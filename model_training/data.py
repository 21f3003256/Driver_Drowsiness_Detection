# Dataset loading (plan §0), landmark subset (§1), augmentation (§5) and heatmap targets (§4).

import json
import os

import numpy as np
import cv2
import torch
from torch.utils.data import Dataset

import config as C
from preprocessing import preprocess, prep_args


# ---------------------------------------------------------------- reading the annotations

def read_landmarks(jsonPath):
	# returns the face box (xs, ys, xe, ye) and the 54 (x, y) points in file order, skipping
	# the "face" rectangle, exactly as the authors' loader does (labels vary: lip_p1 / lip-p1)
	with open(jsonPath) as f:
		data = json.load(f)
	box, points = None, []
	for shape in data["shapes"]:
		if shape["label"] == "face":
			[[xs, ys], [xe, ye]] = shape["points"]
			box = (min(xs, xe), min(ys, ye), max(xs, xe), max(ys, ye))
		else:
			points.extend(shape["points"])
	return box, np.array(points, dtype="float32")


def challenging_set():
	if not C.EXCLUDE_CHALLENGING:
		return set()
	rows = open(C.CHALLENGING_CSV).read().split()[1:]
	return {tuple(int(v) for v in r.split(",")) for r in rows}


def list_split(split):
	# matched (image, json) pairs of one split, minus challenging images; also returns the
	# skipped files with the reason, so prepare_data.py can report them
	root = C.DATASET_DIR / C.COLOR / split
	images = {os.path.splitext(f)[0]: root / "images" / f for f in os.listdir(root / "images")}
	jsons = {os.path.splitext(f)[0]: root / "json" / f for f in os.listdir(root / "json")
		if f.endswith(".json")}
	hard = challenging_set()

	pairs, skipped = [], []
	for name in sorted(set(images) | set(jsons)):
		if name not in jsons:
			skipped.append((name, "image without json"))
			continue
		if name not in images:
			skipped.append((name, "json without image"))
			continue
		# filename: sub_trial_exp_pos_...
		(sub, trial, _, pos) = name.split("_")[:4]
		if (int(sub), int(trial), int(pos)) in hard:
			skipped.append((name, "challenging"))
			continue
		pairs.append((name, images[name], jsons[name]))
	return pairs, skipped


# ---------------------------------------------------------------- subset helpers

def subset_mirror(subset=None):
	# permutation of the subset that swaps left/right after a horizontal flip
	subset = C.SUBSET if subset is None else subset
	pos = {p: i for (i, p) in enumerate(subset)}
	missing = [C.MIRROR_54[p] for p in subset if C.MIRROR_54[p] not in pos]
	assert not missing, "SUBSET must contain the mirror partner of every point: {}".format(missing)
	return np.array([pos[C.MIRROR_54[p]] for p in subset])


def point_weights(cfg=None):
	# heatmap-loss weight per subset point: MAIN_POINTS 1 (eyes EYE_WEIGHT), anchors ANCHOR_WEIGHT
	cfg = cfg or {}
	subset = cfg.get("SUBSET", C.SUBSET)
	main = cfg.get("MAIN_POINTS", C.MAIN_POINTS)
	w = np.ones(len(subset), "float32")
	for (i, p) in enumerate(subset):
		if p not in main:
			w[i] = cfg.get("ANCHOR_WEIGHT", C.ANCHOR_WEIGHT)
		elif p in C.EYES:
			w[i] = cfg.get("EYE_WEIGHT", C.EYE_WEIGHT)
	return w


# ---------------------------------------------------------------- augmentation (raw frame first)

def augment(gray, pts, rng, subset=None):
	# gray: H x W float32 raw frame, pts: K x 2 (x, y) -> augmented frame, points, visibility
	(h, w) = gray.shape
	pts = pts.copy()

	if rng.random() < C.FLIP_PROB:
		gray = gray[:, ::-1].copy()
		pts[:, 0] = (w - 1) - pts[:, 0]
		pts = pts[subset_mirror(subset)]

	# rotate / scale about the face centre, then shift
	angle = rng.uniform(-C.ROTATION_DEG, C.ROTATION_DEG)
	scale = rng.uniform(*C.SCALE_RANGE)
	(cx, cy) = pts.mean(axis=0)
	M = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, scale)
	M[0, 2] += rng.uniform(-C.TRANSLATE_FRAC, C.TRANSLATE_FRAC) * w
	M[1, 2] += rng.uniform(-C.TRANSLATE_FRAC, C.TRANSLATE_FRAC) * h

	fill = float(np.percentile(gray, C.FILL_PERCENTILE))
	gray = cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_LINEAR,
		borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
	pts = pts @ M[:, :2].T + M[:, 2]

	visible = ((pts[:, 0] >= 0) & (pts[:, 0] <= w - 1) &
		(pts[:, 1] >= 0) & (pts[:, 1] <= h - 1)).astype("float32")
	return gray, pts.astype("float32"), visible


# ---------------------------------------------------------------- heatmap targets

def heatmap_shape():
	return (C.IN_H // C.HEATMAP_STRIDE, C.IN_W // C.HEATMAP_STRIDE)


def grid_to_input(i):
	# centre of heatmap cell i, in input-pixel coordinates
	return (i + 0.5) * C.HEATMAP_STRIDE - 0.5


def make_heatmaps(pts, visible):
	# pts in frame coordinates (before padding) -> K x Hh x Wh Gaussian spots
	(hh, wh) = heatmap_shape()
	xs = grid_to_input(np.arange(wh, dtype="float32"))
	ys = grid_to_input(np.arange(hh, dtype="float32"))
	maps = np.zeros((len(pts), hh, wh), "float32")
	s2 = 2 * C.HEATMAP_SIGMA ** 2
	for (k, (x, y)) in enumerate(pts):
		if visible[k] > 0:
			gx = np.exp(-(xs - x) ** 2 / s2)
			gy = np.exp(-(ys - (y + C.PAD_TOP)) ** 2 / s2)
			maps[k] = np.outer(gy, gx)
	return maps


# ---------------------------------------------------------------- datasets

class LandmarkDataset(Dataset):
	# gray: N x H x W uint8 raw frames, pts: N x K x 2 subset points.
	# With augment=True the 3 channels are computed after the geometric augmentation.
	# cfg: the run's config (subset for the flip, Ch1 range / padding); None = config.py
	def __init__(self, gray, pts, augment=False, x=None, channels=None, cfg=None):
		self.gray, self.pts, self.augment = gray, pts, augment
		self.x = x                                      # optional cached preprocessed inputs
		self.channels = C.CHANNELS if channels is None else channels
		self.subset = (cfg or {}).get("SUBSET", C.SUBSET)
		self.prep = prep_args(cfg) if cfg else {}

	def __len__(self):
		return len(self.pts)

	def __getitem__(self, i):
		pts = self.pts[i]
		visible = np.ones(len(pts), "float32")
		if self.augment:
			rng = np.random.default_rng(np.random.randint(0, 2 ** 31))
			(gray, pts, visible) = augment(self.gray[i].astype("float32"), pts, rng, self.subset)
			x = preprocess(gray, self.channels, **self.prep)
		elif self.x is not None and max(self.channels) < self.x.shape[-1]:
			x = self.x[i][:, :, self.channels].astype("float32")
		else:
			x = preprocess(self.gray[i], self.channels, **self.prep)

		return (torch.from_numpy(x.transpose(2, 0, 1).copy()),
			torch.from_numpy(make_heatmaps(pts, visible)),
			torch.from_numpy(visible),
			torch.from_numpy(pts.astype("float32")))


def load_cache(split):
	path = C.CACHE_DIR / "{}.npz".format(split)
	if not path.exists():
		raise SystemExit("{} not found - run prepare_data.py first".format(path))
	d = np.load(path, allow_pickle=False)
	return {k: d[k] for k in d.files}


def select_subset(pts54, subset=None):
	return pts54[:, C.SUBSET if subset is None else subset].astype("float32")


def cached_x(d, cfg):
	# the cache's preprocessed inputs if they were made with the run's Ch1 range and padding, else
	# None (the dataset then preprocesses on the fly). Caches without the stored range used -0.5..1.5.
	if "x" not in d:
		return None
	clip = tuple(float(v) for v in d["ch1_clip"]) if "ch1_clip" in d else (-0.5, 1.5)
	pad0 = float(d["pad0"]) if "pad0" in d else -0.5
	want = prep_args(cfg)
	if clip != tuple(float(v) for v in want["clip"]) or pad0 != float(want["pad_values"][0]):
		print("[INFO] cached inputs use Ch1 range {} / pad {}, this model {} / {} -> preprocessing on the fly".format(
			clip, pad0, want["clip"], want["pad_values"][0]))
		return None
	return d["x"]
