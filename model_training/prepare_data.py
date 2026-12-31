# USAGE
# python prepare_data.py
#
# Reads dataset/<COLOR>/{train,val,test}, keeps matched image/json pairs (minus challenging
# images) and writes cache/<split>.npz with:
#   gray   N x 348 x 464 uint8       raw frames (train.py augments these, plan §5)
#   pts54  N x 54 x 2 float32        all 54 landmarks (x, y) in frame pixels
#   boxes  N x 4 float32             annotated face boxes (only used for statistics)
#   names  N                         file names
#   x      N x 352 x 464 x 4 float16 preprocessed, padded inputs, all channels (val / test only)
# Skipped files are listed in cache/skipped_<split>.txt.

import numpy as np
from tqdm import tqdm

import config as C
from data import list_split, read_landmarks
from preprocessing import preprocess, read_thermal


def build(split):
	pairs, skipped = list_split(split)
	gray, pts54, boxes, names = [], [], [], []
	for (name, imagePath, jsonPath) in tqdm(pairs, desc=split):
		# same reader as for own frames; refuses colour-palette images instead of converting them
		try:
			(T, _) = read_thermal(imagePath, warn=False)
		except (ValueError, IOError) as e:
			skipped.append((name, "unreadable: {}".format(e)))
			continue
		if T.shape != (C.IMG_H, C.IMG_W) or T.max() > 255:
			skipped.append((name, "not an 8-bit {}x{} gray image".format(C.IMG_W, C.IMG_H)))
			continue
		image = T.astype("uint8")
		(box, pts) = read_landmarks(jsonPath)
		if len(pts) != C.N_POINTS_ALL:
			skipped.append((name, "{} landmarks instead of {}".format(len(pts), C.N_POINTS_ALL)))
			continue
		gray.append(image)
		pts54.append(pts)
		boxes.append(box if box else (np.nan,) * 4)
		names.append(name)

	out = {"gray": np.array(gray), "pts54": np.array(pts54, "float32"),
		"boxes": np.array(boxes, "float32"), "names": np.array(names)}
	if split != "train":
		# fixed inputs for validation / testing; all 3 channels, the run selects its channels
		out["x"] = np.array([preprocess(g, list(range(C.N_CHANNELS))) for g in tqdm(gray, desc=split + " preprocess")],
			"float16")
		(out["ch1_clip"], out["pad0"]) = (np.array(C.CH1_CLIP, "float32"), np.float32(C.PAD_VALUES[0]))

	C.CACHE_DIR.mkdir(parents=True, exist_ok=True)
	np.savez(C.CACHE_DIR / "{}.npz".format(split), **out)
	with open(C.CACHE_DIR / "skipped_{}.txt".format(split), "w") as f:
		f.writelines("{}\t{}\n".format(n, r) for (n, r) in sorted(skipped))

	reasons = {}
	for (_, r) in skipped:
		reasons[r] = reasons.get(r, 0) + 1
	subjects = len({n.split("_")[0] for n in names})
	widths = (out["boxes"][:, 2] - out["boxes"][:, 0]) / C.IMG_W * 100
	print("[INFO] {}: {} images, {} subjects, skipped {} | face width {:.0f}-{:.0f} % "
		"(median {:.0f} %)".format(split, len(names), subjects, reasons or 0,
		np.nanmin(widths), np.nanmax(widths), np.nanmedian(widths)))


if __name__ == "__main__":
	for split in ("train", "val", "test"):
		build(split)
