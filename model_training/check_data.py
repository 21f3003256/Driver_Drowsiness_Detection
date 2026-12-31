# USAGE
# python check_data.py                  # 4 random train images, 3 augmented versions each
# python check_data.py --split val --n 6 --aug 0
#
# Saves sanity-check sheets to checks/: for each image the raw frame with numbered subset
# points, Ch1, Ch2, Ch3 and the summed heatmap target. Run this before training.

import argparse

import numpy as np
import cv2

import config as C
from data import load_cache, select_subset, augment, make_heatmaps
from preprocessing import all_channels, pad


def to_u8(a, lo, hi):
	return (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype("uint8")


def sheet(gray, pts, visible, title):
	x = pad(all_channels(gray))
	raw = cv2.cvtColor(to_u8(np.pad(gray, ((C.PAD_TOP, C.PAD_BOTTOM), (0, 0)), mode="edge"),
		gray.min(), gray.max()), cv2.COLOR_GRAY2BGR)
	for (k, (px, py)) in enumerate(pts):
		if visible[k]:
			p = (int(round(px)), int(round(py)) + C.PAD_TOP)
			cv2.circle(raw, p, 2, (0, 0, 255), -1)
			cv2.putText(raw, str(C.SUBSET[k]), (p[0] + 3, p[1] - 3), cv2.FONT_HERSHEY_PLAIN,
				0.7, (0, 255, 255), 1)
	panels = [raw] + [cv2.cvtColor(to_u8(x[:, :, c], *r), cv2.COLOR_GRAY2BGR)
		for (c, r) in [(0, C.CH1_CLIP)] + [(c, (-0.4, 0.4)) for c in range(1, x.shape[2] - 1)] + [(x.shape[2] - 1, (0, 1))]]
	hm = make_heatmaps(pts, visible).max(axis=0)
	hm = cv2.resize(hm, (C.IN_W, C.IN_H), interpolation=cv2.INTER_NEAREST)
	panels.append(cv2.applyColorMap(to_u8(hm, 0, 1), cv2.COLORMAP_JET))
	titles = [title, "Ch1"] + ["ch{} DoG {:.1f}% width".format(c, 100 * f) for (c, f) in enumerate(C.DOG_SIGMAS_FRAC, 1)] + ["ch{} CLAHE".format(C.N_CHANNELS - 1)]
	for (p, t) in zip(panels, titles + ["targets"]):
		cv2.putText(p, t, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
	return np.hstack(panels)


if __name__ == "__main__":
	ap = argparse.ArgumentParser()
	ap.add_argument("--split", default="train")
	ap.add_argument("--n", type=int, default=4, help="number of images")
	ap.add_argument("--aug", type=int, default=3, help="augmented versions per image")
	args = ap.parse_args()

	d = load_cache(args.split)
	pts = select_subset(d["pts54"])
	rng = np.random.default_rng(C.SEED)
	out = C.ROOT / "checks"
	out.mkdir(exist_ok=True)

	for i in rng.choice(len(pts), args.n, replace=False):
		gray = d["gray"][i].astype("float32")
		rows = [sheet(gray, pts[i], np.ones(len(pts[i])), "original")]
		for a in range(args.aug):
			(g, p, v) = augment(gray, pts[i], rng)
			rows.append(sheet(g, p, v, "aug {} ({} pts out)".format(a + 1, int((v == 0).sum()))))
		path = out / "{}_{}.png".format(args.split, d["names"][i])
		cv2.imwrite(str(path), np.vstack(rows))
		print("[INFO] saved", path)
