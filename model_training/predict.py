# USAGE
# python predict.py --checkpoint runs/unet3ch/best.pt --input path/to/frame.asc
# python predict.py --checkpoint runs/unet3ch/best.pt --input path/to/folder --output predictions
# python predict.py --checkpoint runs/unet3ch/best.pt --input frame.asc --scale 0.40
#
# Testing only (plan §8): runs the trained model on whole frames (no face detector) - .asc or
# radiometric .tif/.tiff (°C, read like read_thermal.m) or grayscale images. Each frame is resized by --scale (default PREDICT_WIDTH / frame width *
# PREDICT_EXTRA_SCALE), centre-cropped / padded to 464 x 348, given the same 3-channel
# preprocessing as in training, and the points are mapped back to the original frame.
# Points that disagree with the face-shape model (or have low confidence) are replaced by the
# model's position (shape_model.py; SHAPE_CORRECTION in config.py, --no-shape to switch off).
# --shape fill : the shape model only fills in low-confidence points, confident points stay
# --shape full : also replaces confident points that disagree with the fitted shape
# (without --shape, SHAPE_CORRECTION in config.py decides: True = full, False = off)
# Saves <name>_landmarks.png (replaced points in magenta) and <name>_landmarks.csv
# (x, y = final points; x_model, y_model = the U-Net's own points before any replacement).

import argparse
import csv
from pathlib import Path

import numpy as np
import cv2
import torch

import config as C
from evaluate import load_checkpoint
from model import decode
from preprocessing import preprocess, prep_args, read_thermal
from shape_model import load_or_build

EXTS = {".asc", ".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg"}


def to_frame(img, scale):
	# resize, then centre-crop / pad to IMG_W x IMG_H; returns the frame and the mapping
	small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
	fill = float(np.percentile(small, C.FILL_PERCENTILE))
	frame = np.full((C.IMG_H, C.IMG_W), fill, "float32")
	(h, w) = small.shape
	# offsets of the resized image inside the frame (negative = cropped)
	ox, oy = (C.IMG_W - w) // 2, (C.IMG_H - h) // 2
	(fx0, fy0) = (max(ox, 0), max(oy, 0))
	(sx0, sy0) = (max(-ox, 0), max(-oy, 0))
	cw, ch = min(w - sx0, C.IMG_W - fx0), min(h - sy0, C.IMG_H - fy0)
	frame[fy0:fy0 + ch, fx0:fx0 + cw] = small[sy0:sy0 + ch, sx0:sx0 + cw]
	return frame, (ox, oy)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--checkpoint", required=True)
	ap.add_argument("--input", required=True, help=".asc / .tiff / image file, or a folder of them")
	ap.add_argument("--output", default="predictions")
	ap.add_argument("--scale", type=float, default=None,
		help="resize factor for the original frame (default PREDICT_WIDTH / width * PREDICT_EXTRA_SCALE)")
	ap.add_argument("--no-shape", action="store_true", help="skip the shape-model correction")
	ap.add_argument("--shape", choices=["fill", "full"], default=None,
		help="fill = PCA shape model fills in low-confidence points only; full = also replaces outliers")
	args = ap.parse_args()
	if args.no_shape:
		mode = None
	elif args.shape:
		mode = args.shape
	else:
		mode = "full" if C.SHAPE_CORRECTION else None

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	(model, cfg, _) = load_checkpoint(args.checkpoint, device)
	# built from cache/train.npz once; copy runs/<run>/shape_model.npz along with the checkpoint
	shape = None if mode is None else load_or_build(Path(args.checkpoint).parent, cfg["SUBSET"])
	# fill: never replace a confident point (outlier distance = infinity)
	outlier = float("inf") if mode == "fill" else None

	src = Path(args.input)
	files = sorted(p for p in src.iterdir() if p.suffix.lower() in EXTS) \
		if src.is_dir() else [src]
	# a camera .bmp next to an .asc of the same name: use the .asc
	asc = {p.stem for p in files if p.suffix.lower() == ".asc"}
	files = [p for p in files if p.suffix.lower() == ".asc" or p.stem not in asc]
	out = Path(args.output)
	out.mkdir(parents=True, exist_ok=True)

	for (n, path) in enumerate(files, 1):
		try:
			(img, info) = read_thermal(path, warn=False)
		except (ValueError, IOError) as e:
			print("[WARN] skipping {}: {}".format(path.name, e))
			continue
		img = img.astype("float32")
		scale = args.scale or C.PREDICT_WIDTH / img.shape[1] * C.PREDICT_EXTRA_SCALE
		(frame, (ox, oy)) = to_frame(img, scale)

		x = torch.from_numpy(preprocess(frame, cfg["CHANNELS"], **prep_args(cfg)).transpose(2, 0, 1).copy())[None]
		with torch.no_grad():
			heat = model(x.to(device)).float().cpu().numpy()
		(pts, conf) = decode(heat, cfg["HEATMAP_STRIDE"], cfg["PAD_TOP"])
		(pts, conf) = (pts[0], conf[0])
		model_pts = pts.copy()
		if shape is not None:
			(pts, _, replaced) = shape.correct(pts, conf, outlier=outlier)
		else:
			replaced = conf < cfg["CONF_THRESHOLD"]
		# frame coordinates -> original image coordinates
		orig = (pts - [ox, oy]) / scale
		orig_model = (model_pts - [ox, oy]) / scale

		lo, hi = np.percentile(img, (1, 99))
		vis = cv2.cvtColor((np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype("uint8"),
			cv2.COLOR_GRAY2BGR)
		r = max(2, int(round(2 / scale)))
		for (k, (px, py)) in enumerate(orig):
			color = (255, 0, 255) if replaced[k] else (0, 0, 255)
			cv2.circle(vis, (int(round(px)), int(round(py))), r, color, -1)
		cv2.imwrite(str(out / "{}_landmarks.png".format(path.stem)), vis)

		with open(out / "{}_landmarks.csv".format(path.stem), "w", newline="") as f:
			w = csv.writer(f)
			# replaced = 1: position from the shape model (U-Net point was an outlier or not confident);
			# without the shape model it marks low-confidence points
			w.writerow(["point", "x", "y", "confidence", "replaced", "x_model", "y_model"])
			for (k, p) in enumerate(cfg["SUBSET"]):
				w.writerow([p, "{:.2f}".format(orig[k, 0]), "{:.2f}".format(orig[k, 1]),
					"{:.3f}".format(conf[k]), int(replaced[k]),
					"{:.2f}".format(orig_model[k, 0]), "{:.2f}".format(orig_model[k, 1])])
		weak = (conf < cfg["CONF_THRESHOLD"]).mean()
		print("[INFO] {}/{} {}: scale {:.3f}, {} of {} points {}".format(n, len(files), path.name, scale,
			int(replaced.sum()), len(conf), "replaced by the shape model" if shape and weak <= 1 - C.SHAPE_MIN_CONFIDENT
			else "low confidence"))
		if weak > 1 - C.SHAPE_MIN_CONFIDENT:
			print("[WARN] most points are low confidence - the face is probably the wrong size or out of focus; "
				"try another --scale (the face should be about 35 % of the 464 px frame width)")

	print("[INFO] results in", out)


if __name__ == "__main__":
	main()
