# USAGE
# python evaluate.py --checkpoint runs/unet3ch/best.pt               # test set
# python evaluate.py --checkpoint runs/unet3ch/best.pt --split val --save-images 20
#
# Plan §7: decodes every heatmap (peak + sub-pixel refinement, confidence = peak height) and
# reports NME = mean point error / outer-eye-corner distance (36-45), overall and per group.
# Reports the U-Net result. With SHAPE_CORRECTION = True in config.py it also reports the result
# after the shape-model correction (shape_model.py; off by default).
# Writes next to the checkpoint: eval_<split>_summary.txt, eval_<split>_per_image.csv,
# eval_<split>_points.csv and (optionally) eval_<split>_images/.

import argparse
import csv
from pathlib import Path

import numpy as np
import cv2
import torch
from torch.utils.data import DataLoader

import config as C
from data import LandmarkDataset, load_cache, cached_x
from model import build_model, decode, nme, autocast_dtype
from shape_model import load_or_build


def load_checkpoint(path, device):
	ckpt = torch.load(path, map_location=device, weights_only=False)
	model = build_model(ckpt["config"]).to(device).eval()
	model.load_state_dict(ckpt["model"])
	return model, ckpt["config"], ckpt


def predict_batches(model, loader, cfg, device):
	pts, conf = [], []
	with torch.no_grad():
		for (x, *_rest) in loader:
			amp = autocast_dtype(device, cfg)
			with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
				out = model(x.to(device))
			(p, c) = decode(out.float().cpu().numpy(), cfg["HEATMAP_STRIDE"], cfg["PAD_TOP"])
			pts.append(p)
			conf.append(c)
	return np.concatenate(pts), np.concatenate(conf)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--checkpoint", required=True)
	ap.add_argument("--split", default="test", choices=["train", "val", "test"])
	ap.add_argument("--save-images", type=int, default=10, help="draw this many results (0 = none)")
	args = ap.parse_args()

	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	(model, cfg, ckpt) = load_checkpoint(args.checkpoint, device)
	subset = cfg["SUBSET"]

	d = load_cache(args.split)
	gt = d["pts54"][:, subset].astype("float32")
	ds = LandmarkDataset(d["gray"], gt, x=cached_x(d, cfg), channels=cfg["CHANNELS"], cfg=cfg)
	loader = DataLoader(ds, cfg["BATCH_SIZE"], shuffle=False, num_workers=2)
	(pred, conf) = predict_batches(model, loader, cfg, device)

	out_dir = Path(args.checkpoint).parent
	(raw_scores, raw_err) = nme(pred, gt, subset, cfg["NME_NORM"], cfg["GROUPS"])
	low = conf < cfg["CONF_THRESHOLD"]
	use_shape = C.SHAPE_CORRECTION
	if use_shape:
		(corr, _, replaced) = load_or_build(out_dir, subset).correct(pred, conf)
	else:
		(corr, replaced) = (pred, np.zeros(conf.shape, bool))
	(scores, err) = nme(corr, gt, subset, cfg["NME_NORM"], cfg["GROUPS"])
	tag = "eval_{}".format(args.split)
	lines = ["checkpoint: {} (epoch {}, val loss {:.5f})".format(args.checkpoint, ckpt["epoch"] + 1,
			ckpt["val_loss"]),
		"split: {} ({} images), channels {}, {} points".format(args.split, len(gt), cfg["CHANNELS"],
			len(subset)),
		"NME (normalised by outer-eye-corner distance 36-45):"]
	if not use_shape:
		for (name, v) in scores.items():
			lines.append("  {:6s} mean {:.4f}  median {:.4f}".format(name, v.mean(), np.median(v)))
		lines.append("  failure rate (image NME > 0.10): {:.1%}".format((scores["all"] > 0.10).mean()))
		lines.append("  points with confidence < {}: {:.2%}".format(cfg["CONF_THRESHOLD"], low.mean()))
	else:
		lines.append("  {:6s} {:>22s}   {:>22s}".format("", "U-Net only", "+ shape correction"))
	for name in (scores if use_shape else []):
		(a, b) = (raw_scores[name], scores[name])
		lines.append("  {:6s} mean {:.4f} median {:.4f}   mean {:.4f} median {:.4f}".format(
			name, a.mean(), np.median(a), b.mean(), np.median(b)))
	if use_shape:
		lines.append("  failure rate (image NME > 0.10): {:.1%} -> {:.1%}".format(
			(raw_scores["all"] > 0.10).mean(), (scores["all"] > 0.10).mean()))
		lines.append("  points with confidence < {}: {:.2%}".format(cfg["CONF_THRESHOLD"], low.mean()))
		lines.append("  points replaced by the shape model: {:.2%} (outlier > {} x eye distance or low confidence)".format(
			replaced.mean(), C.SHAPE_OUTLIER))
		lines.append("  images better / worse after correction: {} / {}".format(
			int((scores["all"] < raw_scores["all"] - 1e-4).sum()),
			int((scores["all"] > raw_scores["all"] + 1e-4).sum())))
	print("\n".join(lines))
	(out_dir / (tag + "_summary.txt")).write_text("\n".join(lines) + "\n")

	with open(out_dir / (tag + "_per_image.csv"), "w", newline="") as f:
		w = csv.writer(f)
		w.writerow(["name"] + ["raw_" + k for k in raw_scores] + list(scores) + ["replaced"])
		for i in range(len(gt)):
			w.writerow([d["names"][i]] + ["{:.5f}".format(raw_scores[k][i]) for k in raw_scores] +
				["{:.5f}".format(scores[k][i]) for k in scores] + [int(replaced[i].sum())])
	with open(out_dir / (tag + "_points.csv"), "w", newline="") as f:
		w = csv.writer(f)
		w.writerow(["name", "point", "x_unet", "y_unet", "confidence", "replaced", "x_pred", "y_pred",
			"x_gt", "y_gt", "nme_unet", "nme"])
		for i in range(len(gt)):
			for (k, p) in enumerate(subset):
				w.writerow([d["names"][i], p, "{:.2f}".format(pred[i, k, 0]), "{:.2f}".format(pred[i, k, 1]),
					"{:.3f}".format(conf[i, k]), int(replaced[i, k]),
					"{:.2f}".format(corr[i, k, 0]), "{:.2f}".format(corr[i, k, 1]),
					"{:.2f}".format(gt[i, k, 0]), "{:.2f}".format(gt[i, k, 1]),
					"{:.4f}".format(raw_err[i, k]), "{:.4f}".format(err[i, k])])

	if args.save_images:
		img_dir = out_dir / (tag + "_images")
		img_dir.mkdir(exist_ok=True)
		# the worst (before correction) and a spread of other images
		order = np.argsort(raw_scores["all"])
		picks = np.unique(np.concatenate([order[-args.save_images // 2:],
			order[np.linspace(0, len(order) - 1, args.save_images - args.save_images // 2).astype(int)]]))
		for i in picks:
			vis = cv2.cvtColor(d["gray"][i], cv2.COLOR_GRAY2BGR)
			for k in range(len(subset)):
				cv2.circle(vis, tuple(int(round(v)) for v in gt[i, k]), 2, (0, 255, 0), -1)
				if replaced[i, k]:
					# original U-Net position (hollow magenta) -> shape-model position
					(a, b) = (tuple(int(round(v)) for v in pred[i, k]), tuple(int(round(v)) for v in corr[i, k]))
					cv2.circle(vis, a, 4, (255, 0, 255), 1)
					cv2.line(vis, a, b, (255, 0, 255), 1)
				color = (0, 0, 255) if use_shape or conf[i, k] >= cfg["CONF_THRESHOLD"] else (255, 0, 255)
				cv2.circle(vis, tuple(int(round(v)) for v in corr[i, k]), 2, color, -1)
			text = "NME {:.3f} -> {:.3f}".format(raw_scores["all"][i], scores["all"][i]) if use_shape \
				else "NME {:.3f}".format(scores["all"][i])
			cv2.putText(vis, text, (5, 18),
				cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
			cv2.imwrite(str(img_dir / "{}.png".format(d["names"][i])), vis)
		print("[INFO] images (green = ground truth, red = prediction, magenta = {}) in".format(
			"ring + line: point moved by the shape model" if use_shape else "low confidence"), img_dir)


if __name__ == "__main__":
	main()
