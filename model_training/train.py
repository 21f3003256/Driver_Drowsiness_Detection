# USAGE
# python train.py                                   # run name = date/time
# python train.py --run-name unet3ch
# python train.py --run-name unet_ch1 --channels 0  # Ch1-only ablation (plan §7)
# python train.py --resume runs/unet3ch/last.pt     # continue an interrupted run (keeps its saved config)
# python train.py --resume runs/unet3ch/last.pt --patience 50   # continue past early stopping
# python train.py --run-name unet1ch_struct --channels 0 --epochs 90 --struct-weight 0.002
#                                                   # + neighbour-offset (structure) loss
# Group heatmaps (brows / eyes / nose as 3 extra outputs, see GROUP_* in config.py):
# python train.py --calibrate --channels 0 4 --struct-weight 0            # 3 epochs, lambda = 1
#                                                   # -> group_lambda.json (ratio, lambda equal / double)
# python train.py --run-name m5_2ch_clahe_equal --channels 0 4 --struct-weight 0 --group-lambda equal
# python train.py --run-name m6_2ch_clahe_double --channels 0 4 --struct-weight 0 --group-lambda double
# All 54 points (jaw + mouth as 0.25-weight anchors) + groups, best.pt by the 31-point + 3-centre score:
# python train.py --run-name m7_2ch_clahe_54pt_equal --channels 0 4 --struct-weight 0 --all-points \
#     --group-lambda 0.2289766812059393 --select score
# Same as m7 with only the 31 main points (no --all-points), to measure what the anchors add:
# python train.py --run-name m8_2ch_clahe_31pt_equal --channels 0 4 --struct-weight 0 \
#     --group-lambda 0.2289766812059393 --select score
#
# Trains the 34-point heatmap U-Net from scratch on cache/{train,val}.npz (run prepare_data.py
# first). Writes runs/<run_name>/: config.json, log.csv, best.pt (lowest val loss), last.pt.

import argparse
import csv
import json
import math
import random
import time
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader

import config as C
from data import LandmarkDataset, load_cache, select_subset, point_weights, cached_x
from model import (build_model, heatmap_loss, structure_loss, structure_pairs, decode, nme, autocast_dtype,
	group_index, group_loss, group_centres, selection_score)


def config_dict():
	return {k: (str(v) if hasattr(v, "as_posix") else v)
		for (k, v) in vars(C).items() if k.isupper()}


def seed_everything(seed):
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)


def worker_init(worker_id):
	# give every DataLoader worker its own, reproducible numpy stream for augmentation
	np.random.seed(torch.initial_seed() % 2 ** 32)


def lr_at(epoch, cfg):
	t = min(epoch / max(cfg["EPOCHS"] - 1, 1), 1.0)
	return cfg["LR_END"] + 0.5 * (cfg["LR_START"] - cfg["LR_END"]) * (1 + math.cos(math.pi * t))


def struct_weight_at(epoch, cfg):
	# 0 for the first STRUCT_START epochs (heatmaps form first), then a linear ramp over
	# STRUCT_WARMUP epochs up to STRUCT_WEIGHT
	(start, warm) = (cfg.get("STRUCT_START", 0), cfg.get("STRUCT_WARMUP", 0))
	t = epoch + 1 - start
	if t <= 0:
		return 0.0
	return cfg.get("STRUCT_WEIGHT", 0.0) * (min(1.0, t / warm) if warm else 1.0)


def losses(out, gout, target, visible, pts, cfg, point_w, struct, weight, groups):
	# point heatmap loss, structure loss (always computed for the log), group loss (0 without
	# group head) and the total that is optimised
	hm = heatmap_loss(out, target, visible, point_w, cfg["POS_WEIGHT"])
	(pairs, norm) = struct
	st = structure_loss(out, pts, visible, pairs, norm, cfg["HEATMAP_STRIDE"], cfg["PAD_TOP"],
		cfg["STRUCT_BETA"]) if len(pairs) else torch.zeros((), device=out.device)
	gl = group_loss(gout, target, visible, groups, cfg["POS_WEIGHT"]) if gout is not None \
		else torch.zeros((), device=out.device)
	return hm, st, gl, hm + weight * st + cfg.get("GROUP_LAMBDA", 0.0) * gl


def resolve_group_lambda(value, cfg):
	# "equal" / "double" -> (1 or 2) / ratio from group_lambda.json (--calibrate); a number as it is
	if value in ("equal", "double"):
		path = C.ROOT / C.GROUP_LAMBDA_FILE
		if not path.exists():
			raise SystemExit("[ERROR] {} not found - run: python train.py --calibrate --channels {} "
				"--struct-weight 0".format(path, " ".join(map(str, cfg["CHANNELS"]))))
		cal = json.loads(path.read_text())
		if cal["channels"] != cfg["CHANNELS"] or cal["struct_weight"] != cfg["STRUCT_WEIGHT"]:
			print("[WARN] calibration was done with channels {} / struct weight {}, this run uses {} / {}".format(
				cal["channels"], cal["struct_weight"], cfg["CHANNELS"], cfg["STRUCT_WEIGHT"]))
		lam = cal["lambda_" + value]
		print("[INFO] group lambda {} = {} / ratio {:.4f} = {:.4f} (from {})".format(
			value, 1 if value == "equal" else 2, cal["ratio"], lam, path.name))
		return lam
	return float(value)


def evaluate(model, loader, device, cfg, point_w, amp, struct, weight, groups):
	model.eval()
	sums, n, preds, gts, cents = np.zeros(4), 0, [], [], []
	with torch.no_grad():
		for (x, target, visible, pts) in loader:
			x, target, visible, p_gt = (t.to(device) for t in (x, target, visible, pts))
			with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
				(out, gout) = model(x, groups=True)
			sums += np.array([v.item() for v in losses(out, gout, target, visible, p_gt, cfg, point_w,
				struct, weight, groups)]) * len(x)
			n += len(x)
			(p, _) = decode(out.float().cpu().numpy(), cfg["HEATMAP_STRIDE"], cfg["PAD_TOP"])
			preds.append(p)
			gts.append(pts.numpy())
			if groups and gout is not None:
				cents.append(group_centres(gout.float().cpu().numpy(), cfg["HEATMAP_STRIDE"], cfg["PAD_TOP"],
					cfg["GROUP_CENTRE_LEVEL"]))
	(pred, gt) = (np.concatenate(preds), np.concatenate(gts))
	(scores, _) = nme(pred, gt, cfg["SUBSET"], cfg["NME_NORM"])
	(score, main, cerr) = selection_score(pred, gt, cfg, np.concatenate(cents) if cents else None, groups)
	# point loss, structure loss, group loss, total loss, NME (all subset points),
	# score (main points + group centres), main-point NME, group-centre error (nan without groups)
	return (*(sums / n), float(scores["all"].mean()), float(score.mean()), float(main.mean()),
		float(cerr.mean()) if cerr is not None else float("nan"))


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--run-name", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
	ap.add_argument("--channels", type=int, nargs="+", default=None,
		help="override CHANNELS, e.g. --channels 0 for the Ch1-only ablation")
	ap.add_argument("--epochs", type=int, default=None, help="override EPOCHS")
	ap.add_argument("--limit", type=int, default=None, help="use only N train/val images (smoke test)")
	ap.add_argument("--resume", default=None, help="path to a last.pt to continue from")
	ap.add_argument("--patience", type=int, default=None,
		help="override EARLY_STOP_PATIENCE (needed on --resume: a resumed run keeps its saved config)")
	ap.add_argument("--struct-weight", type=float, default=None,
		help="override STRUCT_WEIGHT (neighbour-offset loss; 0 = off), e.g. 0.002")
	ap.add_argument("--group-lambda", default=None,
		help="group heatmaps on: 'equal' or 'double' (from group_lambda.json, see --calibrate) or a number")
	ap.add_argument("--calibrate", action="store_true",
		help="short run with group lambda = 1 that measures group loss / point loss -> group_lambda.json")
	ap.add_argument("--all-points", action="store_true",
		help="predict all 54 points; points outside MAIN_POINTS (jaw, mouth) are anchors with ANCHOR_WEIGHT")
	ap.add_argument("--anchor-weight", type=float, default=None, help="override ANCHOR_WEIGHT (default 0.25)")
	ap.add_argument("--select", choices=["loss", "score"], default=None,
		help="best.pt / early stopping by val total loss or by the main-point + group-centre score (SELECT_BY)")
	args = ap.parse_args()
	if args.resume and (args.all_points or args.anchor_weight is not None):
		raise SystemExit("[ERROR] --all-points / --anchor-weight cannot change a resumed run")
	if args.calibrate and (args.resume or args.group_lambda):
		raise SystemExit("[ERROR] --calibrate cannot be combined with --resume or --group-lambda")
	if args.calibrate and args.run_name == ap.get_default("run_name"):
		args.run_name = "calibrate_groups"

	resume = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
	cfg = resume["config"] if resume else config_dict()
	if args.channels is not None:
		cfg["CHANNELS"] = args.channels
	if args.epochs is not None:
		cfg["EPOCHS"] = args.epochs
	if args.patience is not None:
		cfg["EARLY_STOP_PATIENCE"] = args.patience
	if args.struct_weight is not None:
		cfg["STRUCT_WEIGHT"] = args.struct_weight
	for k in ("STRUCT_WEIGHT", "STRUCT_START", "STRUCT_WARMUP", "STRUCT_BETA", "STRUCT_PAIRS"):
		cfg.setdefault(k, 0.0 if k == "STRUCT_WEIGHT" else getattr(C, k))  # runs saved before these existed
	cfg.setdefault("GROUP_LAMBDA", 0.0)
	cfg.setdefault("GROUP_WEIGHTS", C.GROUP_WEIGHTS)
	cfg.setdefault("MAIN_POINTS", C.MAIN_POINTS)        # runs saved before these existed
	cfg.setdefault("ANCHOR_WEIGHT", C.ANCHOR_WEIGHT)
	cfg.setdefault("SELECT_BY", "loss")
	cfg.setdefault("GROUP_CENTRE_LEVEL", C.GROUP_CENTRE_LEVEL)
	if args.all_points:
		cfg["SUBSET"] = list(range(C.N_POINTS_ALL))
	if args.anchor_weight is not None:
		cfg["ANCHOR_WEIGHT"] = args.anchor_weight
	if args.select is not None:
		cfg["SELECT_BY"] = args.select
	if args.calibrate:
		(cfg["GROUP_LAMBDA"], cfg["EPOCHS"]) = (1.0, C.GROUP_CALIBRATION_EPOCHS)
	elif args.group_lambda is not None:
		cfg["GROUP_LAMBDA"] = resolve_group_lambda(args.group_lambda, cfg)
	run_dir = C.RUNS_DIR / (resume["run_name"] if resume else args.run_name)
	run_dir.mkdir(parents=True, exist_ok=True)
	with open(run_dir / "config.json", "w") as f:
		json.dump(cfg, f, indent=2)

	seed_everything(cfg["SEED"])
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	torch.backends.cudnn.benchmark = True
	print("[INFO] device: {} | run: {} | channels: {} | Ch1 range {} pad {}".format(
		torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu", run_dir.name, cfg["CHANNELS"],
		tuple(cfg["CH1_CLIP"]), cfg["PAD_VALUES"][0]))
	n_main = sum(p in cfg["MAIN_POINTS"] for p in cfg["SUBSET"])
	print("[INFO] points: {} ({} main, {} anchors x{}) | best.pt by: {}".format(len(cfg["SUBSET"]), n_main,
		len(cfg["SUBSET"]) - n_main, cfg["ANCHOR_WEIGHT"],
		"val total loss" if cfg["SELECT_BY"] == "loss" else "val score (main points + group centres)"))

	tr, va = load_cache("train"), load_cache("val")
	lim = slice(None, args.limit)
	train_ds = LandmarkDataset(tr["gray"][lim], select_subset(tr["pts54"][lim], cfg["SUBSET"]),
		augment=cfg["AUGMENT"], channels=cfg["CHANNELS"], cfg=cfg)
	vx = cached_x(va, cfg)
	val_ds = LandmarkDataset(va["gray"][lim], select_subset(va["pts54"][lim], cfg["SUBSET"]),
		x=vx[lim] if vx is not None else None, channels=cfg["CHANNELS"], cfg=cfg)
	g = torch.Generator()
	g.manual_seed(cfg["SEED"])
	workers = cfg["NUM_WORKERS"]
	train_dl = DataLoader(train_ds, cfg["BATCH_SIZE"], shuffle=True, drop_last=True,
		num_workers=workers, worker_init_fn=worker_init, generator=g,
		pin_memory=device.type == "cuda", persistent_workers=workers > 0)
	val_dl = DataLoader(val_ds, cfg["BATCH_SIZE"], shuffle=False, num_workers=min(workers, 2),
		pin_memory=device.type == "cuda")
	print("[INFO] train {} images, val {} images".format(len(train_ds), len(val_ds)))

	model = build_model(cfg).to(device)
	opt = torch.optim.Adam(model.parameters(), lr=cfg["LR_START"], weight_decay=cfg["WEIGHT_DECAY"])
	amp = autocast_dtype(device, cfg)
	print("[INFO] precision: {}".format("bfloat16 mixed" if amp else "float32"))
	point_w = torch.tensor(point_weights(cfg), device=device)
	print("[INFO] model parameters: {:.1f} M".format(sum(p.numel() for p in model.parameters()) / 1e6))
	(pairs, norm) = structure_pairs(cfg)
	struct = (pairs.to(device), norm)
	print("[INFO] structure loss: weight {} on {} neighbour pairs{}".format(cfg["STRUCT_WEIGHT"], len(pairs),
		" (from epoch {}, ramped up over {} epochs)".format(cfg["STRUCT_START"] + 1, cfg["STRUCT_WARMUP"])
		if cfg["STRUCT_WEIGHT"] else " (off - logged only)"))
	groups = group_index(cfg) if cfg["GROUP_LAMBDA"] else []
	print("[INFO] group heatmaps: {}".format("lambda {:.4f}, {}".format(cfg["GROUP_LAMBDA"], ", ".join(
		"{} x{}".format(name, w) for (name, w, _) in groups)) if groups else "off"))

	start, best, bad = 0, float("inf"), 0
	if resume:
		model.load_state_dict(resume["model"])
		opt.load_state_dict(resume["optimizer"])
		(start, best, bad) = (resume["epoch"] + 1, resume["best_val_loss"], resume["bad_epochs"])
		print("[INFO] resumed at epoch {} | epochs {} | patience {} (no improvement for {} so far)".format(
			start + 1, cfg["EPOCHS"], cfg["EARLY_STOP_PATIENCE"], bad))

	log_path = run_dir / "log.csv"
	history = []                                    # (train point loss, train group loss) per epoch
	if not resume:
		with open(log_path, "w", newline="") as f:
			csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_loss", "val_nme", "seconds",
				"train_heatmap", "train_struct", "val_heatmap", "val_struct", "train_group", "val_group",
				"val_score", "val_nme_main", "val_centre"])

	for epoch in range(start, cfg["EPOCHS"]):
		t0 = time.time()
		lr = lr_at(epoch, cfg)
		sw = struct_weight_at(epoch, cfg)
		for group in opt.param_groups:
			group["lr"] = lr

		model.train()
		sums, n = np.zeros(4), 0
		for (x, target, visible, pts) in train_dl:
			x, target, visible, pts = (t.to(device, non_blocking=True) for t in (x, target, visible, pts))
			with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
				(out, gout) = model(x, groups=True)
			(hm, st, gl, loss) = losses(out, gout, target, visible, pts, cfg, point_w, struct, sw, groups)
			if not torch.isfinite(loss):
				raise SystemExit("[ERROR] loss is {} at epoch {} - set MIXED_PRECISION = False "
					"in config.py and resume from last.pt".format(loss.item(), epoch + 1))
			opt.zero_grad(set_to_none=True)
			loss.backward()
			opt.step()
			sums += np.array([hm.item(), st.item(), gl.item(), loss.item()]) * len(x)
			n += len(x)
		(tr_hm, tr_st, tr_gl, total) = sums / n
		history.append((tr_hm, tr_gl))

		# full structure weight, so epochs compare fairly during the ramp; the total includes
		# GROUP_LAMBDA x group loss, so best.pt / early stopping use the same total as training
		(va_hm, va_st, va_gl, val_loss, val_nme, val_score, val_main, val_cent) = evaluate(model, val_dl, device,
			cfg, point_w, amp, struct, cfg["STRUCT_WEIGHT"], groups)
		metric = val_score if cfg["SELECT_BY"] == "score" else val_loss
		secs = time.time() - t0
		with open(log_path, "a", newline="") as f:
			csv.writer(f).writerow([epoch + 1, "{:.2e}".format(lr), "{:.6f}".format(total),
				"{:.6f}".format(val_loss), "{:.4f}".format(val_nme), "{:.0f}".format(secs),
				"{:.6f}".format(tr_hm), "{:.4f}".format(tr_st), "{:.6f}".format(va_hm), "{:.4f}".format(va_st),
				"{:.6f}".format(tr_gl), "{:.6f}".format(va_gl), "{:.4f}".format(val_score),
				"{:.4f}".format(val_main), "{:.4f}".format(val_cent)])

		improved = metric < best
		if improved:
			best, bad = metric, 0
		else:
			bad += 1
		state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "config": cfg, "run_name": run_dir.name,
			"epoch": epoch, "best_val_loss": best, "bad_epochs": bad,
			"val_loss": val_loss, "val_nme": val_nme, "val_score": val_score, "select_by": cfg["SELECT_BY"]}
		if improved:
			torch.save(state, run_dir / "best.pt")
		torch.save(state, run_dir / "last.pt")

		print("[{:3d}/{}] lr {:.1e} | train {:.5f} | val {:.5f} | val NME {:.4f} | struct tr {:.4f} va {:.4f}"
			"{} | {:.0f}s{}".format(epoch + 1, cfg["EPOCHS"], lr, total, val_loss, val_nme, tr_st, va_st,
			(" | point tr {:.6f} | group tr {:.6f} va {:.6f}".format(tr_hm, tr_gl, va_gl) if groups else "") +
			(" | score {:.4f} (main {:.4f}, centres {:.4f})".format(val_score, val_main, val_cent)
				if cfg["SELECT_BY"] == "score" else ""),
			secs, "  * best" if improved else ""))

		if bad >= cfg["EARLY_STOP_PATIENCE"]:
			print("[INFO] early stopping: no val-{} improvement for {} epochs".format(cfg["SELECT_BY"], bad))
			break

	print("[INFO] best val {} {:.5f} -> {}".format(cfg["SELECT_BY"], best, run_dir / "best.pt"))

	if args.calibrate:
		# ratio = mean group loss / mean point loss over epochs GROUP_CALIBRATION_FROM..end
		use = history[C.GROUP_CALIBRATION_FROM - 1:]
		ratio = float(np.mean([g for (_, g) in use]) / np.mean([h for (h, _) in use]))
		cal = {"ratio": ratio, "lambda_equal": 1.0 / ratio, "lambda_double": 2.0 / ratio,
			"epochs_used": [C.GROUP_CALIBRATION_FROM, len(history)],
			"point_loss": [h for (h, _) in history], "group_loss": [g for (_, g) in history],
			"channels": cfg["CHANNELS"], "struct_weight": cfg["STRUCT_WEIGHT"], "run": run_dir.name}
		for path in (C.ROOT / C.GROUP_LAMBDA_FILE, run_dir / C.GROUP_LAMBDA_FILE):
			path.write_text(json.dumps(cal, indent=2))
		print("[INFO] calibration: group / point loss = {:.4f} (epochs {}-{}) -> lambda equal {:.4f}, "
			"double {:.4f} -> {}".format(ratio, C.GROUP_CALIBRATION_FROM, len(history), cal["lambda_equal"],
			cal["lambda_double"], C.ROOT / C.GROUP_LAMBDA_FILE))


if __name__ == "__main__":
	main()
