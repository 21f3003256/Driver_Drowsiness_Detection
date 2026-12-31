# U-Net (plan §6), heatmap loss, heatmap decoding and NME (plan §7).

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_block(cin, cout, bn):
	layers = []
	for c in (cin, cout):
		layers += [nn.Conv2d(c, cout, 3, padding=1, bias=not bn)]
		if bn:
			layers += [nn.BatchNorm2d(cout)]
		layers += [nn.ReLU(inplace=True)]
	return nn.Sequential(*layers)


class UNet(nn.Module):
	# depth down/up stages; with stride 2 the head sits on the half-resolution decoder level
	def __init__(self, in_ch, out_ch, base=64, depth=4, bn=True, stride=1, activation="sigmoid", n_groups=0):
		super().__init__()
		chs = [base * 2 ** i for i in range(depth + 1)]
		self.down = nn.ModuleList([conv_block(in_ch, chs[0], bn)] +
			[conv_block(chs[i - 1], chs[i], bn) for i in range(1, depth + 1)])
		self.n_up = depth - int(np.log2(stride))
		self.up = nn.ModuleList([nn.ConvTranspose2d(chs[i], chs[i - 1], 2, stride=2)
			for i in range(depth, depth - self.n_up, -1)])
		self.dec = nn.ModuleList([conv_block(2 * chs[i - 1], chs[i - 1], bn)
			for i in range(depth, depth - self.n_up, -1)])
		self.head = nn.Conv2d(chs[depth - self.n_up], out_ch, 1)
		self.activation = activation
		if activation == "sigmoid":
			# start near 0 (almost every target pixel is background) instead of 0.5
			nn.init.constant_(self.head.bias, -4.6)
		# optional group heatmaps (brows / eyes / nose), a separate 1x1 head on the same decoder
		# features; created last, so the rest of the network starts exactly as without it
		self.group_head = nn.Conv2d(chs[depth - self.n_up], n_groups, 1) if n_groups else None
		if self.group_head is not None and activation == "sigmoid":
			nn.init.constant_(self.group_head.bias, -4.6)

	def forward(self, x, groups=False):
		# returns the point heatmaps; with groups=True also the group heatmaps (training only)
		skips = []
		for (i, block) in enumerate(self.down):
			x = block(x if i == 0 else F.max_pool2d(x, 2))
			skips.append(x)
		x = skips.pop()
		for (up, dec) in zip(self.up, self.dec):
			x = dec(torch.cat([skips.pop(), up(x)], dim=1))
		act = torch.sigmoid if self.activation == "sigmoid" else (lambda t: t)
		pts = act(self.head(x))
		if groups:
			return pts, (act(self.group_head(x)) if self.group_head is not None else None)
		return pts


def autocast_dtype(device, cfg):
	# bfloat16 mixed precision on Ampere or newer (RTX 30xx+). Older cards run fp32: fp16
	# gives NaN in this U-Net on GTX 16xx cards (tested on a GTX 1660 SUPER).
	if cfg["MIXED_PRECISION"] and device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8:
		return torch.bfloat16
	return None


def build_model(cfg):
	# cfg: dict with the config values saved in the checkpoint
	n_groups = len(group_index(cfg)) if cfg.get("GROUP_LAMBDA", 0) else 0
	return UNet(len(cfg["CHANNELS"]), len(cfg["SUBSET"]), cfg["BASE_CHANNELS"], cfg["DEPTH"],
		cfg["BATCH_NORM"], cfg["HEATMAP_STRIDE"], cfg["OUTPUT_ACTIVATION"], n_groups)


def group_index(cfg):
	# [(name, weight, [indices into SUBSET])] for every GROUP_WEIGHTS group present in SUBSET
	import config as C
	groups = {"brows": C.BROWS, "eyes": C.EYES, "nose": C.NOSE}
	sub = list(cfg["SUBSET"])
	out = []
	for (name, w) in cfg.get("GROUP_WEIGHTS", C.GROUP_WEIGHTS).items():
		idx = [sub.index(p) for p in groups[name] if p in sub]
		if idx:
			out.append((name, float(w), idx))
	return out


def group_loss(pred, target, visible, groups, pos_weight):
	# pred B x G x H x W group maps; target B x K x H x W point maps. Group target = pixel-wise
	# max of the group's point Gaussians (a point outside the frame has an all-zero map). Same
	# weighted MSE as heatmap_loss per group, then the weighted mean over the groups.
	(total, wsum) = (0.0, 0.0)
	for (g, (_, w, idx)) in enumerate(groups):
		tg = target[:, idx].amax(1)
		vg = visible[:, idx].amax(1)                       # group counts if any point is visible
		wpix = (1 + pos_weight * tg) * vg[:, None, None]
		n = (vg.sum() * tg.shape[1] * tg.shape[2]).clamp(min=1)
		total = total + w * ((pred[:, g].float() - tg) ** 2 * wpix).sum() / n
		wsum += w
	return total / wsum


def heatmap_loss(pred, target, visible, point_w, pos_weight):
	# weighted MSE: pixels near a spot count (1 + pos_weight) times more than background;
	# points that left the frame (visible = 0) are masked out
	# divided by the summed point weights, i.e. a weighted mean over the points: with all weights 1
	# (every run up to m6) this is the plain mean; with 0.25-weight anchors the loss keeps the size of
	# a main point's loss, so a group lambda calibrated on 31 points keeps its meaning
	w = (1 + pos_weight * target) * (visible * point_w)[:, :, None, None]
	n = ((visible * point_w).sum() * target.shape[2] * target.shape[3]).clamp(min=1)
	return ((pred.float() - target) ** 2 * w).sum() / n


def soft_argmax(heat, stride, pad_top, beta):
	# differentiable point positions: expected position under softmax(beta x heatmap) over the
	# whole map. heat B x K x H x W (tensor) -> pts B x K x 2 (x, y in frame coords).
	# A sharp peak gives its own position; a weak or missing peak lets the background pull the
	# point towards the map centre, so hiding an uncertain point is penalised, not ignored.
	(b, k, h, w) = heat.shape
	p = torch.softmax(beta * heat.float().reshape(b, k, -1), dim=2).reshape(b, k, h, w)
	xs = (torch.arange(w, device=heat.device, dtype=torch.float32) + 0.5) * stride - 0.5
	ys = (torch.arange(h, device=heat.device, dtype=torch.float32) + 0.5) * stride - 0.5 - pad_top
	return torch.stack([(p.sum(2) * xs).sum(2), (p.sum(3) * ys).sum(2)], 2)


def structure_loss(heat, gt, visible, pairs, norm, stride, pad_top, beta):
	# neighbour-offset loss: for every pair (i, j) of neighbouring points, the predicted offset
	# p_i - p_j should equal the ground-truth offset g_i - g_j of the same image. Error in units of
	# the ground-truth outer-eye-corner distance, averaged over pairs whose points are both visible.
	# pairs: P x 2 long tensor of subset indices, norm: (i, j) subset indices of points 36 and 45.
	pred = soft_argmax(heat, stride, pad_top, beta)
	(i, j) = (pairs[:, 0], pairs[:, 1])
	diff = (pred[:, i] - pred[:, j]) - (gt[:, i] - gt[:, j])
	err = torch.sqrt((diff ** 2).sum(2) + 1e-8)
	eye = torch.linalg.norm(gt[:, norm[0]] - gt[:, norm[1]], dim=1).clamp(min=1.0)
	ok = visible[:, i] * visible[:, j]
	return (err / eye[:, None] * ok).sum() / ok.sum().clamp(min=1)


def structure_pairs(cfg):
	# STRUCT_PAIRS (54-point numbers) -> subset index tensor, skipping pairs not in the subset
	pos = {p: k for (k, p) in enumerate(cfg["SUBSET"])}
	pairs = [(pos[a], pos[b]) for (a, b) in cfg.get("STRUCT_PAIRS", []) if a in pos and b in pos]
	norm = (pos[cfg["NME_NORM"][0]], pos[cfg["NME_NORM"][1]])
	return torch.tensor(pairs, dtype=torch.long).reshape(-1, 2), norm


def decode(heatmaps, stride, pad_top):
	# heatmaps: B x K x H x W numpy -> points B x K x 2 (x, y in frame coords), confidence B x K
	(b, k, h, w) = heatmaps.shape
	flat = heatmaps.reshape(b, k, -1)
	idx = flat.argmax(axis=2)
	conf = np.take_along_axis(flat, idx[:, :, None], axis=2)[:, :, 0]
	ys, xs = (idx // w).astype("float32"), (idx % w).astype("float32")

	# sub-pixel refinement: 1-D quadratic fit through the peak and its neighbours
	for (bi, ki) in np.ndindex(b, k):
		(x, y), hm = (int(xs[bi, ki]), int(ys[bi, ki])), heatmaps[bi, ki]
		if 0 < x < w - 1:
			(l, c, r) = hm[y, x - 1], hm[y, x], hm[y, x + 1]
			d = l - 2 * c + r
			if d < 0:
				xs[bi, ki] += np.clip(0.5 * (l - r) / d, -0.5, 0.5)
		if 0 < y < h - 1:
			(u, c, dn) = hm[y - 1, x], hm[y, x], hm[y + 1, x]
			d = u - 2 * c + dn
			if d < 0:
				ys[bi, ki] += np.clip(0.5 * (u - dn) / d, -0.5, 0.5)

	pts = np.stack([(xs + 0.5) * stride - 0.5, (ys + 0.5) * stride - 0.5 - pad_top], axis=2)
	return pts, conf


def group_centres(gmaps, stride, pad_top, level):
	# group maps B x G x H x W (numpy) -> weighted centre of each map above level x its peak,
	# B x G x 2 (x, y in frame coords)
	(b, g, h, w) = gmaps.shape
	m = np.maximum(gmaps - level * gmaps.reshape(b, g, -1).max(2)[:, :, None, None], 0)
	s = m.sum((2, 3)).clip(min=1e-12)
	xs = (np.arange(w, dtype="float32") + 0.5) * stride - 0.5
	ys = (np.arange(h, dtype="float32") + 0.5) * stride - 0.5 - pad_top
	return np.stack([(m.sum(2) * xs).sum(2) / s, (m.sum(3) * ys).sum(2) / s], axis=2)


def selection_score(pred, gt, cfg, centres=None, groups=None):
	# per-image score for choosing best.pt: mean of the MAIN_POINTS errors and (if given) the group-centre
	# errors (predicted centre vs mean of the group's true points), / outer-eye-corner distance.
	# Returns (score, main-point NME, mean group-centre error or None), all per image.
	import config as C
	sub = list(cfg["SUBSET"])
	main = [sub.index(p) for p in cfg.get("MAIN_POINTS", C.MAIN_POINTS) if p in sub]
	d = np.linalg.norm(gt[:, sub.index(cfg["NME_NORM"][0])] - gt[:, sub.index(cfg["NME_NORM"][1])], axis=1)
	err = np.linalg.norm(pred[:, main] - gt[:, main], axis=2) / d[:, None]
	if centres is None or not groups:
		return err.mean(1), err.mean(1), None
	true = np.stack([gt[:, idx].mean(1) for (_, _, idx) in groups], axis=1)
	cerr = np.linalg.norm(centres - true, axis=2) / d[:, None]
	return np.concatenate([err, cerr], axis=1).mean(1), err.mean(1), cerr.mean(1)


def nme(pred, gt, subset, norm=(36, 45), groups=None):
	# per-image NME = mean point error / outer-eye-corner distance; returns per-image arrays
	pos = {p: i for (i, p) in enumerate(subset)}
	d = np.linalg.norm(gt[:, pos[norm[0]]] - gt[:, pos[norm[1]]], axis=1)
	err = np.linalg.norm(pred - gt, axis=2) / d[:, None]
	out = {"all": err.mean(axis=1)}
	for (name, pts) in (groups or {}).items():
		cols = [pos[p] for p in pts if p in pos]
		if cols:
			out[name] = err[:, cols].mean(axis=1)
	return out, err
