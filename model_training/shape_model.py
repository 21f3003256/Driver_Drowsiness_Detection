# Shape-model correction of predicted landmarks (an Active-Shape-Model-style constraint).
#
# The U-Net predicts every point on its own heatmap, so one point can jump to a wrong edge
# (e.g. a brow end on the head outline) while its neighbours are fine. This module learns which
# face shapes are possible from the training landmarks (Procrustes alignment + PCA, with
# mirrored copies so left and right are treated alike), fits that model to the predicted points
# with a robust, confidence-weighted fit, and replaces only the points that disagree with the
# fitted shape (or have low confidence). All other points keep the U-Net's position.
#
# USAGE (normally called from evaluate.py / predict.py):
#   sm = load_or_build(run_dir, subset)          # builds runs/<run>/shape_model.npz once
#   corrected, fitted, replaced = sm.correct(pts, conf)

from pathlib import Path

import numpy as np

import config as C

FILE_NAME = "shape_model.npz"


# ---------------------------------------------------------------- similarity transforms

def _similarity(src, dst, w=None):
	# weighted least-squares similarity transform src -> dst (both K x 2): returns (A 2x2, t 2)
	w = np.ones(len(src)) if w is None else w
	sw = w.sum()
	(ms, md) = ((w[:, None] * src).sum(0) / sw, (w[:, None] * dst).sum(0) / sw)
	(s, d) = (src - ms, dst - md)
	den = (w * (s ** 2).sum(1)).sum()
	a = (w * (s[:, 0] * d[:, 0] + s[:, 1] * d[:, 1])).sum() / den
	b = (w * (s[:, 0] * d[:, 1] - s[:, 1] * d[:, 0])).sum() / den
	A = np.array([[a, -b], [b, a]])
	return A, md - ms @ A.T


def _normalise(shape):
	shape = shape - shape.mean(0)
	return shape / np.linalg.norm(shape)


# ---------------------------------------------------------------- model

class ShapeModel:
	def __init__(self, mean, modes, var, subset):
		self.mean = mean                    # 2K, aligned mean shape (unit size)
		self.modes = modes                  # 2K x M, principal modes of variation
		self.var = var                      # M, variance of each mode
		self.subset = list(subset)
		pos = {p: i for (i, p) in enumerate(self.subset)}
		self.norm = (pos[C.NME_NORM[0]], pos[C.NME_NORM[1]])

	@classmethod
	def build(cls, shapes, subset, mirror):
		# shapes: N x K x 2 training landmarks (subset order); mirror: subset permutation for a flip
		flipped = shapes[:, mirror] * [-1, 1]
		shapes = np.concatenate([shapes, flipped]).astype("float64")

		# generalised Procrustes alignment
		aligned = np.stack([_normalise(s) for s in shapes])
		ref = aligned[0].copy()
		mean = ref
		for _ in range(20):
			aligned = np.stack([s @ _similarity(s, mean)[0].T for s in aligned])
			aligned = np.stack([_normalise(s) for s in aligned])
			new = _normalise(aligned.mean(0))
			new = _normalise(new @ _similarity(new, ref)[0].T)      # keep a fixed orientation
			if np.abs(new - mean).max() < 1e-9:
				break
			mean = new

		X = aligned.reshape(len(aligned), -1)
		mu = X.mean(0)
		(_, S, Vt) = np.linalg.svd(X - mu, full_matrices=False)
		var = S ** 2 / (len(X) - 1)
		keep = int(np.searchsorted(np.cumsum(var) / var.sum(), C.SHAPE_VAR_KEEP) + 1)
		keep = min(keep, C.SHAPE_MAX_MODES)
		return cls(mu, Vt[:keep].T, var[:keep], subset)

	def save(self, path):
		np.savez(path, mean=self.mean, modes=self.modes, var=self.var, subset=np.array(self.subset))

	@classmethod
	def load(cls, path):
		d = np.load(path)
		return cls(d["mean"], d["modes"], d["var"], d["subset"].tolist())

	# ------------------------------------------------------------ fitting

	def fit(self, pts, conf=None):
		# robust fit of the model to one set of points (K x 2) -> fitted K x 2, residuals / eye dist
		K = len(pts)
		w0 = np.ones(K) if conf is None else np.clip(conf, 0.05, 1.0)
		w = w0.copy()
		b = np.zeros(len(self.var))
		# prior: model noise of about SHAPE_NOISE x eye distance, in model units
		m = self.mean.reshape(K, 2)
		eye_m = np.linalg.norm(m[self.norm[0]] - m[self.norm[1]])
		sigma2 = (C.SHAPE_NOISE * eye_m) ** 2
		limit = C.SHAPE_LIMIT * np.sqrt(self.var)

		for _ in range(C.SHAPE_ITERATIONS):
			model = (self.mean + self.modes @ b).reshape(K, 2)
			(A, t) = _similarity(model, pts, w)
			# points into the model frame
			y = (pts - t) @ np.linalg.inv(A).T
			w2 = np.repeat(w, 2)
			P = self.modes
			lhs = P.T @ (w2[:, None] * P) + np.diag(sigma2 / self.var)
			rhs = P.T @ (w2 * (y.reshape(-1) - self.mean))
			b = np.clip(np.linalg.solve(lhs, rhs), -limit, limit)

			fitted = (self.mean + self.modes @ b).reshape(K, 2) @ A.T + t
			eye = np.linalg.norm(fitted[self.norm[0]] - fitted[self.norm[1]])
			r = np.linalg.norm(pts - fitted, axis=1) / max(eye, 1e-6)
			# Tukey biweight: points far from the shape lose their say
			u = np.clip(r / C.SHAPE_TUKEY, 0, 1)
			w = w0 * (1 - u ** 2) ** 2 + 1e-6
		return fitted, r

	def correct(self, pts, conf, outlier=None, conf_threshold=None):
		# pts B x K x 2 (or K x 2), conf B x K -> corrected, fitted, replaced (bool)
		# (if fewer than SHAPE_MIN_CONFIDENT of the points are confident, nothing is changed and
		# 'replaced' just marks the low-confidence points)
		outlier = C.SHAPE_OUTLIER if outlier is None else outlier
		conf_threshold = C.CONF_THRESHOLD if conf_threshold is None else conf_threshold
		single = pts.ndim == 2
		(pts, conf) = (pts[None], conf[None]) if single else (pts, conf)
		corrected, fitted, replaced = pts.copy(), np.empty_like(pts), np.zeros(conf.shape, bool)
		for i in range(len(pts)):
			if (conf[i] >= conf_threshold).mean() < C.SHAPE_MIN_CONFIDENT:
				# too few reliable points to fit a face shape: leave the points, flag the weak ones
				(fitted[i], replaced[i]) = (pts[i], conf[i] < conf_threshold)
				continue
			(f, r) = self.fit(pts[i].astype("float64"), conf[i])
			fitted[i] = f
			replaced[i] = (r > outlier) | (conf[i] < conf_threshold)
			corrected[i][replaced[i]] = f[replaced[i]]
		return (corrected[0], fitted[0], replaced[0]) if single else (corrected, fitted, replaced)


# ---------------------------------------------------------------- build / load next to a checkpoint

def mirror_for(subset):
	pos = {p: i for (i, p) in enumerate(subset)}
	return np.array([pos[C.MIRROR_54[p]] for p in subset])


def load_or_build(run_dir, subset):
	path = Path(run_dir) / FILE_NAME
	if path.exists():
		sm = ShapeModel.load(path)
		if sm.subset == list(subset):
			return sm
	from data import load_cache
	pts = load_cache("train")["pts54"][:, subset].astype("float64")
	sm = ShapeModel.build(pts, subset, mirror_for(subset))
	sm.save(path)
	print("[INFO] shape model: {} training shapes (+ mirrored), {} modes -> {}".format(
		len(pts), len(sm.var), path))
	return sm
