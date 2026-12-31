"""MATLAB wrapper: 54 landmarks from the custom model (model/best.pt = m7_2ch_clahe_54pt_equal).

No face detector: the whole frame (or a 4:3 window around a given face box) goes to the network.
The network was trained with +/-20 deg of rotation only. When it is unsure (tilted head, rotated
picture), the frame is retried at other angles and the most confident result is mapped back.
Windowing is the one of matlab_model3/run_model3.m; resizing, preprocessing, decoding and the
shape-model correction are the functions of ../model_training (predict.py and friends).

From MATLAB (dd_python_setup.m / dd_landmarks.m):
    py.landmark_api.load()
    r = struct(py.landmark_api.run(py.numpy.array(T), box, extra_scale, pca_mode, search_rotation))
All returned x, y are MATLAB (1-based) pixels of T.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model_training"))

import torch

import config as C
from evaluate import load_checkpoint
from model import decode
from predict import to_frame
from preprocessing import preprocess, prep_args
from shape_model import load_or_build

CHECKPOINT = ROOT / "model" / "best.pt"
MAIN = slice(17, 48)            # brows, nose, eyes: the 31 points the model was selected on
ENOUGH_CONFIDENT = 28           # of those 31; fewer -> search over rotations
SEARCH_ANGLES = (30, -30, 60, -60, 90, -90, 120, -120, 150, -150, 180)
_state = None


def load(checkpoint=None):
    """Load the network and its shape model once; returns the device used."""
    global _state
    path = Path(str(checkpoint)) if checkpoint else CHECKPOINT
    if _state is None or _state["path"] != path:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        (model, cfg, _) = load_checkpoint(path, device)
        shape = load_or_build(path.parent, cfg["SUBSET"])
        _state = {"path": path, "device": device, "model": model, "cfg": cfg, "shape": shape}
    return str(_state["device"])


def _round(v):
    # MATLAB round(): halves away from zero
    return int(np.sign(v) * np.floor(abs(v) + 0.5))


def _window(T, box, extra_scale):
    # 4:3 window that is resized to 464 x 348; returns it and its top-left (1-based) in T
    (H, W) = T.shape
    if box is None:
        win_w = W / extra_scale
        (cx, cy) = ((W + 1) / 2, (H + 1) / 2)
    else:
        (bx, by, bw, bh) = [float(v) for v in box]
        win_w = bw / 0.35 / extra_scale          # face box = 35 % of the window width
        (cx, cy) = (bx + bw / 2, by + bh / 2)
    (nw, nh) = (_round(win_w), _round(win_w * 348 / 464))
    (x0, y0) = (_round(cx - nw / 2), _round(cy - nh / 2))
    win = np.full((nh, nw), np.percentile(T, 5), "float32")      # outside the image: cold
    (xa, xb) = (max(x0, 1), min(x0 + nw - 1, W))
    (ya, yb) = (max(y0, 1), min(y0 + nh - 1, H))
    win[ya - y0:yb - y0 + 1, xa - x0:xb - x0 + 1] = T[ya - 1:yb, xa - 1:xb]
    return win, (x0, y0)


def _predict(T, box, extra_scale, mode):
    # one network pass on T: (final xy, network xy, confidence, replaced), xy 1-based in T
    (model, cfg, device) = (_state["model"], _state["cfg"], _state["device"])
    (win, (x0, y0)) = _window(T, box, extra_scale)
    scale = C.PREDICT_WIDTH / win.shape[1] * C.PREDICT_EXTRA_SCALE
    (frame, (ox, oy)) = to_frame(win, scale)
    x = torch.from_numpy(preprocess(frame, cfg["CHANNELS"], **prep_args(cfg))
                         .transpose(2, 0, 1).copy())[None]
    with torch.no_grad():
        heat = model(x.to(device)).float().cpu().numpy()
    (pts, conf) = decode(heat, cfg["HEATMAP_STRIDE"], cfg["PAD_TOP"])
    (pts, conf) = (pts[0], conf[0])
    model_pts = pts.copy()
    if mode == "off":
        replaced = np.zeros(len(conf), bool)
    else:
        # fill: never replace a confident point (outlier distance = infinity)
        outlier = float("inf") if mode == "fill" else None
        (pts, _, replaced) = _state["shape"].correct(pts, conf, outlier=outlier)
    # frame pixels (0-based) -> window -> T (1-based)
    final = (pts - [ox, oy]) / scale + [x0, y0]
    raw = (model_pts - [ox, oy]) / scale + [x0, y0]
    return final, raw, conf, replaced


def _predict_rotated(T, box, extra_scale, mode, angle):
    # the same pass on T turned by angle deg (counter-clockwise), points mapped back to T
    (h, w) = T.shape
    M = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1.0)
    (c, s) = (abs(M[0, 0]), abs(M[0, 1]))
    (nw, nh) = (int(round(w * c + h * s)), int(round(w * s + h * c)))
    M[0, 2] += (nw - w) / 2
    M[1, 2] += (nh - h) / 2
    border = float(np.median(np.r_[T[0], T[:, 0], T[:, -1]]))
    R = cv2.warpAffine(T, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=border)
    if box is None:
        extra_scale = extra_scale * nw / w              # keep the face size on the network input
    else:
        (bx, by, bw, bh) = [float(v) for v in box]
        (cx, cy) = M @ [bx + bw / 2 - 1, by + bh / 2 - 1, 1] + 1
        box = (cx - bw / 2, cy - bh / 2, bw, bh)
    (final, raw, conf, replaced) = _predict(R, box, extra_scale, mode)
    Mi = cv2.invertAffineTransform(M)
    back = lambda p: (p - 1) @ Mi[:, :2].T + Mi[:, 2] + 1
    return back(final), back(raw), conf, replaced


def run(T, box=None, extra_scale=1.0, mode="full", search_rotation=True):
    """T: H x W temperatures (or gray levels). mode: 'full' | 'fill' | 'off' (shape model)."""
    load()
    T = np.ascontiguousarray(np.asarray(T, dtype="float32"))
    (mode, extra_scale) = (str(mode).lower(), float(extra_scale))
    score = lambda r: float(r[2][MAIN].mean())

    best = _predict(T, box, extra_scale, mode)
    angle = 0.0
    if search_rotation and (best[2][MAIN] >= _state["cfg"]["CONF_THRESHOLD"]).sum() < ENOUGH_CONFIDENT:
        for a in SEARCH_ANGLES:
            r = _predict_rotated(T, box, extra_scale, mode, a)
            if score(r) > score(best):
                (best, angle) = (r, float(a))
        # one more pass with the eyes exactly level
        d = best[0][42:48].mean(0) - best[0][36:42].mean(0)
        roll = float(np.degrees(np.arctan2(d[1], d[0])))
        r = _predict_rotated(T, box, extra_scale, mode, roll)
        if score(r) > score(best):
            (best, angle) = (r, roll)

    (final, raw, conf, replaced) = best
    as_double = lambda a: np.ascontiguousarray(a, dtype="float64")
    return {
        "point": as_double(_state["cfg"]["SUBSET"]),
        "x": as_double(final[:, 0]), "y": as_double(final[:, 1]),
        "confidence": as_double(conf), "pca": as_double(replaced),
        "x_model": as_double(raw[:, 0]), "y_model": as_double(raw[:, 1]),
        "angle": angle,
    }
