# 3-channel input preprocessing (plan §2-3) and thermal file reading (plan §8, port of read_thermal.m).
# Works on 8-bit gray frames and on °C frames alike, because every step is percentile-based.

import os
import warnings

import numpy as np
import cv2
from skimage.filters import threshold_multiotsu

import config as C


def skin_range(img):
	# Otsu 3-class: the warmest class is the skin sample (occluded / lens areas missing is fine)
	try:
		t = threshold_multiotsu(img, classes=C.OTSU_CLASSES)
		skin = img[img > t[-1]]
	except ValueError:
		# flat image: Otsu cannot split it
		skin = np.empty(0, img.dtype)
	if skin.size < C.MIN_SKIN_FRACTION * img.size:
		skin = img.ravel()
	low, high = np.percentile(skin, C.SKIN_PERCENTILES)
	return float(low), float(high)


def all_channels(img, clip=None):
	# img: H x W gray or °C frame (any dtype) -> H x W x (1 + len(DOG_SIGMAS_FRAC)) float32:
	# Ch1, then one DoG channel per entry of DOG_SIGMAS_FRAC, then CLAHE (see config.py for the numbering)
	# clip: Ch1 range (low, high); None = CH1_CLIP of config.py. A trained model passes its own
	# saved range (prep_args), so models trained with -0.5..1.5 keep getting -0.5..1.5.
	clip = tuple(C.CH1_CLIP if clip is None else clip)
	img = img.astype("float32")
	(low, high) = skin_range(img)
	ch1 = np.clip((img - low) / max(high - low, 1e-6), *clip)

	width = img.shape[1]
	light = cv2.GaussianBlur(ch1, (0, 0), C.DOG_SIGMA_LIGHT)
	dogs = [np.clip(light - cv2.GaussianBlur(ch1, (0, 0), f * width), -C.DOG_CLIP, C.DOG_CLIP)
		for f in C.DOG_SIGMAS_FRAC]
	return np.dstack([ch1] + dogs + [clahe_channel(ch1, clip)]).astype("float32")

def clahe_channel(ch1, clip=None):
	# Ch1 (clip range, e.g. -1.5..1.5) -> 0..1 -> 16-bit CLAHE -> 0..1 (16 bits avoid banding in the stretched skin)
	clip = tuple(C.CH1_CLIP if clip is None else clip)
	x = (np.clip(ch1, *clip) - clip[0]) / (clip[1] - clip[0])
	x16 = np.round(x * 65535).astype(np.uint16)
	# OpenCV's clip limit is per histogram bin: clipLimit x tile pixels / number of bins. A 16-bit image
	# has 65536 bins instead of 256, so x256 gives the same contrast limit as CLAHE_CLIP on 8-bit
	clahe = cv2.createCLAHE(clipLimit=C.CLAHE_CLIP * 256, tileGridSize=(C.CLAHE_TILES, C.CLAHE_TILES))
	return clahe.apply(x16).astype("float32") / 65535.0


three_channels = all_channels          # old name


def pad(x, pad_values=None):
	# H x W x C -> (H + PAD_TOP + PAD_BOTTOM) x W x C, Ch1 padded with its coldest value, the others with 0
	pad_values = C.PAD_VALUES if pad_values is None else pad_values
	out = np.empty((x.shape[0] + C.PAD_TOP + C.PAD_BOTTOM, x.shape[1], x.shape[2]), "float32")
	for c in range(x.shape[2]):
		out[:, :, c] = np.pad(x[:, :, c], ((C.PAD_TOP, C.PAD_BOTTOM), (0, 0)),
			constant_values=pad_values[c] if c < len(pad_values) else 0.0)   # runs before CLAHE saved 4
	return out


def preprocess(img, channels=None, clip=None, pad_values=None):
	# full pipeline: frame -> padded network input (H_in x W_in x len(channels));
	# clip / pad_values None = config.py (use **prep_args(cfg) for a trained model)
	channels = C.CHANNELS if channels is None else channels
	return pad(all_channels(img, clip), pad_values)[:, :, channels]


def prep_args(cfg):
	# the Ch1 range and padding a run was trained with (saved in its config); runs saved before these
	# were settings used -0.5..1.5 and padding -0.5
	return {"clip": tuple(cfg.get("CH1_CLIP", (-0.5, 1.5))),
		"pad_values": tuple(cfg.get("PAD_VALUES", (-0.5, 0.0, 0.0, 0.0, 0.0)))}


def _to_float(v):
	try:
		return float(v.replace(",", "."))
	except ValueError:
		return np.nan


def _fill_missing_rows(T):
	# MATLAB fillmissing(T, 'linear', 2, 'EndValues', 'nearest'): along each row, interpolate
	# NaNs linearly between valid neighbours and copy the nearest valid value at the ends
	cols = np.arange(T.shape[1])
	for row in T:
		bad = np.isnan(row)
		if bad.any() and (~bad).any():
			row[bad] = np.interp(cols[bad], cols[~bad], row[~bad])
	return T


def read_asc(path):
	# IRBIS / VarioCAM .asc export: header, then "[Data]" and tab-separated °C values with
	# decimal commas. Empty or unreadable fields become NaN (filled later), as in read_thermal.m.
	with open(path, "r", encoding="latin-1") as f:
		lines = f.read().splitlines()
	start = next((i + 1 for (i, l) in enumerate(lines) if l.strip() == "[Data]"), 0)
	data = [l for l in lines[start:] if l.strip()]
	# exports normally separate values with tabs, but some use ";" (e.g. Usman_Sir.asc)
	sep = "\t" if "\t" in data[0] else ";" if ";" in data[0] else None
	# no strip(): an empty first or last field must keep its place in the row
	rows = [[_to_float(v) for v in l.split(sep)] for l in data]
	width = max(len(r) for r in rows)
	T = np.full((len(rows), width), np.nan)
	for (i, r) in enumerate(rows):
		T[i, :len(r)] = r
	if np.isnan(T[:, -1]).all():
		T = T[:, :-1]                   # trailing tab on every line
	return T


def read_thermal(path, scale=None, offset=None, page=1, gray_range=None, warn=True):
	# Python port of read_thermal.m. Returns (T, info): T float64 array, info = {"isRadiometric",
	# "unit"}. .asc -> degC; radiometric .tif/.tiff -> degC (integer: value * scale + offset,
	# float: Kelvin if median > 200); .png/.jpg/.bmp -> gray levels, or degC if gray_range is given.
	# The 3-channel preprocessing is percentile-based, so degC and gray levels give the same input.
	path = str(path)
	ext = os.path.splitext(path)[1].lower()
	if not os.path.isfile(path):
		raise FileNotFoundError("File not found: " + path)
	info = {"isRadiometric": True, "unit": "degC"}

	if ext == ".asc":
		T = read_asc(path)

	elif ext in (".tif", ".tiff"):
		(ok, pages) = cv2.imreadmulti(path, flags=cv2.IMREAD_UNCHANGED)
		if not ok or len(pages) < page:
			raise IOError("could not read page {} of {}".format(page, path))
		I = pages[page - 1]
		if I.ndim == 3 and I.shape[2] > 1:
			raise ValueError("{} has {} channels - it is a coloured picture, not temperature data. "
				"Export a radiometric (single-channel) TIFF instead.".format(path, I.shape[2]))
		if np.issubdtype(I.dtype, np.integer):
			s = C.TIFF_SCALE if scale is None else scale
			o = C.TIFF_OFFSET if offset is None else offset
			T = I.astype("float64") * s + o
		else:
			T = I.astype("float64")
			if np.nanmedian(T) > 200:
				T = T - 273.15              # Kelvin -> degC

	elif ext in (".png", ".jpg", ".jpeg", ".bmp"):
		# IMREAD_UNCHANGED keeps 16-bit data; an indexed PNG comes back as 3 equal channels
		# when its palette is gray, so the check below also covers MATLAB's colour-map case
		I = cv2.imread(path, cv2.IMREAD_UNCHANGED)
		if I is None:
			raise IOError("could not read " + path)
		if I.ndim == 3:
			I = I[:, :, :3]                 # drop an alpha channel
			if (I[:, :, 0] == I[:, :, 1]).all() and (I[:, :, 0] == I[:, :, 2]).all():
				I = I[:, :, 0]              # grayscale saved as RGB
			else:
				raise ValueError("{} is a colour-palette picture (e.g. iron). Its colours cannot be "
					"turned back into temperatures reliably - use the grayscale image instead.".format(path))
		if gray_range is None:
			T = I.astype("float64")
			info["unit"] = "gray"
		else:
			full = float(np.iinfo(I.dtype).max) if np.issubdtype(I.dtype, np.integer) else 1.0
			T = gray_range[0] + I.astype("float64") / full * (gray_range[1] - gray_range[0])
		info["isRadiometric"] = False

	else:
		raise ValueError('Unsupported file type "{}" (use .asc, .tif, .tiff or .png).'.format(ext))

	T = _fill_missing_rows(T)

	# sanity check: a face scene should be roughly room-to-body temperature
	if warn:
		if not info["isRadiometric"]:
			warnings.warn("{} is a picture, not temperature data: values are {}, use them for "
				"shape/landmark work only.".format(path, "gray levels" if gray_range is None
				else "approximate degC from gray_range"))
		elif not -40 <= np.median(T) <= 100:
			warnings.warn("Median {:.1f} degC looks wrong - check scale/offset for this camera."
				.format(np.median(T)))
	return T, info
