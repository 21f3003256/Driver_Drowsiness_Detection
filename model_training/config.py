# All parameters for the SF-TL54 34-point heatmap U-Net (see sf-tl54-landmark-training-plan.md).
# Every script imports this file; train.py stores a copy in each run folder and checkpoint,
# so evaluate.py / predict.py always rebuild exactly the model that was trained.

from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------- data (plan §0)
DATASET_DIR = ROOT / "thermal-facial-landmarks-detection-main" / "dataset"
COLOR = "gray"                          # dataset/<COLOR>/{train,val,test}/{images,json}
CHALLENGING_CSV = DATASET_DIR / "challenging_images.csv"
EXCLUDE_CHALLENGING = True              # as the authors did
CACHE_DIR = ROOT / "cache"              # prepare_data.py writes <split>.npz here
RUNS_DIR = ROOT / "runs"                # train.py writes runs/<run_name>/

IMG_H, IMG_W = 348, 464                 # all SF-TL54 frames
N_POINTS_ALL = 54

# ---------------------------------------------------------------- landmark subset (plan §1)
CHIN = [7, 8, 9]                        # or [6, 8, 10] for a wider spread
BROWS = list(range(17, 27))
NOSE = list(range(27, 36))
EYES = list(range(36, 48))
EXTRA = []                              # e.g. [48, 50] mouth corners later
SUBSET = BROWS + NOSE + EYES + EXTRA                 # 31 points: no chin (unet1ch/2ch/3ch used CHIN + ..., 34)
MAIN_POINTS = BROWS + NOSE + EYES                    # the points that matter; others in SUBSET are anchors
ANCHOR_WEIGHT = 0.25                                 # heatmap-loss weight of SUBSET points outside MAIN_POINTS
                                                     # (train.py --all-points: all 54 points, jaw + mouth = anchors)

# full 54-point mirror map (identical to the authors' correct_landmarks_order)
MIRROR_54 = (list(range(16, -1, -1))                 # jaw 0..16 reversed
	+ list(range(26, 16, -1))                        # brows 17..26 reversed
	+ [27, 28, 29, 30]                               # nose bridge: self
	+ [35, 34, 33, 32, 31]                           # nose base reversed
	+ [45, 44, 43, 42, 47, 46, 39, 38, 37, 36, 41, 40]   # eyes
	+ [50, 49, 48, 51, 52, 53])                      # lips

# groups for the per-group NME report (plan §7); indices are 54-point indices
GROUPS = {"chin": CHIN, "brows": BROWS, "nose": NOSE, "eyes": EYES}
NME_NORM = (36, 45)                     # outer eye corners

# ---------------------------------------------------------------- preprocessing (plan §2)
OTSU_CLASSES = 3
SKIN_PERCENTILES = (2, 98)
MIN_SKIN_FRACTION = 0.03                # below this, use whole-image percentiles
CH1_CLIP = (-1.5, 1.5)                  # m1-m6 were trained with (-0.5, 1.5); each run keeps its own range
DOG_SIGMA_LIGHT = 1.0                   # px
DOG_SIGMAS_FRAC = (0.011, 0.03, 0.015)  # x image width -> DoG ~5 px, ~14 px, ~7 px
CLAHE_CLIP = 2.0                        # CLAHE clip limit as for 8-bit images (x256 applied for 16-bit)
CLAHE_TILES = 8                         # CLAHE tile grid: CLAHE_TILES x CLAHE_TILES over the frame
# CLAHE channel: (clip(Ch1, -1.5, 1.5) + 1.5) / 3 -> 0..1 -> 16-bit -> CLAHE -> 0..1
# channel numbers for --channels: 0 = Ch1, 1 = DoG 1.1 %, 2 = DoG 3 %, 3 = DoG 1.5 % of width, 4 = CLAHE
#   Model-1: --channels 0     Model-2: --channels 0 3     Model-3: --channels 0 1 2
#   Model-4 (CLAHE): --channels 0 4
N_CHANNELS = 1 + len(DOG_SIGMAS_FRAC) + 1
DOG_CLIP = 1.0
CHANNELS = [0, 1, 2]                    # [0] = Ch1-only ablation (train.py --channels 0)

# ---------------------------------------------------------------- geometry (plan §3)
PAD_TOP, PAD_BOTTOM = 2, 2              # 348 -> 352
PAD_VALUES = (CH1_CLIP[0], 0.0, 0.0, 0.0, 0.0)  # Ch1 = its coldest value, the DoG channels, CLAHE (0 = coldest)
IN_H, IN_W = IMG_H + PAD_TOP + PAD_BOTTOM, IMG_W  # 352 x 464

# ---------------------------------------------------------------- targets (plan §4)
HEATMAP_STRIDE = 1                      # 1 = full resolution, 2 = half resolution
HEATMAP_SIGMA = 2.5                     # px in input resolution

# ---------------------------------------------------------------- augmentation (plan §5)
AUGMENT = True
FLIP_PROB = 0.5
ROTATION_DEG = 20.0
SCALE_RANGE = (0.8, 1.2)
TRANSLATE_FRAC = 0.05                   # of image width / height
FILL_PERCENTILE = 5                     # border fill value = this percentile of the image

# ---------------------------------------------------------------- model and training (plan §6)
BASE_CHANNELS = 64                      # 64-128-256-512-1024, like the authors' U-Net
DEPTH = 4                               # 4 down / 4 up stages
BATCH_NORM = True
OUTPUT_ACTIVATION = "sigmoid"           # "sigmoid" or "linear"

POS_WEIGHT = 10.0                       # loss weight = 1 + POS_WEIGHT * target (spots outweigh background)
EYE_WEIGHT = 1.0                        # >1 gives eye points (36-47) extra weight

# Neighbour-offset (structure) loss: the predicted offset between neighbouring points must match
# the ground-truth offset of the same image (no template), measured in eye-corner distances.
# Points come from a soft-argmax over the WHOLE heatmap (softmax of STRUCT_BETA x heatmap), so a
# point cannot escape the loss by keeping its heatmap low (the loophole of unet*_struct).
STRUCT_WEIGHT = 0.0005                  # 0 = off (unet1ch/2ch/3ch); measured: at beta 30 the structure gradient
                                        # is ~800-1000x the heatmap gradient, so 0.0005 makes it ~0.4-0.5x
STRUCT_START = 10                       # epochs with heatmap loss only, so heatmaps form first ...
STRUCT_WARMUP = 10                      # ... then the weight ramps up linearly over these epochs
STRUCT_BETA = 30.0                      # softmax sharpness: at 30 the soft-argmax matches the argmax on a trained model
STRUCT_PAIRS = [                        # 54-point numbers; pairs outside SUBSET are ignored
	(17, 18), (18, 19), (19, 20), (20, 21),                   # right brow (image left)
	(22, 23), (23, 24), (24, 25), (25, 26),                   # left brow
	(17, 36), (21, 39), (22, 42), (26, 45),                   # brow ends to eye corners
	(21, 27), (22, 27),                                       # inner brows to nose bridge
	(39, 27), (42, 27),                                       # inner eye corners to nose bridge
	(27, 28), (28, 29), (29, 30), (30, 33),                   # nose bridge down to nose base
	(31, 33), (35, 33),                                       # nostril wings to nose base
	(7, 8), (8, 9), (8, 33),                                  # chin (only if CHIN is in SUBSET)
]

# Group heatmaps (m5/m6): 3 extra outputs, one per group; target = pixel-wise max of the group's
# point Gaussians. Same weighted-MSE as the point maps; group loss = weighted mean over the groups.
# Total = point loss + GROUP_LAMBDA x group loss (+ structure loss if STRUCT_WEIGHT > 0).
# Landmarks are still decoded from the point maps only; the group maps only shape the training.
# GROUP_LAMBDA = 0 -> no group head (all earlier models). Set it with train.py --group-lambda:
#   python train.py --calibrate --channels 0 4 --struct-weight 0      (3 epochs, writes group_lambda.json)
#   python train.py --run-name m5_2ch_clahe_equal --channels 0 4 --struct-weight 0 --group-lambda equal
#   python train.py --run-name m6_2ch_clahe_double --channels 0 4 --struct-weight 0 --group-lambda double
GROUP_LAMBDA = 0.0
GROUP_WEIGHTS = {"brows": 1.5, "eyes": 1.0, "nose": 1.0}    # weights inside the group loss
GROUP_CALIBRATION_EPOCHS = 3            # --calibrate: train this many epochs with lambda = 1 ...
GROUP_CALIBRATION_FROM = 2              # ... ratio = mean group loss / mean point loss over epochs 2..3
GROUP_LAMBDA_FILE = "group_lambda.json" # written by --calibrate in the project folder

# Which epoch becomes best.pt (and drives early stopping), train.py --select:
#   "loss"  = lowest validation total loss (all runs up to m6)
#   "score" = lowest validation score: per image, the mean of the errors of the MAIN_POINTS and of
#             the 3 group centres (brows / nose / eyes), / outer-eye-corner distance (31 + 3 terms).
#             Group centre = weighted centre of the group map above GROUP_CENTRE_LEVEL x its peak,
#             true centre = mean of the group's true points. Without group maps: MAIN_POINTS NME only.
SELECT_BY = "loss"
GROUP_CENTRE_LEVEL = 0.5

EPOCHS = 90
BATCH_SIZE = 8
LR_START = 5e-4
LR_END = 1e-4                           # cosine decay from LR_START to LR_END over EPOCHS
WEIGHT_DECAY = 0.0
EARLY_STOP_PATIENCE = 50                # epochs without val-loss improvement
NUM_WORKERS = 6
MIXED_PRECISION = True                  # CUDA only
SEED = 42

# ---------------------------------------------------------------- decoding (plan §7)
CONF_THRESHOLD = 0.2                    # heatmap peak below this -> point reported as missing

# ---------------------------------------------------------------- shape-model correction (shape_model.py)
# Post-processing only (no retraining): a PCA face-shape model from the training landmarks is
# fitted to the predictions; points far from the fitted shape are replaced by the model's position.
SHAPE_CORRECTION = False                # off: points come from the U-Net only (True = evaluate.py and
                                        # predict.py also apply the PCA shape-model correction)
SHAPE_VAR_KEEP = 0.98                   # keep the modes explaining this share of shape variance
SHAPE_MAX_MODES = 20
SHAPE_LIMIT = 3.0                       # each mode limited to +-3 standard deviations
SHAPE_NOISE = 0.03                      # expected point noise (x eye distance), prior strength
SHAPE_TUKEY = 0.15                      # robust fit: points this far (x eye distance) get no weight
SHAPE_ITERATIONS = 15
SHAPE_OUTLIER = 0.08                    # replace points farther than this (x eye distance) from the fit
SHAPE_MIN_CONFIDENT = 0.5               # skip the correction if fewer than this share of points is confident

# ---------------------------------------------------------------- own frames (plan §8, testing only)
TIFF_SCALE = 0.01                       # radiometric TIFF: degC = value * TIFF_SCALE + TIFF_OFFSET
TIFF_OFFSET = -273.15                   # (centi-Kelvin; same as read_thermal.m and face_api.py)
PREDICT_WIDTH = 464                     # frames are resized to this width ...
PREDICT_EXTRA_SCALE = 1.0               # ... times this lab factor (so the face is ~36 % of width)
