# SF-TL54 thermal landmark U-Net (31 points: brows, nose, eyes; from scratch, no face detector)

PyTorch implementation of `sf-tl54-landmark-training-plan.md`. All parameters are in
`config.py`; the plan section each block implements is noted there.

| File | Purpose |
|---|---|
| `config.py` | every parameter (data paths, subset, preprocessing, augmentation, model, training) |
| `preprocessing.py` | Otsu skin range → Ch1, three DoG channels (1.1 %, 3 %, 1.5 % of width), padding to 352 x 464; `read_thermal()` (Python port of `read_thermal.m`) |
| `data.py` | json reading, challenging-image exclusion, mirror pairs, augmentation, heatmap targets |
| `model.py` | U-Net, weighted heatmap MSE, heatmap decoding, NME |
| `prepare_data.py` | builds `cache/{train,val,test}.npz` (run once) |
| `check_data.py` | sanity-check sheets in `checks/` (look at them before training) |
| `train.py` | training; writes `runs/<name>/` |
| `shape_model.py` | face-shape model (Procrustes + PCA of the training landmarks) that corrects stray points |
| `evaluate.py` | NME on the test (or val) set, overall and per group, without and with the shape correction |
| `compare.py` | final comparison: our models vs the authors' U-Net (GT box / their face detector), original and rotated test images |
| `predict.py` | testing on own VarioCAM `.asc` frames or images |

## 1. Set up the lab PC (Ubuntu, RTX 3080 Ti, driver 555 / CUDA 12.5)

Copy this whole `Custom_Model_Training` folder (including
`thermal-facial-landmarks-detection-main/dataset/gray` and
`dataset/challenging_images.csv`; the `iron`, `rgb` and `neg` folders and `cache/`, `runs/`
are not needed). Then:

```bash
cd Custom_Model_Training
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

The last line must print `True` and the GPU name. If it prints `False`, the PyTorch CUDA build
is newer than the driver supports: install the cu124 or cu118 build instead
(`--index-url https://download.pytorch.org/whl/cu118`) or update the NVIDIA driver.

## 2. Prepare and check the data

```bash
python prepare_data.py
python check_data.py
```

`prepare_data.py` keeps only image/json pairs that both exist and drops the challenging images.
On the current copy of the dataset that gives train 1347 images (88 subjects), val 180 (10),
test 572 (32). Skipped files and the reason are listed in `cache/skipped_<split>.txt`.

`check_data.py` writes sheets to `checks/`: raw frame with numbered points, Ch1, Ch2, Ch3 and
the heatmap targets, for the original and augmented versions.

## 3. Train

```bash
nohup python train.py --run-name unet3ch > unet3ch.log 2>&1 &
tail -f unet3ch.log
```

- Each epoch prints train loss, val loss and val NME; the same goes to `runs/unet3ch/log.csv`.
- `best.pt` is saved whenever the val loss improves; training stops after
  `EARLY_STOP_PATIENCE` epochs without improvement or after `EPOCHS`.
- Interrupted? `python train.py --resume runs/unet3ch/last.pt`. A resumed run uses the config saved in its checkpoint, not config.py; to continue after early stopping, add `--patience 50` (and `--epochs N` to lengthen it).
- On the RTX 3080 Ti it trains in bfloat16 mixed precision; older cards (GTX 16xx/20xx) run
  in float32 because fp16 produced NaN on a GTX 1660.
- If the GPU runs out of memory, lower `BATCH_SIZE` in `config.py` (or `BASE_CHANNELS` to 32).

Ablation (plan §7), same network with Ch1 only:

```bash
nohup python train.py --run-name unet_ch1 --channels 0 > unet_ch1.log 2>&1 &
```

### Current set-up: 31 points and three structured models

`SUBSET` is now brows 17-26, nose 27-35 and eyes 36-47 (31 points, no chin). Earlier runs
(`unet1ch`, `unet2ch`, `unet3ch`, `*_struct`) used 34 points and still load and evaluate.

Channels (`--channels`): 0 = Ch1, 1 = DoG 1.1 % of width (~5 px), 2 = DoG 3 % (~14 px),
3 = DoG 1.5 % (~7 px). After pulling this version, run `python prepare_data.py` once again so the
cached val/test inputs contain all four channels.

Structure loss (on by default, `STRUCT_WEIGHT = 0.0005`): soft-argmax turns each heatmap into a
differentiable point and, for every neighbouring pair in `STRUCT_PAIRS` (along each brow, brow
ends to eye corners, inner brows and inner eye corners to the nose bridge, down the nose), the
predicted offset must equal the ground-truth offset of the same image (no template), measured in
eye-corner distances. The soft-argmax uses the whole heatmap (softmax of 30 x heatmap), so a
point cannot avoid the loss by keeping its heatmap low - the loophole that made `unet1ch_struct`
and `unet2ch_struct` worse. The loss is off for the first 10 epochs (heatmaps form first) and
ramps up over the next 10. At beta 30 the soft-argmax matches the argmax on a trained model
(0.0207 vs 0.0205 NME), and the structure gradient is ~800-1000x the heatmap gradient, hence the
small weight. `best.pt` / early stopping use val heatmap + 0.0005 x structure loss.
Defaults: 90 epochs, patience 50.

```bash
python prepare_data.py
nohup sh -c "python train.py --run-name m1_1ch_struct --channels 0 && \
  python train.py --run-name m2_2ch_struct --channels 0 3 && \
  python train.py --run-name m3_3ch_struct --channels 0 1 2" > m123.log 2>&1 &
tail -f m123.log
```

`--struct-weight 0` trains the same set-up without the structure loss.

## 4. Evaluate on the test set

```bash
python evaluate.py --checkpoint runs/unet3ch/best.pt
python evaluate.py --checkpoint runs/unet_ch1/best.pt
```

Prints NME (normalised by the 36-45 outer-eye-corner distance) overall and for chin, brows,
nose and eyes, for the U-Net alone and after the shape-model correction, and writes
`eval_test_summary.txt`, `eval_test_per_image.csv`, `eval_test_points.csv` and example images
(green = ground truth, red = prediction, magenta ring + line = a point the shape model moved
from its U-Net position) next to the checkpoint.

Optional shape-model correction, **off by default** (`SHAPE_CORRECTION = False`; with True,
evaluate.py reports both columns and predict.py applies it). `shape_model.py`: each heatmap is
decoded on its own, so a single point can jump to a wrong edge (e.g. a chin point on the head
outline). On first use, a face-shape model is built from the training landmarks (Procrustes
alignment + PCA, mirrored copies included) and saved as `runs/<run>/shape_model.npz`. It is
fitted to every prediction with a robust, confidence-weighted fit; points more than
`SHAPE_OUTLIER` (0.08) x eye distance from the fitted shape, or below `CONF_THRESHOLD`, are
replaced by the model's position. No retraining is needed. On the `unet3ch` test set it gives
NME 0.0260 -> 0.0247, chin 0.058 -> 0.044, failures 0.7 % -> 0 %, with 0.44 % of points replaced. Use the test set only for the final numbers; choose settings on val
(`--split val`).

## 4b. Final comparison with the authors' model, original and rotated test images

Run on a PC with TensorFlow, h5py and dlib (installed on the Windows PC), after copying the
`best.pt` files (check that their sizes match the lab PC exactly):

```bash
python compare.py --models runs/m1_1ch_struct/best.pt runs/m2_2ch_struct/best.pt runs/m3_3ch_struct/best.pt
```

For the 31 points it scores our models and the authors' 2-phase model (face box -> their U-Net
`models/unet_model.h5`), the latter (a) with the ground-truth face box from the json and (b) with
their own dlib face detector (`models/dlib_face_detector.svm`), on the original test images and on
copies rotated by +-10, +-20 and +-30 degrees about the face-box centre (`--angles` to change;
border filled with the 5th-percentile value). For rotated images the ground-truth box keeps its
size and centre, i.e. what a perfect detector would give. A missed face counts as a failure.
Output in `comparisons/final/`: `results.md` (tables), `results.csv` (per group and angle),
`per_image.csv`, `sheet_<angle>deg.png` (the same test faces under every method).
`--limit 40` gives a quick check; any other checkpoints (e.g. `runs/unet2ch/best.pt`) can be added.

## 5. Test on own VarioCAM frames (no training on them)

```bash
python predict.py --checkpoint runs/unet3ch/best.pt --input /path/to/S_24_Sep --output predictions
```

Files are read with `read_thermal()`, which gives the same values as `read_thermal.m`:
`.asc` (tab- or `;`-separated) and radiometric `.tif/.tiff` in °C, grayscale `.png/.bmp/.jpg`
as gray levels; colour-palette pictures are refused. Gray levels are fine here because the
preprocessing is percentile-based. Frames are resized to 464 wide (times `PREDICT_EXTRA_SCALE`, or give `--scale` directly) so the
face is about 36 % of the width as in SF-TL54, centre-cropped/padded to 464 x 348, given the
same 3-channel preprocessing, and the points are mapped back to the original frame.
If `SHAPE_CORRECTION = True`, the shape-model correction is applied too (`--no-shape` to skip it; copy
`runs/<run>/shape_model.npz` along with the checkpoint if the PC has no `cache/`). It is skipped
when fewer than half the points are confident, which usually means the face is the wrong size
or out of focus.
Output: `<name>_landmarks.png` (magenta = replaced by the shape model, or low confidence) and
`<name>_landmarks.csv` (`replaced` = 1 for those points).

## Notes

- Points are read from each json in file order, skipping the `face` rectangle, as the authors
  did; this works although some files list `face` first or spell the lips `lip-p1`.
- Mirror pairs come from the authors' `correct_landmarks_order()`; the subset must contain the
  partner of every point (checked at start-up).
- Changing preprocessing, subset or heatmap settings requires a new run (old checkpoints store
  the config they were trained with). After changing a preprocessing setting, also rerun
  `prepare_data.py`: the val/test inputs in `cache/` are computed with the settings at that time.

## Model-4: Ch1 + CLAHE (2 channels)

Channel 4 = CLAHE of Ch1: `(clip(Ch1, -0.5, 1.5) + 0.5) / 2` → 16-bit → CLAHE (clip limit
`CLAHE_CLIP` = 2.0, `CLAHE_TILES` = 8 × 8 tiles) → 0..1. Same structure loss, 90 epochs, patience 50.

```
python prepare_data.py          # once: the cache now holds 5 channels
nohup python train.py --run-name m4_2ch_clahe_struct --channels 0 4 > m4.log 2>&1 &
tail -f m4.log
```
Older models still load (their channel numbers 0-3 are unchanged).

## Model-5 / Model-6: Ch1 + CLAHE with group heatmaps (no structure loss)

Same as Model-4 (`--channels 0 4`, 31 points, same augmentation, 90 epochs, patience 50, seed 42)
but **without the structure loss** and with **3 extra group heatmaps** (brows, eyes, nose) on a
separate 1×1 output head. Group target = pixel-wise max of the group's point Gaussians; each group
uses the same weighted MSE as the point maps, combined as a weighted mean (brows 1.5, eyes 1, nose 1).

    total loss = point loss + λ × group loss        (best.pt and early stopping use the same total)

Landmarks are still read from the 31 point maps only (predict.py, MATLAB, compare.py are unchanged;
`model(x)` returns the point maps). Use PCA `full` on top as before.

λ is set from a short calibration run (3 epochs with λ = 1): ratio = mean group loss / mean point
loss over epochs 2-3, λ_equal = 1 / ratio, λ_double = 2 / ratio, saved to `group_lambda.json`.

Copy `config.py`, `model.py`, `train.py`, `compare.py` to the lab PC (the cache does not need rebuilding), then:
```
python train.py --calibrate --channels 0 4 --struct-weight 0          # ~3 min, prints the lambdas
cat group_lambda.json
nohup sh -c "python train.py --run-name m5_2ch_clahe_equal --channels 0 4 --struct-weight 0 --group-lambda equal && \
  python train.py --run-name m6_2ch_clahe_double --channels 0 4 --struct-weight 0 --group-lambda double" > m56.log 2>&1 &
tail -f m56.log
```
Each run prints `group heatmaps: lambda ...` at the start; the log gets `train_group` / `val_group` columns.

Comparison (on this PC, after copying both `best.pt`), without and with PCA full:
```
python compare.py --models runs/m3_3ch_struct/best.pt runs/m4_2ch_clahe_struct/best.pt runs/m5_2ch_clahe_equal/best.pt runs/m6_2ch_clahe_double/best.pt --pca --out comparisons/m56
```

## Model-7: 54 points (jaw + mouth as anchors) + group heatmaps, Ch1 range -1.5..1.5

- Ch1 is clipped to -1.5..1.5 (was -0.5..1.5), padding -1.5. Each run keeps the range it was trained
  with (saved in its config), so m1-m6, predict.py, compare.py and MATLAB are unaffected.
- All 54 point heatmaps: the 31 main points (brows, nose, eyes) weight 1, the 23 others (jaw, mouth) 0.25.
  Point loss = weighted mean over the points.
- 3 group heatmaps (brows x1.5, eyes, nose) from the main points only; lambda 0.229 (m5's "equal").
- best.pt / early stopping by the val score: mean of the 31 main-point errors and the 3 group-centre
  errors (/ eye distance). log.csv: val_score, val_nme_main, val_centre.

On the lab PC (copy config.py, preprocessing.py, data.py, model.py, train.py, predict.py, compare.py,
evaluate.py, prepare_data.py):

    python prepare_data.py          # cache with the new Ch1 range
    nohup python train.py --run-name m7_2ch_clahe_54pt_equal --channels 0 4 --struct-weight 0 \
        --all-points --group-lambda 0.2289766812059393 --select score > m7.log 2>&1 &
    tail -f m7.log

## Model-8: Model-7 with 31 points instead of 54 (what do the anchors add?)

Same as Model-7 (Ch1 range -1.5..1.5, Ch1 + CLAHE, 3 group heatmaps, lambda 0.229, best.pt by score),
without the jaw / mouth anchors: leave out `--all-points`. The cache made for Model-7 can be reused.

    nohup python train.py --run-name m8_2ch_clahe_31pt_equal --channels 0 4 --struct-weight 0 \
        --group-lambda 0.2289766812059393 --select score > m8.log 2>&1 &
    tail -f m8.log
