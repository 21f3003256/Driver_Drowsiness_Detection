# Thermal facial landmark U-Net — training plan (SF-TL54, from scratch, no face detector)

## 0. Data facts (checked on the local copy)
- Repo: `C:\Users\Image Processing\Downloads\thermal-facial-landmarks-detection-main`
- Use `dataset/gray/{train,val,test}/images/*.png` + `json/*.json` (labelme-style: `shapes`, one `face` rectangle + landmark shapes, 54 points in total).
- All frames 464 x 348, 8-bit gray. Face width = 27–55 % of frame width (median 36 %).
- Split is by subject (no overlap): train 1500 imgs / 88 subjects, val 180 / 10, test 576 / 32. Keep it.
- Exclude images listed in `dataset/challenging_images.csv` (match sub_id, trial_id, pos_id from filename `sub_trial_exp_pos_...`), as the authors did.
- 54-point order (0-based): 0–16 jaw (8 = chin tip), 17–26 brows, 27–30 nose bridge, 31–35 nostrils/nose base, 36–47 eyes, 48–53 lips. Verify against the authors' loader (points are read in json shape order).

## 1. Landmark subset (34 points)
- Chin: 7, 8, 9 (or 6, 8, 10 for wider spread)
- Brows: 17–26 · Nose: 27–35 · Eyes: 36–47
- (Optional later: mouth corners 48, 50 — useful for nod/yawn cues)
- Mirror pairs for flip augmentation: 7↔9 (6↔10), 8 self; 17↔26, 18↔25, 19↔24, 20↔23, 21↔22; 27–30 self; 31↔35, 32↔34, 33 self; 36↔45, 37↔44, 38↔43, 39↔42, 40↔47, 41↔46.

## 2. Per-image preprocessing → 3 channels (on the original 464 x 348 frame)
1. Otsu 3-class on the gray image; class 3 = skin sample (occluded/lens areas missing is fine).
2. Skin range: low = 2nd percentile, high = 98th percentile of class-3 pixels. Fallback: if class 3 < ~3 % of the image, use whole-image percentiles.
3. **Ch1** = (gray − low) / (high − low), clip to [−0.5, 1.5] (skin ≈ 0–1, background flat −0.5).
4. DoG on Ch1 (after clipping): DoG_σ = Gauss(Ch1, σ_light = 1 px) − Gauss(Ch1, σ).
   - **Ch2**: σ = 1.1 % of image width (≈ 5 px) — eye corners, nostrils, brow edges
   - **Ch3**: σ = 3 % of image width (≈ 14 px) — eye sockets, brows, nose
   - Clip both to [−1, 1]. No extra scaling (already in skin-range units).
5. Same recipe must later be applied to VarioCAM .asc frames (works on °C too).

## 3. Geometry / input size
- Pad height 348 → 352 (2 px top + 2 px bottom; shift landmark y by +2). Pad values: Ch1 = −0.5, Ch2/Ch3 = 0.
- Input tensor 352 x 464 x 3 (divisible by 16 for 4 pooling steps).

## 4. Targets
- One heatmap per landmark (34 output channels), Gaussian spot σ ≈ 2–3 px at the landmark (full or half resolution).
- Do NOT use the authors' single combined mask + dense coordinate head (it relies on face crops).

## 5. Augmentation (train only)
- Apply geometric augmentation to the raw gray image + landmarks FIRST, then compute the 3 channels (keeps DoG meaning consistent).
- Horizontal flip (with mirror-pair swap), rotation ±20°, scale 0.8–1.2, small translation.
- Fill rotated/scaled borders with a background-like value (e.g. image 5th percentile), not 0/black.
- Drop landmarks that leave the frame (mask them out of the loss).

## 6. Model and training
- U-Net, 4 down/up stages, input 3 channels, output 34 channels (sigmoid or linear).
- Loss: heatmap MSE with higher weight near spots (or focal-style) — background dominates. Optional: extra weight on eye points.
- Adam, lr 5e-4 → 1e-4, batch 8–16, early stopping on val loss, save best checkpoint.
- Cache preprocessed (non-augmented) arrays to .npz to speed up; fix random seeds; keep all parameters in one config file.

## 7. Decoding and evaluation
- Landmark = peak of each heatmap (+ sub-pixel refinement); confidence = peak height (low → treat as missing).
- Metric: NME = mean point error / distance between outer eye corners (36, 45); report per group (eyes, brows, nose, chin) on the test set.
- Ablation for the thesis: same network with Ch1 only vs 3 channels.

## 8. Later: applying to own VarioCAM frames
- read_thermal (.asc, °C) → resize so the face ≈ 36 % of width (fixed lab factor) and frame to 464 wide → same 3-channel preprocessing → model.
- Place forehead/cheek ROIs from landmarks on the original °C data; use faceSymmetryCheck to skip turned faces.
