Drowsiness_Detection
====================
Run run_drowsiness.m in MATLAB (F5). A file dialog asks for a thermal image
(.asc, .tif, .tiff, .png); or write the path into  f = "..."  at the top.

One window:
  Image        54 landmarks: cyan = network position, white = the same but low
               confidence, red = changed by PCA (circle = before). Counts are
               written above the image. showNumbers adds the point numbers.
               forehead vessel lines (green tick = used, orange tick = accepted but
               not used, red cross = rejected) with the artery temperature, and the
               shaded cheek skin with the temperature of each side. A dashed outline
               marks a cheek that is not used.
  Right side   both cheek temperatures and the one value used, Cheek1/Cheek2 ratios
               (skin area after Otsu), forehead artery mean, forehead - cheek.
  Cursor       temperature under it (left-click pins a value, right-click removes it,
               Shift+click removes all). The toolbar zoom enlarges the forehead.
  Cheek1 is the "left" cheek of the rules below, Cheek2 the "right" one.
  Forehead - cheek is shown with that sign; the .csv column cheek_minus_forehead
  has the opposite sign.

Saved in results\ (saveResults = true):
  <name>_result.png, <name>_landmarks.csv, <name>_cheeks.csv

Every image of a folder: run_cheek_batch.m (asks for the folder). It writes
cheeks_summary.csv and one cheek picture per image to results\batch.

Cheek regions (dd_cheeks.m; P = dlib point number)
  Rectangles: outer side through P36 (left) / P45 (right), inner side 85 % of the
  way to the inner eye corner (P39 / P42), top through the middle of P28-P29,
  bottom through P33. Top and bottom are parallel to the line P36-P45, the other
  two sides perpendicular to it.
  "left" is the side of eye 36-39: on the left of an upright picture, which is the
  subject's right cheek.
  Skin = top class of a three-class Otsu on the raw frame, no hole filling. Only
  the skin pixels of a rectangle are measured (the shaded ones).
    1. A side whose rectangle is less than 50 % skin is dropped.
    2. Of two remaining sides, if the smaller skin area is 50 % or less of the
       larger, only the larger is used.
    3. If both remain and their medians differ by more than cheekMaxDiff (1 degC),
       the higher one is taken; otherwise their average.
  The .csv column "rule" says which of these decided the frame; left_/right_
  rect_median_T are the medians of the whole rectangle (without Otsu) to compare.
  Forehead artery = the mean of the accepted vessel line(s). When no line is accepted
  it is the forehead region mean; this is marked in red in the window and as
  forehead_is_artery = 0 in the .csv.
  Gray-level pictures without grayRange get regions and skin shares but no
  temperatures, so step 3 is not applied to them.
  Limits: Otsu cannot tell nose from cheek (turned head), and removing the colder
  pixels can raise the value of a truly cool cheek.
  A red note appears when landmarks behind the regions are uncertain
  (weak_landmarks in the .csv).

MATLAB files
  run_drowsiness.m      main script and all settings
  dd_python_setup.m     starts Python, loads the model once per session
  dd_landmarks.m        landmarks (calls python\landmark_api.py)
  dd_show_result.m      the window
  dd_add_temp_hover.m   hover temperature   (from add_temp_hover.m, plus a unit)
  dd_vessel.m           upright frame from the eye landmarks, then the tracking
  dd_show_vessel.m      optional detailed vessel view: zoomed forehead and contrast
                        bars (commented out in run_drowsiness.m)
  dd_cheeks.m           cheek regions, temperatures and differences
  dd_show_cheeks.m      cheek picture of run_cheek_batch.m
  dd_plot_landmarks.m   landmarks only (not used by the main script)
  run_cheek_batch.m     the cheek calculation on a whole folder
  st_multistart_lines.m vessel tracking, unchanged
  read_thermal.m, rotate_thermal.m, rotate_points.m, unrotate_points.m,
  unrotate_mask.m, st_prctile.m

Folders
  model\           best.pt of run m7_2ch_clahe_54pt_equal, its config, log and shape model
  python\          landmark_api.py: what MATLAB calls when you run the script
  model_training\  copy of the Python files the model was built with (prepare_data, data,
                   model, preprocessing, train, evaluate, predict, shape_model, config).
                   python\landmark_api.py imports from here, so keep it.
                   To retrain, use the original Custom_Model_Training folder: the SF-TL54
                   dataset and the data cache are not copied.

Compared with Supratrochlear_Tracking
  - No HOG face detector, no authors' U-Net, no search over head-tilt candidates.
    The head roll is the angle of the line between the two eye centres.
  - The old checks that rejected a frame (turned head, brows off skin ...) are gone:
    every frame gets landmarks. Look at the landmarks before trusting the values.

Limits
  - The network was trained with +/-20 deg of rotation. When fewer than 28 of the
    31 brow/nose/eye points are confident, the frame is retried at other angles
    (searchRotation; about 1 s extra). On a turned head with glasses this can still
    be some pixels off.
  - A confident-looking result is not a guarantee of a correct one.
  - .png holds gray levels, not temperatures. Set grayRange = [tmin tmax] if you know
    the range the picture was made with; otherwise the vessel result is only indicative.
  - The face should fill roughly a third of the frame width. For wide shots set
    faceBox = 'draw'.

Python: Python 3.14 with torch, numpy, opencv, scikit-image. MATLAB R2026a prints
"Python version 3.14 is not supported"; it ran correctly in the tests.
