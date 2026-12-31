%% run_drowsiness.m - main script (press F5)
%  One window. Image: 54 landmarks (cyan crosses), forehead vessel lines (tick = accepted,
%  cross = rejected) with the artery temperature, shaded cheeks with both temperatures.
%  Right side: Cheek1/Cheek2 ratios and forehead - cheek.
%  Temperature under the cursor (left-click pins, right-click removes, Shift+click removes all)
%  Input: .asc (IRBIS export), radiometric .tif/.tiff, or grayscale .png. No face detector.
close all; clc
HERE = fileparts(mfilename('fullpath'));
addpath(HERE);

%% 1) Your image and settings
% "" = a file dialog opens. Or give the path here:
f = "C:\Users\Image Processing\Documents\Thermal_Segmentation\Thermal_Image_Files\Screen\Occluded\S_25_Nov\261125_204439.asc";
% f = "C:\Users\Image Processing\Documents\Thermal_Segmentation\Thermal_Image_Files\Screen\Non-Occluded\S_07_Dec\261207_154625.asc";
f="C:\Users\Image Processing\Documents\Thermal_Segmentation\Thermal_Image_Files\Screen\Occluded\S_31_Dec\261231_205359.asc";
f="C:\Users\Image Processing\Documents\Thermal_Segmentation\Thermal_Image_Files\Screen\Non-Occluded\S_31_Dec\261231_205149.asc";
f="C:\Users\Image Processing\Documents\Thermal_Segmentation\Thermal_Image_Files\Screen\Non-Occluded\S_31_Dec\261231_205159.asc";

pythonExe   = "C:\Users\Image Processing\AppData\Local\Python\pythoncore-3.14-64\python.exe";
faceBox     = [];      % [] = whole image (close-ups); 'draw' = drag a box round the face (wide shots)
extraScale  = 1.0;     % > 1 zooms in, < 1 zooms out (only if the points are badly placed)
pcaMode     = 'full';  % face-shape correction: 'full', 'fill' (only weak points) or 'off'
searchRotation = true; % tilted / rotated face: retry at other angles when the model is unsure
showNumbers = true;    % dlib point number next to each landmark
saveResults = true;    % save the window (.png), landmarks and cheek values (.csv) in .\results
grayRange   = [];      % .png only: [tmin tmax] degC that black..white stand for, if you know it
grayContrast = 5;      % .png without grayRange: vessel contrast needed, in gray levels
                       % (the degC threshold of 0.2 has no meaning there)
cheekMaxDiff = 1;      % degC: left and right cheek further apart than this -> the higher
                       % one is taken, otherwise their average

if f == ""
    [file, folder] = uigetfile({'*.asc;*.tif;*.tiff;*.png', 'Thermal images (*.asc, *.tif, *.tiff, *.png)'}, ...
                               'Select a thermal image');
    if isequal(file, 0), return; end
    f = string(fullfile(folder, file));
end
[~, name] = fileparts(f);  name = char(name);

%% 2) Load the model (once per session) and read the image
dd_python_setup(pythonExe);
w = warning('off', 'read_thermal:notRadiometric');
[T, info] = read_thermal(char(f), 'GrayRange', grayRange);
warning(w);

unit = [char(176) 'C'];  minContrast = 0.2;
if ~info.isRadiometric && isempty(grayRange)
    unit = 'gray';  minContrast = grayContrast;
    fprintf('[%s] picture without temperatures: values are gray levels, not %sC.\n', name, char(176));
end

box = faceBox;
if ischar(box) || isstring(box)                                  % 'draw'
    hf = figure('Name', name, 'NumberTitle', 'off');
    imagesc(T); colormap(gray); axis image;
    title('Drag a rectangle around the face (forehead to chin, ear to ear)');
    r = drawrectangle('Color', 'y');
    box = r.Position;  close(hf);
end

%% 3) Landmarks
pts  = dd_landmarks(T, box, extraScale, pcaMode, searchRotation);
if mean(pts.confidence(18:48) < 0.2) > 0.5                       % brows, nose, eyes
    warning(['Most brow/nose/eye points are low confidence - the face is probably the wrong size ' ...
             'or out of focus. Try faceBox = ''draw'' or another extraScale.']);
end

%% 4) Forehead vessel
[M, A] = dd_vessel(T, pts, name, 'MinContrast', minContrast);
% [M, A] = dd_vessel(T, pts, name, 'MinContrast', 0.3);                  % stricter
% [M, A] = dd_vessel(T, pts, name, 'MinContrast', minContrast, 'StartIdx', [19 26]);  % wider start range

%% 5) Cheeks, and cheek - forehead-artery difference
isTemp = info.isRadiometric || ~isempty(grayRange);     % gray levels are not temperatures
[K, cheekRow] = dd_cheeks(T, pts, M, name, isTemp, cheekMaxDiff);

%% 6) One window: image with everything drawn on it + the values
[fig, ax] = dd_show_result(T, pts, M, K, name, unit, showNumbers);
% dd_show_vessel(T, A, M, name, unit);   % the detailed vessel view (zoomed forehead, contrast bars)
outDir = fullfile(HERE, 'results');
if saveResults
    if ~isfolder(outDir), mkdir(outDir); end
    exportgraphics(fig, fullfile(outDir, [name '_result.png']), 'Resolution', 150);
    writetable(pts, fullfile(outDir, [name '_landmarks.csv']));
    writetable(cheekRow, fullfile(outDir, [name '_cheeks.csv']));
end
dd_add_temp_hover(ax, T, unit);

% K.left, K.right: corners, mask, rectArea, area, share, used, T, delta
% K.Tcheek, K.delta, K.rule, K.Tforehead
% M.lines(k): id, side, nStarts, startX, path, strip, Tvessel, Tadj,
%             contrast, straightness, edgeFrac, accepted, reason
% M.Tforehead: the forehead temperature used;  pts: the landmark table
