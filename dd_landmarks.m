function pts = dd_landmarks(T, faceBox, extraScale, pcaMode, searchRotation)
%DD_LANDMARKS  54 landmarks of one thermal frame from the custom model (no face detector).
%   pts = dd_landmarks(T)                                  % whole frame
%   pts = dd_landmarks(T, faceBox, extraScale, pcaMode, searchRotation)
%   Needs dd_python_setup() first.
%
%   faceBox    [] = whole frame, or [x y w h] around the face (wide shots)
%   extraScale > 1 zooms in, < 1 zooms out
%   pcaMode    'full' (default) | 'fill' | 'off'  - face-shape model correction
%   searchRotation  true (default): if the model is unsure, retry at other angles
%              (it was trained with +/-20 deg of rotation only)
%
%   pts        table: point (dlib number 0..53), x, y (MATLAB pixels of T), confidence,
%              pca (true = filled in by the shape model), x_model, y_model
%              Row k = dlib point k-1, so [pts.x pts.y] is the usual 54x2 landmark matrix.
if nargin < 2, faceBox = []; end
if nargin < 3 || isempty(extraScale), extraScale = 1; end
if nargin < 4 || isempty(pcaMode), pcaMode = 'full'; end
if nargin < 5 || isempty(searchRotation), searchRotation = true; end
pcaMode = lower(char(pcaMode));
assert(ismember(pcaMode, {'fill', 'full', 'off'}), 'pcaMode must be ''fill'', ''full'' or ''off''.');

if isempty(faceBox), box = py.None; else, box = py.list(num2cell(double(faceBox))); end
r = struct(py.landmark_api.run(py.numpy.array(single(T)), box, extraScale, pcaMode, logical(searchRotation)));
if double(r.angle) ~= 0
    fprintf('Model unsure on the frame as it is: used it turned by %+.0f deg (points mapped back).\n', double(r.angle));
end
col = @(a) reshape(double(a), [], 1);
pts = table(col(r.point), col(r.x), col(r.y), col(r.confidence), logical(col(r.pca)), ...
    col(r.x_model), col(r.y_model), ...
    'VariableNames', {'point', 'x', 'y', 'confidence', 'pca', 'x_model', 'y_model'});
pts = sortrows(pts, 'point');
end
