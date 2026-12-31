function fig = dd_plot_landmarks(T, pts, name, showNumbers)
%DD_PLOT_LANDMARKS  Window 1: thermal image with the 54 landmarks (colours of plot_landmarks.m).
%   fig = dd_plot_landmarks(T, pts, name, showNumbers)
%   red = confident point, magenta = low confidence (< 0.2, probably wrong),
%   cyan = position filled in by the PCA shape model (a small x marks where the network had it);
%   yellow lines join each brow, the nose bridge, the nostrils and each eye.

if nargin < 3, name = ''; end
if nargin < 4, showNumbers = false; end
lowConf = 0.2;
groups = {17:21, 22:26, 27:30, 31:35, [36:41 36], [42:47 42]};   % dlib point numbers

fig = figure('Name', [name ' - 54 landmarks'], 'NumberTitle', 'off', 'Color', 'w', ...
    'Position', [60 100 1000 800]);
v = sort(T(:));
imagesc(T, [v(max(1, ceil(0.01 * end))), v(ceil(0.99 * end)) + eps(v(end))]);
colormap(gca, gray); axis image off; hold on;

for g = 1:numel(groups)
    [ok, idx] = ismember(groups{g}, pts.point);
    if all(ok), plot(pts.x(idx), pts.y(idx), '-', 'Color', [1 0.8 0], 'LineWidth', 1); end
end
pca = pts.pca;
low = pts.confidence < lowConf & ~pca;
ok  = ~low & ~pca;
ms = max(8, round(size(T, 2) / 60));
if any(pca)                                             % network's original guess for PCA points
    plot(pts.x_model(pca), pts.y_model(pca), 'mx', 'MarkerSize', ms / 2, 'LineWidth', 1);
end
plot(pts.x(ok),  pts.y(ok),  'r.', 'MarkerSize', ms);
plot(pts.x(low), pts.y(low), 'm.', 'MarkerSize', ms);
plot(pts.x(pca), pts.y(pca), 'c.', 'MarkerSize', ms);
if showNumbers
    text(pts.x + 2, pts.y - 2, string(pts.point), 'Color', [0.3 1 0.3], 'FontSize', 7);
end
title(sprintf('%s - 54 landmarks: %d low confidence (magenta), %d filled by PCA (cyan)', ...
    name, nnz(low), nnz(pca)), 'Interpreter', 'none');
hold off;
end
