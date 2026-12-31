function [fig, ax] = dd_show_cheeks(T, C, pts, name, unit)
%DD_SHOW_CHEEKS  Window 3: the two cheek rectangles, the skin kept in them, and the values.
%   [fig, ax] = dd_show_cheeks(T, C, pts, name, unit)
%   C from dd_cheeks. ax is the image axes (for dd_add_temp_hover).
%   Filled pixels = top Otsu class (skin) inside the rectangle: only these are measured.
if nargin < 5 || isempty(unit), unit = [char(176) 'C']; end
unit = char(unit);

fig = figure('Color', 'w', 'Position', [60 60 1280 640], 'Name', [name ' - cheeks'], 'NumberTitle', 'off');
ax = axes(fig, 'Position', [0.02 0.04 0.60 0.85]);
v = sort(T(:));
imagesc(ax, T, [v(max(1, ceil(0.01*end))), v(ceil(0.99*end))]);
axis(ax, 'image', 'off'); colormap(ax, gray); hold(ax, 'on');
title(ax, sprintf('%s | cheek regions (filled = skin that is measured)', name), 'Interpreter', 'none');

S    = [C.left, C.right];
cols = [0 1 1; 1 0 1];                      % left cyan, right magenta
side = {'Left', 'Right'};
for i = 1:2
    col = cols(i,:);  style = '-';
    if ~S(i).used, col = [1 0 0]; style = '--'; end
    if any(S(i).mask(:))
        rgb = repmat(reshape(col, 1, 1, 3), size(T));
        image(ax, rgb, 'AlphaData', 0.40 * S(i).mask, 'HitTest', 'off');
    end
    V = S(i).corners;
    patch(ax, V(:,1), V(:,2), col, 'FaceColor', 'none', 'EdgeColor', col, 'LineStyle', style, ...
          'LineWidth', 1.5, 'HitTest', 'off');
    lab = [side{i} ' not used'];
    if S(i).used
        lab = side{i};
        if C.isTemp, lab = sprintf('%s %.2f %s', side{i}, S(i).T, unit); end
    end
    text(ax, mean(V(:,1)), max(V(:,2)) + 0.025 * size(T,1), lab, 'Color', 'w', 'BackgroundColor', 'k', ...
         'FontWeight', 'bold', 'HorizontalAlignment', 'center', 'Interpreter', 'none', 'HitTest', 'off', ...
         'Clipping', 'on');
end
lm = [28 29 33 36 39 42 45] + 1;            % landmarks the two regions are built from
plot(ax, pts.x(lm), pts.y(lm), 'y.', 'MarkerSize', 12, 'HitTest', 'off');
xlim(ax, [0.5, size(T,2) + 0.5]);  ylim(ax, [0.5, size(T,1) + 0.5]);   % a region may leave the image

% ---------------- values ----------------
tx = axes(fig, 'Position', [0.65 0.02 0.34 0.95]);
axis(tx, 'off'); xlim(tx, [0 1]); ylim(tx, [0 1]);
y = 0.99;
grey = [0.4 0.4 0.4];

put('CHEEK TEMPERATURE', 'k', true);
for i = 1:2
    c = cols(i,:) * 0.6;
    if S(i).passed && C.isTemp
        note = '';  if ~S(i).used, note = '  not used';  c = grey; end
        put(sprintf('%-6s %.2f %s%s', side{i}, S(i).T, unit, note), c, false);
    elseif S(i).used
        put(sprintf('%-6s n/a', side{i}), c, false);
    else
        put(sprintf('%-6s not used', side{i}), 'r', false);
    end
end
if isfinite(C.Tcheek)
    put(sprintf('%-6s %.2f %s', 'Cheek', C.Tcheek, unit), 'k', true, 14);
end
put(C.rule, grey, false, 11);
gap();

put('SKIN KEPT (top Otsu class)', 'k', true);
for i = 1:2
    c = 'k';  if ~S(i).passed, c = 'r'; end
    put(sprintf('%-6s %3.0f %%  (%d of %d px)', side{i}, 100 * S(i).share, S(i).area, S(i).rectArea), c, false);
end
if isfinite(C.areaRatio)
    put(sprintf('smaller / larger = %.0f %%', 100 * C.areaRatio), 'k', false);
end
if C.nWeak > 0
    put(sprintf('!! %d of 7 landmarks uncertain', C.nWeak), 'r', false);
end
gap();

put('FOREHEAD ARTERY', 'k', true);
if C.isTemp && isfinite(C.Tforehead)
    put(sprintf('%.2f %s', C.Tforehead, unit), 'k', false);
    put(char(C.foreheadSource), grey, false, 11);
    if ~C.isArtery, put('!! region mean, NOT an artery', 'r', false); end
elseif C.isTemp
    put(char(C.foreheadSource), 'r', false);
else
    put('n/a', 'k', false);
end
gap();

put(['CHEEK ' char(8722) ' FOREHEAD ARTERY'], 'k', true);
if ~C.isTemp
    put(['n/a: gray levels, not ' char(176) 'C'], 'r', false);
elseif ~isfinite(C.delta)
    put('n/a', 'r', false);
else
    put(sprintf('%+.2f %s', C.delta, unit), 'k', true, 18);
    if all([S.used])
        put(sprintf('left %+.2f, right %+.2f', S(1).delta, S(2).delta), grey, false, 11);
    end
end

    function put(str, col, bold, sz)
        if nargin < 4, sz = 12; end
        weight = 'normal';  if bold, weight = 'bold'; end
        text(tx, 0, y, str, 'Color', col, 'FontName', 'Consolas', 'FontSize', sz, ...
             'FontWeight', weight, 'Interpreter', 'none', 'VerticalAlignment', 'top');
        y = y - 0.044 * sz / 12;
    end

    function gap()
        y = y - 0.028;
    end
end
