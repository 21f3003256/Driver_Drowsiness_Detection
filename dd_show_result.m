function [fig, ax] = dd_show_result(T, pts, M, C, name, unit, showNumbers)
%DD_SHOW_RESULT  One window with everything: landmarks, forehead artery, cheeks and values.
%   [fig, ax] = dd_show_result(T, pts, M, C, name, unit, showNumbers)
%   pts from dd_landmarks, M from dd_vessel, C from dd_cheeks.
%   ax is the image axes (for dd_add_temp_hover).
%   Cheek1 = the "left" side of dd_cheeks (left of an upright picture), Cheek2 = "right".
if nargin < 6 || isempty(unit), unit = [char(176) 'C']; end
if nargin < 7, showNumbers = false; end
unit = char(unit);
TICK = char(10003);  CROSS = char(10007);  MINUS = char(8722);
[H, W] = size(T);

fig = figure('Color', 'w', 'Position', [40 60 1400 780], 'Name', [name ' - result'], 'NumberTitle', 'off');
ax = axes(fig, 'Position', [0.01 0.02 0.69 0.91]);
v = sort(T(:));
imagesc(ax, T, [v(max(1, ceil(0.01*end))), v(ceil(0.99*end)) + eps(v(end))]);
axis(ax, 'image', 'off'); colormap(ax, gray); hold(ax, 'on');

% ---------------- cheeks: shaded skin + rectangle ----------------
S    = [C.left, C.right];
cols = [1 0 1; 1 0.9 0];                       % Cheek1 magenta, Cheek2 yellow
for i = 1:2
    col = cols(i,:);  style = '-';
    if ~S(i).used, style = '--'; end
    if any(S(i).mask(:))
        image(ax, repmat(reshape(col, 1, 1, 3), H, W), 'AlphaData', 0.40 * S(i).mask, 'HitTest', 'off');
    end
    V = S(i).corners;
    patch(ax, V(:,1), V(:,2), col, 'FaceColor', 'none', 'EdgeColor', col, 'LineStyle', style, ...
          'LineWidth', 1.5, 'HitTest', 'off');
end

% ---------------- forehead artery lines ----------------
L = [];
if M.ok, L = M.lines; end
top = zeros(numel(L), 2);
for k = 1:numel(L)
    P = L(k).path;
    [~, j] = min(P(:,2));  top(k,:) = P(j,:);
    if L(k).accepted
        col = [1 0.6 0];  if L(k).selected, col = [0.1 1 0.1]; end     % green used, orange not used
        plot(ax, P(:,1), P(:,2), '-', 'Color', col, 'LineWidth', 2, 'HitTest', 'off');
        label(top(k,1), top(k,2) - 0.018 * H, TICK, col, 13, 'center');
    else
        plot(ax, P(:,1), P(:,2), ':', 'Color', [0.85 0.85 0.85], 'LineWidth', 1.2, 'HitTest', 'off');
        label(top(k,1), top(k,2) - 0.018 * H, CROSS, [1 0.3 0.3], 13, 'center');
    end
end

% ---------------- landmarks ----------------
% cyan = the network's own position; white = same but low confidence;
% red = position changed by the PCA shape model (circle = where the network had it)
moved = logical(pts.pca);
weak  = pts.confidence < 0.2 & ~moved;
ms = max(6, round(W / 90));
cross = @(x, y, col) plot(ax, x, y, 'x', 'Color', col, 'MarkerSize', ms, 'LineWidth', 1.4, 'HitTest', 'off');
if any(moved)
    plot(ax, [pts.x_model(moved) pts.x(moved)]', [pts.y_model(moved) pts.y(moved)]', '-', ...
         'Color', [1 0.2 0.2], 'LineWidth', 0.6, 'HitTest', 'off');
    plot(ax, pts.x_model(moved), pts.y_model(moved), 'o', 'Color', [1 0.2 0.2], ...
         'MarkerSize', ms / 2, 'HitTest', 'off');
end
cross(pts.x(~moved & ~weak), pts.y(~moved & ~weak), [0 1 1]);
cross(pts.x(weak),  pts.y(weak),  [1 1 1]);
cross(pts.x(moved), pts.y(moved), [1 0.2 0.2]);
title(ax, {name, sprintf(['%d landmarks:  %d original (cyan)  |  %d original, low confidence (white)  |  ' ...
      '%d changed by PCA (red; circle = before)'], height(pts), nnz(~moved & ~weak), nnz(weak), nnz(moved))}, ...
      'Interpreter', 'none');
if showNumbers
    text(ax, pts.x + 2, pts.y - 2, string(pts.point), 'Color', [0.3 1 0.3], 'FontSize', 7, ...
         'HitTest', 'off', 'Clipping', 'on');
end

% ---------------- temperatures written on the image ----------------
hasArtery = M.ok && ~isempty(M.selected);
if M.ok
    if hasArtery
        sel = [L.selected];
        str = sprintf('Forehead artery %.2f %s', M.Tforehead, unit);  col = [0.1 1 0.1];
        at  = [mean(top(sel,1)), min(top(:,2))];
    else
        str = sprintf('%s no artery (forehead region %.2f %s)', CROSS, M.Tforehead, unit);
        col = [1 0.3 0.3];
        [yy, xx] = find(M.region);  at = [mean(xx), min(yy)];
    end
    label(at(1), at(2) - 0.065 * H, str, col, 11, 'center');
end

mx = [mean(S(1).corners(:,1)), mean(S(2).corners(:,1))];
for i = 1:2
    V = S(i).corners;
    if ~C.isTemp
        str = sprintf('Cheek%d', i);
    elseif isfinite(S(i).T)
        str = sprintf('Cheek%d %.2f %s', i, S(i).T, unit);
    else
        str = sprintf('Cheek%d no skin', i);
    end
    if ~S(i).used, str = [str ' (not used)']; end %#ok<AGROW>
    % the two labels grow away from each other, so they cannot overlap
    if mx(i) <= mx(3 - i), x = max(V(:,1)); ha = 'right'; else, x = min(V(:,1)); ha = 'left'; end
    label(x, max(V(:,2)) + 0.03 * H, str, cols(i,:), 11, ha);
end
xlim(ax, [0.5, W + 0.5]);  ylim(ax, [0.5, H + 0.5]);

% ---------------- description ----------------
tx = axes(fig, 'Position', [0.715 0.02 0.28 0.93]);
axis(tx, 'off'); xlim(tx, [0 1]); ylim(tx, [0 1]);
y = 0.99;
grey = [0.4 0.4 0.4];
ink  = [0.75 0 0.75; 0.6 0.5 0];

put('CHEEKS  (Cheek1 = left in image)', 'k', true);
for i = 1:2
    if C.isTemp && isfinite(S(i).T), val = sprintf('%.2f %s', S(i).T, unit); else, val = 'n/a'; end
    note = '';  if ~S(i).used, note = '  not used'; end
    put(sprintf('Cheek%d  %-9s skin %3.0f %%%s', i, val, 100 * S(i).share, note), ink(i,:), false, 11);
end
if isfinite(C.Tcheek)
    put(sprintf('Cheek   %.2f %s', C.Tcheek, unit), 'k', true, 14);
end
put(strrep(strrep(C.rule, 'left', 'Cheek1'), 'right', 'Cheek2'), grey, false, 10);
gap();

put('CHEEK1 / CHEEK2  (skin area)', 'k', true);
if S(2).area > 0
    put(sprintf('%.2f', S(1).area / S(2).area), 'k', false, 14);
    put(sprintf('(%d / %d skin px after Otsu)', S(1).area, S(2).area), grey, false, 10);
else
    put('n/a: Cheek2 has no skin', 'k', false);
end
gap();

put('FOREHEAD ARTERY', 'k', true);
if ~M.ok
    put('no forehead region', 'r', false);
else
    put(sprintf('mean %.2f %s', M.Tforehead, unit), 'k', false, 14);
    put(char(M.source), grey, false, 10);
    if ~hasArtery, put('!! region mean, NOT an artery', 'r', false); end
end
gap();

put(['FOREHEAD ' MINUS ' CHEEK'], 'k', true);
if ~C.isTemp
    put(['n/a: gray levels, not ' char(176) 'C'], 'r', false);
elseif ~isfinite(C.delta)
    put('n/a', 'r', false);
else
    put(sprintf('%+.2f %s', -C.delta, unit), 'k', true, 20);
    if all([S.used])
        put(sprintf('Cheek1 %+.2f, Cheek2 %+.2f', -S(1).delta, -S(2).delta), grey, false, 11);
    end
end
gap();


if C.nWeak > 0
    put(sprintf('!! %d of 7 cheek landmarks uncertain', C.nWeak), 'r', false, 11);
end

    function label(x, yLab, str, col, sz, ha)
        yLab = min(max(yLab, 0.03 * H), 0.97 * H);
        text(ax, x, yLab, str, 'Color', col, 'BackgroundColor', 'k', 'Margin', 1, 'FontSize', sz, ...
             'FontWeight', 'bold', 'HorizontalAlignment', ha, 'Interpreter', 'none', ...
             'HitTest', 'off', 'Clipping', 'on');
    end

    function put(str, col, bold, sz)
        if nargin < 4, sz = 12; end
        weight = 'normal';  if bold, weight = 'bold'; end
        text(tx, 0, y, str, 'Color', col, 'FontName', 'Consolas', 'FontSize', sz, ...
             'FontWeight', weight, 'Interpreter', 'none', 'VerticalAlignment', 'top');
        y = y - 0.042 * sz / 12;
    end

    function gap()
        y = y - 0.028;
    end
end
