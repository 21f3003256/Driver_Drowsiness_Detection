function fig = dd_show_vessel(T, A, M, name, unit)
%DD_SHOW_VESSEL  Window 2: the forehead-vessel figure of st_run_multistart.m.
%   fig = dd_show_vessel(T, A, M, name)          % temperatures in degC
%   fig = dd_show_vessel(T, A, M, name, 'gray')  % non-radiometric pictures
if nargin < 5 || isempty(unit), unit = [char(176) 'C']; end
unit = char(unit);
unitTex = strrep(unit, char(176), '\circ');
if ~M.ok                                     % no forehead region: say why
    fig = figure('Color', 'w', 'Name', [name ' - forehead vessel'], 'NumberTitle', 'off');
    show_T(T); hold on
    plot(A.ptsOrig(:,1), A.ptsOrig(:,2), 'r.', 'MarkerSize', 8); hold off
    title({name, ['no vessel result: ' M.reason]}, 'Interpreter', 'none');
    return
end
L = M.lines;
pal  = [0 1 1; 1 0 1; 0.2 1 0.2; 0.3 0.6 1; 1 1 1; 1 0.6 0];   % visible on 'hot'
cols = pal(mod(0:max(numel(L),1)-1, size(pal,1)) + 1, :);
fig = figure('Color', 'w', 'Position', [40 80 1650 580], 'Name', [name ' - all start columns'], ...
       'NumberTitle', 'off');
Bo = unrotate_points(M.brows, A.angle, size(T), size(A.Trot));
S20 = A.ptsOrig([20 25], :);

subplot(1, 3, 1);
show_T(T); hold on
plot(A.ptsOrig(:,1), A.ptsOrig(:,2), 'r.', 'MarkerSize', 8);
plot(Bo(:,1), Bo(:,2), 'g.', 'MarkerSize', 16);
plot(S20(:,1), S20(:,2), 'yo', 'MarkerSize', 9, 'LineWidth', 1.5);
visboundaries(M.region, 'Color', 'y', 'LineWidth', 1);
draw_lines(L, cols);
title({sprintf('%s | landmarks 20 & 25 circled', name), ...
       sprintf('%dx%d px | brow distance D = %.0f px | settings x%.2f', ...
               size(T,2), size(T,1), M.D, M.scale)}, 'Interpreter', 'none'); hold off

subplot(1, 3, 2);
[yy, xx] = find(M.region);
kk = max(M.scale, 0.15);                          % label/margin size follows face size
ys = max(1, round(min(yy)-45*kk)):min(size(T,1), round(max(yy)+30*kk));   % room above for labels
xs = max(1, round(min(xx)-30*kk)):min(size(T,2), round(max(xx)+30*kk));
v = T(M.region);
imagesc(xs, ys, T(ys, xs), [st_prctile(v, 2) - 0.3, st_prctile(v, 99.5) + 0.2]);
axis image; colormap(gca, hot); colorbar; hold on
visboundaries(M.region, 'Color', 'y', 'LineWidth', 1);
for s = 1:numel(M.rawPaths)                         % every start, thin grey
    P = M.rawPaths{s};
    if ~isempty(P), plot(P(:,1), P(:,2), '-', 'Color', [0.6 0.6 0.6], 'LineWidth', 0.4); end
end
rr = find(any(M.regionRot, 2));                     % region rows in the upright frame
xw = unrotate_points([M.xSupra(1) rr(1); M.xSupra(1) rr(end); M.xSupra(2) rr(1); M.xSupra(2) rr(end)], ...
                     A.angle, size(T), size(A.Trot));
plot(xw(1:2,1), xw(1:2,2), 'w--', xw(3:4,1), xw(3:4,2), 'w--', 'LineWidth', 0.8);   % landmarks 21 / 24
draw_lines(L, cols);
TICK = char(10003);  CROSS = char(10007);            % check mark / cross
for k = 1:numel(L)
    P = L(k).path;  [~, i] = min(P(:,2));            % top end of the line
    if L(k).accepted
        if L(k).selected, col = [0.1 0.9 0.1]; else, col = [1 0.6 0.1]; end   % green kept / orange not used
        lab = sprintf('%d %s', L(k).id, TICK);
        if L(k).belowRegion, lab = [lab ' !']; end
        text(P(i,1), P(i,2) - 7*kk, lab, 'Color', col, ...
             'FontWeight', 'bold', 'FontSize', 11, 'HorizontalAlignment', 'center', ...
             'BackgroundColor', 'k', 'Margin', 1, 'Interpreter', 'none');
        text(P(i,1), P(i,2) - 22*kk, sprintf('%.2f %s', L(k).Tvessel, unit), 'Color', col, ...
             'FontWeight', 'bold', 'FontSize', 10, 'HorizontalAlignment', 'center', ...
             'BackgroundColor', 'k', 'Margin', 1, 'Interpreter', 'none');
    else
        text(P(i,1), P(i,2) - 7*kk, sprintf('%d %s', L(k).id, CROSS), 'Color', [1 0.25 0.25], ...
             'FontWeight', 'bold', 'FontSize', 11, 'HorizontalAlignment', 'center', ...
             'BackgroundColor', 'k', 'Margin', 1, 'Interpreter', 'none');
    end
end
xlim([xs(1) xs(end)]);  ylim([ys(1) ys(end)]);
text(xs(1) + 3, ys(end) - 3, sprintf('Region mean %.2f %s', M.Tregion, unit), ...
     'Color', 'y', 'FontWeight', 'bold', 'FontSize', 11, 'BackgroundColor', 'k', 'Margin', 2, ...
     'HorizontalAlignment', 'left', 'VerticalAlignment', 'bottom', 'Interpreter', 'none');
if M.Tregion == M.Tforehead
    title({sprintf('%d starts (grey) \\rightarrow %d lines, %d accepted', ...
          numel(M.validCols), numel(L), sum([L.accepted])), ...
          sprintf('forehead region mean %.2f %s  |  %.2f %s (%s)', ...
          M.Tregion, unitTex, M.Tforehead, unitTex, char(M.source))});
else
    title({sprintf('%d starts (grey) \\rightarrow %d lines, %d accepted', ...
          numel(M.validCols), numel(L), sum([L.accepted])), ...
          sprintf('forehead region mean %.2f %s  |  T_{vessel} %.2f %s (%s)', ...
          M.Tregion, unitTex, M.Tforehead, unitTex, char(M.source))});
end
hold off % 'green = used, orange = accepted but not used, ! = below region mean'

subplot(1, 3, 3); hold on; grid on
for k = 1:numel(L)
    c = [0.75 0.75 0.75];  if L(k).accepted, c = cols(k,:); end
    bar(k, L(k).contrast, 0.7, 'FaceColor', c, 'EdgeColor', 'k');
end
for k = 1:numel(L)
    yl = max(L(k).contrast, 0) + 0.02;
    text(k, yl, sprintf('%.2f %s', L(k).Tvessel, unit), 'HorizontalAlignment', 'center', ...
         'VerticalAlignment', 'bottom', 'FontWeight', 'bold', 'Interpreter', 'none');
end
plot([0.3 numel(L)+0.7], M.settings.MinContrast * [1 1], 'k--', 'LineWidth', 1);
yy2 = [L.contrast];  ylim([min(0, min(yy2)) - 0.05, max(0.3, max(yy2)) + 0.12]);
set(gca, 'XTick', 1:numel(L), 'XTickLabel', arrayfun(@(s) sprintf('%d', s.id), L, 'UniformOutput', false));
xlim([0.3 numel(L)+0.7]);
xlabel('line id (left \rightarrow right)'); ylabel(['contrast of vessel with nearby skin T_{vessel} - T_{adj}  (' unitTex ')']);
title({'coloured = accepted, grey = rejected', ...
       sprintf('number on bar = T_{vessel};  dashed = %g %s', M.settings.MinContrast, unitTex)}); hold off
end

function draw_lines(L, cols)
for k = 1:numel(L)
    P = L(k).path;
    if L(k).accepted
        plot(P(:,1), P(:,2), '-', 'Color', cols(k,:), 'LineWidth', 2);
    else
        plot(P(:,1), P(:,2), ':', 'Color', [0.85 0.85 0.85], 'LineWidth', 1.2);
    end
end
end

function show_T(T)
v = sort(T(:));
imagesc(T, [v(max(1, ceil(0.01*end))), v(ceil(0.99*end))]); axis image; colormap(gca, gray);
end
