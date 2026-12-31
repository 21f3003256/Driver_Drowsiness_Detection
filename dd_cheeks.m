function [C, row] = dd_cheeks(T, pts, M, name, isTemp, maxDiff)
%DD_CHEEKS  Cheek temperature and cheek - forehead-artery difference.
%   [C, row] = dd_cheeks(T, pts, M, name, isTemp, maxDiff)
%   T       : the frame as read (raw, not rotated, not filtered)
%   pts     : table from dd_landmarks, row k = dlib point k-1
%   M       : result of dd_vessel (M.Tforehead, M.source), or [] to leave the forehead out
%   isTemp  : false when T holds gray levels -> regions and areas only, no temperatures
%   maxDiff : degC; medians further apart than this -> the higher one is taken (default 1)
%   row     : one-line table of the results of this frame (for the .csv)
%
%   Each cheek is a rectangle built from the landmarks (P = dlib point, 0-based):
%     u = unit(P45 - P36)  horizontal axis      w = perpendicular to u
%     outer side : through P36 (left)  / P45 (right), parallel to w
%     inner side : through P36 + 0.85 (P39 - P36)  /  P45 + 0.85 (P42 - P45), parallel to w
%     top        : through (P28 + P29) / 2, parallel to u
%     bottom     : through P33, parallel to u
%   "left" = the side of eye 36-39: on the left of an upright picture (the subject's right).
%
%   Skin = top class of a three-class Otsu on the raw frame (no hole filling).
%   Only the skin pixels of a rectangle are measured.
%     1. a side whose rectangle is less than MIN_SKIN (50 %) skin is dropped
%     2. of the two that remain, if the smaller skin area is MIN_RATIO (50 %) or less
%        of the larger, only the larger is used
%     3. if both remain and their medians differ by more than maxDiff degC, the higher
%        one is the cheek temperature; otherwise the average of the two

if nargin < 6 || isempty(maxDiff), maxDiff = 1; end
MIN_SKIN  = 0.5;
MIN_RATIO = 0.5;

P = @(k) [pts.x(k + 1), pts.y(k + 1)];
u = P(45) - P(36);  u = u / norm(u);
w = [-u(2), u(1)];                        % perpendicular to the line P36-P45
mid = (P(28) + P(29)) / 2;
low = P(33);
outer = {P(36), P(45)};
inner = {P(36) + 0.85 * (P(39) - P(36)), P(45) + 0.85 * (P(42) - P(45))};

th = multithresh(T, 2);                   % two thresholds = three classes
skin = T > th(2);                         % top class

S = struct('corners', {[], []}, 'mask', [], 'rectArea', 0, 'area', 0, 'share', 0, ...
           'passed', false, 'used', false, 'T', NaN, 'Trect', NaN, 'delta', NaN);
for i = 1:2
    V = [meet(mid, u, outer{i}, w)        % top outer
         meet(mid, u, inner{i}, w)        % top inner
         meet(low, u, inner{i}, w)        % bottom inner
         meet(low, u, outer{i}, w)];      % bottom outer
    S(i).corners = V;
    [rect, S(i).rectArea] = rect_mask(V, size(T));
    S(i).mask = rect & skin;              % skin pixels of the rectangle
    S(i).area = nnz(S(i).mask);
    if S(i).rectArea > 0, S(i).share = S(i).area / S(i).rectArea; end   % off-image part is not skin
    if isTemp
        if S(i).area > 0, S(i).T = median(T(S(i).mask)); end
        if any(rect(:)),  S(i).Trect = median(T(rect)); end            % without Otsu, for comparison
    end
end

% ---------------- which cheeks count ----------------
a      = [S.area];
passed = [S.share] >= MIN_SKIN & a > 0;
used   = passed;
side   = {'left', 'right'};
ratio  = NaN;
rule   = '';
if ~any(passed)
    rule = 'no side: both under 50 % skin';
elseif ~all(passed)
    rule = sprintf('%s only: %s under 50 %% skin', side{passed}, side{~passed});
else
    ratio = min(a) / max(a);
    if ratio <= MIN_RATIO
        [~, j] = min(a);
        used(j) = false;
        rule = sprintf('%s only: %s area <= 50 %% of %s', side{used}, side{j}, side{used});
    end
end

% ---------------- one cheek temperature ----------------
Tcheek = NaN;
if all(used)
    if ~isTemp
        rule = 'both kept: gray levels, no degC';
    elseif abs(S(1).T - S(2).T) > maxDiff
        [~, j] = max([S.T]);
        used(3 - j) = false;
        rule = sprintf('higher side (%s): differ > %g degC', side{j}, maxDiff);
        Tcheek = S(j).T;
    else
        rule = sprintf('average of both: differ <= %g degC', maxDiff);
        Tcheek = mean([S.T]);
    end
elseif any(used) && isTemp
    Tcheek = S(used).T;
end

% ---------------- forehead ----------------
Tf = NaN;  source = "not computed";  isArtery = false;
if ~isempty(M)
    source = "no forehead region";
    if M.ok
        Tf = M.Tforehead;
        source = string(M.source);
        isArtery = ~isempty(M.selected);      % else M.Tforehead is the forehead region mean
    end
end
for i = 1:2
    S(i).passed = passed(i);
    S(i).used = used(i);
    if used(i), S(i).delta = S(i).T - Tf; end
end
delta = Tcheek - Tf;
nWeak = nnz(pts.confidence([28 29 33 36 39 42 45] + 1) < 0.2);     % of the 7 used here

C = struct('left', S(1), 'right', S(2), 'areaRatio', ratio, 'rule', rule, 'Tcheek', Tcheek, ...
           'delta', delta, 'Tforehead', Tf, 'foreheadSource', source, 'isArtery', isArtery, ...
           'isTemp', isTemp, 'maxDiff', maxDiff, 'skinThreshold', th(2), 'nWeak', nWeak);

row = table(string(name), string(rule), Tcheek, delta, used(1), used(2), ...
            S(1).rectArea, S(2).rectArea, a(1), a(2), S(1).share, S(2).share, ratio, ...
            S(1).T, S(2).T, S(1).Trect, S(2).Trect, Tf, source, isArtery, ...
            S(1).delta, S(2).delta, th(2), nWeak, ...
    'VariableNames', {'frame', 'rule', 'cheek_T', 'cheek_minus_forehead', 'left_used', 'right_used', ...
                      'left_rect_px', 'right_rect_px', 'left_skin_px', 'right_skin_px', ...
                      'left_skin_share', 'right_skin_share', 'area_ratio', ...
                      'left_median_T', 'right_median_T', 'left_rect_median_T', 'right_rect_median_T', ...
                      'forehead_T', 'forehead_source', 'forehead_is_artery', ...
                      'left_minus_forehead', 'right_minus_forehead', 'skin_threshold', 'weak_landmarks'});

% ---------------- print ----------------
deg = [char(176) 'C'];
fprintf('\n[%s] cheeks | skin kept: left %.0f%% (%d px), right %.0f%% (%d px)\n', ...
        name, 100 * S(1).share, a(1), 100 * S(2).share, a(2));
if nWeak > 0
    fprintf('  !! %d of the 7 landmarks behind the regions are low confidence - check window 3\n', nWeak);
end
fprintf('  rule: %s\n', rule);
if ~isTemp
    fprintf('  no temperatures: this file holds gray levels, not %s\n', deg);
    return
end
for i = 1:2
    if S(i).passed
        fprintf('  %-5s cheek: %.2f %s (median of skin)%s\n', side{i}, S(i).T, deg, ...
                repmat(' - not used', 1, ~used(i)));
    end
end
if ~any(used), return; end
fprintf('  cheek temperature: %.2f %s\n', Tcheek, deg);
if isempty(M), return; end
fprintf('  forehead artery: %.2f %s (%s)\n', Tf, deg, source);
if M.ok && ~isArtery
    fprintf('  !! no vessel line was accepted: this is the forehead REGION mean, not an artery\n');
end
fprintf('  => cheek - forehead artery = %+.2f %s\n', delta, deg);
if all(used)
    fprintf('     (left %+.2f, right %+.2f %s)\n', S(1).delta, S(2).delta, deg);
end
end

function X = meet(p, d, q, e)
% crossing of the line p + s*d with the line q + t*e
st = [d(:), -e(:)] \ (q - p)';
X = p + st(1) * d;
end

function [mask, total] = rect_mask(V, sz)
% mask: pixels of the image whose centre lies inside the polygon V (x y)
% total: the same count without clipping to the image
mask = false(sz);
[X, Y] = meshgrid(floor(min(V(:,1))):ceil(max(V(:,1))), floor(min(V(:,2))):ceil(max(V(:,2))));
in = inpolygon(X, Y, V(:,1), V(:,2));
total = nnz(in);
in = in & X >= 1 & X <= sz(2) & Y >= 1 & Y <= sz(1);
mask(sub2ind(sz, Y(in), X(in))) = true;
end
