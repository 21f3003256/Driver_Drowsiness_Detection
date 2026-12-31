function M = st_multistart_lines(T, Trot, Q, ang, varargin)
%ST_MULTISTART_LINES  Start a vessel path from EVERY column between brow
%  landmarks 20 and 25, follow each upward, merge paths that end up on the
%  same ridge, and test every distinct line.
%
%   M = st_multistart_lines(T, Trot, Q, ang)
%   T    : original temperature frame (deg C)
%   Trot : frame rotated upright (align_and_run out.Trot)
%   Q    : 54x2 landmarks [x y], 1-based, ROTATED frame (out.r.pts + 1)
%   ang  : rotation used (out.angle)
%
%   Region (upright frame):
%     columns : x of landmark 20 (middle of one brow) to x of landmark 25
%               (middle of the other brow)
%     bottom  : brow line (landmarks 18-27, joined), raised by Gap px
%     top     : HeightFrac x D above it (D = brow-centre distance), cut at
%               the hairline; hair pixels removed
%   Columns with forehead pixels in fewer than half of the region's rows
%   are not used as starts.
%
%   For every remaining column:
%     start at its lowest forehead pixel (just above the brow), then row by
%     row upward take the warmest pixel (Gaussian sigma 2) within +/-Step px
%     of the previous position, inside the region. Stops after 5 rows with
%     no forehead pixel in reach.
%   Paths that meet (same pixel in any row) or run within MergeDist px over
%   the upper half of their common rows are one line; nStarts = how many
%   starts ended on it. The line drawn/measured is the straightest member.
%
%   Each line is ACCEPTED if
%     contrast   = Tvessel - Tadj >= MinContrast      (strip +/-Half px vs
%                  skin AdjIn..AdjOut px either side, inside the region)
%     straightness (std of sideways distance from its least-squares
%                  straight line x = a*y + b)          <= MaxStraight px
%     edgeFrac   (share of its rows within EdgeDist px of any non-forehead
%                  pixel: region edge or hair)             <= MaxEdgeFrac
%     nRows      >= MinRows
%
%   Choice: accepted lines whose mean x lies between landmarks 21 and 24
%   (supratrochlear window) are candidates; at most ONE per side of the nose
%   line is kept (highest contrast). If none on either side, a centre line
%   (merged midline vessel) is used. Tforehead = mean of the kept lines,
%   else the region mean. A kept/accepted line colder than the region mean
%   is flagged (belowRegion) - check the frame.
%
%   Face-size scaling: the pixel settings (Gap, Half, AdjIn, AdjOut, EdgeDist,
%   MergeDist, MinRows, MaxStraight, smoothing) are given for a face with a
%   brow-centre distance of RefD = 130 px and are multiplied by D/RefD
%   (AutoScale, default true). M.D, M.scale and M.settings record what was used.
%
%   Options (defaults): 'StartIdx' [20 25], 'SupraIdx' [21 24], 'HeightFrac' 0.8, 'Gap' 4,
%     'Step' 2, 'Half' 8, 'AdjIn' 18, 'AdjOut' 38, 'MinContrast' 0.2,
%     'MaxStraight' 8, 'MaxEdgeFrac' 0.3, 'EdgeDist' 3, 'MergeDist' 3,
%     'MinRows' 20, 'BROW_IDX' 18:27, 'NOSE_IDX' 28:31

p = inputParser;
addParameter(p, 'StartIdx',    [20 25]);
addParameter(p, 'SupraIdx',    [21 24]);   % supratrochlear window (anatomy)
addParameter(p, 'HeightFrac',  0.8);
addParameter(p, 'Gap',         4);
addParameter(p, 'Step',        2);
addParameter(p, 'Half',        8);
addParameter(p, 'AdjIn',       18);
addParameter(p, 'AdjOut',      38);
addParameter(p, 'MinContrast', 0.2);
addParameter(p, 'MaxStraight', 8);
addParameter(p, 'MaxEdgeFrac', 0.3);
addParameter(p, 'EdgeDist',    3);
addParameter(p, 'MergeDist',   3);
addParameter(p, 'MinRows',     20);
addParameter(p, 'BROW_IDX',    18:27);
addParameter(p, 'NOSE_IDX',    28:31);
addParameter(p, 'AutoScale',   true);     % scale pixel settings with face size
addParameter(p, 'RefD',        130);      % brow-centre distance (px) the settings were tuned at
parse(p, varargin{:});
o = p.Results;
[Hr, Wr] = size(Trot);  sz = size(T);

% ---------------- region ----------------
B  = Q(o.BROW_IDX, :);
b1 = sortrows(B(1:5, :), 1);  b2 = sortrows(B(6:10, :), 1);
if mean(b1(:,1)) > mean(b2(:,1)), [b1, b2] = deal(b2, b1); end
xs2 = sort(Q(o.StartIdx, 1));
xA = xs2(1);  xB = xs2(2);
D  = norm(mean(b1) - mean(b2));

% ---------------- scale pixel settings to this face ----------------
% All pixel values above are for a face whose brow-centre distance is RefD px
% (the 1024x768 VarioCAM close-ups). For a smaller/larger face every distance
% is multiplied by k = D / RefD, so the method means the same at any size.
if o.AutoScale, k = D / o.RefD; else, k = 1; end
o.Gap         = max(1, round(o.Gap * k));
o.Half        = max(1, round(o.Half * k));
o.AdjIn       = max(o.Half + 2, round(o.AdjIn * k));
o.AdjOut      = max(o.AdjIn + 2, round(o.AdjOut * k));
o.EdgeDist    = max(1, round(o.EdgeDist * k));
o.MergeDist   = max(1, o.MergeDist * k);
o.MinRows     = max(5, round(o.MinRows * k));
o.MaxStraight = max(1.5, o.MaxStraight * k);
sigma   = max(0.7, 2 * k);                 % Gaussian smoothing for tracking
erodeR  = max(1, round(3 * k));            % keep off hair/skin edge
missMax = max(2, round(5 * k));            % rows without forehead before a path stops
% Step (max sideways move per row) is a slope, so it is not scaled.
bp = [b1; b2];
xs = (floor(xA):ceil(xB))';
yb = interp1(bp(:,1), bp(:,2), xs, 'linear', 'extrap') - o.Gap;
yt = yb - o.HeightFrac * D;
box = poly2mask([xs; flipud(xs)], [yb; flipud(yt)], Hr, Wr);

th   = multithresh(T, 2);
skin = imfill(T > th(2), 'holes');
skin = imclose(skin, strel('disk', max(2, round(0.01*sz(2))), 0));
skin = keep_largest(skin);
skinR = imrotate(skin, ang, 'nearest', 'loose');
skinR = imerode(skinR, strel('disk', erodeR, 0));
reg = box & skinR;
rows = find(any(box, 2));
for y = rows(:)'                                   % cut at the hairline
    if nnz(reg(y,:)) < 0.6 * nnz(box(y,:)), reg(y,:) = false; else, break; end
end
reg = keep_largest(reg);

M = struct('ok', false, 'reason', '', 'regionRot', reg, 'region', [], ...
    'xA', xA, 'xB', xB, 'D', D, 'xMid', mean(Q(o.NOSE_IDX, 1)), ...
    'brows', [b1; b2], 'H', 0, 'validCols', [], 'rawPaths', {{}}, 'lines', [], ...
    'Tregion', NaN, 'Tregion90', NaN, 'regionPx', 0, ...
    'xSupra', [NaN NaN], 'Tforehead', NaN, 'source', "none", 'selected', [], ...
    'scale', k, 'settings', o);
if nnz(reg) < 200
    M.reason = 'forehead region too small (hair/glasses?)';  return
end
M.region = unrotate_mask(reg, ang, sz);
% whole middle-forehead region (landmark 20 to 25, brows to hairline, no hair)
M.Tregion   = mean(T(M.region));
M.Tregion90 = st_prctile(T(M.region), 90);
M.regionPx  = nnz(M.region);
rr = find(any(reg, 2));  topRow = rr(1);  botRow = rr(end);
H = botRow - topRow + 1;  M.H = H;

% ---------------- valid start columns ----------------
cnt = sum(reg, 1);
validCols = find(cnt >= 0.5 * H);
validCols = validCols(validCols >= ceil(xA) & validCols <= floor(xB));
M.validCols = validCols;
if isempty(validCols)
    M.reason = 'no column has forehead in half of the rows';  return
end

% ---------------- one path per start column ----------------
Ts = imgaussfilt(Trot, sigma);
nS = numel(validCols);
X = nan(H, nS);                                   % X(row - topRow + 1, start)
raw = cell(1, nS);
for s = 1:nS
    c  = validCols(s);
    y0 = find(reg(:, c), 1, 'last');              % lowest forehead pixel
    x = c;  miss = 0;  P = zeros(0, 2);
    for y = y0:-1:topRow
        cc = find(reg(y, :));
        cc = cc(abs(cc - x) <= o.Step);
        if isempty(cc)
            miss = miss + 1;
            if miss > missMax, break; end
            continue
        end
        miss = 0;
        [~, i] = max(Ts(y, cc));  x = cc(i);
        P(end+1, :) = [x y]; %#ok<AGROW>
        X(y - topRow + 1, s) = x;
    end
    raw{s} = P;
end
M.rawPaths = cellfun(@(P) unrotate_points(P, ang, sz, [Hr Wr]), raw, 'UniformOutput', false);
M.rawPathsRot = raw;

% ---------------- merge paths that share a ridge ----------------
% Each step depends only on the previous x, so two paths that land on the
% same pixel in any row are identical from there upward: same ridge.
% Paths that never meet but run within MergeDist px over the upper half of
% their common rows are also the same ridge.
grp = 1:nS;
for s = 1:nS
    for t = s+1:nS
        both = find(~isnan(X(:, s)) & ~isnan(X(:, t)));
        if isempty(both), continue; end
        d = abs(X(both, s) - X(both, t));
        upper = both(1:ceil(numel(both)/2));          % smaller row index = higher up
        if any(d == 0) || mean(abs(X(upper, s) - X(upper, t))) < o.MergeDist
            grp(grp == grp(t)) = grp(s);
        end
    end
end
[~, ~, grp] = unique(grp);  grp = grp(:)';  g = max(grp);

% ---------------- measure every distinct line ----------------
edgeDist = bwdist(~reg);
gapW = max(10, b2(1,1) - b1(end,1));
L = [];
for k = 1:g
    mem = find(grp == k);
    % representative = the straightest long member: the start that sat on
    % the ridge, not one that climbed diagonally onto it
    len = cellfun(@(P) size(P, 1), raw(mem));
    sr  = inf(size(mem));
    for j = 1:numel(mem)
        P = raw{mem(j)};
        if size(P, 1) >= max(3, 0.8 * max(len))
            pf = polyfit(P(:,2), P(:,1), 1);
            sr(j) = std(P(:,1) - polyval(pf, P(:,2)));
        end
    end
    [~, j] = min(sr);  rep = mem(j);
    P = raw{rep};
    S = struct();
    S.id = k;  S.nStarts = numel(mem);
    S.startX = [min(validCols(mem)) max(validCols(mem))];
    S.pathRot = P;  S.nRows = size(P, 1);
    S.path = unrotate_points(P, ang, sz, [Hr Wr]);
    S.meanXRot = mean(P(:, 1));
    dx = S.meanXRot - M.xMid;                    % + = right of the nose line
    S.dxMid   = dx;                               % px from the nose line (upright frame)
    S.dxFracD = dx / D;                           % same, as a fraction of D
    S.nearMid = abs(dx) <= 0.3 * gapW;            % close to the nose line
    if dx < 0, S.side = "left (image)"; else, S.side = "right (image)"; end
    S = measure(S, T, reg, skinR, edgeDist, ang, sz, o);
    if isempty(L), L = S; else, L(end+1) = S; end %#ok<AGROW>
end
[~, ordr] = sort([L.meanXRot]);
L = L(ordr);
for k = 1:numel(L), L(k).id = k; end

% ---------------- anatomy-based choice (at most one line per side) ----------------
% Supratrochlear arteries: one each side, ~1.1-2.2 cm from the midline,
% i.e. between brow landmarks 21 and 24. Lines outside that window are
% "lateral" (possibly supraorbital) and are never used. Inside the window
% the side is decided only by which side of the nose line the line lies on.
xS = sort(Q(o.SupraIdx, 1));  M.xSupra = xS(:)';
for k = 1:numel(L)
    L(k).inSupra     = L(k).meanXRot >= xS(1) && L(k).meanXRot <= xS(2);
    L(k).belowRegion = L(k).accepted && L(k).Tvessel < M.Tregion;
    L(k).selected    = false;
    if L(k).accepted && ~L(k).inSupra, L(k).side = "lateral"; end
end
cand = find([L.accepted] & [L.inSupra]);
% one line per side of the nose line (the strongest = highest contrast);
% a line left AND a line right of the nose line -> both used and averaged
pick = [];
dxc = [L(cand).dxMid];
for cc = {cand(dxc < 0), cand(dxc >= 0)}             % left of nose line, right of it
    c = cc{1};
    if ~isempty(c), [~, j] = max([L(c).contrast]); pick(end+1) = c(j); end %#ok<AGROW>
end
for k = pick, L(k).selected = true; end
M.selected = [L(pick).id];
if ~isempty(pick)
    M.Tforehead = mean([L(pick).Tvessel]);
    if numel(pick) == 2
        M.source = "left + right (image)";
    elseif L(pick).nearMid
        M.source = "centre (single line near the nose line)";
    else
        M.source = string(L(pick).side) + " only";
    end
else
    M.Tforehead = M.Tregion;
    M.source = "region mean (no accepted line in landmarks 21-24)";
end
M.lines = L;
M.ok = true;
end

% ================= helpers =================
function S = measure(S, T, reg, skinR, edgeDist, ang, sz, o)
[Hr, Wr] = size(reg);
strip = false(Hr, Wr);  adj = false(Hr, Wr);
P = S.pathRot;
for k = 1:size(P, 1)
    x = P(k,1);  y = P(k,2);
    strip(y, max(1, x-o.Half):min(Wr, x+o.Half)) = true;
    adj(y, max(1, x-o.AdjOut):max(1, x-o.AdjIn)) = true;
    adj(y, min(Wr, x+o.AdjIn):min(Wr, x+o.AdjOut)) = true;
end
strip = strip & reg;  adj = adj & reg & skinR;
S.strip = unrotate_mask(strip, ang, sz);
S.adj   = unrotate_mask(adj,   ang, sz);
S.Tvessel = mean(T(S.strip));
S.Tadj    = mean(T(S.adj));
S.contrast = S.Tvessel - S.Tadj;
if size(P, 1) >= 3
    pf = polyfit(P(:,2), P(:,1), 1);
    S.straightness = std(P(:,1) - polyval(pf, P(:,2)));
else
    S.straightness = NaN;
end
S.edgeFrac = mean(edgeDist(sub2ind([Hr Wr], P(:,2), P(:,1))) <= o.EdgeDist);
why = {};
if ~(S.contrast >= o.MinContrast),      why{end+1} = sprintf('contrast %.2f < %.2f', S.contrast, o.MinContrast); end
if ~(S.straightness <= o.MaxStraight),  why{end+1} = sprintf('wavy %.1f px', S.straightness); end
if ~(S.edgeFrac <= o.MaxEdgeFrac),      why{end+1} = sprintf('on edge %.0f%%', 100*S.edgeFrac); end
if S.nRows < o.MinRows,                 why{end+1} = sprintf('short (%d rows)', S.nRows); end
S.accepted = isempty(why);
if S.accepted, S.reason = "accepted"; else, S.reason = string(strjoin(why, ', ')); end
end

function bw = keep_largest(bw)
cc = bwconncomp(bw);
if cc.NumObjects == 0, return; end
[~, k] = max(cellfun(@numel, cc.PixelIdxList));
bw = false(size(bw));  bw(cc.PixelIdxList{k}) = true;
end
