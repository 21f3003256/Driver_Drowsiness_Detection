function [M, A] = dd_vessel(T, pts, name, varargin)
%DD_VESSEL  Forehead vessel lines from the custom model's landmarks (no HOG detector, no old U-Net).
%   [M, A] = dd_vessel(T, pts, name)
%   [M, A] = dd_vessel(T, pts, name, 'MinContrast', 0.3, 'StartIdx', [19 26])
%   pts = table from dd_landmarks. Extra options go to st_multistart_lines.
%
%   The head roll is the angle of the line joining the two eye centres, so no angle
%   search is needed. The frame is turned upright, the same landmarks are turned with
%   it, and st_multistart_lines (unchanged) does the tracking.
%   A = struct with angle, Trot, ptsOrig; M = result of st_multistart_lines.

Q  = [pts.x pts.y];                              % 54x2, row k = dlib point k-1
cL = mean(Q(37:42, :), 1);                       % eye on the image's left (when upright)
cR = mean(Q(43:48, :), 1);
ang  = atan2d(cR(2) - cL(2), cR(1) - cL(1));     % positive = rotate counter-clockwise
Trot = rotate_thermal(T, ang);
Qr   = rotate_points(Q, ang, size(T), size(Trot));
A = struct('angle', ang, 'Trot', Trot, 'ptsOrig', Q);
M = st_multistart_lines(T, double(Trot), Qr, ang, varargin{:});
if ~M.ok
    fprintf('[%s] %s\n', name, M.reason);  return
end

L = M.lines;
fprintf('\n[%s] angle %+.1f | %d start columns -> %d distinct lines -> %d accepted\n', ...
    name, A.angle, numel(M.validCols), numel(L), sum([L.accepted]));
fprintf('  Middle forehead region (landmark 20-25, brows to hairline): mean %.2f, 90th pct %.2f, %d px\n', ...
    M.Tregion, M.Tregion90, M.regionPx);
fprintf('  Face size: brow-centre distance D = %.0f px -> pixel settings x%.2f (strip +/-%d px, skin %d-%d px)\n', ...
    M.D, M.scale, M.settings.Half, M.settings.AdjIn, M.settings.AdjOut);
fprintf('  id  side            dx/D   starts  start x (upright)   rows  Tvessel   Tadj  contrast  straight  onEdge  result\n');
for k = 1:numel(L)
    res = char(L(k).reason);
    if L(k).accepted && ~L(k).inSupra, res = [res ' - outside landmarks 21-24 (lateral), not used']; end %#ok<AGROW>
    if L(k).selected,    res = [res ' - SELECTED']; end %#ok<AGROW>
    if L(k).belowRegion, res = [res '  !! below region mean, check frame']; end %#ok<AGROW>
    fprintf('  %2d  %-14s  %+5.2f  %5d   %4d-%-4d           %4d   %6.2f  %6.2f   %+6.2f   %6.1f    %4.0f%%  %s\n', ...
        L(k).id, char(L(k).side), L(k).dxFracD, L(k).nStarts, L(k).startX(1), L(k).startX(2), L(k).nRows, ...
        L(k).Tvessel, L(k).Tadj, L(k).contrast, L(k).straightness, 100*L(k).edgeFrac, res);
end
fprintf('  => Tforehead = %.2f  from %s\n', M.Tforehead, char(M.source));
nAcc = sum([L.accepted] & [L.inSupra]);
if nAcc > 2
    fprintf('  note: %d accepted lines in landmarks 21-24; kept the strongest per side.\n', nAcc);
end
end
