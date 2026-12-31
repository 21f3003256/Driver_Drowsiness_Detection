function [Tr, valid] = rotate_thermal(T, ang)
%ROTATE_THERMAL  Rotate a temperature frame (degC) by ang degrees (positive = counter-clockwise).
%   [Tr, valid] = rotate_thermal(T, ang)
%   The canvas grows ('loose') so no part of the head is cut off. The new empty corners are
%   filled with the background temperature (median of the top row and both side columns),
%   not 0 degC, so the 1-99 percentile contrast stretch in face_api is not disturbed.
%   valid marks the pixels that come from the original frame.
%   Tr is interpolated (bilinear) - use it for detection only; take temperatures for
%   statistics from the original T with a mask mapped back by unrotate_mask.
bg    = median([T(1, :), T(:, 1)', T(:, end)']);
Tr    = imrotate(T, ang, 'bilinear', 'loose');
valid = imrotate(true(size(T)), ang, 'nearest', 'loose');
Tr(~valid) = bg;
end
