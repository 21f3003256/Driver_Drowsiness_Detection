function M = unrotate_mask(Mr, ang, origSize)
%UNROTATE_MASK  Map a mask from a frame rotated by rotate_thermal(T, ang) back to T.
%   M = unrotate_mask(Mr, ang, size(T))
%   Nearest-neighbour, so the mask stays logical. Accurate to about 1 pixel.
M = imrotate(Mr, -ang, 'nearest', 'loose');
[H, W] = size(M);
h = origSize(1);  w = origSize(2);
r0 = floor((H - h) / 2) + 1;
c0 = floor((W - w) / 2) + 1;
M = M(r0:r0 + h - 1, c0:c0 + w - 1);
end
