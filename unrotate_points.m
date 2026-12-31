function P = unrotate_points(Pr, ang, origSize, rotSize)
%UNROTATE_POINTS  Map (x, y) points from a frame rotated by rotate_thermal(T, ang) back to T.
%   P = unrotate_points(Pr, ang, size(T), size(Tr))
%   Pr : N x 2 [x y] in the rotated frame, MATLAB 1-based pixels
%   P  : N x 2 [x y] in the original frame, MATLAB 1-based pixels
cxr = (rotSize(2) + 1) / 2;   cyr = (rotSize(1) + 1) / 2;
cx  = (origSize(2) + 1) / 2;  cy  = (origSize(1) + 1) / 2;
dx  = Pr(:, 1) - cxr;         dy  = Pr(:, 2) - cyr;
c = cosd(ang);  s = sind(ang);
P = [dx * c - dy * s + cx, dx * s + dy * c + cy];
end
