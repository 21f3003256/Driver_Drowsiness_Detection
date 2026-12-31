function Pr = rotate_points(P, ang, origSize, rotSize)
%ROTATE_POINTS  Map (x, y) points of T into the frame rotate_thermal(T, ang) (inverse of unrotate_points).
%   Pr = rotate_points(P, ang, size(T), size(Tr))
%   P, Pr : N x 2 [x y], MATLAB 1-based pixels
cxr = (rotSize(2) + 1) / 2;   cyr = (rotSize(1) + 1) / 2;
cx  = (origSize(2) + 1) / 2;  cy  = (origSize(1) + 1) / 2;
dx  = P(:, 1) - cx;           dy  = P(:, 2) - cy;
c = cosd(ang);  s = sind(ang);
Pr = [dx * c + dy * s + cxr, -dx * s + dy * c + cyr];
end
