function [T, info] = read_thermal(f, varargin)
%READ_THERMAL  Read a thermal frame as a temperature matrix in degC.
%   T = read_thermal(f)                 % .asc (IRBIS export), .tif/.tiff (radiometric) or .png (gray)
%   [T, info] = read_thermal(f)         % info.isRadiometric / info.unit
%   T = read_thermal(f, 'Scale', 0.01, 'Offset', -273.15)   % override TIFF conversion
%
%   .asc  : IRBIS text export, data after the "[Data]" line, tab-separated,
%           decimal comma. Values are already degC.
%   .tiff : single-channel radiometric TIFF. Integer data is converted with
%           T = value*Scale + Offset; the default (0.01, -273.15) is the usual
%           centi-Kelvin encoding (30000 -> 300.00 K -> 26.85 degC).
%           Float data is taken as Kelvin if its median > 200, otherwise degC.
%           Must match TIFF_SCALE / TIFF_OFFSET in face_api.py.
%   .png/.jpg/.bmp : 8/16-bit GRAYSCALE thermal pictures (e.g. SF-TL54 "gray"
%           images). These are NOT radiometric - pixel values are relative
%           brightness, not degC. By default T = gray level (0..255 for 8-bit).
%           T = read_thermal(f, 'GrayRange', [tmin tmax]) maps black..white to
%           tmin..tmax degC, ONLY meaningful if you know the range used when
%           the image was made (e.g. asc_to_png.py --tmin/--tmax).
%           Fine for Otsu, HOG, symmetry and landmarks; NOT for absolute
%           temperatures or forehead/cheek temperature ratios.
%
%   info.isRadiometric : true for .asc/.tif, false for picture formats
%   info.unit          : 'degC', or 'gray' for unmapped pictures

p = inputParser;
addParameter(p, 'Scale',  0.01);
addParameter(p, 'Offset', -273.15);
addParameter(p, 'Page',   1);          % frame index for multi-page TIFFs
addParameter(p, 'GrayRange', []);      % [tmin tmax] degC for picture formats
parse(p, varargin{:});
o = p.Results;
[~, ~, ext] = fileparts(f);
if ~isfile(f)
    error('File not found: %s', f);
end
info.isRadiometric = true;
info.unit = 'degC';
switch lower(ext)
    case '.asc'
        L   = readlines(f);
        hdr = find(strtrim(L) == "[Data]", 1);
        if isempty(hdr), hdr = 0; end
        T = readmatrix(f, 'FileType','text', 'NumHeaderLines',hdr, ...
                       'Delimiter','\t', 'DecimalSeparator',',');
        T = double(T);

    case {'.tif', '.tiff'}
        t = Tiff(f, 'r');
        c = onCleanup(@() close(t));          % closes the file even if an error occurs
        if o.Page > 1, setDirectory(t, o.Page); end
        I = read(t);
        if size(I, 3) > 1
            error('read_thermal:notRadiometric', ...
                  ['%s has %d channels - it is a coloured picture, not temperature data. ' ...
                   'Export a radiometric (single-channel) TIFF instead.'], f, size(I,3));
        end
        if isinteger(I)
            T = double(I) * o.Scale + o.Offset;
        else
            T = double(I);
            if median(T(:), 'omitnan') > 200, T = T - 273.15; end   % Kelvin -> degC
        end

    case {'.png', '.jpg', '.jpeg', '.bmp'}
        [I, map] = imread(f);
        if ~isempty(map)                          % indexed PNG: only accept a gray colour map
            if max(abs(map(:,1) - map(:,2))) < 1e-6 && max(abs(map(:,1) - map(:,3))) < 1e-6
                g = map(:, 1);
                I = uint8(round(255 * g(double(I) + 1)));   % keeps the image shape
            else
                error('read_thermal:palette', ...
                      '%s uses a colour palette - use the grayscale image instead.', f);
            end
        end
        if size(I, 3) == 3
            if isequal(I(:,:,1), I(:,:,2)) && isequal(I(:,:,1), I(:,:,3))
                I = I(:,:,1);                     % grayscale saved as RGB
            else
                error('read_thermal:palette', ...
                      ['%s is a colour-palette picture (e.g. iron). Its colours cannot be turned back ' ...
                       'into temperatures reliably - use the grayscale image instead.'], f);
            end
        end
        if isempty(o.GrayRange)
            T = double(I);
            info.unit = 'gray';
        else
            if isinteger(I), fullScale = double(intmax(class(I))); else, fullScale = 1; end
            T = o.GrayRange(1) + double(I) / fullScale * diff(o.GrayRange);
        end
        info.isRadiometric = false;

    otherwise
        error('read_thermal:ext', 'Unsupported file type "%s" (use .asc, .tif, .tiff or .png).', ext);
end

T = fillmissing(T, 'linear', 2, 'EndValues', 'nearest');

% Sanity check: a face scene should be roughly room-to-body temperature
med = median(T(:));
if ~info.isRadiometric
    warning('read_thermal:notRadiometric', ...
        '%s is a picture, not temperature data: values are %s, use them for shape/landmark work only.', ...
        f, ternary(isempty(o.GrayRange), 'gray levels', 'approximate degC from GrayRange'));
elseif med < -40 || med > 100
    warning('read_thermal:range', ...
        'Median %.1f degC looks wrong - check Scale/Offset for this camera.', med);
end
end

function out = ternary(c, a, b)
if c, out = a; else, out = b; end
end
