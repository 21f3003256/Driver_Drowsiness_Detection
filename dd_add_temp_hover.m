function dd_add_temp_hover(ax, T, unit, mask, maskName)
%DD_ADD_TEMP_HOVER  Live temperature readout on an image figure (add_temp_hover.m + a unit).
%   dd_add_temp_hover(gca, T)                       % temperature (degC) under the cursor
%   dd_add_temp_hover(gca, T, 'gray')               % other unit, for non-radiometric pictures
%   dd_add_temp_hover(gca, T, '', mask, 'Forehead') % + inside/outside mask and mask stats
%
%   The axes must show an image with the same pixel grid as T (size(T) = image size).
%   Move the mouse : x, y, T (pixel and 3x3 mean) on a second title line + label at the cursor
%   Left-click     : pin a point (value stays on the image, also printed in the Command Window)
%   Right-click    : remove all pinned points
%   The figure's existing title stays as the first title line.
%   While the toolbar zoom/pan tool is ON, MATLAB pauses the readout - switch it off to resume.

if nargin < 3 || isempty(unit), unit = [char(176) 'C']; end
if nargin < 4, mask = []; end
if nargin < 5 || isempty(maskName), maskName = 'ROI'; end
unit = char(unit);

[H, W] = size(T);
fig = ancestor(ax, 'figure');

baseTitle = ax.Title.String;
if iscell(baseTitle), baseTitle = baseTitle{1}; end
if isempty(baseTitle), baseTitle = ''; end
maskInfo = '';
if ~isempty(mask) && any(mask(:))
    tm = T(mask);
    maskInfo = sprintf('%s: mean %.2f, min %.2f, max %.2f %s', ...
                       maskName, mean(tm), min(tm), max(tm), unit);
end
setTitle('Move the cursor over the image');

hold(ax, 'on');
cursorMk  = plot(ax, NaN, NaN, '+', 'Color', 'c', 'MarkerSize', 14, 'LineWidth', 1.5, ...
                 'HitTest', 'off');
cursorTxt = text(ax, NaN, NaN, '', 'Color', 'w', 'BackgroundColor', 'k', ...
                 'FontSize', 10, 'FontWeight', 'bold', 'Margin', 2, ...
                 'Interpreter', 'none', 'Clipping', 'on', 'HitTest', 'off');
pins  = gobjects(0, 2);      % each row: [marker, label]
pinXY = zeros(0, 2);         % pinned pixel positions

fig.WindowButtonMotionFcn = @onMove;
fig.WindowButtonDownFcn   = @onClick;

    function setTitle(line2)
        lines = {baseTitle};
        if ~isempty(maskInfo), lines{end+1} = maskInfo; end
        lines{end+1} = line2;
        title(ax, lines, 'Interpreter', 'none');
    end

    function [x, y, ok] = pixelUnderCursor()
        cp = ax.CurrentPoint;
        x  = round(cp(1, 1));
        y  = round(cp(1, 2));
        ok = x >= 1 && x <= W && y >= 1 && y <= H;
    end

    function [v, v3, inMask] = tempAt(x, y)
        v  = T(y, x);
        v3 = mean(T(max(1, y-1):min(H, y+1), max(1, x-1):min(W, x+1)), 'all');
        inMask = ~isempty(mask) && mask(y, x);
    end

    function onMove(~, ~)
        if ~isgraphics(ax), return; end
        [x, y, ok] = pixelUnderCursor();
        if ~ok
            set(cursorMk, 'XData', NaN, 'YData', NaN);
            set(cursorTxt, 'String', '');
            return
        end
        [v, v3, inMask] = tempAt(x, y);
        set(cursorMk, 'XData', x, 'YData', y);
        if x > 0.75 * W, ha = 'right'; dx = -3; else, ha = 'left'; dx = 3; end
        if y < 0.10 * H, va = 'top';   dy = 3;  else, va = 'bottom'; dy = -3; end
        set(cursorTxt, 'Position', [x + dx, y + dy, 0], 'String', sprintf('%.2f %s', v, unit), ...
            'HorizontalAlignment', ha, 'VerticalAlignment', va);
        where = '';
        if ~isempty(mask)
            if inMask, where = ['   [inside ' maskName ']']; else, where = ['   [outside ' maskName ']']; end
        end
        setTitle(sprintf('x = %d, y = %d   T = %.2f %s   (3x3 mean %.2f %s)%s', ...
                 x, y, v, unit, v3, unit, where));
    end

    function onClick(~, ~)
        if ~isgraphics(ax), return; end
        switch fig.SelectionType
            case 'alt'                               % right-click: erase the nearest pin
                if isempty(pinXY), return; end
                cp = ax.CurrentPoint;
                [dmin, k] = min(hypot(pinXY(:,1) - cp(1,1), pinXY(:,2) - cp(1,2)));
                if dmin <= 0.03 * max(H, W)          % only if you clicked near a pin
                    delete(pins(k, isgraphics(pins(k,:))));
                    pins(k,:)  = [];
                    pinXY(k,:) = [];
                end
                return
            case 'extend'                            % Shift+click or middle-click: erase all
                delete(pins(isgraphics(pins)));
                pins  = gobjects(0, 2);
                pinXY = zeros(0, 2);
                return
        end
        [x, y, ok] = pixelUnderCursor();
        if ~ok, return; end
        [v, v3, inMask] = tempAt(x, y);
        hm = plot(ax, x, y, 'o', 'Color', 'g', 'MarkerSize', 6, 'LineWidth', 1.5, 'HitTest', 'off');
        ht = text(ax, x + 3, y, sprintf('%.2f', v), 'Color', 'g', 'FontWeight', 'bold', 'HitTest', 'off');
        pins(end+1, :)  = [hm ht];
        pinXY(end+1, :) = [x y];
        fprintf('x = %4d, y = %4d   T = %6.2f %s   3x3 mean = %6.2f %s   in %s: %d\n', ...
                x, y, v, unit, v3, unit, maskName, inMask);
    end
end
