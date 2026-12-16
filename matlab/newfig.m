function f = newfig(w, h)
%NEWFIG  An invisible white figure w x h inches, drawn at the size it is printed.
f = figure('Visible', 'off', 'Color', 'w', 'Units', 'inches', 'Position', [0.5 0.5 w h], ...
    'PaperPositionMode', 'auto', 'InvertHardcopy', 'off');
end
