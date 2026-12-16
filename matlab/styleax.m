function styleax(ax, S)
%STYLEAX  Standard MATLAB axes: box on, ticks in, default colors; one font size throughout.
ax.FontName = S.font;  ax.FontSize = S.fs;  ax.LineWidth = 0.5;
ax.LabelFontSizeMultiplier = 1;  ax.TitleFontSizeMultiplier = 1;
ax.Box = 'on';  ax.TickDir = 'in';  ax.Layer = 'top';
end
