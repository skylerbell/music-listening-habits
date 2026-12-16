function exportpng(f, O, name)
%EXPORTPNG  Save the figure as a 300-dpi PNG cropped to its content, then close it.
exportgraphics(f, fullfile(O, [name '.png']), 'Resolution', 300, 'BackgroundColor', 'white');
close(f);
end
