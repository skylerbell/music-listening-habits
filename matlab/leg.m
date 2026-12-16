function lg = leg(ax, h, labels, loc, S)
%LEG  Standard boxed MATLAB legend.
lg = legend(ax, h, labels, 'Location', loc, 'FontSize', S.fs - 1, 'Box', 'on');
end
