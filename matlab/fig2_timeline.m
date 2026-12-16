function fig2_timeline(D, O, S)
%FIG2_TIMELINE  Plays per week in the modeling year, stacked by outcome; the test months shaded.
T = readtable(fullfile(D, 'timeline.csv'));
M = readtable(fullfile(D, 'timeline_months.csv'), 'TextType', 'string');
meta = jsondecode(fileread(fullfile(D, 'meta.json')));  mt = meta.timeline;
f = newfig(6.5, 2.1);
tl = tiledlayout(f, 1, 1, 'Padding', 'compact');  ax = nexttile(tl);  hold(ax, 'on');
Y = [T.early T.late T.finish];
top = max(sum(Y, 2)) * 1.35;
sw = mt.split_week;
patch(ax, [sw sw 52 52], [0 top top 0], S.shade, 'EdgeColor', 'none', 'HandleVisibility', 'off');
b = bar(ax, T.week + 0.5, Y, 0.8, 'stacked', 'EdgeColor', 'none');
for k = 1:3, b(k).FaceColor = S.cls(k, :); end
xline(ax, sw, '-k', 'LineWidth', 0.8, 'HandleVisibility', 'off');
xlim(ax, [0 52]);  ylim(ax, [0 top]);
styleax(ax, S);
ax.XTick = M.x;  ax.XTickLabel = cellstr(M.label);
ylabel(ax, 'Plays per week');
dash = char(8211);
text(ax, sw / 2 + 4, top * 0.95, sprintf('Training (%s plays, Oct 30 %s Aug 19)', commas(mt.n_train), dash), ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', 'FontSize', S.fs, 'FontName', S.font);
text(ax, (sw + 52) / 2, top * 0.95, {'Test', sprintf('(%s plays)', commas(mt.n_test))}, ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', 'FontSize', S.fs, 'FontName', S.font);
leg(ax, b, {'Early skip', 'Late skip', 'Finish'}, 'northwest', S);
exportpng(f, O, 'fig2_timeline');
end
