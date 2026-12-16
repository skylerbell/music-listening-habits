function fig4_floor(D, O, S)
%FIG4_FLOOR  Distribution of the next outcome after each outcome (training months), against all plays.
%   Outlined: the Bayes rule's call, the next outcome with the largest lift P(k | j) / pi_k.
T = readtable(fullfile(D, 'floor.csv'), 'TextType', 'string');
P = 100 * [T.early T.late T.finish];
f = newfig(5.2, 2.1);
tl = tiledlayout(f, 1, 1, 'Padding', 'compact');  ax = nexttile(tl);  hold(ax, 'on');
b = barh(ax, 1:4, P, 0.6, 'stacked', 'EdgeColor', 'w', 'LineWidth', 0.8);
for k = 1:3, b(k).FaceColor = S.cls(k, :); end
txt = {[0 0 0], [0 0 0], [1 1 1]};
for r = 1:4
    left = 0;
    for k = 1:3
        w = P(r, k);
        if w >= 5
            text(ax, left + w / 2, r, sprintf('%.0f%%', w), 'HorizontalAlignment', 'center', ...
                'FontSize', S.fs - 1, 'Color', txt{k}, 'FontName', S.font);
        end
        if T.rule(r) == k - 1
            rectangle(ax, 'Position', [left, r - 0.3, w, 0.6], 'EdgeColor', 'k', 'LineWidth', 1.2);
        end
        left = left + w;
    end
end
xlim(ax, [0 100]);  ylim(ax, [0.4 4.6]);  ax.YDir = 'reverse';
styleax(ax, S);
labels = cellstr(T.row);  labels{1} = 'All training plays';
labels = regexprep(labels, '^after', 'After');
ax.YTick = 1:4;  ax.YTickLabel = labels;  ax.XTick = 0:20:100;
xlabel(ax, 'Share of next plays (%)');
lg = leg(ax, b, {'Early skip', 'Late skip', 'Finish'}, 'northoutside', S);
lg.Orientation = 'horizontal';  lg.Title.String = 'Next play';  lg.Title.FontWeight = 'normal';
exportpng(f, O, 'fig4_floor');
end
