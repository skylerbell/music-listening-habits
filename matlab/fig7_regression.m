function fig7_regression(D, O, S)
%FIG7_REGRESSION  (a) Ridge regression's prediction of r against the softmax rewritten as a regression, sum_c p_c rbar_c,
%   for 3,000 test plays by outcome. (b) The actual fraction heard on the test months against both regressors.
Sc = readtable(fullfile(D, 'reg_scatter.csv'));
Hh = readtable(fullfile(D, 'reg_hist.csv'));
meta = jsondecode(fileread(fullfile(D, 'meta.json')));  m = meta.reg;
f = newfig(6.5, 2.2);
tl = tiledlayout(f, 1, 7, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl, [1 3]);  hold(ax, 'on');
lim = [min([Sc.derived; Sc.ridge]) - 0.03, max([Sc.derived; Sc.ridge]) + 0.03];
plot(ax, lim, lim, '--k', 'LineWidth', 0.7, 'HandleVisibility', 'off');
hs = gobjects(1, 3);
for c = [3 1 2]
    k = Sc.y == c - 1;
    hs(c) = scatter(ax, Sc.derived(k), Sc.ridge(k), 4, S.clsL(c, :), 'filled', 'MarkerFaceAlpha', 0.45, ...
        'MarkerEdgeColor', 'none');
end
text(ax, lim(1) + 0.02, lim(2) - 0.03, sprintf('\\rho = %.3f', m.corr), 'FontSize', S.fsSmall, ...
    'Color', S.ink, 'VerticalAlignment', 'top', 'FontName', S.font);
xlim(ax, lim);  ylim(ax, lim);  axis(ax, 'square');
styleax(ax, S);
xlabel(ax, 'Softmax expected {\itr}');
ylabel(ax, 'Ridge prediction');
ttl(ax, '(a) Ridge vs. Rewritten Softmax', S);
leg(ax, hs, {'Early skip', 'Late skip', 'Finish'}, 'southeast', S);

ax = nexttile(tl, [1 4]);  hold(ax, 'on');
Y = 100 * [Hh.actual / sum(Hh.actual), Hh.ridge / sum(Hh.ridge), Hh.mlp / sum(Hh.mlp)];
b = bar(ax, Hh.center, Y, 0.9, 'EdgeColor', 'none');
b(1).FaceColor = S.ink;  b(2).FaceColor = S.hair;  b(3).FaceColor = S.rule;
xlim(ax, [0 1]);
styleax(ax, S);
ax.XTick = 0:0.1:1;
xlabel(ax, 'Fraction of song heard, {\itr}');  ylabel(ax, 'Test plays (%)');
ttl(ax, '(b) Distribution of {\itr}', S);
leg(ax, b, {'Actual', sprintf('Ridge (R^2 = %.2f)', m.r2_ridge), sprintf('MLP regressor (R^2 = %.2f)', m.r2_mlp)}, 'north', S);
exportpng(f, O, 'fig7_regression');
end
