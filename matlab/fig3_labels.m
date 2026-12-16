function fig3_labels(D, O, S)
%FIG3_LABELS  (a) Fraction heard for every play, by outcome (log scale). (b) EM fit to the training skips, and tau.
Lt = readtable(fullfile(D, 'labels_late.csv'));
Hs = readtable(fullfile(D, 'labels_em_hist.csv'));
meta = jsondecode(fileread(fullfile(D, 'meta.json')));  m = meta.labels;
f = newfig(6.5, 2.5);
tl = tiledlayout(f, 1, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl);  hold(ax, 'on');
h1 = bar_patch(ax, 0, m.tau, m.n_early, 1, S.early);
for k = 1:height(Lt)
    h2 = bar_patch(ax, Lt.left(k), Lt.right(k), max(Lt.count(k), 1), 1, S.late);
    h2.EdgeColor = [1 1 1];  h2.LineWidth = 0.3;
end
h3 = bar_patch(ax, 1.005, 1.03, m.n_finish, 1, S.finish);
ax.YScale = 'log';  xlim(ax, [0 1.04]);  ylim(ax, [5 6e4]);
styleax(ax, S);
ax.YTick = [10 100 1000 10000];  ax.YTickLabel = {'10', '100', '1,000', '10,000'};
xlabel(ax, 'Fraction of song heard, {\itr}');  ylabel(ax, 'Plays');
ttl(ax, '(a) Outcome Distribution', S);
sh = round(100 * [m.n_early m.n_late m.n_finish] / m.n);
leg(ax, [h1 h2 h3], {sprintf('Early skip (%d%%)', sh(1)), sprintf('Late skip (%d%%)', sh(2)), ...
    sprintf('Finish (%d%%)', sh(3))}, 'north', S);

ax = nexttile(tl);  hold(ax, 'on');
for k = 1:height(Hs)
    if Hs.density(k) > 0, bar_patch(ax, Hs.left(k), Hs.right(k), Hs.density(k), 1e-3, S.rule); end
end
x = linspace(5e-4, 0.3, 3000);
g = @(mu, v) exp(-(x - mu) .^ 2 / (2 * v)) / sqrt(2 * pi * v);
c1 = m.pi(1) * g(m.mu(1), m.var(1));  c2 = m.pi(2) * g(m.mu(2), m.var(2));
p1 = plot(ax, x, c1, '-', 'Color', S.earlyL, 'LineWidth', 1.5);
p2 = plot(ax, x, c2, '-', 'Color', S.lateL, 'LineWidth', 1.5);
p3 = plot(ax, x, c1 + c2, '--k', 'LineWidth', 0.8);
xline(ax, m.tau, '-k', 'LineWidth', 0.8);
text(ax, m.tau + 0.006, 100, sprintf('\\tau = %.4f', m.tau), 'FontSize', S.fs, 'FontName', S.font, ...
    'VerticalAlignment', 'top');
ax.YScale = 'log';  xlim(ax, [0 0.3]);  ylim(ax, [0.05 200]);
styleax(ax, S);
ax.YTick = [0.1 1 10 100];  ax.YTickLabel = {'0.1', '1', '10', '100'};
xlabel(ax, 'Fraction heard before skipping, {\itr}');  ylabel(ax, 'Density');
ttl(ax, '(b) EM Fit to Training Skips', S);
leg(ax, [p1 p2 p3], {'Early component', 'Late component', 'Mixture'}, 'northeast', S);
exportpng(f, O, 'fig3_labels');
end

function h = bar_patch(ax, x0, x1, y, base, c)
h = patch(ax, [x0 x1 x1 x0], [base base y y], c, 'EdgeColor', 'none');
end
