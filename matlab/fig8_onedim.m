function fig8_onedim(D, O, S)
%FIG8_ONEDIM  One dimension.
%   (a) The calibrated softmax's state for 3,000 test plays, (p early, p late, p finish), in the probability triangle,
%       shaded by distance from the one-score curve (darker = closer); the curve is every state one score can reach.
%   (b) PC1 of the 26 standardized inputs (found with no outcomes) against the one score, 1,800 training plays.
%   (c) What PC1 and PC2 are made of: the loading of each input, grouped by part of the window.
St = readtable(fullfile(D, 'ternary_states.csv'));
Cv = readtable(fullfile(D, 'ternary_curve.csv'));
Pc = readtable(fullfile(D, 'pca_scatter.csv'));
Ld = readtable(fullfile(D, 'pca_loadings.csv'), 'TextType', 'string');
meta = jsondecode(fileread(fullfile(D, 'meta.json')));  m = meta.one_dim;
f = newfig(6.5, 4.8);
tl = tiledlayout(f, 5, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) the triangle: corners early (0,0), late (1/2, sqrt(3)/2), finish (1,0)
ax = nexttile(tl, [3 1]);  hold(ax, 'on');
CORN = [0 0; 0.5 sqrt(3) / 2; 1 0];
xy = @(P) P * CORN;
E = eye(3);
for t = 0.2:0.2:0.8
    for k = 1:3
        o = setdiff(1:3, k);
        p1 = xy(t * E(k, :) + (1 - t) * E(o(1), :));  p2 = xy(t * E(k, :) + (1 - t) * E(o(2), :));
        plot(ax, [p1(1) p2(1)], [p1(2) p2(2)], '-', 'Color', S.rule, 'LineWidth', 0.5);
    end
    q = xy(t * E(1, :) + (1 - t) * E(3, :));
    text(ax, q(1), q(2) - 0.035, sprintf('%.1f', t), 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
        'FontSize', 6.5, 'Color', 'k', 'FontName', S.font);
    q = xy(t * E(2, :) + (1 - t) * E(1, :));
    text(ax, q(1) - 0.03, q(2), sprintf('%.1f', t), 'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle', ...
        'FontSize', 6.5, 'Color', 'k', 'FontName', S.font);
    q = xy(t * E(3, :) + (1 - t) * E(2, :));
    text(ax, q(1) + 0.03, q(2), sprintf('%.1f', t), 'HorizontalAlignment', 'left', 'VerticalAlignment', 'middle', ...
        'FontSize', 6.5, 'Color', 'k', 'FontName', S.font);
end
plot(ax, CORN([1 2 3 1], 1), CORN([1 2 3 1], 2), '-', 'Color', S.ink, 'LineWidth', 0.8);
% which probability each edge's ticks read (bottom: early skip, left: late skip, right: finish)
text(ax, 0.5, -0.1, '{\itP}(early skip)', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
    'FontSize', S.fsSmall, 'Color', 'k', 'FontName', S.font);
mL = [0.25 sqrt(3) / 4] + 0.17 * [-sqrt(3) / 2 0.5];
text(ax, mL(1), mL(2), '{\itP}(late skip)', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
    'Rotation', 60, 'FontSize', S.fsSmall, 'Color', 'k', 'FontName', S.font);
mR = [0.75 sqrt(3) / 4] + 0.17 * [sqrt(3) / 2 0.5];
text(ax, mR(1), mR(2), '{\itP}(finish)', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', ...
    'Rotation', -60, 'FontSize', S.fsSmall, 'Color', 'k', 'FontName', S.font);
q = xy([St.p_early St.p_late St.p_finish]);
[~, o] = sort(St.dist, 'descend');                     % far first, so the near ones sit on top
cmap = interp1([0 0.5 1], [S.ink; S.muted; S.rule], linspace(0, 1, 256));
scatter(ax, q(o, 1), q(o, 2), 5, St.dist(o), 'filled', 'MarkerFaceAlpha', 0.7, 'MarkerEdgeColor', 'none');
colormap(ax, cmap);  clim(ax, [0 0.12]);
c = xy([Cv.p_early Cv.p_late Cv.p_finish]);
plot(ax, c(:, 1), c(:, 2), '-', 'Color', [1 1 1], 'LineWidth', 3.4);
plot(ax, c(:, 1), c(:, 2), '-', 'Color', S.late, 'LineWidth', 2);
[~, j] = max(c(:, 2));
text(ax, c(j, 1), c(j, 2) + 0.04, 'One-score curve', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
    'FontSize', S.fs, 'Color', 'k', 'FontName', S.font, 'BackgroundColor', [1 1 1], ...
    'Margin', 0.5);
off = [0 -0.1; 0 0.07; 0 -0.1];
va = {'top', 'bottom', 'top'};
for k = 1:3
    plot(ax, CORN(k, 1), CORN(k, 2), 'o', 'MarkerSize', 6, 'MarkerFaceColor', S.cls(k, :), 'MarkerEdgeColor', [1 1 1]);
    text(ax, CORN(k, 1) + off(k, 1), CORN(k, 2) + off(k, 2), S.names{k}, 'HorizontalAlignment', 'center', ...
        'VerticalAlignment', va{k}, 'FontSize', S.fs, 'Color', 'k', 'FontName', S.font);
end
axis(ax, 'equal');  xlim(ax, [-0.12 1.12]);  ylim(ax, [-0.2 1.02]);  axis(ax, 'off');
ttl(ax, '(a) Test-Month States', S);
ax.Title.Visible = 'on';

% (b) PCA, no outcomes used, against the one score
ax = nexttile(tl, [3 1]);  hold(ax, 'on');
hs = gobjects(1, 3);
for cl = [3 2 1]
    k = Pc.y == cl - 1;
    hs(cl) = scatter(ax, Pc.pc1(k), Pc.score(k), 5, S.clsL(cl, :), 'filled', 'MarkerFaceAlpha', 0.5, ...
        'MarkerEdgeColor', 'none');
end
xlim(ax, [-4.5 4]);  ylim(ax, [-3 2.5]);
styleax(ax, S);
xlabel(ax, 'PC1 (no outcomes used)');  ylabel(ax, 'One score {\itz}');
text(ax, 0.04, 0.96, sprintf('|\\rho| = %.2f', m.corr_pc1_score), 'Units', 'normalized', ...
    'VerticalAlignment', 'top', 'FontSize', S.fsSmall, 'Color', S.ink, 'FontName', S.font);
ttl(ax, '(b) PC1 vs. One Score', S);
leg(ax, hs, {'Early skip', 'Late skip', 'Finish'}, 'southeast', S);

% (c) loadings, grouped by part of the window
ax = nexttile(tl, [2 2]);  hold(ax, 'on');
n = height(Ld);  x = 1:n;
b = bar(ax, x, [Ld.pc1 Ld.pc2], 0.85, 'EdgeColor', 'none');
b(1).FaceColor = S.neutral;  b(2).FaceColor = S.pale;
plot(ax, [0.4 n + 0.6], [0 0], '-', 'Color', S.hair, 'LineWidth', 0.6);
parts = unique(Ld.part, 'stable');
yl = [-0.65 0.75];
for p = 1:numel(parts)
    idx = find(Ld.part == parts(p));
    if p > 1
        plot(ax, (idx(1) - 0.5) * [1 1], yl, ':', 'Color', S.hair, 'LineWidth', 0.7);
    end
    pn = char(parts(p));  pn(1) = upper(pn(1));
    text(ax, mean(idx), yl(2) - 0.03, pn, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
        'FontSize', S.fsSmall, 'Color', 'k', 'FontName', S.font);
end
xlim(ax, [0.4 n + 0.6]);  ylim(ax, yl);
styleax(ax, S);
labs = cellstr(Ld.label);  labs = cellfun(@(t) [upper(t(1)) t(2:end)], labs, 'UniformOutput', false);
ax.XTick = x;  ax.XTickLabel = labs;  ax.XTickLabelRotation = 50;  ax.FontSize = 6.5;
ax.XAxis.FontSize = 6.5;  ax.YAxis.FontSize = S.fs;
ylabel(ax, 'Loading', 'FontSize', S.fs);
ttl(ax, '(c) PCA Loadings', S);
lg = leg(ax, b, {sprintf('PC1 (%.0f%% of variance)', 100 * m.var_ratio(1)), sprintf('PC2 (%.0f%% of variance)', 100 * m.var_ratio(2))}, 'south', S);
lg.Orientation = 'horizontal';
exportpng(f, O, 'fig8_onedim');
end
