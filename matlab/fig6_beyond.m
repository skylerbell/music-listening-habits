function fig6_beyond(D, O, S)
%FIG6_BEYOND  What the full model adds beyond the last outcome.
%   (a) Share of the uncertainty removed on the test months, by parts of the window on their own and added in order
%       (calibrated softmax; whiskers: 95% intervals over resampled test days).
%   (b) Class-weighted softmax weights on "the k-th previous play was a skip".
%   (c-e) Each classifier minus the "same as last song" baseline on the test months, with 95% intervals over resampled days.
I = readtable(fullfile(D, 'info.csv'), 'TextType', 'string');
Mw = readtable(fullfile(D, 'memory.csv'));
C = readtable(fullfile(D, 'calls.csv'), 'TextType', 'string');
f = newfig(6.5, 4.0);
tl = tiledlayout(f, 2, 6, 'TileSpacing', 'compact', 'Padding', 'compact');

% (a) shares of the uncertainty
ax = nexttile(tl, [1 4]);  hold(ax, 'on');
alone = I(I.block == "alone", :);  step = I(I.block == "step", :);
y0 = [1 2 3];  y1 = [5.2 6.2 7.2];
names0 = {'Last outcome', 'Clock', 'History with song'};
names1 = {'Last outcome', '+ Last ten and moment', '+ History with song'};
h = 0.62;
for k = 1:3
    hbar(ax, 0, alone.share(k), y0(k), h, S.neutral);
    whisk(ax, alone.lo(k), alone.hi(k), y0(k), S);
    text(ax, max(alone.share(k), alone.hi(k)) + 0.6, y0(k), sprintf('%.1f%%', alone.share(k)), ...
        'VerticalAlignment', 'middle', 'FontSize', S.fsSmall, 'Color', S.ink, 'FontName', S.font);
end
start = 0;
for k = 1:3
    hbar(ax, start, start + step.share(k), y1(k), h, S.neutral);
    if k > 1
        plot(ax, [start start], [y1(k - 1) - h / 2, y1(k) + h / 2], ':', 'Color', S.hair, 'LineWidth', 0.7);
    end
    whisk(ax, start + step.lo(k), start + step.hi(k), y1(k), S);
    lab = sprintf('%.1f%%', step.share(k));
    if k > 1, lab = ['+' lab]; end
    text(ax, start + max(step.share(k), step.hi(k)) + 0.6, y1(k), lab, 'VerticalAlignment', 'middle', ...
        'FontSize', S.fsSmall, 'Color', S.ink, 'FontName', S.font);
    start = start + step.share(k);
end
text(ax, start + 1.2, y1(3) + 0.85, sprintf('Unexplained: %s%.0f%%', char(8776), ...
    100 - start), 'FontSize', S.fsSmall, 'Color', 'k', 'HorizontalAlignment', 'right', ...
    'VerticalAlignment', 'middle', 'FontName', S.font);
xlim(ax, [-0.6 36]);  ylim(ax, [-0.2 8.6]);  ax.YDir = 'reverse';
styleax(ax, S);
ax.YTick = [y0 y1];  ax.YTickLabel = [names0 names1];
ax.XTick = 0:10:30;
xlabel(ax, 'Uncertainty removed (%)');
text(ax, 0.4, 0.05, 'Individual', 'FontWeight', 'bold', 'FontSize', S.fsSmall, 'Color', S.ink, ...
    'VerticalAlignment', 'middle', 'FontName', S.font);
text(ax, 0.4, 4.25, 'Cumulative', 'FontWeight', 'bold', 'FontSize', S.fsSmall, 'Color', S.ink, ...
    'VerticalAlignment', 'middle', 'FontName', S.font);
ttl(ax, '(a) Uncertainty Removed by Input Group', S);

% (b) skip memory
ax = nexttile(tl, [1 2]);  hold(ax, 'on');
yline(ax, 0, ':k');
W = [Mw.early Mw.late Mw.finish];
hl = gobjects(1, 3);
for c = 1:3
    hl(c) = plot(ax, Mw.lag, W(:, c), '-o', 'Color', S.clsL(c, :), 'MarkerFaceColor', S.clsL(c, :), ...
        'MarkerEdgeColor', [1 1 1], 'MarkerSize', 3.5, 'LineWidth', 1.3);
end
xlim(ax, [0.5 10.5]);  ylim(ax, [-0.3 0.35]);
styleax(ax, S);
ax.XTick = 1:10;  ax.XTickLabelRotation = 0;  ax.XAxis.FontSize = 6.5;
xlabel(ax, 'Lag {\itk} (songs)', 'FontSize', S.fs);  ylabel(ax, 'Softmax weight');
ttl(ax, '(b) Skip-Memory Weights', S);
leg(ax, hl, {'Early skip', 'Late skip', 'Finish'}, 'northeast', S);

% (c-e) differences from the "same as last song" baseline
keys = {'d_macro', 'd_late', 'd_acc'};
xl = {'Difference', 'Difference', 'Difference (% points)'};
tt = {'(c) Macro-F1 vs. Baseline', '(d) Late-Skip F1 vs. Baseline', '(e) Accuracy vs. Baseline'};
nm = cellstr(C.model);  n = numel(nm);
for j = 1:n, nm{j}(1) = upper(nm{j}(1)); end   % 'softmax' -> 'Softmax', 'linear SVM' -> 'Linear SVM'
for p = 1:3
    ax = nexttile(tl, [1 2]);  hold(ax, 'on');
    v = C.(keys{p});  lo = C.([keys{p} '_lo']);  hi = C.([keys{p} '_hi']);
    xline(ax, 0, ':k');
    for j = 1:n
        plot(ax, [lo(j) hi(j)], [j j], '-', 'Color', S.neutral, 'LineWidth', 1.1);
        sig = lo(j) > 0 || hi(j) < 0;
        if sig, fc = S.neutral; else, fc = [1 1 1]; end
        plot(ax, v(j), j, 'o', 'MarkerSize', 4.5, 'MarkerFaceColor', fc, 'MarkerEdgeColor', S.neutral, ...
            'LineWidth', 1.1);
    end
    ylim(ax, [0.4 n + 0.6]);  ax.YDir = 'reverse';
    span = max(abs([lo; hi])) * 1.15;  xlim(ax, [-span span]);
    styleax(ax, S);
    ax.YTick = 1:n;
    if p == 1, ax.YTickLabel = nm; else, ax.YTickLabel = {}; end
    xlabel(ax, xl{p});
    ttl(ax, tt{p}, S);
end
exportpng(f, O, 'fig6_beyond');
end

function hbar(ax, x0, x1, y, h, c)
patch(ax, [x0 x1 x1 x0], [y - h / 2, y - h / 2, y + h / 2, y + h / 2], c, 'EdgeColor', 'none');
end

function whisk(ax, lo, hi, y, S)
plot(ax, [lo hi], [y y], '-', 'Color', S.ink, 'LineWidth', 0.8);
plot(ax, [lo lo], y + [-0.13 0.13], '-', 'Color', S.ink, 'LineWidth', 0.8);
plot(ax, [hi hi], y + [-0.13 0.13], '-', 'Color', S.ink, 'LineWidth', 0.8);
end
