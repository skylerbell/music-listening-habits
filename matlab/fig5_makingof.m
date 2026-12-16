function fig5_makingof(D, O, S)
%FIG5_MAKINGOF  (a) My gradient descent on the class-weighted softmax loss. (b-d) Validation macro-F1 (mean +/- s.d.
%   over the four forward-chaining folds) as the softmax is penalized, the RBF SVM bends, and the MLP grows.
J = readtable(fullfile(D, 'gd_loss.csv'));
Cs = readtable(fullfile(D, 'cv_softmax.csv'));
Cr = readtable(fullfile(D, 'cv_rbf_svm.csv'));
Cm = readtable(fullfile(D, 'cv_mlp.csv'));
meta = jsondecode(fileread(fullfile(D, 'meta.json')));  mo = meta.making_of;
f = newfig(6.5, 4.0);
tl = tiledlayout(f, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

ax = nexttile(tl);  hold(ax, 'on');
plot(ax, [1 1e4], log(3) * [1 1], '-', 'Color', S.hair, 'LineWidth', 0.7);
plot(ax, J.step, J.J, '-', 'Color', S.neutral, 'LineWidth', 1.4);
text(ax, 1.2, log(3) + 0.012, 'Initial loss: ln 3', 'FontSize', S.fsSmall, 'Color', 'k', ...
    'VerticalAlignment', 'bottom', 'FontName', S.font);
text(ax, J.step(end), J.J(end) + 0.012, sprintf('Final: %.3f after %s iterations', J.J(end), commas(J.step(end))), ...
    'FontSize', S.fsSmall, 'Color', 'k', 'HorizontalAlignment', 'right', 'VerticalAlignment', 'bottom', ...
    'FontName', S.font);
ax.XScale = 'log';  xlim(ax, [1 3000]);  ylim(ax, [0.7 1.17]);
styleax(ax, S);
ax.XTick = [1 10 100 1000];  ax.XTickLabel = {'1', '10', '100', '1,000'};
xlabel(ax, 'Iteration');  ylabel(ax, 'Training loss {\itJ} (nats)');
ttl(ax, '(a) Gradient-Descent Convergence', S);

ax = nexttile(tl);
sweep(ax, S, Cs.lam, Cs.mean, Cs.std, [], [], mo.best.softmax.lam, [], NaN, '');
xlabel(ax, 'Penalty \lambda');
ttl(ax, '(b) Softmax Regression', S);

ax = nexttile(tl);
sweep(ax, S, Cr.gamma, Cr.mean, Cr.std, Cr.C, 'C', mo.best.rbf_svm.gamma, mo.best.rbf_svm.C, mo.ref, 'C');
xlabel(ax, 'Kernel coefficient \gamma');
ttl(ax, '(c) RBF SVM', S);

ax = nexttile(tl);
sweep(ax, S, Cm.width, Cm.mean, Cm.std, Cm.alpha, 'alpha', mo.best.mlp.width, mo.best.mlp.alpha, mo.ref, '\alpha');
xlabel(ax, 'Hidden units {\itm}');
ttl(ax, '(d) MLP', S);
exportpng(f, O, 'fig5_makingof');
end

function sweep(ax, S, xv, mu, sd, gv, ~, xbest, gbest, ref, gname)
% one line per value of the second setting; the chosen one dark with error bars, the rest light
hold(ax, 'on');
xs = unique(xv);  pos = @(v) find(abs(xs - v) < 1e-12, 1);
hs = gobjects(0);  labs = {};
if ~isempty(gv)
    for gval = unique(gv)'
        if abs(gval - gbest) < 1e-12, continue; end
        m = abs(gv - gval) < 1e-12;  [~, o] = sort(xv(m));  xx = arrayfun(pos, xv(m));  yy = mu(m);
        hl = plot(ax, xx(o), yy(o), '-o', 'Color', S.pale, 'MarkerFaceColor', S.pale, 'MarkerSize', 2.5, ...
            'LineWidth', 0.9);
    end
    hs(end + 1) = hl;  labs{end + 1} = sprintf('Other %s', gname);
    m = abs(gv - gbest) < 1e-12;
else
    m = true(size(xv));
end
[~, o] = sort(xv(m));  xx = arrayfun(pos, xv(m));  yy = mu(m);  ss = sd(m);
xx = xx(o);  yy = yy(o);  ss = ss(o);
he = errorbar(ax, xx, yy, ss, '-o', 'Color', S.neutral, 'MarkerFaceColor', S.neutral, 'MarkerSize', 3, ...
    'LineWidth', 1.2, 'CapSize', 3);
ib = pos(xbest);
plot(ax, ib, yy(xx == ib), 'o', 'MarkerSize', 8, 'Color', 'k', 'LineWidth', 1, 'HandleVisibility', 'off');
if ~isempty(gv)
    hs = [he hs];  labs = [{sprintf('%s = %g (chosen)', gname, gbest)} labs];
end
if ~isnan(ref)
    hr = plot(ax, [0.5 numel(xs) + 0.5], [ref ref], '-', 'Color', S.hair, 'LineWidth', 0.8);
    hs(end + 1) = hr;  labs{end + 1} = 'Best softmax';
end
xlim(ax, [0.5 numel(xs) + 0.5]);  ylim(ax, [0.58 0.65]);
styleax(ax, S);
ax.XTick = 1:numel(xs);  ax.XTickLabel = arrayfun(@(v) sprintf('%g', v), xs, 'UniformOutput', false);
ylabel(ax, 'Validation macro-F1');
if ~isempty(hs)
    leg(ax, hs, labs, 'southwest', S);
end
end
