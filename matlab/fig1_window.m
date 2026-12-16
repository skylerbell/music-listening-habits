function fig1_window(~, O, S)
%FIG1_WINDOW  The window at song i (a diagram; the outcomes drawn are an illustration, not data).
W = 6.5;  H = 1.62;
f = newfig(W, H);
ax = axes(f, 'Units', 'normalized', 'Position', [0 0 1 1]);
hold(ax, 'on');  axis(ax, [0 W 0 H]);  ax.DataAspectRatio = [1 1 1];  axis(ax, 'off');
yd = 1.06;                                   % the line the plays sit on
old = [3 1 3 3 2 3 1];                       % earlier plays: 1 early skip, 2 late skip, 3 finish
pat = [3 3 1 1 1 2 3 3 1 1];                 % outcomes of songs i-10 ... i-1
xo = 0.32 + 0.25 * (0:6);
xm = 2.30 + 0.265 * (0:9);
xi = 5.20;
xf = 5.72 + 0.26 * (0:2);

plot(ax, [0.14 xi], [yd yd], '-', 'Color', S.hair, 'LineWidth', 0.9);
plot(ax, [xi xf(end) + 0.2], [yd yd], ':', 'Color', S.hair, 'LineWidth', 0.9);
text(ax, 0.06, yd, '...', 'Color', S.muted, 'FontSize', 8, 'HorizontalAlignment', 'center', ...
    'VerticalAlignment', 'middle', 'FontName', S.font);
for k = 1:numel(xo)
    circ(ax, xo(k), yd, 0.13, 0.5 * S.cls(old(k), :) + 0.5, 'none', 0.5, '-');
end
for k = 1:numel(xm)
    circ(ax, xm(k), yd, 0.18, S.cls(pat(k), :), [1 1 1], 0.6, '-');
end
circ(ax, xi, yd, 0.26, [1 1 1], S.ink, 1.4, '-');
for k = 1:numel(xf)
    circ(ax, xf(k), yd, 0.15, [1 1 1], S.hair, 0.8, ':');
end

% the step that makes the model autoregressive: song i's outcome becomes the newest of the last ten
t = linspace(0, 1, 60);
xa = xi - 0.03 + (xm(end) + 0.03 - xi + 0.03) * t;
ya = yd + 0.16 + 0.30 * sin(pi * t);
plot(ax, xa, ya, '-', 'Color', S.muted, 'LineWidth', 0.8);
d = [xa(end) - xa(end - 3), ya(end) - ya(end - 3)];  d = d / norm(d);  n = [-d(2) d(1)];
tip = [xa(end) ya(end)];  L = 0.07;  Wd = 0.035;
patch(ax, [tip(1), tip(1) - L * d(1) + Wd * n(1), tip(1) - L * d(1) - Wd * n(1)], ...
    [tip(2), tip(2) - L * d(2) + Wd * n(2), tip(2) - L * d(2) - Wd * n(2)], S.muted, 'EdgeColor', 'none');
text(ax, xm(end) - 0.12, yd + 0.44, 'When song {\iti} ends, its outcome becomes the newest of the last ten', ...
    'HorizontalAlignment', 'right', 'VerticalAlignment', 'middle', 'FontSize', S.fsSmall, 'Color', 'k', ...
    'FontName', S.font);

% brackets, names, input counts and contents
G = {xo(1) - 0.12, xo(end) + 0.12, 'Earlier plays', '6 inputs', ...
        {'Plays of this song and artist,', 'its past {\itr}, first plays, liked'};
     xm(1) - 0.14, xm(end) + 0.14, 'Last ten outcomes', '11 inputs', ...
        {'Skipped or not, one input each,', 'and whether the last was a late skip'};
     xi - 0.20, xi + 0.20, 'Song {\iti}', '9 inputs', {'Hour, weekday, shuffle,', 'how it began'}};
yb = 0.84;
for g = 1:3
    x0 = G{g, 1};  x1 = G{g, 2};  xc = (x0 + x1) / 2;
    plot(ax, [x0 x0 x1 x1], [yb + 0.06, yb, yb, yb + 0.06], '-', 'Color', S.muted, 'LineWidth', 0.7);
    text(ax, xc, yb - 0.05, G{g, 3}, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
        'FontSize', S.fs, 'Color', S.ink, 'FontName', S.font);
    text(ax, xc, yb - 0.23, G{g, 4}, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
        'FontSize', S.fs, 'FontWeight', 'bold', 'Color', S.ink, 'FontName', S.font);
    text(ax, xc, yb - 0.41, G{g, 5}, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
        'FontSize', S.fsSmall, 'Color', 'k', 'FontName', S.font);
end
text(ax, mean(xf), yb - 0.05, 'Future', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
    'FontSize', S.fs, 'Color', 'k', 'FontName', S.font);
text(ax, mean(xf), yb - 0.23, 'Never seen', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
    'FontSize', S.fsSmall, 'Color', 'k', 'FontName', S.font);
for xp = [2.22, 4.42]
    text(ax, xp, yb - 0.23, '+', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'top', ...
        'FontSize', S.fs, 'FontWeight', 'bold', 'Color', S.ink, 'FontName', S.font);
end
exportpng(f, O, 'fig1_window');
end

function circ(ax, x, y, d, fc, ec, lw, ls)
rectangle(ax, 'Position', [x - d / 2, y - d / 2, d, d], 'Curvature', [1 1], 'FaceColor', fc, ...
    'EdgeColor', ec, 'LineWidth', lw, 'LineStyle', ls);
end
