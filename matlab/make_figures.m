%MAKE_FIGURES  Draw every report figure from figures/data/ (written by code/export_figdata.py) into figures/.
%   Run from anywhere:  run('<project folder>/matlab/make_figures.m')
%   Each figure is drawn at the size it is printed (6.5 in = the report's text width) and saved as a 300-dpi PNG.
%   Progress and any error go to matlab/make_figures.log.
here = fileparts(mfilename('fullpath'));
addpath(here);
D = fullfile(here, '..', 'figures', 'data');
O = fullfile(here, '..', 'figures');
S = figstyle();
set(groot, 'defaultAxesFontName', S.font, 'defaultTextFontName', S.font, 'defaultLegendFontName', S.font);
figs = {'fig1_window', 'fig2_timeline', 'fig3_labels', 'fig4_floor', 'fig5_makingof', 'fig6_beyond', ...
        'fig7_regression', 'fig8_onedim'};
fid = fopen(fullfile(here, 'make_figures.log'), 'w');
fprintf(fid, '%s  MATLAB %s\n', char(datetime('now')), version);
for k = 1:numel(figs)
    try
        feval(figs{k}, D, O, S);
        fprintf(fid, '%s OK\n', figs{k});
    catch err
        fprintf(fid, '%s ERROR\n%s\n', figs{k}, getReport(err, 'extended', 'hyperlinks', 'off'));
        close all force;
    end
end
fprintf(fid, 'done\n');
fclose(fid);
disp(fileread(fullfile(here, 'make_figures.log')));
