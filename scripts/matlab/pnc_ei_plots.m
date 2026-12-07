function pnc_ei_plots(mat_file, out_dir)
% pnc_ei_plots(mat_file, out_dir)
%
% PNC E/I figures in MATLAB, as the original pFIC figures (CBIG stable_projects/fMRI_dynamics/
% Zhang2024_pFIC/util/plot/CBIG_pFIC_plot_figure_4.m and _5.m) and the original DELSSOME maps:
%
%   age_scatter.{png,svg}        mean cortical E/I vs group-average age, fitlm line and 95% CI
%                                (figure 4B style), one panel per arm
%   cognition_boxplot.{png,svg}  high vs low overall accuracy, paired lines (figure 5C style)
%   regional_agreement.{png,svg} regional age slope and Cohen's d, each arm vs the reference arm
%   network_boxplot_age_slope.{png,svg}, network_boxplot_cognition_d.{png,svg}   regional values
%                                by Yeo 7 network (figures 4D, 5E), one panel per arm
%   age_slope_<arm>.png          regional age slope of E/I (figure 4C), silver grey = FDR q >= 0.05
%   cognition_d_<arm>.png        regional Cohen's d, low - high (figure 5D), silver grey = FDR q >= 0.05
%   mean_ei_<arm>.png            regional E/I, mean of the 29 age groups
%   cognition_d_own_<arm>.png    Cohen's d with the analytic arms on their own Q1-Q3 scale
%   <map>_maps.png               each map's arms in a 2 x 2 grid (pnc_grid_images.m), arm order as
%                                the box plots
%
% Colour maps as pFIC: 'cool'; for the age slope cyan = steeper decline, for Cohen's d the map is
% flipped so that cyan = larger effect, for E/I cyan = lower. One colour scale per map type,
% shared by the arms (fixed, or [min max] over the arms), except cognition_d_own. Map
% definitions: pnc_ei_map_specs.m (shared with the freeview maps of render_freeview_maps.sh).
%
% mat_file is written by scripts/pnc_ei_figures.py (statistics from scripts/pnc_ei_report.py:
% the original analysis_PNC.py's): age (29 x 1), arms and labels (cells), reference, and one
% struct per arm with ei_age, ei_high, ei_low, mean_ei, slope, q_age, r_age, p_age, sig_age, d,
% q_cog, t_cog, p_cog, sig_cog, low_higher, n_cog.

S = load(mat_file);
arms = cellstr(S.arms);
labels = cellstr(S.labels);
ref = strtrim(char(S.reference));
n = numel(arms);
if ~exist(out_dir, 'dir')
    mkdir(out_dir);
end
grey = [105 105 105] / 255;

%% age: mean E/I vs age (figure 4B style)
f = figure('Visible', 'off', 'Position', [100 100 480 * n 520], 'Color', 'w', ...
           'DefaultAxesFontSize', 19, 'DefaultAxesTickDir', 'out', 'DefaultAxesLineWidth', 2);
t = tiledlayout(f, 1, n, 'TileSpacing', 'loose', 'Padding', 'loose');
axs = gobjects(n, 1);
lo_hi = [inf -inf];
for k = 1:n
    A = S.(arms{k});
    ok = all(isfinite(A.ei_age), 2);
    x = S.age(ok);
    y = mean(A.ei_age(ok, :), 2);
    lo_hi = [min(lo_hi(1), min(y)), max(lo_hi(2), max(y))];
    axs(k) = nexttile(t);
    hold on
    mdl = fitlm(x, y, 'linear');
    xs = linspace(min(x), max(x), 100)';
    [yp, ci] = predict(mdl, xs);
    patch([xs; flipud(xs)], [ci(:, 1); flipud(ci(:, 2))], 'r', 'FaceColor', [1 0.8 0.8], ...
          'EdgeColor', 'none', 'FaceAlpha', 0.5);
    plot(xs, yp, 'r-', 'LineWidth', 2);
    plot(x, y, '.', 'Color', grey, 'MarkerSize', 22);
    hold off
    xlim([floor(min(x)) - 0.5, ceil(max(x)) + 0.5]);
    % axes first: setting the axes FontSize afterwards would rescale the labels
    set(axs(k), 'TickDir', 'out', 'LineWidth', 2, 'FontSize', 19, 'Box', 'off');
    title({labels{k}, sprintf('r = %.2f, p = %s, %d/68 regions', A.r_age, fmt_p(A.p_age), A.sig_age)}, ...
          'FontWeight', 'normal', 'FontSize', 18, 'Interpreter', 'none');
    xlabel('group-average age (years)', 'FontSize', 20);
end
linkaxes(axs, 'y');
ylim(axs(1), lo_hi + [-0.08 0.08] * diff(lo_hi));
left_ylabel(axs(1), 'mean cortical E/I ratio', 21, -0.17);
save_fig(f, fullfile(out_dir, 'age_scatter'));

%% cognition: high vs low (figure 5C style)
f = figure('Visible', 'off', 'Position', [100 100 480 * n 620], 'Color', 'w', ...
           'DefaultAxesFontSize', 19, 'DefaultAxesTickDir', 'out', 'DefaultAxesLineWidth', 2);
t = tiledlayout(f, 1, n, 'TileSpacing', 'loose', 'Padding', 'loose');
t.OuterPosition = [0 0 1 0.9];   % room for the three-line titles (boxplot axes ignore them)
lo_hi = [inf -inf];
axs = gobjects(n, 1);
for k = 1:n
    A = S.(arms{k});
    ok = all(isfinite(A.ei_high), 2) & all(isfinite(A.ei_low), 2);
    E = [mean(A.ei_high(ok, :), 2), mean(A.ei_low(ok, :), 2)];
    axs(k) = nexttile(t);
    boxplot(E, 'Colors', 'k', 'Labels', {'high-performance', 'low-performance'});
    hold on
    lo_hi = [min(lo_hi(1), min(E(:))), max(lo_hi(2), max(E(:)))];
    set(findobj(axs(k), 'LineStyle', '--'), 'LineStyle', '-');
    set(findobj(axs(k), 'tag', 'Outliers'), 'MarkerEdgeColor', 'black', 'MarkerSize', 7, 'Marker', '+');
    set(findobj(axs(k), 'type', 'line'), 'linew', 2);
    for i = 1:size(E, 1)
        plot([1 2], E(i, :), 'o-', 'color', grey, 'LineWidth', 1.5, 'MarkerEdgeColor', 'r', 'MarkerSize', 7);
    end
    hold off
    % axes first: setting the axes FontSize afterwards would rescale the labels
    set(axs(k), 'TickDir', 'out', 'LineWidth', 2, 'FontSize', 19, 'Box', 'off');
    title({labels{k}, sprintf('paired t = %.2f, p = %s', A.t_cog, fmt_p(A.p_cog)), ...
           sprintf('low > high in %d/%d pairs', A.low_higher, A.n_cog)}, ...
          'FontWeight', 'normal', 'FontSize', 18, 'Interpreter', 'none');
    xlim([0.5 2.5]);
end
linkaxes(axs, 'y');
ylim(axs(1), lo_hi + [-0.08 0.08] * diff(lo_hi));
left_ylabel(axs(1), 'mean cortical E/I ratio', 21, -0.19);
save_fig(f, fullfile(out_dir, 'cognition_boxplot'));

%% regional agreement with the reference arm
others = arms(~strcmp(arms, ref));
if any(strcmp(arms, ref)) && ~isempty(others)
    R = S.(ref);
    m = numel(others);
    f = figure('Visible', 'off', 'Position', [100 100 480 * m 960], 'Color', 'w');
    t = tiledlayout(f, 2, m, 'TileSpacing', 'loose', 'Padding', 'loose');
    t.OuterPosition = [0.04 0 0.96 1];   % room for the left column's moved y labels
    fields = {'slope', 'regional age slope of E/I (per year)'; 'd', 'regional Cohen''s d (low - high)'};
    for row = 1:2
        allv = R.(fields{row, 1})(:);
        for k = 1:m
            allv = [allv; S.(others{k}).(fields{row, 1})(:)]; %#ok<AGROW>
        end
        lim = [min(allv), max(allv)] + [-1 1] * 0.06 * range(allv);
        for k = 1:m
            ax = nexttile(t);
            x = R.(fields{row, 1})(:);
            y = S.(others{k}).(fields{row, 1})(:);
            hold on
            plot(lim, lim, '--', 'Color', [0.6 0.6 0.6], 'LineWidth', 1);
            plot(x, y, '.', 'Color', grey, 'MarkerSize', 20);
            hold off
            axis(ax, [lim lim]);
            axis square
            c = corrcoef(x, y);
            % axes first: setting the axes FontSize afterwards would rescale the labels
            set(ax, 'TickDir', 'out', 'LineWidth', 1.5, 'FontSize', 16, 'Box', 'off');
            title({fields{row, 2}, sprintf('r = %.3f', c(1, 2))}, ...
                  'FontWeight', 'normal', 'FontSize', 17, 'Interpreter', 'none');
            xlabel(labels{strcmp(arms, ref)}, 'Interpreter', 'none', 'FontSize', 15);
            % wrapped at the comma, at a fixed distance left of the axis (headless placement
            % puts it over the tick labels)
            yl = ylabel(strsplit(labels{strcmp(arms, others{k})}, ', '), 'Interpreter', 'none', ...
                        'FontSize', 15);
            yl.Units = 'normalized';
            yl.Position(1) = -0.24;
        end
    end
    save_fig(f, fullfile(out_dir, 'regional_agreement'));
end

%% network box plots (pFIC figures 4D and 5E; CBIG_pFIC_plot_figure_4.m / _5.m)
% As the original: every region (not only the FDR-significant ones), DK68 padded to Desikan 72,
% upsampled to fsaverage5 vertices and grouped by Yeo 7 network (CBIG_pFIC_ROI2network), so a
% region weighs by its vertex count; black boxes at positions 1:0.8:5.8, width 0.5, outliers '+'.
% One panel per arm, each with its own y range so that its network ordering shows: the range of
% the whiskers plus the outliers within half that span of them. Farther outliers (the cunei's
% Cohen's d in two arms) fall outside the y range, so they are not drawn (the boxes and whiskers
% still include them); the log names them (DK68 names from the fsaverage5 aparc colour table)
% with their values. Exported with the whole figure area (axes placed by hand; the default tight
% crop cut the bold tick labels' lower edge).
pfic = fullfile(getenv('CBIG_CODE_DIR'), 'stable_projects', 'fMRI_dynamics', 'Zhang2024_pFIC', 'util', 'plot');
if ~exist(fullfile(pfic, 'CBIG_pFIC_ROI2network.m'), 'file')
    error('pnc_ei_plots: CBIG_pFIC_ROI2network.m not found in %s (CBIG_CODE_DIR)', pfic);
end
addpath(pfic);
networks = {'Som', 'Vis', 'DA', 'VA', 'Lim', 'Control', 'Default'};
aparc = CBIG_ReadNCAvgMesh('lh', 'fsaverage5', 'inflated', 'aparc.annot');
dk = aparc.MARS_ct.struct_names([2:4, 6:36]);   % aparc 1 unknown and 5 corpus callosum: not in DK68
if numel(dk) ~= 34 || any(ismember(dk, {'unknown', 'corpuscallosum'}))
    error('pnc_ei_plots: fsaverage5 aparc colour table does not give the 34 DK regions');
end
hemi = {'L', 'R'};
box_maps = {'slope', {'age slope of E/I', '(per year)'}, 'network_boxplot_age_slope'; ...
            'd', {'Cohen''s d', '(low - high)'}, 'network_boxplot_cognition_d'};
rows = ceil(n / 2);
% layout in pixels: panel height, gap between rows (x tick labels + title), top and bottom margins
ax_h = 470;
gap = 150;
top = 80;
bottom = 80;
W = 1900;
H = rows * ax_h + (rows - 1) * gap + top + bottom;
for b = 1:size(box_maps, 1)
    f = figure('Visible', 'off', 'Position', [100 100 W H], 'Color', 'w');
    fprintf('%s, network medians (%s):\n', box_maps{b, 3}, strjoin(networks, ' / '));
    for k = 1:n
        v = S.(arms{k}).(box_maps{b, 1})(:);
        if numel(v) ~= 68 || any(~isfinite(v)) || any(v == 0)
            error('pnc_ei_plots: %s %s needs 68 finite non-zero values (CBIG_pFIC_ROI2network drops zeros)', ...
                  arms{k}, box_maps{b, 1});
        end
        v72 = [0; v(1:3); 0; v(4:34); 0; v(35:37); 0; v(38:68)];
        na = CBIG_pFIC_ROI2network(v72);
        if ~isequal(unique(na(:, 1))', 1:7)
            error('pnc_ei_plots: CBIG_pFIC_ROI2network returned networks %s, expected 1-7', mat2str(unique(na(:, 1))'));
        end
        % axes placed by hand: boxplot axes ignore a tiled layout's margins (tick labels clipped)
        row = floor((k - 1) / 2);
        ax = axes(f, 'Position', [0.115 + 0.48 * mod(k - 1, 2), (bottom + (rows - 1 - row) * (ax_h + gap)) / H, ...
                                  0.385, ax_h / H]);
        boxplot(ax, na(:, 2), na(:, 1), 'Colors', 'k', 'Positions', 1:0.8:5.8, 'Widths', 0.5);
        set(findobj(ax, 'tag', 'Outliers'), 'MarkerEdgeColor', 'black', 'MarkerSize', 9, 'Marker', '+');
        set(findobj(ax, 'type', 'line'), 'linew', 2);
        set(ax, 'FontSize', 24, 'TickDir', 'out', 'FontWeight', 'bold', 'LineWidth', 2, 'Box', 'off', ...
            'XTickLabel', networks, 'XLim', [0.6 6.2]);
        whisk = [get(findobj(ax, 'tag', 'Lower Whisker'), 'YData'); get(findobj(ax, 'tag', 'Upper Whisker'), 'YData')];
        whisk = [whisk{:}];
        span = max(whisk) - min(whisk);
        keep = na(:, 2) >= min(whisk) - 0.5 * span & na(:, 2) <= max(whisk) + 0.5 * span;
        lim = [min(na(keep, 2)), max(na(keep, 2))];
        ylim(ax, lim + [-0.06 0.06] * diff(lim));
        % regions outside the y range (a region's value is on all its vertices, so a region is
        % either drawn or not): in the log only (user)
        for side = {'below', v < lim(1); 'above', v > lim(2)}'
            idx = find(side{2});
            if ~isempty(idx)
                fprintf('  %s: not drawn, %s the y range: %s\n', arms{k}, side{1}, strjoin(arrayfun(@(i) ...
                    sprintf('%s %s %.3f', hemi{1 + (i > 34)}, dk{mod(i - 1, 34) + 1}, v(i)), idx(:)', ...
                    'UniformOutput', false), ', '));
            end
        end
        title(ax, labels{k}, 'FontWeight', 'normal', 'FontSize', 23, 'Interpreter', 'none');
        if mod(k, 2) == 1
            yl = ylabel(ax, box_maps{b, 2}, 'FontSize', 30, 'FontWeight', 'normal');
            yl.Units = 'normalized';
            yl.Position(1) = -0.2;
        end
        med = arrayfun(@(i) median(na(na(:, 1) == i, 2)), 1:7);
        fprintf('  %-55s %s\n', labels{k}, sprintf('%8.4f', med));
    end
    save_fig(f, fullfile(out_dir, box_maps{b, 3}), 'figure');
end

%% surface maps (map definitions shared with the freeview version: pnc_ei_map_specs.m)
for spec = pnc_ei_map_specs()
    [values, show, threshold, ticks] = pnc_ei_map_values(S, arms, spec);
    files = cell(n, 1);
    for k = 1:n
        files{k} = fullfile(out_dir, sprintf('%s_%s.png', spec.name, arms{k}));
        pnc_draw_DK68_surface(values(:, k), show(:, k), threshold(k, :), spec.cmap, labels{k}, ...
                              spec.label, files{k}, [], ticks(k, :));
        fprintf('wrote %s\n', files{k});
    end
    pnc_grid_images(files, fullfile(out_dir, sprintf('%s_maps.png', spec.name)), 2, 40);   % 2 x 2, as the box plots
end
fprintf('figures in %s\n', out_dir);
end


function s = fmt_p(p)
if p >= 1e-3
    s = sprintf('%.2g', p);
else
    s = sprintf('%.1e', p);
end
end


function save_fig(f, base, padding)
% padding: exportgraphics 'Padding' ('tight' by default; 'figure' keeps the whole figure area)
if nargin < 3
    padding = 'tight';
end
exportgraphics(f, [base '.png'], 'Resolution', 200, 'BackgroundColor', 'white', 'Padding', padding);
print(f, base, '-dsvg');
close(f);
fprintf('wrote %s.{png,svg}\n', base);
end


function left_ylabel(ax, text, font_size, x)
% y label at a fixed distance left of the axis (headless MATLAB places it over the tick labels)
if nargin < 3
    font_size = 15;
end
if nargin < 4
    x = -0.14;
end
yl = ylabel(ax, text, 'FontSize', font_size);
yl.Units = 'normalized';
yl.Position(1) = x;
end
