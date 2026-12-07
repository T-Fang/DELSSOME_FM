function pnc_ei_freeview_maps(step, mat_file, out_dir, maps, work_dir)
% pnc_ei_freeview_maps(step, mat_file, out_dir, maps, work_dir)
%
% The two MATLAB steps of scripts/matlab/render_freeview_maps.sh (run that script, not this
% function; it starts the virtual display and runs freeview between the steps): the PNC E/I
% DK68 maps drawn by freeview on the fsLR-164k very inflated surface, as the original pFIC /
% DELSSOME paper maps (CBIG stable_projects/fMRI_dynamics/Zhang2024_pFIC/util/plot/
% CBIG_pFIC_draw_surface_maps.m; lifespan_EI src/lifespan_ei/utils/matlab/surf_map_FS/).
%
%   'prepare'   DK68 regions on fsLR-164k (fsaverage5 aparc -> nearest neighbour to fsaverage6
%               -> CBIG_project_fsaverage2fsLR, once for all maps), Yeo 7-network boundaries
%               two vertices thick (CBIG_pFIC_BuildTwoVertThickBoundary) and the medial wall
%               in black; per map and arm a pair of annot files whose colour table gives each
%               region its colour (silver grey for FDR q >= 0.05), a title image and per map a
%               colour bar (<out_dir>/views/); the annot pairs for the freeview step
%               (<work_dir>/jobs.txt: name, lh annot, rh annot).
%   'assemble'  per arm: title, lateral views (left | right), colour bar, medial views (the
%               layout of lifespan_EI combine_FS_surf_map.m) -> <out_dir>/<map>_<arm>.png; the
%               arms in a 2 x 2 grid -> <out_dir>/<map>_maps.png. Each medial view is scaled to the width
%               of the same hemisphere's lateral view: freeview turns the camera about the
%               scene origin, not the hemisphere's centre, so its medial views come out ~15%
%               smaller (the shell step renders them at a higher magnification, so this shrinks).
%
% Differences from CBIG_pFIC_draw_surface_maps.m: colours are linear in the value over a scale
% shared by the arms (the original gives each distinct value a colour by its RANK, so the
% colour bar's two end values do not describe the steps between them, and arms cannot share a
% scale); each region is labelled and projected once (the original projects the values of
% every map), so the same vertices carry the same region in every map.
%
% maps: cell of names from pnc_ei_map_specs.m (age_slope, cognition_d, mean_ei, cognition_d_own); colour
% conventions and scales as the MATLAB surface maps of pnc_ei_plots.m.

maps = cellstr(maps);
switch step
    case 'prepare'
        prepare(mat_file, out_dir, maps, work_dir);
    case 'assemble'
        assemble(mat_file, out_dir, maps);
    otherwise
        error('pnc_ei_freeview_maps: step must be ''prepare'' or ''assemble'', found ''%s''', step);
end
end


function prepare(mat_file, out_dir, maps, work_dir)
S = load(mat_file);
arms = cellstr(S.arms);
labels = cellstr(S.labels);
pfic = fullfile(getenv('CBIG_CODE_DIR'), 'stable_projects', 'fMRI_dynamics', 'Zhang2024_pFIC', 'util', 'plot');
if ~exist(pfic, 'dir')
    error('pnc_ei_freeview_maps: pFIC plotting utilities not found at %s (CBIG_CODE_DIR)', pfic);
end
addpath(pfic);
views = fullfile(out_dir, 'views');
if ~exist(views, 'dir')
    mkdir(views);
end

[lh_region, rh_region] = dk68_fslr164k(work_dir, pfic);
jobs = fullfile(work_dir, 'jobs.txt');
fid = fopen(jobs, 'w');
if fid < 0
    error('pnc_ei_freeview_maps: cannot write %s', jobs);
end
for spec = pnc_ei_map_specs(maps)
    [values, show, threshold, ticks] = pnc_ei_map_values(S, arms, spec);
    for k = 1:numel(arms)
        name = [spec.name '_' arms{k}];
        % one colour bar per arm: arms may have their own scale (spec.own_arms)
        colorbar_image(spec.cmap, threshold(k, :), ticks(k, :), spec.label, ...
                       fullfile(views, [name '_colorbar.png']));
        lh_annot = fullfile(work_dir, [name '_lh.annot']);
        rh_annot = fullfile(work_dir, [name '_rh.annot']);
        % colour table row 1 = label 0 (medial wall, network boundary), row r + 1 = region r
        table = [0 0 0; region_colors(values(:, k), show(:, k), threshold(k, :), spec.cmap)];
        CBIG_pFIC_parcellation_to_annot(lh_region, rh_region, lh_annot, rh_annot, table);
        title_image(labels{k}, fullfile(views, [name '_title.png']));
        fprintf(fid, '%s %s %s\n', name, lh_annot, rh_annot);
    end
end
fclose(fid);
fprintf('wrote %s\n', jobs);
end


function assemble(mat_file, out_dir, maps)
S = load(mat_file);
arms = cellstr(S.arms);
views = fullfile(out_dir, 'views');
for spec = pnc_ei_map_specs(maps)
    files = cell(numel(arms), 1);
    for k = 1:numel(arms)
        name = [spec.name '_' arms{k}];
        cbar = read_rgb(fullfile(views, [name '_colorbar.png']));
        view = @(v) read_rgb(fullfile(views, [name '_' v '.png']));
        lh_lateral = view('lh_lateral');
        rh_lateral = view('rh_lateral');
        lateral = hstack(lh_lateral, rh_lateral, 30);
        medial = hstack(fit_width(view('lh_medial'), size(lh_lateral, 2)), ...
                        fit_width(view('rh_medial'), size(rh_lateral, 2)), 30);
        img = vstack_centred({read_rgb(fullfile(views, [name '_title.png'])), lateral, cbar, medial}, 20);
        files{k} = fullfile(out_dir, [name '.png']);
        imwrite(img, files{k});
        fprintf('wrote %s\n', files{k});
    end
    pnc_grid_images(files, fullfile(out_dir, [spec.name '_maps.png']), 2, 40);   % 2 x 2, as the box plots
    fprintf('wrote %s\n', fullfile(out_dir, [spec.name '_maps.png']));
end
end


function [lh, rh] = dk68_fslr164k(work_dir, pfic)
% DK68 region (1-34 lh, 35-68 rh) of every fsLR-164k vertex; 0 = medial wall or Yeo 7-network
% boundary. Same chain as CBIG_pFIC_ROI2fs5 + CBIG_pFIC_draw_surface_maps.
region = zeros(1, 36);
region([2:4, 6:36]) = 1:34;   % aparc label -> DK68 region; 1 unknown and 5 corpus callosum: none
hemis = {'lh', 'rh'};
fs6 = cell(1, 2);
for h = 1:2
    cortex5 = CBIG_ReadNCAvgMesh(hemis{h}, 'fsaverage5', 'inflated', 'cortex');
    aparc5 = CBIG_ReadNCAvgMesh(hemis{h}, 'fsaverage5', 'inflated', 'aparc.annot');
    lab = double(aparc5.MARS_label(:)');
    if ~all(ismember(lab, 1:36))
        error('pnc_ei_freeview_maps: %s fsaverage5 aparc has %d labels outside 1-36', hemis{h}, sum(~ismember(lab, 1:36)));
    end
    r = region(lab);
    r(r > 0) = r(r > 0) + 34 * (h - 1);
    r(cortex5.MARS_label(:)' ~= 2) = 0;   % cortex mask: 1 medial wall, 2 cortex
    cortex6 = CBIG_ReadNCAvgMesh(hemis{h}, 'fsaverage6', 'inflated', 'cortex');
    fs6{h} = MARS_NNInterpolate_kdTree(cortex6.vertices, cortex5, r);
end
[~, ~, lh, rh] = CBIG_project_fsaverage2fsLR(fs6{1}, fs6{2}, 'fsaverage6', 'label', fullfile(work_dir, 'fslr_projection'));
yeo = load(fullfile(pfic, 'yeo7network_fsLR164k_label.mat'), 'lh_yeo_label_fsLR_164k', 'rh_yeo_label_fsLR_164k');
lh_mesh = CBIG_read_fslr_surface('lh', 'fs_LR_164k', 'very_inflated');
rh_mesh = CBIG_read_fslr_surface('rh', 'fs_LR_164k', 'very_inflated');
[lh_boundary, rh_boundary] = CBIG_pFIC_BuildTwoVertThickBoundary(lh_mesh, rh_mesh, ...
    yeo.lh_yeo_label_fsLR_164k, yeo.rh_yeo_label_fsLR_164k);
lh = double(lh(:));
rh = double(rh(:));
lh(lh_boundary == 0) = 0;
rh(rh_boundary == 0) = 0;
missing = [setdiff(1:34, lh), setdiff(35:68, rh)];
if ~isempty(missing) || any(~ismember(lh, 0:34)) || any(~ismember(rh, [0, 35:68]))
    error('pnc_ei_freeview_maps: fsLR-164k region labels wrong (missing regions: %s)', mat2str(missing));
end
end


function rgb = region_colors(values, show, threshold, cmap)
% 68 x 3 colours in 0-255: linear in the value over threshold; silver grey where ~show
L = size(cmap, 1);
v = min(max(values(:), threshold(1)), threshold(2));
idx = round(interp1(linspace(threshold(1), threshold(2), L), 1:L, v));
rgb = round(255 * cmap(idx, :));
rgb(~show(:), :) = repmat([192 192 192], sum(~show(:)), 1);
end


function colorbar_image(cmap, threshold, ticks, label, file)
f = figure('Visible', 'off', 'Position', [100 100 1000 220], 'Color', 'w');
ax = axes(f, 'Position', [0 0 1 1], 'Visible', 'off');
colormap(ax, cmap);
set(ax, 'CLim', threshold);
cb = colorbar(ax, 'horiz', 'Position', [0.3 0.55 0.4 0.18], 'XTick', threshold, 'XTickLabel', ticks);
cb.FontSize = 22;
cb.Label.String = label;
cb.Label.FontSize = 20;
save_trimmed(f, file);
end


function title_image(text_str, file)
f = figure('Visible', 'off', 'Position', [100 100 1600 120], 'Color', 'w');
axes(f, 'Position', [0 0 1 1], 'Visible', 'off');
text(0.5, 0.5, text_str, 'Units', 'normalized', 'HorizontalAlignment', 'center', 'FontSize', 26, ...
     'Interpreter', 'none');
save_trimmed(f, file);
end


function save_trimmed(f, file)
tmp = [tempname '.png'];
exportgraphics(f, tmp, 'Resolution', 250, 'BackgroundColor', 'white');   % scaled to the 3x freeview views
close(f);
pnc_trim_image(tmp, file, 10);
delete(tmp);
end


function img = read_rgb(file)
[img, map] = imread(file);
if ~isempty(map)
    img = im2uint8(ind2rgb(img, map));
end
if size(img, 3) == 1
    img = repmat(img, 1, 1, 3);
end
img = im2uint8(img(:, :, 1:3));
end


function img = fit_width(img, w)
% scaled (aspect kept) to width w
img = imresize(img, [round(size(img, 1) * w / size(img, 2)), w]);
end


function out = hstack(a, b, pad)
% left | right with pad white columns, both kept at their scale and centred on white at the
% taller one's height
h = max(size(a, 1), size(b, 1));
out = cat(2, pad_height(a, h), 255 * ones(h, pad, 3, 'uint8'), pad_height(b, h));
end


function img = pad_height(img, h)
top = floor((h - size(img, 1)) / 2);
img = cat(1, 255 * ones(top, size(img, 2), 3, 'uint8'), img, ...
          255 * ones(h - size(img, 1) - top, size(img, 2), 3, 'uint8'));
end


function out = vstack_centred(imgs, pad)
% images stacked top to bottom, each centred on white at the widest width, pad white rows between
w = max(cellfun(@(x) size(x, 2), imgs));
out = zeros(0, w, 3, 'uint8');
for i = 1:numel(imgs)
    im = imgs{i};
    left = floor((w - size(im, 2)) / 2);
    im = cat(2, 255 * ones(size(im, 1), left, 3, 'uint8'), im, ...
             255 * ones(size(im, 1), w - size(im, 2) - left, 3, 'uint8'));
    if i > 1
        out = cat(1, out, 255 * ones(pad, w, 3, 'uint8'));
    end
    out = cat(1, out, im);
end
end
