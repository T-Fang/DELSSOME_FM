function pnc_draw_DK68_surface(values, show, threshold, cmap, fig_title, cbar_label, out_png, mesh_name, ticks)
% pnc_draw_DK68_surface(values, show, threshold, cmap, fig_title, cbar_label, out_png, mesh_name, ticks)
%
% One DK68 map on an inflated FreeSurfer average surface (left lateral and medial on top, right
% lateral and medial below), Yeo 7-network boundaries and the medial wall in black, regions with
% show == 0 in silver grey (pFIC's convention, CBIG_pFIC_draw_surface_maps.m), colour bar with
% its two end values.
%
% Adapted from lifespan_EI src/lifespan_ei/utils/matlab/surf_map/vis_DK68_param_with_mask.m and
% CBIG_DrawSurfaceMapsWithBoundary_mod.m (themselves from CBIG's
% CBIG_mfm_rfMRI_DrawOverlap_WI_Desikan68_Yeo7_fsaverage5 and CBIG_DrawSurfaceMapsWithBoundary,
% Peng Wang / CBIG, MIT license). Changes: drawn on fsaverage6 by default with its own aparc and
% Yeo2011_7Networks_N1000 annotations, so the network boundary is thinner than on fsaverage5
% (fsaverage's aparc is refused by CBIG's reader; for the paper's own fsLR-164k freeview look use
% render_freeview_maps.sh); medial wall black and
% masked regions silver grey (were the same grey); the colour map is an argument (pFIC flips
% 'cool' for Cohen's d so that cyan is the larger effect in both maps); the colour scale is the
% given threshold (shared across arms); the figure is invisible and saved with its white margin
% trimmed.
%
% Input:
%   values     68 x 1, DK68 order (lh then rh, aparc without unknown and corpus callosum)
%   show       68 x 1 logical; 0 = silver grey (e.g. FDR q >= 0.05)
%   threshold  [min max] of the colour scale; values outside are clipped
%   cmap       L x 3 colour map in [0, 1]
%   fig_title  title (may be '')
%   cbar_label colour bar label (may be '')
%   out_png    output file
%   mesh_name  optional, default 'fsaverage6' ('fsaverage5' also works; CBIG's reader refuses
%              fsaverage's aparc: more than 5 unlabelled vertices); [] = the default
%   ticks      optional 1 x 2 cell, the colour bar's end labels (tex); default the two values

if nargin < 8 || isempty(mesh_name)
    mesh_name = 'fsaverage6';
end
if nargin < 9
    ticks = {num2str(threshold(1), '%0.3g'), num2str(threshold(2), '%0.3g')};
end
values = values(:);
show = logical(show(:));
if numel(values) ~= 68 || numel(show) ~= 68
    error('pnc_draw_DK68_surface: expected 68 values and 68 flags, found %d and %d', numel(values), numel(show));
end
if ~(threshold(2) > threshold(1))
    error('pnc_draw_DK68_surface: threshold must be increasing, found [%g %g]', threshold(1), threshold(2));
end

masked = [192 192 192] / 255;
v = min(max(values, threshold(1)), threshold(2));
L = size(cmap, 1);
idx = round(interp1(linspace(threshold(1), threshold(2), L), 1:L, v));
rgb = cmap(idx, :);
hide = ~show | ~isfinite(values);
rgb(hide, :) = repmat(masked, sum(hide), 1);

% colour table indexed by the vertex value: 0 medial wall, 1..72 the aparc labels of both
% hemispheres (1, 5, 37, 41 = unknown and corpus callosum: medial wall), 73 network boundary
keep = true(72, 1);
keep([1 5 37 41]) = false;
table72 = zeros(72, 3);
table72(keep, :) = rgb;
colors = [0 0 0; table72; 0 0 0];

h = figure('Visible', 'off', 'Position', [100 100 800 600], 'Color', 'w');
colormap(h, colors);
pos = [0.020, 0.510, 0.415, 0.470; 0.455, 0.510, 0.415, 0.470; ...
       0.020, 0.020, 0.415, 0.470; 0.455, 0.020, 0.415, 0.470];
views = {'lh', -90; 'lh', 90; 'rh', 90; 'rh', -90};
for k = 1:4
    hemi = views{k, 1};
    dk = CBIG_ReadNCAvgMesh(hemi, mesh_name, 'inflated', 'aparc.annot');
    yeo = CBIG_ReadNCAvgMesh(hemi, mesh_name, 'inflated', 'Yeo2011_7Networks_N1000.annot');
    data = double(dk.MARS_label(:)');
    if strcmp(hemi, 'rh')
        data = data + 36;
        wall = ~ismember(data, 37:72) | ismember(data, [37 41]);
    else
        wall = ~ismember(data, 1:36) | ismember(data, [1 5]);
    end
    data(wall) = 0;
    labels = int32(yeo.MARS_label(:)');
    % network boundary: a vertex with a neighbour of another network (as CBIG's)
    boundary = false(size(labels));
    nb = dk.vertexNbors;
    for j = 1:size(nb, 1)
        n = nb(j, :);
        ok = n ~= 0;
        boundary(ok) = boundary(ok) | (labels(n(ok)) ~= labels(ok));
    end
    data(boundary) = 73;
    ax = subplot('Position', pos(k, :));
    trisurf(dk.faces', dk.vertices(1, :)', dk.vertices(2, :)', dk.vertices(3, :)', data);
    axis equal;
    shading flat;
    caxis(ax, [0 73]);
    view(views{k, 2}, 0);
    axis off;
    if k == 1 && ~isempty(fig_title)
        title(fig_title, 'Units', 'normalized', 'Position', [1.05, 1.02, 0], 'FontSize', 22, ...
              'FontWeight', 'normal', 'Interpreter', 'none');
    end
end

ax1 = axes('Position', [0 0 1 1], 'Visible', 'off');
colormap(ax1, cmap);
set(ax1, 'CLim', threshold);
cb = colorbar(ax1, 'horiz', 'Position', [0.33 0.5 0.24 0.022], 'XTick', threshold, 'XTickLabel', ticks);
cb.FontSize = 18;
if ~isempty(cbar_label)
    cb.Label.String = cbar_label;
    cb.Label.FontSize = 14;
end

tmp = [tempname '.png'];
exportgraphics(h, tmp, 'Resolution', 150, 'BackgroundColor', 'white');
close(h);
pnc_trim_image(tmp, out_png, 10);
delete(tmp);
end
