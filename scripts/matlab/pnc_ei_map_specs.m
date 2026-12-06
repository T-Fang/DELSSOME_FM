function specs = pnc_ei_map_specs(names)
% specs = pnc_ei_map_specs(names)
%
% The DK68 maps of the PNC E/I figures (pnc_ei_plots.m: MATLAB surface; pnc_ei_freeview_maps.m:
% freeview), one struct per map: name (file name), field (of the arm struct), qfield (FDR q
% field; '' = every region shown), cmap, label (colour bar). Colour maps as pFIC
% (CBIG_pFIC_plot_figure_4.m / _5.m): 'cool'; for Cohen's d flipped so that cyan = larger
% effect, as for the age slope (cyan = steeper decline); for E/I cyan = lower.
%
% names: optional cell of map names (default: all, in the order below).

c = cool(256);
specs = struct('name', {'age_slope', 'cognition_d', 'mean_ei'}, ...
               'field', {'slope', 'd', 'mean_ei'}, ...
               'qfield', {'q_age', 'q_cog', ''}, ...
               'cmap', {c, flipud(c), c}, ...
               'label', {'age slope of E/I (per year)', 'Cohen''s d, low - high', ...
                         'E/I ratio, mean of the 29 age groups'});
if nargin == 0
    return
end
names = cellstr(names);
[ok, idx] = ismember(names, {specs.name});
if ~all(ok)
    error('pnc_ei_map_specs: unknown map(s) %s; expected some of %s', strjoin(names(~ok), ', '), ...
          strjoin({specs.name}, ', '));
end
specs = specs(idx);
end
