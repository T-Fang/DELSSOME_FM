function [values, show, threshold] = pnc_ei_map_values(S, arms, spec)
% [values, show, threshold] = pnc_ei_map_values(S, arms, spec)
%
% Regional values of one map (a struct from pnc_ei_map_specs) for every arm of S (loaded
% report_data.mat): values and show are 68 x n (show = FDR q < 0.05, or all true when the map
% has no q field); threshold = [min max] over the arms, the colour scale they share.

n = numel(arms);
values = zeros(68, n);
show = true(68, n);
for k = 1:n
    A = S.(arms{k});
    values(:, k) = A.(spec.field)(:);
    if ~isempty(spec.qfield)
        show(:, k) = A.(spec.qfield)(:) < 0.05;
    end
end
if any(~isfinite(values(:)))
    error('pnc_ei_map_values: %s has %d non-finite regional values', spec.name, sum(~isfinite(values(:))));
end
threshold = [min(values(:)), max(values(:))];
end
