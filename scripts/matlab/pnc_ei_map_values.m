function [values, show, threshold] = pnc_ei_map_values(S, arms, spec)
% [values, show, threshold] = pnc_ei_map_values(S, arms, spec)
%
% Regional values of one map (a struct from pnc_ei_map_specs) for every arm of S (loaded
% report_data.mat): values and show are 68 x n (show = FDR q < 0.05, or all true when the map
% has no q field); threshold = the colour scale the arms share: spec.range, or [min max] over
% the arms when the map has none. Prints how many shown regions lie outside a set range (they
% are drawn in the end colour).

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
if isempty(spec.range)
    threshold = [min(values(:)), max(values(:))];
    return
end
threshold = spec.range;
if ~(numel(threshold) == 2 && threshold(2) > threshold(1))
    error('pnc_ei_map_values: %s range must be an increasing pair, found %s', spec.name, mat2str(threshold));
end
for k = 1:n
    below = sum(show(:, k) & values(:, k) < threshold(1));
    above = sum(show(:, k) & values(:, k) > threshold(2));
    fprintf('%s %s: range [%g %g], data [%.3g %.3g]; shown regions below %d, above %d (end colour)\n', ...
            spec.name, arms{k}, threshold(1), threshold(2), min(values(:, k)), max(values(:, k)), below, above);
end
end
