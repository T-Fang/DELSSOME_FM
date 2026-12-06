function [values, show, threshold, ticks] = pnc_ei_map_values(S, arms, spec)
% [values, show, threshold, ticks] = pnc_ei_map_values(S, arms, spec)
%
% Regional values of one map (a struct from pnc_ei_map_specs) for every arm of S (loaded
% report_data.mat): values and show are 68 x n (show = FDR q < 0.05, or all true when the map
% has no q field); threshold = n x 2, each arm's colour scale: spec.range (or [min max] over the
% arms when the map has none), except for the arms in spec.own_arms, which get the
% spec.own_quantiles of their own shown values, rounded outwards to a tenth of the scale's order
% of magnitude. ticks = n x 2 cell, the colour bar's end labels: the values, marked \leq / \geq
% (tex) in maps with own_arms where shown regions lie outside the scale. Prints, per arm, the
% scale and how many shown regions lie outside it (drawn in the end colour).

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
unknown = setdiff(spec.own_arms, arms);
if ~isempty(unknown)
    error('pnc_ei_map_values: %s own_arms not among the arms: %s', spec.name, strjoin(unknown, ', '));
end
if isempty(spec.range)
    shared = [min(values(:)), max(values(:))];
else
    shared = spec.range;
end
threshold = repmat(shared, n, 1);
own = find(ismember(arms, spec.own_arms));
for k = own(:)'   % a row: a loop over a 0 x 1 column would run once
    q = quantile(values(show(:, k), k), spec.own_quantiles);
    step = 10 ^ (floor(log10(q(2) - q(1))) - 1);
    threshold(k, :) = [floor(q(1) / step) * step, ceil(q(2) / step) * step];
end
ticks = cell(n, 2);
for k = 1:n
    t = threshold(k, :);
    if ~(numel(t) == 2 && t(2) > t(1))
        error('pnc_ei_map_values: %s %s scale must be an increasing pair, found %s', spec.name, arms{k}, mat2str(t));
    end
    below = sum(show(:, k) & values(:, k) < t(1));
    above = sum(show(:, k) & values(:, k) > t(2));
    ticks(k, :) = {num2str(t(1), '%0.3g'), num2str(t(2), '%0.3g')};
    if ~isempty(spec.own_arms)
        if below > 0
            ticks{k, 1} = ['\leq ' ticks{k, 1}];
        end
        if above > 0
            ticks{k, 2} = ['\geq ' ticks{k, 2}];
        end
    end
    if ~isempty(spec.range) || ismember(arms{k}, spec.own_arms)
        fprintf('%s %s: range [%g %g], data [%.3g %.3g]; shown regions below %d, above %d (end colour)\n', ...
                spec.name, arms{k}, t(1), t(2), min(values(show(:, k), k)), max(values(show(:, k), k)), below, above);
    end
end
end
