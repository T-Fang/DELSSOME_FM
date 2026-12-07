function pnc_grid_images(files, out_png, ncol, pad)
% pnc_grid_images(files, out_png, ncol, pad)
% Images in a grid of ncol columns, filled row by row (files{1} top left, files{2} to its
% right, ...), pad white pixels between cells. Every image is rescaled to the first image's
% width (aspect kept) and centred on white at its row's tallest height; an empty last cell
% stays white. ncol = 1 stacks the images top to bottom (lifespan_EI combine_FS_surf_map.m
% vstack_images).
if isempty(files)
    error('pnc_grid_images: no images for %s', out_png);
end
if ncol < 1 || ncol ~= round(ncol)
    error('pnc_grid_images: ncol must be a positive integer, found %g', ncol);
end
imgs = cellfun(@read_rgb, files(:)', 'UniformOutput', false);
w = size(imgs{1}, 2);
for i = 2:numel(imgs)
    if size(imgs{i}, 2) ~= w
        imgs{i} = imresize(imgs{i}, [round(size(imgs{i}, 1) * w / size(imgs{i}, 2)), w]);
    end
end
ncol = min(ncol, numel(imgs));
nrow = ceil(numel(imgs) / ncol);
rows = cell(nrow, 1);
for r = 1:nrow
    cells = imgs((r - 1) * ncol + 1:min(r * ncol, numel(imgs)));
    h = max(cellfun(@(x) size(x, 1), cells));
    row = pad_height(cells{1}, h);
    for c = 2:ncol
        if c <= numel(cells)
            cell_img = pad_height(cells{c}, h);
        else
            cell_img = 255 * ones(h, w, 3, 'uint8');
        end
        row = cat(2, row, 255 * ones(h, pad, 3, 'uint8'), cell_img);
    end
    rows{r} = row;
end
out = rows{1};
for r = 2:nrow
    out = cat(1, out, 255 * ones(pad, size(out, 2), 3, 'uint8'), rows{r});
end
imwrite(out, out_png);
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


function img = pad_height(img, h)
top = floor((h - size(img, 1)) / 2);
img = cat(1, 255 * ones(top, size(img, 2), 3, 'uint8'), img, ...
          255 * ones(h - size(img, 1) - top, size(img, 2), 3, 'uint8'));
end
