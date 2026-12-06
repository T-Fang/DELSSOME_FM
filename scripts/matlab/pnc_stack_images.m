function pnc_stack_images(files, out_png, pad)
% pnc_stack_images(files, out_png, pad)
% Stack images vertically with pad white rows between them, each rescaled to the first image's
% width (from lifespan_EI combine_FS_surf_map.m vstack_images).
imgs = cellfun(@imread, files, 'UniformOutput', false);
w = size(imgs{1}, 2);
out = imgs{1};
for i = 2:numel(imgs)
    im = imgs{i};
    if size(im, 2) ~= w
        im = imresize(im, [round(size(im, 1) * w / size(im, 2)), w]);
    end
    out = cat(1, out, 255 * ones(pad, w, size(out, 3), 'uint8'), im);
end
imwrite(out, out_png);
end
