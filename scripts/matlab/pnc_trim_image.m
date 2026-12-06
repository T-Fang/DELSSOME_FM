function pnc_trim_image(in_png, out_png, pad)
% pnc_trim_image(in_png, out_png, pad)
% Crop the white margin of an image and keep pad white pixels around the content.
img = imread(in_png);
content = any(img < 250, 3);
rows = find(any(content, 2));
cols = find(any(content, 1));
if isempty(rows)
    error('pnc_trim_image: %s is blank', in_png);
end
img = img(rows(1):rows(end), cols(1):cols(end), :);
img = padarray(img, [pad pad], 255, 'both');
imwrite(img, out_png);
end
