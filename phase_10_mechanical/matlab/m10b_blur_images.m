function m10b_blur_images(levels)
%M10B_BLUR_IMAGES Phase 10, milestone b, part 2: apply vertical camera-motion blur to the lab test images.
%   For every scene in results/detection_clean.csv, writes <scene>_full.png and <scene>_no_A.png blurred by a
%   vertical linear PSF of each length in `levels` (pixels) to data/phase10_blur/b<L>/. Verifies V3 (sum = 1).
if nargin < 1, levels = [1 2 4 8]; end
root = fileparts(fileparts(mfilename('fullpath'))); repo = fileparts(root);
TH = jsondecode(fileread(fullfile(root, 'preregistration', 'thresholds.json')));
f = fullfile(root, 'results', 'detection_clean.csv'); o = detectImportOptions(f); o = setvartype(o, 'scene', 'string');
T = readtable(f, o);
scenes = unique(T.scene);
src = fullfile(repo, 'data', 'lab3', 'test_cf', 'rgb');
v3 = zeros(size(levels));
for li = 1:numel(levels)
    L = levels(li); k = motion_blur_kernel(L); v3(li) = abs(sum(k) - 1);
    out = fullfile(repo, 'data', 'phase10_blur', sprintf('b%g', L)); if ~exist(out, 'dir'), mkdir(out); end
    p = floor(numel(k) / 2);
    for s = 1:numel(scenes)
        for var = ["full", "no_A"]
            fn = sprintf('%s_%s.png', scenes(s), var);
            I = double(imread(fullfile(src, fn)));
            Ip = I([ones(1, p), 1:size(I, 1), size(I, 1) * ones(1, p)], :, :);   % replicate border
            J = zeros(size(I));
            for c = 1:3, J(:, :, c) = conv2(Ip(:, :, c), k, 'valid'); end
            imwrite(uint8(round(J)), fullfile(out, fn));
        end
    end
    fprintf('blur %g px: %d scenes written (kernel %d taps, |sum-1| = %.1e)\n', L, numel(scenes), numel(k), v3(li));
end
fid = fopen(fullfile(root, 'results', 'm10b_blur_images.json'), 'w');
fwrite(fid, jsonencode(struct('levels_px', levels, 'kernel_sum_err', v3, 'V3_pass', all(v3 <= TH.V3_kernel_sum_tol), ...
    'n_scenes', numel(scenes)), 'PrettyPrint', true)); fclose(fid);
end
