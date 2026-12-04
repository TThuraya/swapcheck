function [h, dh] = floor_profile(F, seed)
%FLOOR_PROFILE Warehouse floor elevation h(x) (m) and slope dh/dx as function handles of distance x (m).
%
%   Random part: ISO 8608 spectral shape Gd(n) = Gd(n0) (n/n0)^-2, n0 = 0.1 cycles/m, realised as a sum of
%   cosines with random phases over n = 0.05 .. 20 cycles/m (wavelengths 5 cm .. 20 m; shorter waves are
%   bridged by the wheel). Joints: a cosine-shaped dip of depth joint_step_m and width 3 cm every
%   joint_spacing_m (slab joints and saw cuts).
rs = RandStream('mt19937ar', 'Seed', seed);
n0 = 0.1; n = logspace(log10(0.05), log10(20), 400)';
dn = gradient(n);
amp = sqrt(2 * F.Gd_n0_m3 * (n / n0).^-2 .* dn);
ph = 2 * pi * rand(rs, numel(n), 1);
w = 0.03; Lj = F.joint_spacing_m; hj = F.joint_step_m; x0 = Lj * rand(rs);
    function y = jdip(x)
        s = mod(x - x0, Lj);
        y = -hj * 0.5 * (1 - cos(2 * pi * s / w)) .* (s < w);
    end
    function y = jslope(x)
        s = mod(x - x0, Lj);
        y = -hj * 0.5 * (2 * pi / w) * sin(2 * pi * s / w) .* (s < w);
    end
h = @(x) reshape(sum(amp .* cos(2 * pi * n * x(:)' + ph), 1), size(x)) + jdip(x);
dh = @(x) reshape(sum(-amp .* 2 * pi .* n .* sin(2 * pi * n * x(:)' + ph), 1), size(x)) + jslope(x);
end
