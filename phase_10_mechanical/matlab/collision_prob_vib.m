function Pc = collision_prob_vib(v, pfun2, blurSeries, L, P, N, rngSeed)
%COLLISION_PROB_VIB collision_prob with camera vibration: each analysed frame has a motion-blur length taken
%   from a simulated ride (a random contiguous segment of blurSeries, one value per camera frame), and the
%   detection probability is pfun2(d, b). Everything else as in collision_prob.
if nargin < 7, rngSeed = 1; end
rs = RandStream('mt19937ar', 'Seed', rngSeed);
a = min(P.mu * P.g, P.a_max_mps2);
fe = min(P.f_cam_hz, 1 / L);
D0 = P.start_distance_m;
M = ceil((D0 / v) * fe) + 2;
phase = rand(rs, N, 1) / fe;
t = phase + (0:M-1) / fe; d = D0 - v * t; valid = d > P.d_standoff_m;
nb = numel(blurSeries); assert(nb > M, 'blur series too short');
st = randi(rs, nb - M, N, 1); Bm = blurSeries(st + (0:M-1));
rho = P.rho_frame; s = sqrt(1 - rho^2);
Z = zeros(N, M); Z(:, 1) = randn(rs, N, 1);
for m = 2:M, Z(:, m) = rho * Z(:, m-1) + s * randn(rs, N, 1); end
U = 0.5 * erfc(-Z / sqrt(2));
det = (U < pfun2(max(d, 0), Bm)) & valid;
k = P.k_confirm;
if k > 1, run = movsum(double(det), [k-1 0], 2) >= k; else, run = det; end
[has, idx] = max(run, [], 2); has = logical(has);
tDec = nan(N, 1); lin = sub2ind([N M], find(has), idx(has)); tDec(has) = t(lin) + L;
dStop = D0 - v * (tDec + P.t_act_s) - v.^2 / (2 * a);
Pc = mean(~has | dStop < P.d_standoff_m);
end
