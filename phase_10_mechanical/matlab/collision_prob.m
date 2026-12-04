function [Pc, dStop] = collision_prob(v, pfun, L, P, N, rngSeed)
%COLLISION_PROB Monte Carlo probability that the robot hits a stationary cart when approaching at speed v.
%
%   The robot starts P.start_distance_m from the cart and drives at constant speed v.
%   Frames are analysed at f_eff = min(f_cam, 1/L) (a model slower than the camera drops frames). Frame i
%   detects the cart if U_i < pfun(d_i), where U_i = Phi(Z_i) and Z is a Gaussian AR(1) sequence with
%   correlation P.rho_frame (consecutive frames see almost the same scene). After k_confirm consecutive
%   detections the decision is available L seconds later, braking starts t_act after that, and the robot
%   decelerates at a = min(mu g, a_max). A collision is any approach that cannot stop at least d_standoff
%   before the cart (including approaches with no decision in time).
%
%   v: speed (m/s); pfun: @(d) detection probability; L: inference latency (s); P: parameters; N: approaches.
%   Returns Pc (collision probability) and dStop (remaining distance at standstill, NaN if no decision).
if nargin < 6, rngSeed = 1; end
rs = RandStream('mt19937ar', 'Seed', rngSeed);
a = min(P.mu * P.g, P.a_max_mps2);
fe = min(P.f_cam_hz, 1 / L);
D0 = P.start_distance_m;
M = ceil((D0 / v) * fe) + 2;                         % frames until the cart is reached
phase = rand(rs, N, 1) / fe;                         % first analysed frame time within one period
t = phase + (0:M-1) / fe;                            % N x M frame times
d = D0 - v * t;                                      % distance at each frame
valid = d > P.d_standoff_m;
rho = P.rho_frame; s = sqrt(1 - rho^2);
Z = zeros(N, M); Z(:, 1) = randn(rs, N, 1);
for m = 2:M
    Z(:, m) = rho * Z(:, m-1) + s * randn(rs, N, 1);
end
U = 0.5 * erfc(-Z / sqrt(2));                        % uniform marginals, correlated in time
det = (U < pfun(max(d, 0))) & valid;
k = P.k_confirm;
if k > 1
    run = movsum(double(det), [k-1 0], 2) >= k;
else
    run = det;
end
[has, idx] = max(run, [], 2);
has = logical(has);
tDec = nan(N, 1);
lin = sub2ind([N M], find(has), idx(has));
tDec(has) = t(lin) + L;                              % decision available
tBrake = tDec + P.t_act_s;
dBrake = D0 - v * tBrake;
dStop = dBrake - v.^2 / (2 * a);
hit = ~has | dStop < P.d_standoff_m;
Pc = mean(hit);
end
