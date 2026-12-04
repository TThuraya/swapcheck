function [t, q, qd] = simulate_ride(S, h, dh, v, Tend, dt, wheelbase)
%SIMULATE_RIDE Response of the AMR model to the floor at constant speed v (exact zero-order-hold discretisation).
%   Front wheel at x = v t, rear wheel at x = v t - wheelbase. Returns t (s), q (3 x N) and qd (3 x N).
t = 0:dt:Tend; N = numel(t);
xf = v * t; xr = xf - wheelbase;
w = [h(xf); h(xr); v * dh(xf); v * dh(xr)];
E = expm([S.A S.B; zeros(4, 10)] * dt);
Ad = E(1:6, 1:6); Bd = E(1:6, 7:10);
X = zeros(6, N);
for k = 1:N-1
    X(:, k+1) = Ad * X(:, k) + Bd * w(:, k);
end
q = X(1:3, :); qd = X(4:6, :);
end
