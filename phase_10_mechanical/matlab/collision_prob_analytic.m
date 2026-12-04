function Pc = collision_prob_analytic(v, R, L, P)
%COLLISION_PROB_ANALYTIC Closed-form collision probability for an ideal detector: p(d) = 1 for d <= R, 0 beyond.
%   The first analysed frame inside R arrives a uniform delay delta ~ U(0, 1/f_eff) after the cart enters R;
%   the decision needs (k-1) further frames and L; braking starts t_act later. A collision happens if
%   v (delta + (k-1)/f_eff + L + t_act) + v^2/(2a) > R - d_standoff, i.e. if delta > delta*(v).
a = min(P.mu * P.g, P.a_max_mps2);
fe = min(P.f_cam_hz, 1 / L);
fixed = (P.k_confirm - 1) / fe + L + P.t_act_s;
dstar = (R - P.d_standoff_m - v.^2 / (2 * a)) ./ v - fixed;
Pc = min(max(1 - fe * dstar, 0), 1);
end
