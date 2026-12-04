function S = amr_model(V)
%AMR_MODEL Linear pitch-plane model of an AMR with a camera mast (3 degrees of freedom).
%
%   q = [z; theta; phi]:  z     chassis heave at the centre of mass (m)
%                         theta chassis pitch (rad)
%                         phi   camera-mast pitch, absolute (rad)
%   Two wheel contacts (front at +a, rear at -b from the centre of mass, a = b = wheelbase/2), each a spring
%   k_w and damper c_w to the floor profile u_f(t), u_r(t). The mast is joined to the chassis by a torsional
%   spring k_m and damper c_m. Small angles; mast base acceleration torques are neglected (stated limitation).
%
%     M q'' + C q' + K q = Bk [u_f; u_r] + Bc [u_f'; u_r']
%
%   Returns S.M, S.C, S.K, S.A, S.B (state space, x = [q; q'], input w = [u_f; u_r; u_f'; u_r']),
%   natural frequencies S.fn (Hz), damping ratios S.zeta, and mode shapes S.modes.
a = V.wheelbase_m / 2; b = a;
gf = [1 a 0]; gr = [1 -b 0];
Dm = [0 0 0; 0 1 -1; 0 -1 1];
M = diag([V.mass_kg, V.chassis_inertia_kgm2, V.mast_inertia_kgm2]);
K = V.k_w_Npm * (gf' * gf + gr' * gr) + V.k_m_Nmprad * Dm;
C = V.c_w_Nspm * (gf' * gf + gr' * gr) + V.c_m_Nmsprad * Dm;
Bw = [V.k_w_Npm * gf', V.k_w_Npm * gr', V.c_w_Nspm * gf', V.c_w_Nspm * gr'];
A = [zeros(3) eye(3); -M \ K, -M \ C];
B = [zeros(3, 4); M \ Bw];
[Vec, Lam] = eig(A); lam = diag(Lam);
keep = imag(lam) > 0; lam = lam(keep); Vec = Vec(1:3, keep);
[wd, o] = sort(abs(lam)); lam = lam(o); Vec = Vec(:, o);
S = struct('M', M, 'C', C, 'K', K, 'A', A, 'B', B, 'a', a, 'b', b);
S.fn = abs(lam) / (2 * pi);                 % undamped natural frequency, Hz
S.fd = imag(lam) / (2 * pi);                % damped frequency, Hz
S.zeta = -real(lam) ./ abs(lam);
S.modes = abs(Vec) ./ max(abs(Vec), [], 1);
end
