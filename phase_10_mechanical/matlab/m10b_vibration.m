function m10b_vibration()
%M10B_VIBRATION Phase 10, milestone b, part 1: AMR ride vibration and camera motion blur.
%   Modal analysis, verification against ode45 (V2), frequency response, blur statistics per speed and floor,
%   and a camera-mount stiffness/damping design sweep. Writes results/m10b_*.csv/json and figures/fig10_7..10.
root = fileparts(fileparts(mfilename('fullpath')));
P = load_params(root);
TH = jsondecode(fileread(fullfile(root, 'preregistration', 'thresholds.json')));
floors = P.raw.vibration.floor_profiles; fnames = string(fieldnames(floors))';
figdir = fullfile(root, 'figures'); resdir = fullfile(root, 'results');
dt = 1e-3;

%% 1. modal analysis
S = amr_model(P);
fprintf('Natural frequencies (Hz): %s   damping ratios: %s\n', mat2str(S.fn', 3), mat2str(S.zeta', 3));
modeNames = mode_names(S);

%% 2. V2: each mode excited alone (initial displacement = its mode shape), integrated with ode45, FFT peak vs eig
[Vec, Lam] = eig(S.A); lam = diag(Lam); sel = find(imag(lam) > 0); [~, o] = sort(abs(lam(sel))); sel = sel(o);
Tf = 8; ts = 0:dt:Tf; peaks = zeros(numel(sel), 1);
for c = 1:numel(sel)
    shape = real(Vec(1:3, sel(c))); x0 = [shape / max(abs(shape)) * 1e-3; 0; 0; 0];
    [~, X] = ode45(@(t, x) S.A * x, ts, x0, odeset('RelTol', 1e-10, 'AbsTol', 1e-14));
    [~, dof] = max(sqrt(diag(S.M)) .* abs(shape));
    y = X(:, dof) - mean(X(:, dof)); Y = abs(fft(y .* hann(numel(y)), 2^20));
    fr = (0:2^19 - 1) / (2^20 * dt); [~, k] = max(Y(2:2^19)); peaks(c) = fr(k + 1);
end
v2err = abs(peaks - S.fd) ./ S.fd;
fprintf('V2: mode-wise FFT peaks %s Hz vs damped eig %s Hz; max rel. error %.4f\n', mat2str(peaks', 4), mat2str(S.fd', 4), max(v2err));

%% 3. frequency response: floor -> camera pitch rate (front input, rear delayed), at 1.5 m/s
fq = logspace(log10(0.5), log10(60), 600); vr = 1.5;
H = frf(S, fq, vr, P.wheelbase_m);
Pm = P; Pm.k_m_Nmprad = 15; Pm.c_m_Nmsprad = 0.6; Hm = frf(amr_model(Pm), fq, vr, P.wheelbase_m);

%% 4. blur statistics: speeds x floors, baseline mount
speeds = [0.5 1.0 1.5 2.0 2.5]; Tend = 40;
st = table();
for f = fnames
    [h, dh] = floor_profile(floors.(f), 11);
    for v = speeds
        [t, q] = simulate_ride(S, h, dh, v, Tend, dt, P.wheelbase_m);
        b = blur_from_ride(t, q(3, :), P);
        st = [st; table(f, v, median(b), prctile_(b, 95), prctile_(b, 99), max(b), ...
            'VariableNames', {'floor', 'speed', 'p50', 'p95', 'p99', 'max'})]; %#ok<AGROW>
    end
end
disp(st);
writetable(st, fullfile(resdir, 'm10b_blur_stats.csv'));

%% 5. mount design sweep (rough floor, 2.0 m/s, 20 s)
km = logspace(log10(10), log10(400), 14); cm = logspace(log10(0.02), log10(2), 14);
[h, dh] = floor_profile(floors.rough, 12); vs = 2.0; Ts = 20;
t = 0:dt:Ts; xf = vs * t; xr = xf - P.wheelbase_m;
w = [h(xf); h(xr); vs * dh(xf); vs * dh(xr)];
P95 = zeros(numel(cm), numel(km));
for i = 1:numel(km)
    for j = 1:numel(cm)
        Q = P; Q.k_m_Nmprad = km(i); Q.c_m_Nmsprad = cm(j);
        phi = ride_phi(amr_model(Q), w, dt);
        P95(j, i) = prctile_(blur_from_ride(t, phi, P), 95);
    end
end
ok = P95 <= TH.mount_blur_p95_target_px;
[~, ib] = min(abs(km - P.k_m_Nmprad)); [~, jb] = min(abs(cm - P.c_m_Nmsprad));
writetable(array2table(P95, 'VariableNames', compose('km_%.1f', km), 'RowNames', compose('cm_%.3f', cm)), ...
    fullfile(resdir, 'm10b_mount_sweep_p95.csv'), 'WriteRowNames', true);

%% figures
f7 = newfig('Position', [0 0 1500 560]); tl = tiledlayout(f7, 1, 2, 'TileSpacing', 'compact');
ax = nexttile(tl); bar(ax, S.modes'); set(ax, 'XTickLabel', compose('%.1f Hz: ', S.fn) + modeNames');
legend(ax, {'chassis heave z', 'chassis pitch \theta', 'mast pitch \phi'}, 'Location', 'northoutside', 'Orientation', 'horizontal');
ylabel(ax, 'relative modal amplitude'); title(ax, 'Mode shapes'); grid(ax, 'on');
ax = nexttile(tl); loglog(ax, fq, abs(H), 'Color', [0.12 0.25 0.47], 'LineWidth', 2); hold(ax, 'on');
loglog(ax, fq, abs(Hm), '--', 'Color', [0.85 0.45 0.10], 'LineWidth', 2);
xline(ax, S.fn, ':k'); grid(ax, 'on'); ylim(ax, [1e-2 1e4]); xlabel(ax, 'frequency (Hz)'); ylabel(ax, '|camera pitch rate / floor height| (rad s^{-1} m^{-1})');
legend(ax, {sprintf('baseline mount (k_m = %g N m/rad, c_m = %g)', P.k_m_Nmprad, P.c_m_Nmsprad), 'soft damped mount (k_m = 15, c_m = 0.6)'}, 'Location', 'southwest');
title(ax, sprintf('Floor-to-camera transmissibility at %.1f m/s', vr));
exportgraphics(f7, fullfile(figdir, 'fig10_7_modes_frf.png'), 'Resolution', 150); close(f7);

f8 = newfig('Position', [0 0 1000 560]); ax = axes(f8); hold(ax, 'on'); cl = [0.20 0.55 0.35; 0.12 0.37 0.66; 0.85 0.45 0.10];
for k = 1:numel(fnames)
    s = st.floor == fnames(k);
    plot(ax, st.speed(s), st.p95(s), '-o', 'Color', cl(k, :), 'LineWidth', 2, 'MarkerFaceColor', cl(k, :));
    plot(ax, st.speed(s), st.p50(s), ':', 'Color', cl(k, :), 'LineWidth', 1.5);
end
yline(ax, TH.mount_blur_p95_target_px, 'k--', '1 px'); grid(ax, 'on'); set(ax, 'YScale', 'log');
xlabel(ax, 'robot speed (m/s)'); ylabel(ax, 'vertical motion blur per frame (px)');
legend(ax, reshape([fnames + " floor, 95th percentile"; fnames + " floor, median"], 1, []), 'Location', 'northwest');
title(ax, sprintf('Camera motion blur, baseline mount, exposure %.0f ms', 1e3 * P.t_exp_s));
exportgraphics(f8, fullfile(figdir, 'fig10_8_blur_vs_speed.png'), 'Resolution', 150); close(f8);

f9 = newfig('Position', [0 0 900 700]); ax = axes(f9);
contourf(ax, km, cm, log10(P95), 16, 'LineColor', 'none'); hold(ax, 'on'); set(ax, 'XScale', 'log', 'YScale', 'log');
contour(ax, km, cm, P95, [1 1] * TH.mount_blur_p95_target_px, 'k', 'LineWidth', 2.5);
plot(ax, P.k_m_Nmprad, P.c_m_Nmsprad, 'wp', 'MarkerSize', 18, 'MarkerFaceColor', 'w');
cb = colorbar(ax); cb.Label.String = 'log_{10}(95th-percentile blur, px)';
xlabel(ax, 'mount torsional stiffness k_m (N m/rad)'); ylabel(ax, 'mount damping c_m (N m s/rad)');
title(ax, 'Camera-mount design: rough floor, 2.0 m/s (black line = 1 px; star = baseline)');
exportgraphics(f9, fullfile(figdir, 'fig10_9_mount_design.png'), 'Resolution', 150); close(f9);

f10 = newfig('Position', [0 0 900 480]); ax = axes(f10); hold(ax, 'on');
stem(ax, S.fd, ones(size(S.fd)), 'k', 'LineWidth', 2); stem(ax, peaks, 0.8 * ones(size(peaks)), 'Color', [0.85 0.45 0.10], 'LineWidth', 2);
xlabel(ax, 'frequency (Hz)'); set(ax, 'YTick', []); grid(ax, 'on'); xlim(ax, [0 max(S.fd) * 1.3]);
legend(ax, {'eigenvalues of A (damped)', 'FFT peaks of ode45 free response'}, 'Location', 'northwest');
title(ax, sprintf('V2 verification: max relative error %.2f%%', 100 * max(v2err)));
exportgraphics(f10, fullfile(figdir, 'fig10_10_verification_modes.png'), 'Resolution', 150); close(f10);

dec = struct('fn_Hz', S.fn', 'fd_Hz', S.fd', 'zeta', S.zeta', 'mode_names', modeNames, 'V2_peaks_Hz', peaks', ...
    'V2_max_rel_err', max(v2err), 'V2_pass', max(v2err) <= TH.V2_eig_vs_integration_freq_rel_err_max, ...
    'baseline_mount_p95_rough_2mps', P95(jb, ib), 'mounts_meeting_1px', nnz(ok), 'mounts_total', numel(ok), ...
    'best_mount', struct('k_m', km(find(any(P95 == min(P95(:)), 1), 1)), 'c_m', cm(find(any(P95 == min(P95(:)), 2), 1)), 'p95', min(P95(:))));
fid = fopen(fullfile(resdir, 'm10b_vibration.json'), 'w'); fwrite(fid, jsonencode(dec, 'PrettyPrint', true)); fclose(fid);
disp(dec);
end

function H = frf(S, fq, v, W)
%Camera pitch rate per metre of floor height, front input with the rear input delayed by W/v.
H = zeros(size(fq)); Cphi = [0 0 0 0 0 1];
for k = 1:numel(fq)
    w = 2 * pi * fq(k); e = exp(-1i * w * W / v);
    H(k) = Cphi * ((1i * w * eye(6) - S.A) \ (S.B * [1; e; 1i * w; 1i * w * e]));
end
end

function phi = ride_phi(S, w, dt)
E = expm([S.A S.B; zeros(4, 10)] * dt); Ad = E(1:6, 1:6); Bd = E(1:6, 7:10);
N = size(w, 2); x = zeros(6, 1); phi = zeros(1, N);
for k = 1:N - 1
    x = Ad * x + Bd * w(:, k); phi(k + 1) = x(3);
end
end

function p = prctile_(x, q)
%Percentile without the Statistics Toolbox (linear interpolation between order statistics).
x = sort(x(:)); n = numel(x); r = 1 + (n - 1) * q / 100;
p = x(floor(r)) + (r - floor(r)) * (x(min(ceil(r), n)) - x(floor(r)));
end

function n = mode_names(S)
%Name each mode by the coordinate holding most of its kinetic energy (M-weighted), so metres and radians compare.
[Vec, Lam] = eig(S.A); lam = diag(Lam); sel = find(imag(lam) > 0); [~, o] = sort(abs(lam(sel))); sel = sel(o);
lab = ["heave", "chassis pitch", "mast pitch"]; n = strings(1, numel(sel));
for k = 1:numel(sel), e = diag(S.M) .* abs(Vec(1:3, sel(k))).^2; [~, i] = max(e); n(k) = lab(i); end
end

function w = hann(N)
w = 0.5 * (1 - cos(2 * pi * (0:N - 1)' / (N - 1)));
end

function f = newfig(varargin)
f = figure('Visible', 'off', varargin{:});
try, theme(f, 'light'); catch, end
end
