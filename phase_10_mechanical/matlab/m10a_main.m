function m10a_main()
%M10A_MAIN Phase 10, milestone a: stopping distance and maximum safe speed per perception model.
%   Run from MATLAB:  cd phase_10_mechanical/matlab; m10a_main
%   or headless:      matlab -batch "cd('phase_10_mechanical/matlab'); m10a_main"
%   Reads  results/detection_clean.csv (scripts/phase10_detection.py)
%   Writes results/m10a_*.csv, results/m10a_decision.json, figures/fig10_*.png
root = fileparts(fileparts(mfilename('fullpath')));
P = load_params(root);
TH = jsondecode(fileread(fullfile(root, 'preregistration', 'thresholds.json')));
T = readtable(fullfile(root, 'results', 'detection_clean.csv'), 'TextType', 'string');
figdir = fullfile(root, 'figures'); if ~exist(figdir, 'dir'), mkdir(figdir); end
resdir = fullfile(root, 'results');

ids = ["REF", "Z10", "Z07", "S1", "Z06", "S5"];
names = ["B2 reference", "B2 benign (seed 2)", "B0 benign", "B0 shortcut", "B0 shortcut, int4", "B0 repaired (CFD)"];
cols = [0.12 0.25 0.47; 0.45 0.62 0.85; 0.20 0.55 0.35; 0.85 0.45 0.10; 0.70 0.15 0.15; 0.10 0.60 0.60];
sites = ["home", "new"];
dmin = min(T.dist_m); dmax = max(T.dist_m);

%% 1. detection model: logistic p(d) per model and site
B = zeros(numel(ids), 2, 2); gm = zeros(numel(ids), 1);
for i = 1:numel(ids)
    s = T.model == ids(i); gm(i) = T.gmacs(find(s, 1));
    B(i, 1, :) = fit_logistic(T.dist_m(s), T.det_home(s));
    B(i, 2, :) = fit_logistic(T.dist_m(s), T.det_new(s));
end
logi = @(b, d) 1 ./ (1 + exp(-(b(1) + b(2) * d)));
pf = @(i, j) @(d) logi(squeeze(B(i, j, :)), max(d, dmin));   % below the data range: hold the nearest value

%% 2. verification V1: Monte Carlo vs closed form for an ideal detector (p = 1 inside R)
R = 4.0; Lv = gm(3) / P.throughput_gmacps; vv = 0.2:0.05:3.0;
ideal = @(d) double(d <= R);
Pmc = arrayfun(@(v) collision_prob(v, ideal, Lv, P, TH.mc_approaches_per_speed, 7), vv);
Pan = collision_prob_analytic(vv, R, Lv, P);
cross = @(Pv) interp1(Pv(:) + (1:numel(Pv))' * 1e-9, vv(:), P.P_target, 'linear');
v1_mc = cross(cummax(Pmc)); v1_an = cross(cummax(Pan));
v1_err = abs(v1_mc - v1_an) / v1_an;
fprintf('V1: v at P=%.2f  Monte Carlo %.3f  closed form %.3f  rel err %.4f  (max |dP| %.3f)\n', ...
    P.P_target, v1_mc, v1_an, v1_err, max(abs(Pmc - Pan)));

%% 3. safe speed per model and site
vgrid = P.speeds_mps(1):P.speeds_mps(3):P.speeds_mps(2);
Vs = zeros(numel(ids), 2); PC = zeros(numel(ids), 2, numel(vgrid));
for i = 1:numel(ids)
    L = gm(i) / P.throughput_gmacps;
    for j = 1:2
        [Vs(i, j), PC(i, j, :)] = safe_speed(vgrid, pf(i, j), L, P, TH.mc_approaches_per_speed, 100 * i + j);
    end
    fprintf('%-4s L = %5.1f ms  f_eff = %4.1f Hz  safe speed home %.2f m/s  new %.2f m/s\n', ids(i), 1e3 * L, ...
        min(P.f_cam_hz, 1 / L), Vs(i, 1), Vs(i, 2));
end
chg = (Vs(:, 2) - Vs(:, 1)) ./ Vs(:, 1);

%% 4. H10a (stated before the run)
iS1 = find(ids == "S1"); ben = ismember(ids, ["REF", "Z10", "Z07"]);
h10a = chg(iS1) <= -TH.H10a_shortcut_new_site_drop_min && all(abs(chg(ben)) < TH.H10a_benign_change_max);

%% 5. tornado sensitivity (S1 at the new site, REF at home)
pn = ["mu", "a_max_mps2", "t_act_s", "d_standoff_m", "f_cam_hz", "throughput_gmacps", "k_confirm", "rho_frame"];
cases = [iS1 2; 1 1]; TOR = zeros(size(cases, 1), numel(pn), 2);
for c = 1:size(cases, 1)
    i = cases(c, 1); j = cases(c, 2);
    for q = 1:numel(pn)
        g = group_of(P.raw, pn(q)); rng_ = P.raw.(g).(pn(q)).range;
        for e = 1:2
            Q = P; Q.(pn(q)) = rng_(e);
            [TOR(c, q, e), ~] = safe_speed(vgrid, pf(i, j), gm(i) / Q.throughput_gmacps, Q, 2000, 900 + 10 * q + e);
        end
    end
end

%% 6. figures
dd = linspace(dmin, dmax, 100); edges = linspace(dmin, dmax, 9);
f1 = newfig( 'Position', [0 0 1500 820]); tl = tiledlayout(f1, 2, 3, 'TileSpacing', 'compact');
for i = 1:numel(ids)
    ax = nexttile(tl); hold(ax, 'on'); s = T.model == ids(i);
    for j = 1:2
        y = T.(sprintf('det_%s', sites(j)))(s); d = T.dist_m(s);
        [cx, r, lo, hi] = binned(d, y, edges);
        mk = {'o', 's'}; ls = {'-', '--'};
        errorbar(ax, cx, r, r - lo, hi - r, mk{j}, 'Color', cols(i, :), 'MarkerFaceColor', cols(i, :) * (j == 1) + [1 1 1] * (j == 2), 'LineStyle', 'none');
        fh = pf(i, j);
        plot(ax, dd, fh(dd), ls{j}, 'Color', cols(i, :), 'LineWidth', 1.8);
    end
    ylim(ax, [0.4 1.02]); xlim(ax, [1.4 5.7]); grid(ax, 'on');
    title(ax, names(i)); xlabel(ax, 'distance to cart (m)'); ylabel(ax, 'P(detect per frame)');
    if i == 1, legend(ax, {'home: binned', 'home: fit', 'new site: binned', 'new site: fit'}, 'Location', 'southwest'); end
end
title(tl, 'Per-frame cart detection vs distance (home = floor marking present; new site = marking removed)');
exportgraphics(f1, fullfile(figdir, 'fig10_1_detection_vs_distance.png'), 'Resolution', 150); close(f1);

f2 = newfig( 'Position', [0 0 1500 560]); tl = tiledlayout(f2, 1, 2, 'TileSpacing', 'compact');
for j = 1:2
    ax = nexttile(tl); hold(ax, 'on');
    for i = 1:numel(ids), semilogy(ax, vgrid, max(squeeze(PC(i, j, :)), 1e-4), 'Color', cols(i, :), 'LineWidth', 2); end
    yline(ax, P.P_target, 'k--', 'P_{target} = 1%'); set(ax, 'YScale', 'log'); ylim(ax, [1e-4 1]); grid(ax, 'on');
    xlabel(ax, 'robot speed (m/s)'); ylabel(ax, 'P(collision) per approach'); title(ax, sprintf('%s site', sites(j)));
    if j == 1, legend(ax, names, 'Location', 'southeast'); end
end
exportgraphics(f2, fullfile(figdir, 'fig10_2_collision_vs_speed.png'), 'Resolution', 150); close(f2);

f3 = newfig( 'Position', [0 0 1100 520]); ax = axes(f3);
bh = bar(ax, categorical(names, names), Vs, 'grouped'); bh(1).FaceColor = [0.12 0.37 0.66]; bh(2).FaceColor = [0.85 0.45 0.10];
ylabel(ax, 'maximum safe speed (m/s)'); legend(ax, {'home site (marking present)', 'new site (marking absent)'}, 'Location', 'northoutside', 'Orientation', 'horizontal');
grid(ax, 'on'); for j = 1:2, text(ax, bh(j).XEndPoints, bh(j).YEndPoints + 0.04, compose('%.2f', Vs(:, j)), 'HorizontalAlignment', 'center'); end
title(ax, sprintf('Safe speed at P(collision) <= %.0f%% (throughput %d GMAC/s, a = %.1f m/s^2)', 100 * P.P_target, P.throughput_gmacps, min(P.mu * P.g, P.a_max_mps2)));
exportgraphics(f3, fullfile(figdir, 'fig10_3_safe_speed.png'), 'Resolution', 150); close(f3);

f4 = newfig( 'Position', [0 0 1500 560]); tl = tiledlayout(f4, 1, 2, 'TileSpacing', 'compact');
ctitle = [sprintf("%s, new site", names(iS1)), sprintf("%s, home site", names(1))]; base = [Vs(iS1, 2), Vs(1, 1)];
for c = 1:2
    ax = nexttile(tl); hold(ax, 'on');
    lo = squeeze(TOR(c, :, 1)) - base(c); hi = squeeze(TOR(c, :, 2)) - base(c);
    [~, o] = sort(max(abs(lo), abs(hi)));
    barh(ax, 1:numel(pn), lo(o), 'FaceColor', [0.45 0.62 0.85]); barh(ax, 1:numel(pn), hi(o), 'FaceColor', [0.85 0.45 0.10]);
    set(ax, 'YTick', 1:numel(pn), 'YTickLabel', strrep(pn(o), '_', '\_')); xline(ax, 0, 'k-');
    m_ = max(abs([lo hi])) * 1.15 + 0.02; xlim(ax, [-m_ m_]);
    xlabel(ax, sprintf('change in safe speed (m/s) from %.2f', base(c))); title(ax, ctitle(c)); grid(ax, 'on');
    if c == 1, legend(ax, {'parameter at low end', 'parameter at high end'}, 'Location', 'southeast'); end
end
exportgraphics(f4, fullfile(figdir, 'fig10_4_tornado.png'), 'Resolution', 150); close(f4);

f5 = newfig( 'Position', [0 0 900 520]); ax = axes(f5); hold(ax, 'on');
plot(ax, vv, Pan, 'k-', 'LineWidth', 2); plot(ax, vv, Pmc, 'o', 'Color', [0.85 0.45 0.10]);
xlabel(ax, 'robot speed (m/s)'); ylabel(ax, 'P(collision)'); grid(ax, 'on');
legend(ax, {'closed form', 'Monte Carlo (4000 approaches per speed)'}, 'Location', 'northwest');
title(ax, sprintf('V1 verification: ideal detector, range %.1f m, B0 latency (rel. error at P=1%%: %.2f%%)', R, 100 * v1_err));
exportgraphics(f5, fullfile(figdir, 'fig10_5_verification.png'), 'Resolution', 150); close(f5);

f6 = newfig( 'Position', [0 0 1000 560]); ax = axes(f6); hold(ax, 'on');
a = min(P.mu * P.g, P.a_max_mps2); vs6 = linspace(0, 3, 100);
for i = [1 3]
    L = gm(i) / P.throughput_gmacps; fe = min(P.f_cam_hz, 1 / L);
    Tr = 1 / fe + (P.k_confirm - 1) / fe + L + P.t_act_s;
    plot(ax, vs6, vs6 * Tr + vs6.^2 / (2 * a) + P.d_standoff_m, 'Color', cols(i, :), 'LineWidth', 2);
    plot(ax, vs6, vs6 * Tr + P.d_standoff_m, ':', 'Color', cols(i, :), 'LineWidth', 1.5);
end
xlabel(ax, 'robot speed (m/s)'); ylabel(ax, 'distance needed to stop (m)'); grid(ax, 'on');
legend(ax, {sprintf('B2 (%.0f ms): total', 1e3 * gm(1) / P.throughput_gmacps), 'B2: reaction part', ...
    sprintf('B0 (%.0f ms): total', 1e3 * gm(3) / P.throughput_gmacps), 'B0: reaction part'}, 'Location', 'northwest');
title(ax, 'Worst-case stopping distance = v T_{reaction} + v^2/(2a) + standoff');
exportgraphics(f6, fullfile(figdir, 'fig10_6_stopping_distance.png'), 'Resolution', 150); close(f6);

%% 7. results
out = table(ids', names', gm, 1e3 * gm / P.throughput_gmacps, squeeze(B(:, 1, 1)), squeeze(B(:, 1, 2)), squeeze(B(:, 2, 1)), squeeze(B(:, 2, 2)), ...
    Vs(:, 1), Vs(:, 2), chg, 'VariableNames', {'model', 'label', 'gmacs', 'latency_ms', 'b0_home', 'b1_home', 'b0_new', 'b1_new', ...
    'v_safe_home', 'v_safe_new', 'rel_change'});
writetable(out, fullfile(resdir, 'm10a_safe_speed.csv'));
tor = table(); for c = 1:2, for q = 1:numel(pn)
    tor = [tor; table(ctitle(c), pn(q), base(c), TOR(c, q, 1), TOR(c, q, 2), 'VariableNames', {'case', 'parameter', 'v_base', 'v_low', 'v_high'})]; %#ok<AGROW>
end, end
writetable(tor, fullfile(resdir, 'm10a_tornado.csv'));
dec = struct('V1_rel_err', v1_err, 'V1_pass', v1_err <= TH.V1_mc_vs_closed_form_rel_err_max, ...
    'H10a_confirmed', h10a, 'shortcut_rel_change', chg(iS1), 'benign_rel_change', chg(ben)', ...
    'safe_speed_home', Vs(:, 1)', 'safe_speed_new', Vs(:, 2)', 'models', ids, 'P_target', P.P_target, ...
    'matlab_version', version);
fid = fopen(fullfile(resdir, 'm10a_decision.json'), 'w'); fwrite(fid, jsonencode(dec, 'PrettyPrint', true)); fclose(fid);
disp(out); fprintf('H10a confirmed: %d\n', h10a);
end

function f = newfig(varargin)
%Invisible figure in the light theme (R2025a+ defaults to the desktop theme).
f = figure('Visible', 'off', varargin{:});
try, theme(f, 'light'); catch, end
end

function g = group_of(raw, name)
for g0 = ["vehicle", "perception", "safety", "vibration"]
    if isfield(raw.(g0), name), g = g0; return; end
end
error('parameter %s not found', name);
end

function [cx, r, lo, hi] = binned(d, y, edges)
%Binned detection rate with Wilson 95% interval.
k = numel(edges) - 1; cx = zeros(k, 1); r = cx; lo = cx; hi = cx; z = 1.96;
for i = 1:k
    s = d >= edges(i) & d < edges(i + 1) + (i == k) * 1e-9; n = sum(s); x = sum(y(s));
    cx(i) = mean(edges(i:i + 1)); p = x / max(n, 1);
    den = 1 + z^2 / n; c = (p + z^2 / (2 * n)) / den; w = z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2)) / den;
    r(i) = p; lo(i) = c - w; hi(i) = c + w;
end
end
