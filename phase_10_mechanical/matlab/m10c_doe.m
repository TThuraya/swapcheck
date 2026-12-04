function m10c_doe()
%M10C_DOE Phase 10, milestone c: coupled perception-vibration-braking simulation, full factorial design of
%   experiments with ANOVA, safe speed with vibration, and an FMEA of the perception-motion chain.
root = fileparts(fileparts(mfilename('fullpath')));
P = load_params(root);
TH = jsondecode(fileread(fullfile(root, 'preregistration', 'thresholds.json')));
figdir = fullfile(root, 'figures'); resdir = fullfile(root, 'results');
floors = P.raw.vibration.floor_profiles;
dt = 1e-3;

%% V4: ANOVA code against a textbook worked example (Montgomery, battery life, 3 materials x 3 temperatures)
yb = [130 155 74 180 34 40 80 75 20 70 82 58 150 188 159 126 136 122 106 115 25 70 58 45 ...
      138 110 168 160 174 120 150 139 96 104 82 60]';
mat = kron((1:3)', ones(12, 1)); tmp = repmat(kron((1:3)', ones(4, 1)), 3, 1);
Av = anova_balanced(yb, [mat tmp], {'material', 'temperature'}, true);
ref = [10683.72; 39118.72; 9613.78; 18230.75];
v4err = max(abs(Av.SS(1:4) - ref) ./ ref);
fprintf('V4: ANOVA vs textbook SS, max rel. error %.2e\n', v4err); disp(Av);

%% detection curves per model, site and blur level
levels = [0 2 4 8]; tags = ["clean", "blur2", "blur4", "blur8"];
ids = ["REF", "Z07", "S1", "S5"]; names = ["B2 reference", "B0 benign", "B0 shortcut", "B0 repaired"];
gm = [16.939 2.069 2.069 2.069];
Bs = zeros(numel(ids), 2, numel(levels), 2); dmin = inf;
for l = 1:numel(levels)
    f = fullfile(resdir, sprintf('detection_%s.csv', tags(l))); o = detectImportOptions(f); o = setvartype(o, 'scene', 'string');
    T = readtable(f, o); dmin = min(dmin, min(T.dist_m));
    for i = 1:numel(ids)
        s = T.model == ids(i);
        Bs(i, 1, l, :) = fit_logistic(T.dist_m(s), T.det_home(s));
        Bs(i, 2, l, :) = fit_logistic(T.dist_m(s), T.det_new(s));
    end
end
pf2 = @(i, j) @(d, b) pdet_blur(d, b, squeeze(Bs(i, j, :, :)), levels, dmin);

%% blur time series per speed, floor, mount (90 s rides)
speeds = [1.9 2.2 2.5]; fn = ["smooth", "average", "rough"];
mounts = struct('name', {"baseline", "damped"}, 'k', {P.k_m_Nmprad, 15}, 'c', {P.c_m_Nmsprad, 0.6});
BL = cell(numel(speeds), numel(fn), numel(mounts));
for a = 1:numel(speeds)
    for b = 1:numel(fn)
        [h, dh] = floor_profile(floors.(fn(b)), 20 + b);
        for c = 1:numel(mounts)
            Q = P; Q.k_m_Nmprad = mounts(c).k; Q.c_m_Nmsprad = mounts(c).c;
            [t, q] = simulate_ride(amr_model(Q), h, dh, speeds(a), 90, dt, P.wheelbase_m);
            BL{a, b, c} = blur_from_ride(t, q(3, :), P);
        end
    end
end

%% full factorial: speed x floor x mount x model x site, replicates
R = TH.doe_replicates; rows = zeros(0, 6); Pc = [];
for a = 1:numel(speeds), for b = 1:numel(fn), for c = 1:numel(mounts), for i = 1:numel(ids), for j = 1:2
    for r = 1:R
        Pc(end+1, 1) = collision_prob_vib(speeds(a), pf2(i, j), BL{a, b, c}, gm(i) / P.throughput_gmacps, P, 2000, ...
            1e5 * a + 1e4 * b + 1e3 * c + 100 * i + 10 * j + r); %#ok<AGROW>
        rows(end+1, :) = [a b c i j r]; %#ok<AGROW>
    end
end, end, end, end, end
yT = asin(sqrt(Pc));                                  % variance-stabilising transform for proportions
fac = {'speed', 'floor', 'mount', 'model', 'site'};
A = anova_balanced(yT, rows(:, 1:5), fac, true);
disp(A);
D = array2table([rows Pc], 'VariableNames', [fac, {'replicate', 'P_collision'}]);
D.speed = speeds(D.speed)'; D.floor = fn(D.floor)'; D.mount = [mounts(D.mount).name]'; D.model = ids(D.model)'; siteNames = ["home", "new"]; D.site = siteNames(D.site)';
writetable(D, fullfile(resdir, 'm10c_doe_runs.csv')); writetable(A, fullfile(resdir, 'm10c_anova.csv'));

%% safe speed with vibration (rough floor), both mounts, vs no vibration
vgrid = 1.4:0.05:2.8; VS = zeros(numel(ids), 2, 3);   % 3: no vibration, baseline mount, damped mount
[h, dh] = floor_profile(floors.rough, 31);
for i = 1:numel(ids), for j = 1:2
    p2 = pf2(i, j); L = gm(i) / P.throughput_gmacps;
    for c = 0:2
        Pv = zeros(size(vgrid));
        for k = 1:numel(vgrid)
            if c == 0
                bs = zeros(1, 3000);
            else
                Q = P; Q.k_m_Nmprad = mounts(c).k; Q.c_m_Nmsprad = mounts(c).c;
                [t, q] = simulate_ride(amr_model(Q), h, dh, vgrid(k), 60, dt, P.wheelbase_m); bs = blur_from_ride(t, q(3, :), P);
            end
            Pv(k) = collision_prob_vib(vgrid(k), p2, bs, L, P, 3000, 7000 + 10 * k + c);
        end
        bad = find(Pv > P.P_target, 1); VS(i, j, c + 1) = vgrid(max([bad - 1, 1])) * ~isempty(bad) + vgrid(end) * isempty(bad);
    end
end, end
VT = table(ids', names', VS(:, 1, 1), VS(:, 1, 2), VS(:, 1, 3), VS(:, 2, 1), VS(:, 2, 2), VS(:, 2, 3), 'VariableNames', ...
    {'model', 'label', 'home_no_vib', 'home_rough_baseline', 'home_rough_damped', 'new_no_vib', 'new_rough_baseline', 'new_rough_damped'});
disp(VT); writetable(VT, fullfile(resdir, 'm10c_safe_speed_vibration.csv'));

%% FMEA (ratings 1-10; justification column cites the phase that supplies the evidence)
F = fmea_table();
writetable(F, fullfile(resdir, 'm10c_fmea.csv'));

%% figures
cl = [0.12 0.25 0.47; 0.20 0.55 0.35; 0.85 0.45 0.10; 0.10 0.60 0.60];
f11 = newfig('Position', [0 0 1600 420]); tl = tiledlayout(f11, 1, 5, 'TileSpacing', 'compact');
lv = {string(speeds), fn, [mounts.name], ids, ["home", "new"]};
for q = 1:5
    ax = nexttile(tl); m = accumarray(rows(:, q), Pc, [], @mean);
    plot(ax, 1:numel(m), 100 * m, '-o', 'LineWidth', 2, 'Color', [0.12 0.37 0.66], 'MarkerFaceColor', [0.12 0.37 0.66]);
    set(ax, 'XTick', 1:numel(m), 'XTickLabel', lv{q}); xlim(ax, [0.5 numel(m) + 0.5]); grid(ax, 'on');
    ylim(ax, [0, 100 * max(accumarray(rows(:, 1), Pc, [], @mean)) * 1.1]);
    title(ax, fac{q}); if q == 1, ylabel(ax, 'mean P(collision) (%)'); end
end
title(tl, 'Main effects on collision probability (full factorial, 3x3x2x4x2, 5 replicates)');
exportgraphics(f11, fullfile(figdir, 'fig10_11_main_effects.png'), 'Resolution', 150); close(f11);

f12 = newfig('Position', [0 0 1000 520]); ax = axes(f12); hold(ax, 'on');
for i = 1:numel(ids)
    m = [mean(Pc(rows(:, 4) == i & rows(:, 5) == 1)), mean(Pc(rows(:, 4) == i & rows(:, 5) == 2))];
    plot(ax, [1 2], 100 * m, '-o', 'LineWidth', 2.5, 'Color', cl(i, :), 'MarkerFaceColor', cl(i, :));
end
set(ax, 'XTick', [1 2], 'XTickLabel', {'home site (marking present)', 'new site (marking absent)'}); xlim(ax, [0.7 2.3]);
ylabel(ax, 'mean P(collision) (%)'); legend(ax, names, 'Location', 'northwest'); grid(ax, 'on');
title(ax, 'Interaction: model x site');
exportgraphics(f12, fullfile(figdir, 'fig10_12_interaction_model_site.png'), 'Resolution', 150); close(f12);

f13 = newfig('Position', [0 0 1000 560]); ax = axes(f13);
Ar = A(1:end-2, :); [~, o] = sort(Ar.eta2, 'descend'); Ar = Ar(o, :); top = min(10, height(Ar));
barh(ax, flipud(100 * Ar.eta2(1:top)), 'FaceColor', [0.12 0.37 0.66]);
set(ax, 'YTick', 1:top, 'YTickLabel', flipud(Ar.term(1:top))); grid(ax, 'on');
xlabel(ax, 'share of variance explained, \eta^2 (%)');
title(ax, sprintf('ANOVA of asin(sqrt(P_{collision})): error term %.1f%%', 100 * A.eta2(end-1)));
exportgraphics(f13, fullfile(figdir, 'fig10_13_anova_eta2.png'), 'Resolution', 150); close(f13);

f14 = newfig('Position', [0 0 1100 520]); ax = axes(f14);
bh = barh(ax, categorical(F.failure_mode, flipud(F.failure_mode)), [F.RPN_before F.RPN_after], 'grouped');
bh(1).FaceColor = [0.85 0.45 0.10]; bh(2).FaceColor = [0.12 0.37 0.66]; grid(ax, 'on');
legend(ax, {'before mitigation', 'after mitigation'}, 'Location', 'southeast'); xlabel(ax, 'risk priority number (S x O x D)');
title(ax, 'FMEA of the perception-motion chain');
exportgraphics(f14, fullfile(figdir, 'fig10_14_fmea.png'), 'Resolution', 150); close(f14);

f15 = newfig('Position', [0 0 1200 520]); ax = axes(f15);
bh = bar(ax, categorical(names, names), [VS(:, 2, 1) VS(:, 2, 2) VS(:, 2, 3)], 'grouped');
bh(1).FaceColor = [0.6 0.6 0.6]; bh(2).FaceColor = [0.85 0.45 0.10]; bh(3).FaceColor = [0.12 0.37 0.66];
ylabel(ax, 'maximum safe speed (m/s), new site'); grid(ax, 'on'); ylim(ax, [0 3]);
legend(ax, {'no vibration', 'rough floor, baseline mount', 'rough floor, damped mount'}, 'Location', 'northoutside', 'Orientation', 'horizontal');
exportgraphics(f15, fullfile(figdir, 'fig10_15_safe_speed_vibration.png'), 'Resolution', 150); close(f15);

dec = struct('V4_rel_err', v4err, 'V4_pass', v4err < 1e-3, 'top_terms', {Ar.term(1:min(6, height(Ar)))'}, ...
    'top_eta2', Ar.eta2(1:min(6, height(Ar)))', 'error_eta2', A.eta2(end-1), 'n_runs', numel(Pc));
fid = fopen(fullfile(resdir, 'm10c_decision.json'), 'w'); fwrite(fid, jsonencode(dec, 'PrettyPrint', true)); fclose(fid);
end

function p = pdet_blur(d, b, Bl, levels, dmin)
%Detection probability at distance d and blur b: logistic fits per blur level, linear in b between levels.
d = max(d, dmin); b = min(max(b, levels(1)), levels(end));
Pl = zeros([size(d) numel(levels)]);
for l = 1:numel(levels), Pl(:, :, l) = 1 ./ (1 + exp(-(Bl(l, 1) + Bl(l, 2) * d))); end
p = zeros(size(d));
for l = 1:numel(levels) - 1
    w = (b - levels(l)) / (levels(l + 1) - levels(l)); in = b >= levels(l) & b <= levels(l + 1);
    p(in) = (1 - w(in)) .* Pl(find(in) + (l - 1) * numel(d)) + w(in) .* Pl(find(in) + l * numel(d));
end
end

function F = fmea_table()
fm = ["Shortcut cue absent at new site"; "Capacity loss of smaller model"; "Inference latency delays braking"; ...
      "Camera vibration blur"; "Weather or lighting shift"; "Unnamed non-colour shortcut"];
eff = ["cart missed, collision"; "objects missed or mislabelled"; "late braking, longer stopping distance"; ...
       "degraded detection on rough floors"; "detection loss in fog, glare"; "cart missed, collision"];
S = [9; 8; 8; 6; 8; 9]; O = [6; 5; 3; 3; 4; 3]; D = [8; 3; 4; 6; 5; 9];
mit = ["SwapCheck stage 2 (named or discovered suspects) + Counterfactual Distillation"; ...
       "SwapCheck stage 1 accuracy and agreement screen"; "latency-aware safe-speed limit (M10a)"; ...
       "damped camera mount (M10b design sweep)"; "agreement screen (AUROC 0.85) + speed reduction"; ...
       "site acceptance test with exact counterfactuals; richer concept descriptors (future)"];
O2 = [3; 3; 3; 1; 4; 3]; D2 = [2; 2; 2; 3; 3; 6];
ev = ["phases 4, 7, 8; M10a"; "phases 2, 4"; "M10a"; "M10b"; "phase 3"; "limitation of phase 7"];
F = table(fm, eff, S, O, D, S .* O .* D, mit, O2, D2, S .* O2 .* D2, ev, 'VariableNames', ...
    {'failure_mode', 'effect', 'S', 'O', 'D', 'RPN_before', 'mitigation', 'O_after', 'D_after', 'RPN_after', 'evidence'});
end

function f = newfig(varargin)
f = figure('Visible', 'off', varargin{:});
try, theme(f, 'light'); catch, end
end
