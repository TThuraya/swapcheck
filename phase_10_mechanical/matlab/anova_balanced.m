function A = anova_balanced(y, X, names, inter)
%ANOVA_BALANCED Fixed-effects ANOVA for a balanced full-factorial design (core MATLAB, no toolbox).
%   y: responses (n x 1); X: factor levels (n x k, any numeric codes); names: k factor names;
%   inter: true to include all two-way interactions (higher-order terms pool into the error).
%   Returns a table: term, SS, df, MS, F, p, eta2 (SS / SS_total). F p-values from the F distribution via betainc.
y = y(:); n = numel(y); k = size(X, 2); g = mean(y);
SStot = sum((y - g).^2);
terms = {}; SS = []; DF = [];
codes = zeros(n, k); L = zeros(1, k);
for j = 1:k
    [~, ~, codes(:, j)] = unique(X(:, j)); L(j) = max(codes(:, j));
    m = accumarray(codes(:, j), y, [], @mean); c = accumarray(codes(:, j), 1);
    terms{end+1} = names{j}; SS(end+1) = sum(c .* (m - g).^2); DF(end+1) = L(j) - 1; %#ok<AGROW>
end
if nargin > 3 && inter
    for a = 1:k
        for b = a+1:k
            mab = accumarray([codes(:, a) codes(:, b)], y, [L(a) L(b)], @mean);
            cab = accumarray([codes(:, a) codes(:, b)], 1, [L(a) L(b)]);
            ma = accumarray(codes(:, a), y, [], @mean); mb = accumarray(codes(:, b), y, [], @mean);
            r = mab - ma - mb' + g;
            terms{end+1} = [names{a} ' x ' names{b}]; SS(end+1) = sum(cab(:) .* r(:).^2); %#ok<AGROW>
            DF(end+1) = (L(a) - 1) * (L(b) - 1); %#ok<AGROW>
        end
    end
end
SSe = SStot - sum(SS); DFe = n - 1 - sum(DF); MSe = SSe / DFe;
MS = SS ./ DF; F = MS / MSe;
p = 1 - betainc(DF .* F ./ (DF .* F + DFe), DF / 2, DFe / 2);
A = table([terms'; {'error'}; {'total'}], [SS'; SSe; SStot], [DF'; DFe; n - 1], [MS'; MSe; NaN], [F'; NaN; NaN], ...
    [p'; NaN; NaN], [SS' / SStot; SSe / SStot; 1], 'VariableNames', {'term', 'SS', 'df', 'MS', 'F', 'p', 'eta2'});
end
