function [b, nll] = fit_logistic(d, y)
%FIT_LOGISTIC Maximum-likelihood logistic regression p(d) = 1 / (1 + exp(-(b(1) + b(2) d))).
%   d: distances (m), y: 0/1 detection outcomes. Core MATLAB only (fminsearch).
d = d(:); y = y(:);
f = @(b) negll(b, d, y);
opts = optimset('TolX', 1e-8, 'TolFun', 1e-10, 'MaxFunEvals', 2e4, 'MaxIter', 2e4);
b = fminsearch(f, [2; -0.3], opts);
nll = f(b);
end

function v = negll(b, d, y)
p = 1 ./ (1 + exp(-(b(1) + b(2) * d)));
p = min(max(p, 1e-9), 1 - 1e-9);
v = -sum(y .* log(p) + (1 - y) .* log(1 - p));
end
