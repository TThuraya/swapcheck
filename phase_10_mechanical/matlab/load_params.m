function P = load_params(root)
%LOAD_PARAMS Baseline engineering parameters (struct of base values) from preregistration/params.json.
%   P = load_params(root) returns a flat struct: P.mu, P.a_max_mps2, ... and P.raw (the decoded JSON).
raw = jsondecode(fileread(fullfile(root, 'preregistration', 'params.json')));
P = struct('raw', raw);
groups = {'vehicle', 'perception', 'safety', 'vibration'};
for g = groups
    S = raw.(g{1});
    f = fieldnames(S);
    for i = 1:numel(f)
        v = S.(f{i});
        if isstruct(v) && isfield(v, 'base')
            P.(f{i}) = v.base;
        elseif isnumeric(v)
            P.(f{i}) = v;
        end
    end
end
P.g = 9.81;
end
