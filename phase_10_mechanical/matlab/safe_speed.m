function [vSafe, Pc] = safe_speed(vgrid, pfun, L, P, N, seed)
%SAFE_SPEED Largest speed on vgrid whose collision probability, and that of every slower speed, is <= P_target.
if nargin < 6, seed = 1; end
Pc = zeros(size(vgrid));
for i = 1:numel(vgrid)
    Pc(i) = collision_prob(vgrid(i), pfun, L, P, N, seed + i);
end
ok = Pc <= P.P_target;
firstBad = find(~ok, 1);
if isempty(firstBad)
    vSafe = vgrid(end);
elseif firstBad == 1
    vSafe = 0;
else
    vSafe = vgrid(firstBad - 1);
end
end
