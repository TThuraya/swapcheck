function b = blur_from_ride(t, phi, Pp, transient_s)
%BLUR_FROM_RIDE Vertical motion-blur length (pixels) of every camera frame during a ride.
%   A frame starting at t_k sweeps the camera pitch from phi(t_k) to phi(t_k + t_exp); the image of a distant
%   point moves f_px * |delta phi| pixels. Frames start every 1/f_cam; the first transient_s seconds are skipped.
if nargin < 4, transient_s = 1.0; end
tk = transient_s:1 / Pp.f_cam_hz:(t(end) - Pp.t_exp_s);
p0 = interp1(t, phi, tk); p1 = interp1(t, phi, tk + Pp.t_exp_s);
b = Pp.f_px * abs(p1 - p0);
end
