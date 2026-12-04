function k = motion_blur_kernel(L)
%MOTION_BLUR_KERNEL Vertical linear motion-blur point spread function of length L pixels (column vector).
%   Uniform over L pixels; a fractional length puts the remainder equally at both ends. sum(k) = 1.
if L <= 1
    k = 1; return
end
n = floor(L); r = L - n;
if mod(n, 2) == 0, n = n - 1; r = r + 1; end      % odd core keeps the kernel centred
k = ones(n, 1);
if r > 0, k = [r / 2; k; r / 2]; end
k = k / sum(k);
end
