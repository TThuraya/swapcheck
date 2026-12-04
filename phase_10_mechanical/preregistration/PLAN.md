# Phase 10 plan: mechanical extension (MATLAB)

Frozen 2026-10-20, before any phase 10 result exists. Assumed parameters: `params.json`. Pass and fail rules:
`thresholds.json`.

## Why this phase exists

SwapCheck judges a perception model by what it sees. A warehouse robot is a machine, though, and a missed cart
is a collision. A faster, smaller model also reacts sooner. Phase 10 turns every perception result into an
engineering quantity that a mechanical or safety engineer works with:
- the **maximum safe speed** of the robot with that model, at the home site and at a new site;
- its **sensitivity to vibration** from the floor and the camera mount;
- a **structured test plan and risk analysis**.

## Tools

- **MATLAB R2026b, core only.** Simulink and the Statistics Toolbox are licensed but not installed. Everything
  here uses core MATLAB: `ode45`, `expm`, `eig`, `fft`, `conv2`, `betainc` for the F distribution, and plotting.
  Python (PyTorch) is still used for one job only: running the segmentation models on images.
- **Simulink (optional, M10b).** If the user installs Simulink from the Add-On Explorer, the vibration model is
  rebuilt as a Simulink block diagram and checked against the MATLAB version.

## Milestones and gates

### M10a: stopping distance and safe speed

1. **Perception data (Python).** Use the 800 lab v3 test scenes that are rendered with and without the floor
   marking at an identical pose. For each scene with a cart, and for each model:
   - the true camera-to-cart distance, from the scene metadata;
   - whether the cart is detected (at least 50% of the true cart pixels labelled cart) when the marking is present
     (the "home site") and when it is removed (the "new site").

   Models:
   - REF (B2, the teacher);
   - Z07 (B0, benign);
   - Z10 (B2, benign, second seed);
   - S1 (B0 trained on correlated data, the shortcut model);
   - Z06 (S1 at int4);
   - S5 (B0 repaired by Counterfactual Distillation).

   Per-model compute (GMACs) comes from the audit record.
2. **Detection model (MATLAB).** Fit a logistic curve of detection probability against distance, per model and site.
3. **Vehicle and braking model (MATLAB).**
   - The robot drives at constant speed `v` towards a stationary cart.
   - The camera delivers a frame every `1/f_cam`; each frame is processed after the model's latency
     `L = GMACs / throughput`.
   - The robot brakes after `k` consecutive detections plus the actuator delay `t_act`.
   - Deceleration is `a = min(mu g, a_max)`.
   - The robot collides if it cannot stop more than `d_standoff` before the cart.
   - Monte Carlo over the start phase and the detection outcomes gives `P_collision(v)`.
   - Safe speed: the largest `v` with `P_collision <= P_target`.
4. **Verification.** With detection certain (p = 1), the simulated collision boundary must match the closed form
   `v_max = a (-T + sqrt(T^2 + 2 (R - d_standoff) / a))`.
5. **Sensitivity analysis.** A one-at-a-time tornado over every assumed parameter in `params.json`.

**Gate M10a** (thresholds in `thresholds.json`):
- V1: Monte Carlo vs closed form agree within 2%.
- H10a (prediction stated before the run): the shortcut model's safe speed at the new site is at least 30% lower
  than at the home site, while REF and the benign models change by less than 10%.

  If H10a fails, it is reported as not confirmed, and phase 10 continues.

### M10b: vibration and camera motion blur

1. **Model.** A 3-degree-of-freedom pitch-plane model (MATLAB, state space):
   - chassis heave `z`;
   - chassis pitch `theta`;
   - camera-mast pitch `phi`, joined to the chassis by a torsional spring and damper (`k_m`, `c_m`).

   Two wheel contacts (stiffness `k_w`, damping `c_w`) follow the floor profile, the rear wheel delayed by
   `wheelbase / v`.
2. **Floor.** Three profiles, from smooth to rough:
   - random roughness, with a spatial PSD of ISO 8608 shape scaled to warehouse floor flatness;
   - plus slab joints (a step of height `h_j` every `L_j` metres).
3. **Outputs.**
   - Natural frequencies (`eig`) and the floor-to-camera transmissibility.
   - Camera pitch rate during the exposure, giving the blur length `b = f_px * |omega| * t_exp` in pixels
     (`f_px = 261` for the lab camera: 320 px wide, 1.1 rad field of view).
   - The blur distribution per speed, floor and mount.
4. **Mount design.** A sweep of `k_m` and `c_m` for a mount that keeps the 95th-percentile blur at or below 1 px.
5. **Re-test.** Apply vertical motion-blur kernels (MATLAB `conv2`) to the test images at four blur levels.
   Re-measure each model's detection (Python), and feed the curves back into M10a: the safe speed with vibration.

**Gate M10b:**
- V2: the time integration of the free response matches the `eig` frequencies within 2%.
- V3: the blur kernel preserves image energy (sum = 1).
- H10b (exploratory, stated in advance): the B0 models lose more detection under blur than REF.

### M10c: design of experiments and FMEA

1. **Full factorial design.**
   - Factors: speed (3 levels), floor (3), mount (2), model (4: REF, Z07, S1, S5) and site (2), giving 144 cells.
   - Response: `P_collision`, from the coupled M10a + M10b simulation.
   - Five Monte Carlo replicates per cell.
2. **ANOVA (core MATLAB).** Main effects and two-way interactions, with F tests and effect sizes (eta squared).
3. **FMEA.** Failure modes of the perception–motion chain:
   - shortcut reliance;
   - vibration blur;
   - inference latency;
   - capacity loss;
   - weather;
   - an unnamed, undiscovered shortcut.

   Each failure mode gets severity, occurrence and detection ratings and a risk priority number (RPN), with the
   mitigation (SwapCheck check, mount design, speed limit) and the RPN after mitigation.

**Gate M10c:**
- V4: the ANOVA code reproduces a textbook worked example exactly.
- Report which factors explain most of the variance in `P_collision`.

### M10d: integration

- Add a `mechanical` section to the SwapCheck decision record: safe speed at the home and new site, and the blur
  tolerance.
- Add a "maximum safe speed" tile to the report.
- Write the results into the paper as new sections, a mechanical setup and results, plus the FMEA in the appendix.
- Update the evidence log and the changelog.

## What is assumed, and how it is handled

The vehicle parameters, such as mass, friction, deceleration limit, actuator delay, frame rate, compute
throughput and wheel and mount stiffness, are engineering assumptions for a typical indoor AMR, not measurements
of a specific robot. Each one is listed in `params.json` with its range, and the tornado analysis shows how much
each one moves the result. Safe speeds are therefore reported as model outputs under these assumptions, never as
a compliance claim. ISO 3691-4 is cited as the context for stopping requirements only.

## Amendment 1 (2026-10-20, before any M10a result)

Consecutive frames see almost the same scene, so their detection outcomes are correlated. Independent frames would
make even a weak detector look safe. Detection outcomes are therefore drawn from a Gaussian AR(1) copula with
frame-to-frame correlation `rho_frame`: base 0.9, and the tornado analysis includes the range [0, 0.98].
