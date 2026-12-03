# Long runs of the four-vortex flow: PPa and GMa (2026-12-02 / 03, Linux)

Four-vortex flow, n = 5000, the three centroidal layouts (`yesweights/{uniform,band2,radial}_5k_4vort_centroidal.pp`),
U = U0 = 0.1, h = 1/sqrt(n) = 0.0141, h/U0 = 0.1415; runs to t = 20, about two revolutions of the vortex cores
(period 1/U = 10). Gaps |c_i - q_i| of the diagram used by each step, in units of h; "rms" and "largest" are the
volume-weighted rms gap and the largest gap of each step, averaged over the steps (and the maximum over the steps
where stated). K = sum Vbar |v|^2. All runs with runPP2D (`build/runPP2D`), settings in each run's `run.txt` /
`param.txt`.

Data: `experiments/pp2d/data/ppa-long-runs-energy.tgz` (31 PP runs) and `gm-long-runs-energy.tgz` (13 GM runs):
energy.csv (per step: t, kinetic, potential, total, quantization, centroidResidual, iterations, maxCentroidGap, ...),
timing.csv, run.txt, param.txt and the log of each run. Frames (for re-renders) in `experiments/pp2d/runs/`
(git-ignored), videos in `/pixar/ws/users/fernando/sweeps-videos/`.

## 1. Power Particles (PP0 = diagram of F, PPa = diagram of G_alpha)

Rule for alpha: alpha = c h / (dt U0) (latex/flow.tex, eq:flow-pp-alpha).

### dt = 0.01 (runs `pp-video-uniform`, `ppa-video-uniform-a*`, `video5-*`, `video2-*`)

| layout | alpha | c | reaches | rms | largest | K(20)/K0 |
|---|---|---|---|---|---|---|
| uniform | 0 | 0 | t = 20 | 0.0068 | 0.052 (max 0.117) | 0.936 |
| uniform | 1 | 0.07 | t = 20 | 0.0051 | 0.035 | 0.934 |
| uniform | 2 | 0.14 | t = 20 | 0.0043 | 0.028 | 0.932 |
| uniform | 4 | 0.28 | t = 20 | 0.0036 | 0.023 | 0.927 |
| uniform | 8 | 0.57 | t = 20 | 0.0032 | 0.019 (max 0.062) | 0.912 |
| uniform | 16 | 1.13 | fails t = 2.10 (damping failed) | | | |
| uniform | 32 | 2.26 | fails t = 2.05 (damping failed) | | | |
| band | 0 / 8 | 0 / 0.57 | t = 20 | 0.0072 / 0.0035 | 0.056 / 0.022 | 0.925 / 0.898 |
| radial | 0 / 8 | 0 / 0.57 | t = 20 | 0.0057 / 0.0029 | 0.041 / 0.015 | 0.939 / 0.922 |

PP8 vs PP0: rms 2.0-2.1x smaller, largest 2.6-2.8x smaller (over t <= 1: 4.7x for the rms, uniform). Newton
iterations 2.1 vs 1.1 per step; G_alpha solve about 3.6x the F solve per step (six concurrent runs).

### dt = 0.02 (runs `vid02-*`, `fig02-uniform-*`)

| layout | alpha | c | reaches | rms | largest | K(20)/K0 |
|---|---|---|---|---|---|---|
| uniform | 0 | 0 | t = 20 | 0.0099 | 0.068 | 0.905 |
| uniform | 0.5 / 1 / 2 | 0.07 / 0.14 / 0.28 | t = 20 | 0.0083 / 0.0074 / 0.0065 | 0.057 / 0.049 / 0.042 | 0.904 / 0.903 / 0.900 |
| uniform | 4 | 0.57 | t = 20 | 0.0057 | 0.037 | 0.891 |
| uniform | 8 | 1.13 | fails t = 2.16 (damping failed) | | | |
| band | 0 / 4 | | t = 20 | 0.0105 / 0.0062 | 0.076 / 0.041 | 0.897 / 0.880 |
| radial | 0 / 4 | | t = 20 | 0.0086 / 0.0052 | 0.054 / 0.029 | 0.908 / 0.898 |

**The alpha limit of PPa on long runs is set by c:** c ~ 0.57 completes two revolutions at both time steps,
c >= 1.13 stalls at t ~ 2.1 at both (up to t = 1, alpha = 64, c = 4.5, completes at dt = 0.01). The extra dissipation
of the softened diagram grows with c (K(20): -2.4 points at c = 0.57, dt = 0.01; -1.4 at dt = 0.02; <= 0.3 for
c <= 0.14); doubling dt costs both diagrams more (PP0: 0.936 -> 0.905).

Figures: `latex/figures/flow-ppa-long-alpha{,-dt0.02}.pdf` (frames at t = 20, gap colour scale 0-0.02 h),
`flow-ppa-long-energy.pdf` (K(t)/K0, both dt). Videos: `pp0-vs-pp8-*` (dt = 0.01), `pp0-vs-pp4-*-dt0.02`.

## 2. GM and GMa

GM: v += kappa dt (c - q), kappa = 1/eps^2, on the diagram of F. GMa: the diagram of G_alpha at q,
v += kappa (1 + alpha) dt (c - q). Stability: dt < 2 eps / sqrt(1 + alpha) (eq:softened-time-step).

### 2.1 Findings of the investigation (uniform unless stated)

1. **Energy measurement (fixed in `src/core`, 2026-12-03).** The logged GMa potential was kappa (Q + R) instead of the
   potential of G_alpha. Now `Integrator::_Measure` uses `GetDiagramPotential()` (GMa and the softened integrator):
   U = kappa (sum_i int_{C_i} |x - p_i|^2 - (1 + 1/alpha) sum_i Vbar_i |u_i|^2) = max G_alpha / eps^2
   (eq:flow-sup-convolution); it equals kappa (Q + (1 + alpha) R) to 1e-11 at the maximizer. GM and PP unchanged.
2. **The GMa force is exact.** Central differences of Phi_alpha (solves to 1e-12, delta = 1e-6) agree with the step's
   force 2 (1 + alpha) Vbar (q - c) to 1e-8 .. 2.5e-6 relative, in random directions and over the 50 largest-gap
   particles, at mid-run states (alpha = 3 and 8). Checker: `/scratch/tmp/gacheck/checkGaGradient.cpp` (not in the repo).
3. **GMa needs tight solves.** With the solve tolerance 1e-4 (both residuals) the total energy of GMa grows without
   bound (eps = 0.02, alpha = 3: +11% at t = 5, x3.3 at t = 20; K grows x15): the centroid error ~1e-4 h is 1-2% of
   GMa's force and keeps its sign. With 1e-8: total energy within 1e-4 .. 2e-3 (as GM), K decays as GM's; cost
   5.4 vs 4.5 Newton iterations per step. GM and PP are insensitive to the tolerance. Halving dt did not reduce the
   drift at 1e-4 (dt-independent), which pointed to the solves. **All earlier long GMa conclusions at 1e-4 (energy gain,
   the sqrt(1 + alpha) eps <= 0.36 h/U0 "bound") are void.**
4. **Generator collisions** remain at soft eps (real dynamics, energy conserved): at eps = h/U0, alpha = 1 fails at
   t = 1.50 at both tolerances; GM's own particles bunch at that eps (closest pair 0.90 h -> 0.17 h by t ~ 1.5, 0.03 h at
   t = 20). Collisions happen at the stagnation points (separatrices meeting the walls, corners, central saddle);
   the offsets q - c oscillate at 2 pi eps / sqrt(1 + alpha) (measured 32 vs predicted 29.6 steps) and the
   generators p = q + alpha (q - c) amplify them. The warm start (`--gastart fstart`) changes nothing (unique maximizer).
5. **The slow pull toward the centroids is kappa (c0 - q), independent of alpha** (c_alpha - q ~ (c0 - q)/(1 + alpha) for
   small gaps), so GMa at GM's eps keeps GM's kinetics; matching the total stiffness (1 + alpha)/eps^2 to GM's instead
   (eps = m dt, alpha = m^2 - 1) weakens the pull by m^2 and cancels most of the gap reduction.

### 2.2 Matched stiffness, eps = m dt, alpha = m^2 - 1, dt = 0.01, tol 1e-8 (uniform)

| m | alpha | eps | reaches | rms | largest | K at t = 1 / 5 / 10 / 20 |
|---|---|---|---|---|---|---|
| GM | 0 | 0.01 | t = 20 | 0.0281 | 0.089 | 0.42 / 0.53 / 0.52 / 0.63 |
| 2 | 3 | 0.02 | t = 20 | 0.0211 | 0.069 | 0.65 / 0.43 / 0.44 / 0.52 |
| 2.5 | 5.25 | 0.025 | fails t = 15.7 | 0.0179 | 0.061 | 0.74 / 0.51 / 0.43 / - |
| 3 / 4 / 6 | 8 / 15 / 35 | 0.03 / 0.04 / 0.06 | fail t = 0.97 / 0.96 / 0.98 | | | |

### 2.3 Fixed eps (adopted rule: GM's eps, alpha = 2 at eps = dt), tol 1e-8

| layout | dt | eps | alpha | reaches | rms | largest (mean / max) | K at t = 1 / 5 / 10 / 20 | vel. err | max dE/E0 | closest particles |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform | 0.01 | dt | 0 | t = 20 | 0.0281 | 0.089 / 0.150 | 0.42 / 0.53 / 0.52 / 0.63 | 1.29 | 1.1e-3 | 0.76-0.83 h |
| uniform | 0.01 | dt | 2 | t = 20 | 0.0164 | 0.052 / 0.122 | 0.42 / 0.45 / 0.44 / 0.76 | 1.34 | 5.3e-3 | 0.79-0.84 h |
| band | 0.01 | dt | 0 | t = 20 | 0.0277 | 0.096 / 0.139 | 0.43 / 0.51 / 0.52 / 0.61 | 1.28 | 9.8e-4 | 0.64-0.72 h |
| band | 0.01 | dt | 2 | t = 20 | 0.0164 | 0.057 / 0.086 | 0.42 / 0.44 / 0.44 / 0.78 | 1.33 | 4.7e-3 | 0.69-0.74 h |
| radial | 0.01 | dt | 0 | t = 20 | 0.0278 | 0.116 / 0.168 | 0.51 / 0.50 / 0.51 / 0.60 | 1.26 | 3.8e-4 | 0.45-0.49 h |
| radial | 0.01 | dt | 2 | t = 20 | 0.0172 | 0.073 / 0.115 | 0.50 / 0.43 / 0.46 / 0.87 | 1.37 | 3.4e-3 | 0.48-0.53 h |
| uniform | 0.02 | dt | 0 | t = 20 | 0.0500 | 0.169 / 0.253 | 0.64 / 0.43 / 0.44 / 0.53 | 1.24 | 3.7e-3 | 0.61-0.69 h |
| uniform | 0.02 | dt | 2 | t = 20 | 0.0303 | 0.101 / 0.145 | 0.64 / 0.37 / 0.38 / 0.70 | 1.31 | 2.8e-2 | 0.71-0.73 h |
| uniform | 0.01 | h/(4U0) | 0 | t = 20 | 0.0707 | 0.260 / 0.368 | 0.84 / 0.67 / 0.58 / 0.51 | 0.99 | 5.6e-4 | 0.45-0.57 h |
| uniform | 0.01 | h/(4U0) | 1 | t = 20 | 0.0469 | 0.170 / 0.263 | 0.83 / 0.66 / 0.57 / 0.50 | 1.00 | 6.2e-4 | 0.41-0.58 h |
| uniform | 0.01 | h/(4U0) | 2 | fails t = 1.93 | | | | | | |
| uniform | 0.01 | h/U0 | 1 | fails t = 1.50 | | | | | | |

Runs: `gmm8-uniform-gm`, `gmfix8-uniform-*`, `gmdt01-{band2,radial}-*`, `gmdt02-uniform-*`, `gmm8-uniform-gma` (m = 2).

**GMa vs GM at eps = dt, alpha = 2:** rms 1.62-1.71x smaller, largest 1.60-1.73x smaller on the three layouts, the same
gain at dt = 0.02 (1.65x) since the stability margin sqrt(3) dt/eps = 1.73 (limit 2) does not depend on dt. K matches GM
at t = 1 (within 0.01), is 0.05-0.08 lower at t = 5-10 and 0.13-0.27 higher at t = 20; velocity error 4-9% higher;
total energy conserved to 3-5e-3 (2.8e-2 at dt = 0.02: alpha = 2 is at 87% of the stability limit).
At eps = h/(4U0), alpha = 1 tracks GM's K within 0.014 over the whole run with 1.5x smaller gaps; alpha = 2 collides.

### 2.4 Narrative (to be written into Sec. 5.2 / 5.3)

- Both softened integrators reduce the gaps without changing the flow in a bounded range of alpha.
- PPa: the bound scales as 1/dt through c = alpha dt U0 / h (c ~ 0.57 safe on long runs), because the gaps come from the
  advection dt |v| and the Lloyd step resets the sites to the centroids every step.
- GMa: two limits, by eps: stability alpha < (2 eps/dt)^2 - 1 (alpha < 3 at eps = dt) and generator collisions at soft
  eps (GM's particles bunch; the undamped offset oscillation is amplified by alpha in the generators). At dt = 0.01:
  alpha <= 2 for GMa against 8 for PPa; gain 1.7x against 2x.
- Absolute gaps: GM ~ 0.028 h vs PP0 ~ 0.007 h (4x); GMa2 ~ 0.017 h vs PP8 ~ 0.003 h (5x). Up to t = 1:
  GM / PP0 = 9-11x, GMa8 / PP8 = 5.0-5.3x (latex/flow.tex, Sec. 5.3).
- Implementation: GMa needs solves at 1e-8 on long runs (1e-4 pumps energy); the Sec. 5.2 sweeps (1e-4, t <= 1) drift < 1%.

## 3. Open items

- Render GM vs GMa (eps = dt, alpha = 2) for the three layouts (frames every 10 steps, gap scale 0-0.1 h).
- Paper: the GM(a) long-run results and the tolerance requirement in Sec. 5.2/5.3; the timings are still Linux
  (concurrent runs); `MAC_TIMINGS_PROMPT.md` to run on the Mac.
- Commit the `src/core` energy change (integrator.{h,cpp}, gmIntegrator.h, softenedIntegrator.h); testIntegrators passes.
- Not tried: a second dt for the collision limit at soft eps; damping or limiting the GMa offsets.
