# Power Particles and GM with the diagram from G_alpha (PPa, GMa)

Status: in progress. The dt/eps/alpha sweep (section 7) is done. Code changes are uncommitted on `main`.

## 1. Question

Does replacing the diagram of each step by the maximizer of G_alpha (instead of F) change the
centroid residual, and how does that depend on alpha and on the stiffness kappa?

- **PP**: Power Particles of the 2015 code, diagram = argmax F at q(k), sigma = 0.5.
- **PPa**: the same step, diagram = argmax G_alpha at q(k) (u and w, warm-started from the F solve).
- **GM**: Gallouet–Merigot step, diagram = argmax F, velocity update v += kappa dt (c - q).
- **GMa**: the GM step with the diagram from G_alpha, and the force of the G_alpha potential,
  v += kappa (1 + alpha) dt (c - q).
- **Softened**: G_alpha diagram with the penalty force -kappa (1 + 1/alpha) u. At convergence
  it equals GMa, and in our runs the two agree to six digits.

## 2. Definitions

- **Centroid residual (reported as `centroidResidual`, and `maxCentroidGap` for the max):**
  R(k) = sum_i Vbar_i |c_i - q_i(k)|^2, with c_i the centroids of the diagram used in step k,
  built at the sites q(k) before any motion. Units are area^2 x length, so the absolute value
  depends on the mesh. `maxCentroidGap` = max_i |c_i - q_i(k)| is about 1e-3 here, roughly
  0.07 h with h = 1/sqrt(5000).
- **Row convention:** row f of `energy.csv` is the measurement of step f, i.e. the residual of the
  diagram at q(f-1). Row 0 is the initial state.
- **Potential:** for GM and softened, `GetPotential` uses the residual, so the reported potential
  and total energy use the same q(k) residual. PP's potential is 0.
- **Practical estimate of alpha** (`PP::PracticalAlpha`, eq:regularized-practical in
  latex/appendix-softened-bound.tex): min over i != j of |q_i - q_j| / (e_i + e_j), with
  e_i = |c_i - q_i| for the F diagram at the sites q. Evaluated at frame 0 (the loaded
  positions, before Initialize). Not guaranteed.

## 3. Code changes (uncommitted)

- `src/core/integrator.{h,cpp}`: shared `_CentroidResidual`, `_SetCentroidResidual`.
  `IntegratorOptions::_gaDiagram` (PPa, GMa).
- `src/core/softenedIntegrator.{h,cpp}`: `SolveSoftenedDiagram` (the G_alpha solve, moved out of
  the member `_Solve`), `PracticalAlpha` (moved from `benchmarks/cells/solveCells.cpp`).
- `src/core/powerParticlesIntegrator.{h,cpp}`: operators use the diagram's generators, facet
  distances and shifted weights (not the sites). `_SolveGaDiagram`. With `_gaDiagram`, the
  weight Newton solve is skipped, and the state is re-expressed at the moved sites
  (u = p - q, w = lambda - |u|^2), as in the softened integrator.
- `src/core/gmIntegrator.{h,cpp}`: `_gaDiagram` branch (GMa) with force kappa (1 + alpha) dt (c - q).
- `src/core/softenedIntegrator.cpp`: residual at q(k) (uses the shared helpers).
- `benchmarks/pp2d/runPP2D.cpp`: `--gadiagram`, `--alphamult M` (alpha = M x practical estimate),
  and `practical_alpha` / `alpha_multiple` in `run.txt`. `--csv-every N`: frame CSVs only every N-th
  frame, while energy.csv still gets a row for every frame.
- `tests/testIntegrators.cpp`: calls updated to the new operator signatures.

Tests: `testIntegrators` and `testFreeSurface` pass. The Houdini plugin target fails to link
because it writes into `~/Library/Preferences/houdini` (outside the repo).

## 4. Setup

- Inputs: `experiments/pp2d/yesweights/` (4-vortex, n = 5000, centroidal start
  `uniform_5k_4vort_centroidal.pp`), `param.txt` (dt = 0.01), `square.line`.
- Runs: 100 frames, t = 1, `--lloydtol 1e-6`, one thread each.
- Example:
  `build/runPP2D experiments/pp2d/yesweights/square.line experiments/pp2d/yesweights/uniform_5k_4vort_centroidal.pp experiments/pp2d/yesweights/param.txt OUT --frames 100 --lloydtol 1e-6 --integrator powerparticles --sigma 0.5 [--gadiagram --alpha A]`
  `build/runPP2D ... --integrator gm [--stiffness K] [--gadiagram --alpha A]`
- Scratch outputs were written to `/tmp/gaTest/` (not in the repo, and not persistent).

## 5. Results

Mean and final residual over frames 1-100 (the final value is at frame 100).

| method | alpha | kappa | mean R | final R | kinetic at t = 1 |
|---|---|---|---|---|---|
| PP | - | - | 1.2e-8 | 2.3e-8 | 4.9867e-3 |
| PPa | 0.25 | - | 9.7e-9 | 2.3e-8 | 4.9865e-3 |
| PPa | 1 | - | 5.3e-9 | 2.0e-8 | 4.9864e-3 |
| PPa | 4 | - | 1.0e-9 | 4.0e-9 | 4.9861e-3 |
| PPa | 16 | - | 2.6e-10 | 8.4e-10 | 4.9869e-3 |
| PP, sigma = 1 | - | - | 6.1e-9 | 9.9e-9 | 4.9868e-3 |
| GM (F) | - | 1 | 4.1e-5 | 1.9e-4 | 4.814e-3 |
| GMa | 0.25 | 1 | 4.0e-5 | 1.8e-4 | 4.778e-3 (softened-equal) |
| GMa | 1 | 1 | 3.7e-5 | 1.6e-4 | 4.688e-3 |
| GMa | 4, 16 | 1 | fail (frames 80, 46) | | |
| GM (F) | - | 49.96 | 5.4e-7 | 1.7e-7 | 4.884e-3 |
| GM (F) | - | 199.8 | 6.1e-8 | 1.75e-7 | 4.681e-3 |
| GM (F) | - | 799.3 | 3.6e-8 | 1.5e-7 | 4.195e-3 |
| GM (F) | - | 1e4 (eps = dt) | — | 5.6e-8 | 2.23e-3 |
| GMa | 0.25 | 1e4 | — | 4.3e-8 | 2.27e-3 |
| GMa | 1 | 1e4 | — | 2.2e-8 | 2.25e-3 |

The kappa values 49.96, 199.8, 799.3 come from the epsilon rule eps = C h / U with C = 1, 0.5, 0.25,
h = 1/sqrt(5000), U = 0.09996 (largest initial speed). Note that 1e4 = 1/dt^2 (eps = dt).

Findings:

- **PP vs PPa:** the residual falls as alpha increases, and it is monotone over the tested
  alphas. At alpha = 16 it is about 45 times below PP (F, sigma = 0.5). PPa at alpha = 0.25 is
  close to PP (F).
- **GM vs GMa at kappa = 1:** alpha barely matters, and the residual is dominated by kappa.
  GMa at alpha = 4 and 16 fails.
- **kappa:** the residual drops by orders of magnitude as kappa increases, and the kinetic energy
  falls with it. At eps = dt (kappa = 1e4) the residual is 5e-8 at frame 100 for GM and GMa alike.
  Their kinetic energy falls to about 45% of the initial value, so the penalty acts as strong damping.
- **alpha at large kappa:** at kappa = 1e4, alpha between 0.25 and 1 changes the residual by
  about a factor of two.
- **Time variation:** at kappa = 1, the GM residual grows by about four orders of magnitude over
  the run. At large kappa it grows from about 1e-10 (frame 20) to about 5e-8 (frame 100).

## 6. Practical alpha and the particle-count baseline

- Flow input `uniform_5k_4vort.pp` (raw): alpha* = 3.097 at frame 0.
- Centroidal flow input: alpha* = 1.8e5. Its residual at frame 0 is about zero, so the estimate is
  degenerate.
- Random uniform raw inputs (`/tmp/gaTest/gen/gen_uniform.py`, 3 seeds each): mean alpha*
  = 0.0104 (n = 1000), 0.0056 (n = 5000), 0.0019 (n = 20000), roughly n^(-1/2). The estimate is
  an extreme value over pairs, so it follows the closest pair of sites.
- The estimate depends on the input family, not only on n.
- For GM and softened, `Initialize` fails on the raw flow input (Lloyd does not converge), so
  they can only start from the centroidal input.

**Open:** the baseline for alpha is not settled. Because alpha has little effect at large kappa,
it may not matter much.

## 7. GM against GMa over dt, eps and alpha (2026-11-30)

Question: does GMa reach the centroid residual of GM with a softer eps (smaller stiffness), and so
allow a larger dt, while giving a similar flow?

- Script: `experiments/pp2d/run_gma_dt_eps.py`. Outputs: `runs/gma-dt-eps/` (`summary.csv`,
  `dt*.png`, `hypothesis.png`, `videos/dt*-C*.mp4`, with one column for GM and one per GMa alpha).
- 4-vortex, n = 5000, centroidal start, t = 1. dt in {0.01, 0.005, 0.0025, 0.001}, eps = C dt with
  C in {1, 2, 3, 5, 10}, GM (`--integrator gm`) and GMa (`--gadiagram`) at alpha in {0.5, 1, 2, 4, 8}.
  Runs with alpha >= 4 C^2 - 1 (the stability bound dt < 2 eps / sqrt(1 + alpha)) are skipped,
  which leaves 112 runs.
- Measures: energy.csv now has one row per step (`runPP2D --csv-every N` keeps the frame CSVs
  every 0.01 of time). They are the max volume error, the centroid residual R (max and mean over the
  steps), K(1)/K(0), and the relative rms velocity error against the steady 4-vortex field (from the
  frames, every 0.01).
- Volume errors stay at the solver tolerance (about 1e-8) in every run. All runs reach t = 1 except
  dt = 0.01, C = 3, alpha = 8, which stops at t = 0.96. That alpha is above the spacing estimate
  min |q_i - q_j| / (dt (|v_i| + |v_j|)) = 6.6 at dt = 0.01, which scales as 1/dt.

Findings:

- **The results depend on eps, not on dt.** Runs with the same eps match: eps = 0.05 gives
  max R 1.74e-7 / 1.73e-7, velocity error 0.249 / 0.249 and K 0.900 / 0.899 at dt = 0.01 / 0.005.
  eps = 0.025 at dt = 0.005 and 0.0025 also agree. For dt <= 0.01 and C >= 1, stability never
  limits dt; dt enters only through eps = C dt.
- **Small eps ruins the flow.** At eps <= 0.0025, GM gains kinetic energy (K(1)/K(0) = 1.4 at
  eps = 0.0025, 5.0 at eps = 0.001) and the velocity error goes above 1.5. As eps grows, the flow
  approaches the steady field (error 0.11 at eps = 0.1) while R grows. This is consistent with the
  h^2/eps^2 term of GM Thm 1.4 (h = 0.014). It answers open item 6 of the previous list: the
  kinetic-energy loss is set by eps.
- **alpha decouples R from the flow.** At fixed eps, GMa lowers max R by a factor between 1 + alpha
  and (1 + alpha)^2, closer to (1 + alpha)^2 at large eps. At dt = 0.01, alpha = 8 lowers it 23x at
  C = 2 and 71x at C = 10 (81 = 9^2); at eps = 0.1 that is 4.6e-7 for GM down to 6.5e-9. K and the
  velocity error change by about 1%.
- **The hypothesis holds.** GMa at dt = 0.01, eps = 0.1, alpha = 8 has R 6.5e-9, error 0.10 and
  K 0.96. GM reaches R ~ 7-9e-9 only at eps = 0.001-0.0025, i.e. dt <= 0.0025, with error 1.8-2.4.
  At equal bound tau = eps / sqrt(1 + alpha), GMa also wins: GM C = 3 (tau = 3 dt) against GMa C = 5,
  alpha = 2 (tau = 2.89 dt) gives R 1.4e-7 against 3.4e-8 and error 0.40 against 0.25 (dt = 0.01).
- **Cell regularity and particle spacing do not improve with alpha** (frames at t = 0.5 and 1,
  `projection/analyze_frames.py`; regular hexagon NSM 0.160). They are set by eps:
  stiff (dt 0.001, C 1): NSM mean/max 0.161/0.176, closest pair 0.90 h;
  soft (dt 0.01, C 10): GM 0.171/0.286, 0.56 h; GMa alpha = 8: 0.172/0.280, 0.57 h.
  GMa lowers the largest |c - q| by 2-3x (0.21 h to 0.08 h at C = 10), but its max NSM is at times
  larger (C = 3: 0.250 against 0.211). The R of GMa is measured with its own G_alpha diagram, so the
  lower R comes partly from the choice of diagram.
- **Like with like: the F residual R_F at the GMa positions** (`runPP2D --f-residual`, which solves
  argmax F at the positions of every frame and writes `f_residual.csv`; for GM it reproduces R to
  13 digits). alpha lowers R_F much less than R. At eps = 10 dt, dt = 0.01: max R_F 4.6e-7 (GM) to
  9.9e-8 (alpha = 8), 4.7x; mean 1.8e-7 to 2.2e-8, 8.3x. That mean equals GM's at eps = dt
  (2.1e-8), with the flow of eps = 10 dt (velocity error 0.10 against 1.16, K 0.96 against 0.45).
  At smaller eps the gain is 1.5-2.5x, and it levels off above alpha = 4 (C = 10: 1.14e-7 at
  alpha = 4, 9.9e-8 at alpha = 8).
- **Cost:** a GMa step costs 7-9 times a GM step (earlier: 4.4). At equal wall time (about 90 s),
  GMa at dt = 0.01 is still far better than GM at dt = 0.001.

| eps | GM max R | GM vel. err | GM K(1)/K(0) | GMa alpha = 8 max R | GMa vel. err |
|---|---|---|---|---|---|
| 0.001 (dt 0.001, C 1) | 7.3e-9 | 2.39 | 5.0 | skipped (alpha < 3) | |
| 0.0025 (dt 0.0025, C 1) | 9.0e-9 | 1.78 | 1.42 | skipped (alpha < 3) | |
| 0.01 (dt 0.005, C 2) | 5.5e-8 | 1.15 | 0.44 | 2.0e-9 | 1.14 |
| 0.05 (dt 0.005, C 10) | 1.7e-7 | 0.25 | 0.90 | 5.8e-9 | 0.25 |
| 0.1 (dt 0.01, C 10) | 4.6e-7 | 0.11 | 0.96 | 6.5e-9 | 0.10 |

The visual check is left to the videos: `videos/dt0.01-C10.mp4` (soft eps) and
`videos/dt0.001-C1.mp4` (stiff eps, where the flow breaks down).

## 8. PP against PPa, and the band and radial inputs (2026-12-01)

Same driver (`run_gma_dt_eps.py --method pp`, `--flow band|radial`), same grid, plus the cell
regularity every 0.1 of time (`regularity.csv`) and R_F for every run. Outputs:
`runs/ppa-dt-eps-uniform/`, `runs/gma-dt-eps-band/`, `runs/gma-dt-eps-radial/` (with videos), and
the uniform GM sweep re-measured in place.

**PP (sigma = 1) against PPa, uniform** (dt in {0.01, 0.005, 0.0025, 0.001}, alpha 0.5-8):
- PPa lowers the residual of its own diagram (dt = 0.01: max R 1.2e-8 for PP down to 1.2e-9 at
  alpha = 8), but **R_F at the particles grows with alpha**: mean 6.2e-9 (PP) to 2.2e-8
  (alpha = 8) at dt = 0.01, and 5.4e-10 to 5.4e-9 at dt = 0.001. The largest NSM also grows
  (0.204 to 0.283 at dt = 0.01) and the closest pair falls (0.76 h to 0.57 h).
- Velocity error and kinetic energy are unchanged (0.021, 0.997 at dt = 0.01).
- **PPa makes the volumes exact**: largest volume error 1e-8, against 3.1-3.8e-3 for PP at every
  dt. PP's volume error is that of its Lloyd projection.
- Cost: 5-8 Newton iterations per step against 1, about 10x the wall time.
- One failure: dt = 0.0025, alpha = 2 (damping failed at frame 81, t = 0.2); alpha = 4 and 8 at
  the same dt complete.
- **The hypothesis does not hold for PP.** PP has no eps to soften, and alpha moves the particles
  away from their F centroids. The one gain is exact volumes.

**GM against GMa on the band and radial inputs:** the uniform findings hold.
- The velocity error depends on eps only (band: 0.263 at dt = 0.01, C = 5 and 0.264 at dt = 0.005,
  C = 10).
- alpha = 8 lowers mean R_F by 1.4-2x at most eps. At eps = 0.1 it is 8x (band 1.81e-7 to 2.2e-8,
  radial 1.77e-7 to 1.9e-8), but that is where GM's own R_F jumps (4.3e-8 at eps = 0.05), so the
  large gain is mostly GM degrading at the largest eps.
- alpha does not improve the cells and can worsen them at large eps (radial, eps = 0.1: largest
  NSM 0.267 for GM, 0.351 for alpha = 8).
- Early stops, all at alpha = 8 except one: band dt 0.01 C 3 (t = 0.94), dt 0.005 C 5 and
  dt 0.0025 C 10 (both eps = 0.025, t = 0.84-0.85); radial dt 0.01 C 5 and dt 0.005 C 10 (both
  eps = 0.05, t = 0.85), and dt 0.01 C 10 alpha = 2 (t = 0.95). Runs at the same eps stop at the
  same time.

**Splash:** GM fails at every eps tested (eps = dt, 3 dt, 10 dt; line search failed at
t = 0.30-0.44), GMa earlier (alpha = 0.5: t = 0.14-0.30), PP completes. Not run as a grid.

## 9. PP with the diagram of F or G_alpha, both solved to the same tolerance (2026-12-01)

Supersedes the PP-vs-PPa table of section 8. That table compared converged G_alpha solves with the
2015 PP weight iterations (5 Newton steps from zero weights after the advection, volume error
3.5e-3). Now each step is: (1) argmax F or G_alpha at the sites q^k, solved to tau
(`runPP2D --fdiagram [--gadiagram --alpha A]`); (2) pressure projection with that diagram's
operators (generator distances); (3) advection q^{k+1} = c^k + dt v^{k+1} (sigma = 1). With F this
is the original PP.

- Stats per step, in h: the rms gap sqrt(R_k / sum Vbar) and the largest gap max_i |c_i - q_i| of
  the diagram of stage 1; reported as means (and maxima) over the steps.
- tau = 1e-4 for both residuals (`--volumetol 1e-4`). The gaps are the same as at tau = 1e-8.
- Grid: dt in {0.005, 0.01, 0.02, 0.03}, alpha in {0, 1, ..., 32}; uniform, band and radial.
  Every run completes. Scan at dt = 0.01 up to alpha = 1024: alpha <= 64 completes; 128 fails at
  t = 0.6-0.9; larger values fail earlier. The failure: the shifts grow 3-4x per step, the generators
  drift several h from their sites, and the Newton solve stalls.
- Rule: alpha = c h / (dt U0). The gains level off near c = 2; c = 1 gets within about 1.5x of the
  plateau. The first failure is near c = 9 (dt = 0.01 only).
- At equal gaps: alpha = 8, dt = 0.03 beats F at dt = 0.005 (rms 0.0017 h vs 0.0035 h, largest
  0.012 h vs 0.032 h), for about 10 s against 7 s per run.
- Cost: 3.8-7.4 Newton iterations per step (including the F start) against 1.0-1.6 for F. Solve
  time 6-12x per step. Wall times are noisy (4 jobs on 8 cores).
- Kinetic energy within 7e-4 of F. Velocity error -0.003 to +0.010 against F's 0.02.
- Code: `--fdiagram`, `--accept-capped` (unused in the final runs), `timing.csv` per run,
  `Integrator::Result::_diagramSeconds`. Scripts: `run_pp_diagram.py` (`--flow`, `--tol`),
  `plot_ppa_figure.py`. Paper: latex/flow.tex sec:flow-pp-softened (backup flow_v8.tex).

## 10. GM against GMa over dt, eps = C h / U0 and alpha (2026-12-01)

`run_pp_diagram.py --method gm --tol 1e-4 --frame-every 1 --cleanup` (stats in `stats.json` per run,
frames deleted). dt in {0.005, 0.01, 0.02, 0.03}, C in {1/8, 1/4, 1/2, 1} (eps = 0.018 to 0.141),
alpha in {0, 1, ..., 32}; uniform, band, radial; (dt, alpha) with dt >= 2 eps / sqrt(1 + alpha)
skipped (18 per layout); 94 runs per layout. Same gap stats as section 9 (diagram used by each
method), plus velocity error against the steady field and K(1)/K(0). Outputs:
`runs/gm-diagram-tol0.0001-<layout>/`, tables in `runs/gm-diagram-dt-<layout>.log`.

- **eps sets the flow; dt and alpha barely change it.** GM, uniform, every dt within +-0.01:
  eps = 0.018 / 0.035 / 0.071 / 0.141 give velocity error 0.65 / 0.35 / 0.17 / 0.076 and
  K(1)/K(0) 0.60 / 0.84 / 0.94 / 0.98. The rms gap grows with eps:
  0.0097 / 0.0108 / 0.0158 / 0.0445 h.
- **GMa replaces a stiff GM with a soft eps plus alpha.** At eps = 0.141 (uniform, dt = 0.01):
  alpha = 2 gives rms gap 0.0161 h (GM at eps = 0.071: 0.0158 h); alpha = 4 gives 0.0096 h (GM at
  eps = 0.018: 0.0097 h); alpha = 8 gives 0.0052 h, below every GM run. At alpha = 4 the worst gap
  is 0.048 h against 0.17 h, the velocity error 0.06 against 0.65, and K(1)/K(0) 0.98 against
  0.60. So eps can be 8x larger (64x less stiff) at equal gaps. Band and radial agree.
- **dt:** no effect within the grid. The stability bound allows dt < 0.035 for GM at eps = 0.018,
  against dt < 0.13 for GMa at eps = 0.141 with alpha = 4. Tested in section 11.
- **Failures** (Newton stall at t = 0.6-0.99) do not depend on dt; they depend on eps and on the
  layout, not monotonically. eps = 0.035: from alpha = 16 (uniform, radial) or 4 (band).
  eps = 0.071: radial from alpha = 4, band at 32. eps = 0.141: alpha = 32 in some runs only. At the
  default eps = h / U0, alpha <= 16 completes everywhere. PP's rule alpha = c h / (dt U0) does not
  carry over: in GM the gaps are set by eps, not dt.
- **Cost:** 1.0-2.2 Newton iterations per step for GM against 4.5-6.2 for GMa, and 6-10x the solve
  time. Wall times with 5 concurrent jobs, about 2x the PP sweep's.

## 11. GM against GMa at larger dt (2026-12-01)

Same driver with `--cfl 1000` (no CFL substeps; every step is one substep, checked), dt in
{0.03, 0.05, 0.075, 0.1}, C in {1/8, 1/2, 1}, alpha in {0, 2, 4, 8, 16}; three layouts, 29 runs each.
Outputs: `runs/gm-largedt-<layout>/`.

- GM at the stiff eps = 0.018 cannot run beyond dt = 0.035 (every dt >= 0.05 is skipped by the bound).
- GMa at eps = 0.141 with alpha = 4 gives the same results at every dt up to 0.1: rms gap
  0.0098-0.0104 h, velocity error 0.054-0.058, K(1)/K(0) 0.974-0.977, on all three layouts.
- Equal gaps: GM eps = 0.018 at dt = 0.03 (rms 0.0107 h, error 0.67, K 0.64) against GMa
  eps = 0.141, alpha = 4 at dt = 0.1 (0.0101 h, 0.056, 0.98): a 3x larger step than GM's largest
  stable one, a 12x smaller velocity error, about 2x the solve time per run (uniform and band:
  3.0 s against 1.5 s; radial timings noisy).
- alpha limit: radial dt = 0.05 alpha = 16 stops at t = 0.95; at eps = h / U0, alpha <= 8 completes
  in all runs of sections 10 and 11. At C = 1/2, radial fails from alpha = 2 at dt = 0.075 and from
  alpha = 8 at dt = 0.03.

## 12. Solver speedups (2026-12-01)

Profile of one G_alpha solve per step (PP, uniform, alpha = 8, dt = 0.01, single thread, new
`timing.csv` columns buildSeconds / hessianSeconds / factorSeconds): 179 ms, of which 108 ms is the
sparse factorization (3 unknowns per particle) and about 40 ms the F solve it starts from. F takes
26 ms.

- Factorization: runPP2D now leaves CHOLMOD's choice (supernodal) at any thread count, for F and
  G_alpha alike. `--reproducible` forces simplicial, as before. Two supernodal runs differ by at most
  6e-12 (relative) in R and 3e-12 h in the positions at t = 1.
- Start: PP's G_alpha solve (`--fdiagram --gadiagram`) and GMa (`--gastart`, now `prevdiagram` by
  default) start from the previous step's diagram, without the F solve; they fall back to the F
  start if that fails.
- Result: PP G_alpha 65 ms per step against F's 29 ms (2.2x, was 7-9x); GMa (eps = h/U0, alpha = 4)
  66 ms (was 128 ms with the F start), Newton iterations 2.0 per step (was 5.6). Gaps and energies
  unchanged (rms gap 0.0010 h for PP alpha = 8; 0.0097 h against 0.0096 h for GMa).
- The cost numbers in Sec. 5.2 and 5.3 (6-12x, about 2x per run) predate this and must be updated.

## 13. PPa on the 2015 splash with a free surface (2026-12-02)

Splash input of 2015 (`experiments/pp2d/splash/`: rect.line, initial_med.pp, 3687 particles, param.txt:
dt = 0.01, gravity 9.8), `--free-surface` (cells clipped by the balls of radius sqrt(lambda), no air
particles), sigma = 1, tolerance 1e-8.

- With the 2015 CFL factor 1, PPa fails at every alpha >= 1 (damping failed): alpha = 1 at frames 148-164
  (the frame varies between runs), 2 and 4 at 41, 8 at 59. alpha = 0.01 and 0.1 complete t = 2.
- One change at a time at alpha = 4 (runs/ppa-fs-sweep, 100 frames): tolerance 1e-6 or 1e-4 and
  `--retry 4` (down to dt = 6e-5) fail at frame 41 as the default; cfl 0.5 and 0.25 complete. The stall
  is far above 1e-4, and the G_alpha solve is at the current sites, so a shorter retried step solves the
  same problem. cfl 0.5 over 200 frames: alpha = 1, 2, 4 complete t = 2, alpha = 8 stops at t = 1.49.
- These runs used `--gadiagram` without `--fdiagram`, i.e. every G_alpha solve started from u = 0 and an
  F solve. The paper's PPa (Sec. 5.3, the 4-vortex runs) starts from the previous diagram
  (`--fdiagram --gadiagram`, F start only as a fallback). `--gastart` only applies to GMa, so the
  "F start" test of the stall changed nothing. The paper runs: `run_splash.py` (cfl 0.5 by default,
  `pp` = `--fdiagram`, `ppa*` = `--fdiagram --gadiagram`), runs/splash-pp-cfl0.5.
- Diagnosis of the stall (alpha = 1, cfl 1): the Levenberg damping drops to 1e-18 while the shift
  residual decreases by about 0.1% per iteration (0.014 to 0.013). The gradient and Hessian match finite
  differences, also on the free surface: off the converged state (weights scaled by 1.02) the
  directional errors are 1e-12. The Reynolds boundary term vanishes on the circles as on the facets (the
  air has power distance 0, the fluid cell |x - p|^2 - lambda = 0 on its circle). At the converged state,
  some sites near the bottom wall show errors decreasing like t^0.6 (non-smooth); there a facet
  (510-511) shrinks to 2e-4 and vanishes between solves. At the stall, two cells near the left wall
  (1627, 1633) have generators equal to 6 digits and 15-16% volume errors. Not resolved further: the
  smaller CFL step avoids these states.
- Diagnostics added to runPP2D (uncommitted): `--fd-step`, `--check-directions` (with
  `--check-derivatives`), `--watch-facet I,J` (with `--log`); with `--log`, DualSolver also prints the
  three cells with the largest volume error at every iteration.
- The 2015 order of PP (`pp-2015`, weights solved after the advection, 3 Newton iterations per step from
  param.txt) completes t = 2 at cfl 0.5 with volume errors up to 7% in its first frames.
- Paper configuration (`--fdiagram`): at cfl 1, alpha = 1 and 2 stall at frames 112, 113, alpha = 4 and 8
  at frame 41 (runs/splash-pp-cfl1). At cfl 0.5, alpha = 1, 2, 4 complete t = 2 and alpha = 8 stalls at
  t = 1.47; at cfl 0.25 alpha = 8 completes (runs/splash-pp-cfl0.5, runs/splash-pp-cfl0.25; table in
  runs/splash-pp-summary.md, paper: flow.tex paragraph "Free surface", tab:flow-ppa-splash).
- Results (gaps of the saved frames, in h): rms mean 0.0170 (PP) and 0.0117 / 0.0095 / 0.0073 for
  alpha = 1 / 2 / 4 at cfl 0.5; 0.0122 (PP) and 0.0036 (alpha = 8) at cfl 0.25. All runs but alpha = 8
  at cfl 0.25 reach their largest gap (0.26-0.29) at t = 0.02 (first steps from rest are not shortened by
  the CFL bound). PPa keeps 10-17% more kinetic energy at the second maximum (t = 1.3); halving the CFL
  factor lowers PP's from 0.313 to 0.276. Solve 194-218 ms per step against 63 ms for F (Mac, 5-6
  concurrent runs), 7-8 Newton iterations against 3.3.

## 13b. Reproducibility and the PP0 / PP8 pair (2026-12-03)

- Identical runs differed from frame 1 (positions by 3e-13, 1.4h at t = 0.3): CHOLMOD's supernodal factorization
  called Accelerate's BLAS, whose round-off varies run to run even single-threaded (VECLIB_MAXIMUM_THREADS=1 at
  launch does not help). The rest is deterministic for a fixed thread count. Fix: `external/detblas/build.sh`
  (CHOLMOD 5.4 on Eigen's BLAS and an Eigen dpotrf), `SUITESPARSE_DIR=external/detblas/install`; frames and
  energy.csv now byte-identical; G_alpha solve 18% slower than with Accelerate (simplicial: 2.3x slower).
- Reproducible reruns, t <= 2: cfl 0.5: PP, alpha = 1, 2 complete, alpha = 4 and 8 stall at t = 1.62 and 1.14;
  cfl 0.25: PP and alpha = 1, 2, 4, 8 complete. The earlier "cfl 0.5 completes alpha <= 4" was one trajectory.
- Paper pair (cfl 0.25, runs/splash-pp-cfl0.25-t10): alpha = 8 stalls at t = 8.04 (max iterations), alpha = 0
  reaches t = 10; compared over t <= 8.04: rms gap 0.0191h / 0.0056h, largest per frame 0.079h / 0.023h (after
  t = 0.1 at most 0.144h / 0.051h); dissipatable energy kept 77% / 90% at t = 1, 48% / 66% at t = 1.5; solve
  54 / 122 ms per step, 3.4 / 6.0 Newton iterations, 11373 / 12708 steps (runs/splash-pp-cfl0.25-t8-timing).

## 14. Open items

1. Decide the alpha baseline (see section 6).
2. Run GMa at kappa >= 50 across an alpha grid. Done in section 7 (kappa = 100 to 1e6).
3. GMa fails at alpha >= 4 with kappa = 1. Find out why.
4. alpha = 0 in Ga mode is untested.
5. The Initialize failure on the raw flow input for GM and softened.
6. Check whether the kinetic-energy loss at large kappa is physical or a penalty artefact.
   Section 7: it is set by eps (h^2/eps^2), and at eps <= 0.0025 K grows instead.
7. Softened, GMa, and GM are reported with the q(k) residual. The earlier PP-only numbers
   were measured at q(k+1) and are superseded.
8. Commit the changes once the results are settled. Commit only when asked.
