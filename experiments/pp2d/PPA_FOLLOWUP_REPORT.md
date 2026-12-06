# PPa follow-up: visible gap, larger time steps, cost of the solve (Mac, 2026-12-05)

Three questions after the Sec. 6.3 results: is PPa's gap reduction visible, does PPa allow larger time
steps than PP0, and could a gap-triggered coarse solve cut its cost. Figures and the run table in
`data/largedt/`; the runs (934 MB, not in git) in `runs/pp-largedt-uniform/`.

## 1. Is the gap reduction visible? (from the existing videos)

Frames of `latex/videos/pp0-vs-pp8-*-closeup.mp4` (splash at t = 0.96, 3.84, 7.68; uniform four-vortex at t = 19.2):

- The gap itself is visible only when it is drawn (cell colours, the c - q arrows of the close-ups):
  PP0 has dark streaks of large gaps between the vortices, PP8 is nearly uniform (rms 0.0071h against
  0.0033h on the uniform layout at t = 19.2; 0.024h against 0.007h on the splash at t = 7.68).
- The cells differ: PP0's bulk cells settle into nearly regular hexagons, PP8's are irregular but
  centred on their sites.
- The four-vortex flow looks the same with both once the gaps are not drawn.
- The splash differs macroscopically, early: at t = 0.96 PP8's column climbs visibly higher up the right
  wall, and PP0's is lower and bulges more (`data/largedt/video-splash-t0.96.png`). Later frames differ
  more, partly because the two trajectories diverge (chaotic flow). Not yet measured: the column height
  and the kinetic energy of the two runs against t, which would tell whether PP0 dissipates more.

## 2. Does PPa allow larger time steps? (four-vortex = Taylor-Green flow)

The four-vortex field of the inputs (`bnot_centroidal.four_vortices`) is the 2 x 2 Taylor-Green vortex,
a steady solution of the Euler equations, so the velocity error against it measures accuracy.
Runs: uniform layout, n = 5000, `run_pp_diagram.py --dt 0.03 0.05 0.1 0.2 0.3 --alpha 0.707 1.415 2.83
4.716 --t-end 5 --cfl 1e9` (no substeps: every step has length dt), tolerance 1e-8, single thread,
`build-det/runPP2D` (detblas, reproducible), `PP_RUNPP2D` selects the binary. CFL = U0 dt / h = 0.21 to
2.1; c = alpha dt U0 / h.

| dt | CFL | PP0 to t = 5: rms gap (mean) / K(5)/K(0) / vel. err. | PPa that reach t = 5 | PPa with c >= 1 |
|---|---|---|---|---|
| 0.03 | 0.21 | 0.012h / 0.967 / 0.037 | c <= 0.6: rms gap 0.010-0.0076h, K 0.966-0.965, err 0.039-0.046 | fail at t = 2.4 |
| 0.05 | 0.35 | 0.016h / 0.950 / 0.045 | c <= 0.5: 0.014-0.012h, K 0.949-0.948, err 0.046-0.049 | fail at t = 2.2-2.5 |
| 0.1 | 0.71 | 0.026h / 0.909 / 0.069 | c = 0.5: 0.024h, K 0.908, err 0.072 | fail at t = 2.2-2.6 |
| 0.2 | 1.41 | 0.055h / 0.840 / 0.120 | none | fail at t = 1.8-3.2 |
| 0.3 | 2.12 | 0.097h / 0.781 / 0.167 | none | fail at t = 0.9-3.0 |

- **No.** PP0 completes every time step up to CFL 2.1, with gaps and dissipation that grow with dt.
  PPa completes only with c <= 0.6, where it lowers the rms gap by 10 to 36 %, and every run with
  c >= 1 fails ("damping failed"), at about the same time t = 2.2 to 2.6 whatever dt, as in
  `COARSE_FLOW_TEST.md` (a generator pair merging at a stagnation point).
- **The flow is not better with PPa:** at equal dt, K(t) and the velocity error agree with PP0 to
  within 0.003 and 0.01, slightly worse with PPa (`data/largedt/largedt-curves.png`).
- **But the particle arrangement differs visibly** at large c: PPa lines the particles up in straight
  lanes along the walls and in bands across the stagnation lines, where PP0 is disordered
  (`data/largedt/largedt-frames.png`, t = 2, coloured by the velocity error).
- The gap of PPa is reduced most early in the run; after t ~ 2 the curves of the surviving runs meet
  PP0's within about 20 %.

## 3. Cost of a PPa step, and does the gap predict it?

From `timing.csv` (dt 0.03, 0.05, 0.1; PPa with c = 0.5 to 0.6):

| | step | diagram solve | cell builds | Hessian | factorization | builds / step | Newton iters / step |
|---|---|---|---|---|---|---|---|
| PP0 | 50-58 ms | 44-52 ms | 30-36 ms | 2 ms | 12-13 ms | 3.6-3.9 | 2.6-2.9 |
| PPa | 169-186 ms | 163-180 ms | 52-56 ms | 13-14 ms | 92-103 ms | 6.2-6.3 | 5.1-5.3 |

- The PPa solve costs 3.3 to 3.5 times PP0's, and the factorization is 57 % of it: 17 to 19 ms per
  factorization against 4.5 ms for PP0 (3n unknowns instead of n, and a denser matrix), times twice the
  iterations. A step restricted to a coarse subspace would remove most of that 57 %, but not the cell
  builds (about 30 %), which every iteration needs.
- The gap of the current state predicts the work of the next solve, moderately: the correlation
  between the largest gap of step k and the Newton iterations of step k+1 is 0.73 to 0.76 (0.53 to 0.62
  with the rms gap). So the large-gap states are the expensive ones, which needs care for the proposal:
  a coarse solve when the gap is small (little to correct) is the safe direction; a coarse solve when
  the gap is large would be applied exactly where the full solve needs the most iterations.

Not done: an offline test of how much of the PPa correction (the shifts u) a coarse subspace captures
at a given gap, which is the measurement that decides between the design options below.

### Design options (to choose before any code)

1. **Coarse-only steps when the gap is small.** If the F gap of the state is below a threshold, take
   the G_alpha step in the coarse subspace (the 8 x 8 grid of `_coarseGridSize`) and keep the fine
   volume solve; otherwise the full solve. Cheapest to try; risk: the fine-scale part of the shifts,
   which is what reduces the gap, is dropped.
2. **Two-level Newton: coarse first, fine finishing.** Every PPa solve starts with coarse steps until
   their gain stalls, then 1 to 2 fine steps. The gap decides how many fine steps (0 when small). Same
   converged result as now, fewer fine factorizations if the coarse steps carry most of the correction.
3. **Reuse the factorization.** Keep the full system but factor it only when the gap or the residual
   changed by more than a factor since the last factorization (chord / modified Newton), a cheap way to
   attack the same 57 % without a subspace. More iterations, each without a factorization.
