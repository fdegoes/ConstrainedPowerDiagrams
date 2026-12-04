# Can the coarse correction raise the alpha / CFL limit of PPa? (Linux, 2026-12-04)

Quick test of the coarse correction of H (`src/core/dualSolver.cpp`) in the H_alpha solves of the
flows. Experimental flags, off by default: `DualSolver::Parameters::_coarseSoftened` (the correction
in SoftenedSolver) and `_coarseRescue` (one coarse step tried when a damped step fails), both set by
`runPP2D --coarse G`.

Runs: four-vortex uniform layout (`experiments/pp2d/yesweights/square.line`,
`uniform_5k_4vort_centroidal.pp`), `--lloydtol 1e-6 --volumetol 1e-4 --threads 1 --integrator
powerparticles --sigma 1 --fdiagram --gadiagram --alpha A`, `param.txt` with `cap_tol 1e-6`,
`cap_max_iters 5`. Script `/tmp/coarseflow/run.sh`.

| setting | c = alpha dt U0 / h | coarse off | `--coarse 8` |
|---|---|---|---|
| alpha 16, dt 0.01 | 1.13 | fails at frame 211 (t 2.11), damping failed; energy.csv identical to `runs/ppa-video-uniform-a16` | fails at frame 211, damping failed; no coarse step accepted; 68 s against 48 s |
| alpha 8, dt 0.02 | 1.13 | fails at frame 109 (t 2.18), damping failed (as `runs/fig02-uniform-a8`) | fails at frame 109, max iterations; no coarse step accepted |

Why (logs with `--log`): both failures are a collapse of generator pairs, not a stall along smooth
modes.

- alpha 16, frame 211: the warm-started H_alpha solve stalls at a centroid residual of 0.072 with
  the objective flat (3.68454e-5) and mu down to 1e-14, then mu explodes; the F-start fallback stalls
  at 0.080. The worst cells are two pairs whose generators merge: 1343-1548 (2.8e-4 apart, 0.01 h)
  and 3947-4525 (1.5e-5 apart, 5e-4 h).
- alpha 8, dt 0.02, frame 109: the same pair 3947-4525, at the same place (about (0.474, 0.001)),
  1.7e-5 h apart; the residual creeps from 0.0079 to 0.0063 over 50 iterations, mu down to 1e-31.

So the supremum of H_alpha is approached as generators merge (alpha above the realizability bound
at that stagnation point), the case described at the end of the safeguards in
`latex/implementation.tex`; no step of the solver can fix it, and the coarse correction (built for a
large smooth displacement) neither triggers usefully nor rescues the steps. GMa was not tested
(the plan's step 4 was conditional on a gain here); its failures were also attributed to generator
collisions at stagnation points (`LONG_RUNS_REPORT.md`).

Conclusion: the alpha / CFL limit of PPa (c about 1) is a collapse of the continuous problem, not a
solver stall; the coarse correction does not raise it.
