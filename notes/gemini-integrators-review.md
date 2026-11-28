# Review of notes/gemini_integrators.pdf (2026-11-27)

Decision: no change to Sec. 5 for now (paper still paused); this note records the comparison.

## Same integrator as Sec. 5.4 (Implicit Projection, sec:flow-backward-euler)

Dictionary: a = shifts s, b = weights w, phi = joint dual J with targets t = q,
U = max phi = constrained potential, grad U = 2 m_i a_i = eq. (flow-potential-gradient).

- Their step (20), argmin (1/2dt^2)|q - q~|_M^2 + U(q), is eq. (flow-backward-euler).
- Their Psi_k, after a' = (1 - 2dt^2) a, is J_alpha with sites and targets at q~ and
  1/alpha = 2dt^2/(1 - 2dt^2), i.e. alpha = 1/(2dt^2) - 1.
- Their Lagrangian 1/2 qdot^T M qdot - U is ours (sum m|qdot|^2 - U/eps^2) with eps^2 = 1/2,
  so our alpha' = eps^2/dt^2 - 1 coincides.
- Bound dt < 1/sqrt2 = our dt <= eps; limit dt = 1/sqrt2 = our eps = dt Lloyd step.
- Dissipation already in 5.4 (89% kinetic energy lost by t = 1 at eps = dt).

## Errors in the document

- Sec. 3.1/4.1: assumes U differentiable and a unique force via Danskin. False at every
  realizable q: the dilation mode changes 2 m a. This is why our 5.1 uses a holonomic
  constraint with the gauge (s, t, s_B) as normal-cone multipliers.
- Dilation mode is delta a_i = kappa p_i (generators), not kappa a_i; localized
  homotheties (cut cells) are missing.
- Angular-momentum O(dt^2) claim is asserted, not derived.
- Sec. 4.2 (penalty removes all shift modes) is correct and already in Sec. 4.2 of the paper.

## Worth reusing later

1. Derivation of 5.4 from the proximal step, eliminating q_{k+1} into one J_alpha
   maximization (no need for the achievable set or the closed form of U).
2. External forces V(q) by a Verlet half-step around the implicit correction
   (none of the Sec. 5 integrators has them; relevant for splash/free surface).
3. Centre of mass pinned: sum m_i q_i = |Omega| c_Omega for any exact-centroid integrator.

## Options discussed

A. polish 5.4 with 1-3 (recommended); B. rewrite 5.2-5.5 as one template (prediction +
one J_alpha maximization, alpha from the time scheme, comparison table); C. backward
Euler as the core integrator (not recommended).

## Revisions 2 and 3 (2026-11-27): implicit midpoint on the constrained potential

The step is the alpha -> infinity limit of the penalty midpoint of Sec. 5.5 (one
J_alpha' solve, 1/alpha' = dt^2/(2 - dt^2) in their units, alpha' = 3 at eps = dt, as in 5.3),
with no gauge constraints: the proximal term fixes the homotheties, so there is no bordered
system and no cut-cell search. Revision 3 fixed: U finite on all of A; the distinct-generator
condition; delta a = kappa p; symplecticity and energy downgraded to formal/midpoint-bounded;
angular momentum needs a symmetric domain; the generator-collapse and stiffness limitations stated.

Remaining in revision 3:
- A lies in the hyperplane sum m q = |Omega| c_Omega, so "int(A)" must be the relative
  interior and N_A always contains the translations (not {0}).
- Step 3 should say q_{k+1/2} in dA (a power diagram), not "in A".
- Sec. 4 still calls the constraint q in M; in Sec. 3 it is q in A with s >= 0.
- The collapse it describes (all generators at one point) is the extreme case; the observed
  failures are local merges of two generators.

Correction (2026-11-27, after revision 4): the "lift-off" reading above is wrong.
On dA the outward bulk force 2Mq and the curvature of the convex set both require an
inward reaction, R = f_n + kappa |v|^2 > 0, so continuous trajectories never leave dA and
s stays positive; in the discrete midpoint step the endpoint is a reflection through a
boundary point, so the dilated prediction lies outside A and the projection lands on dA.
The real collapse route: M (power diagrams with distinct generators) is a proper subset of
dA, which also contains faces of degenerate partitions (two generators coinciding, their
cells splitting a shared power cell). The failures are trajectories reaching such a face,
which matches the pairwise merges of the 5.3 runs. The sign of s is therefore not a useful
diagnostic; track the closest generator pair instead. The flow.tex 5.1 sentence ("these
multipliers carry no sign") is still loose, since the normal cone forces s >= 0.

Revision 4: the PDF was never regenerated from the fixes; the five fixes were applied
directly to notes/gemini_integrators.tex (original backed up in /tmp only).

Pending test: alpha = infinity midpoint on the four-vortex flow, eps in {dt, 3dt, 10dt}:
failure time, midpoint energy, endpoint centroid gap, Newton iterations, compared with 5.3.

Revision 4, further fix applied to the .tex: M is a proper subset of dA (Table 1 and
Sec. 3.1), dA also has faces of degenerate partitions. Left as notes, not edited:
- Sec. 4.3 conditioning: Newton is affine-invariant, so rescaling a changes nothing except
  for iterative linear solvers; the global-convergence claim is unsupported (Psi only
  piecewise C^2, Hessian degenerates as generators merge).
- Sec. 1: a, b are multipliers of the partition constraints; the constraint on the
  particles is q in A, and a maximizer exists only for q in M.
- Sec. 2 intro: "unconditionally feasible" contradicts the distinct-generator condition.
- Sec. 5: "projection onto M" / "RATTLE on M" ignore the faces.

## Test (2026-11-27): alpha = infinity midpoint vs. the 5.3 Newmark integrator

Code: --integrator softened --midpoint --alpha inf (SoftenedIntegrator::_MidpointStep, the
alpha -> infinity limit: m = c, v^{k+1} = v^k + 4 (c - a)/dt; energy, volumes and gaps measured
at the midpoint). Sweep: run_sweep.py --method midpoint-inf newmark --flow 4vort, n = 5000,
dt = 0.01, 100 frames, runs/sweep-2026-11-27-midinf; analysis: analyze_generators.py.

| run | reached t | closest generators (min, at t) | max energy drift | iters/step | K/K0, vel. err at 0.3 / 0.6 / 1 |
|---|---|---|---|---|---|
| midpoint-inf eps=dt   | 1.00 | 0.24h at 0.76 | 1.0e-3 | 5.1 | 0.60 37%, 0.48 87%, 0.53 117% |
| newmark      eps=dt   | 1.00 | 0.49h at 0.65 | 1.6e-3 | 4.9 | 0.61 36%, 0.44 84%, 0.38 110% |
| midpoint-inf eps=3dt  | 0.88 (Newton max iters at frame 89) | 0.010h at 0.88 | 4.1e-4 | 7.4 | 0.94 7%, 0.84 24% |
| newmark      eps=3dt  | 0.93 (frame 94) | 0.019h at 0.88 | 8.1e-4 | 6.1 | 0.94 7%, 0.84 23% |
| midpoint-inf eps=10dt | 0.81 (frame 82) | 0.36h at 0.81 (last frame) | 7.2e-5 | 9.7 | 0.99 3%, 0.98 6% |
| newmark      eps=10dt | 0.81 (frame 82) | 0.071h at 0.81 | 1.6e-4 | 8.6 | 0.99 1%, 0.98 4% |

Findings: the scheme does not get past the failures: it fails at the same time as 5.3 for
eps = 10dt and earlier for eps = 3dt (0.88 vs 0.93). Particles stay >= 0.64h apart while two
generators merge (0.010h), confirming the face mechanism. The flow is the same as 5.3 (same
velocity errors); the energy drift is about half. Verdict: a remark (gauge-free, single
unbordered solve, half the drift), not a basis for rewriting Sec. 5.

## Time-step refinement at fixed eps (2026-11-27)

run_dt_refine.py (kappa = 1/eps^2 fixed, frames every 0.01), runs/dt-refine-2026-11-27.
Failure time (Newton failure at the step after the last frame):

| eps | dt | newmark | midpoint-inf |
|---|---|---|---|
| 0.03 | 0.01 / 0.005 / 0.0025 | 0.93 / 0.79 / 0.80 | 0.88 / 0.80 / 0.80 |
| 0.1  | 0.01 / 0.005 / 0.0025 | 0.81 / 0.80 / 0.80 | 0.81 / 0.81 / 0.81 |

Particles 0.63-0.67h apart at every failure; generators 0.04-0.4h in the last frame.
Velocity errors at t = 0.3 / 0.6 identical across dt (7/23-24% at 0.03, 1-2/4% at 0.1).
Energy drift falls with dt (midpoint-inf eps 0.1: 7e-5, 1e-5, 1.5e-6). Newton iterations per
step grow as dt shrinks (midpoint-inf eps 0.1: 9.7, 22, 49; newmark 8.6, 19, 41).

Conclusion: the failure time converges to t ~ 0.80 for both integrators and both eps, and the
coarse dt = 0.01 only delayed it at eps = 0.03. The generator merging belongs to the continuous
model on this flow (the trajectory reaches a face of dA), not to the discretization: no
integrator fixes it. Untested: eps = 0.01 (= dt in the runs that survive) with smaller dt, and the
one-vortex flow.

## Looser Newton tolerances (2026-11-27), dt = 0.005

run_dt_refine.py --dt 0.005 --tol 1e-4 1e-3. Failure time (1e-8 / 1e-4 / 1e-3):
newmark eps 0.03: 0.79 / 0.79 / 0.86; midpoint-inf eps 0.03: 0.80 / 0.74 / 0.87;
newmark eps 0.1: 0.80 / 0.35 / 0.81; midpoint-inf eps 0.1: 0.81 / 0.23 / 0.05.
At eps 0.03 with 1e-3 the runs go on a few frames past 0.80 only with merged generators
(newmark 0.007h at 0.81) and volume errors up to 1e-3. At eps 0.1 the loose solves fail early,
with generators at 0.15h by t = 0.23: the residual of an inexact solve drives the soft generator
motions. Looser tolerances do not help; keep 1e-8.

## Loose centroid tolerance only (e_u), e_w = 1e-8 (2026-11-27), dt = 0.005

runPP2D --shifttol U (after --volumetol); run_dt_refine.py --dt 0.005 --shifttol 1e-4 1e-3.
e_u = 1e-4 never binds: identical runs to 1e-8 (same failure times, iteration totals, closest
pairs; centroid gaps 1e-11), since Newton converges both residuals together and e_w sets the
stopping iteration. e_u = 1e-3 binds occasionally: eps 0.03 runs go on to 0.86-0.87 with
generators already merged (0.001-0.002h, gaps up to 1.7e-6), midpoint-inf eps 0.1 fails earlier
(0.73). No help.

## Where the generators merge

Last-frame closest pair of every failed four-vortex run (generators, not particles) lies at the
walls: eps = 0.03 at the side walls near mid-height ((0.477, -0.02), (-0.489, -0.01)); eps = 0.1
at the bottom-right corner ((0.48..0.49, -0.49..-0.50)), with generators slightly outside the
domain. These are the wall stagnation points and corners of the four-vortex field, where the flow
presses cells against the boundary. Lead for the model question: the soft generator modes normal
to the walls. The one-vortex flow (eps = 3dt) completes t = 1 with both integrators (closest
generators 0.69h).

Videos: experiments/pp2d/videos/{4vort,1vort}-eps3dt-newmark-vs-midpointinf.mp4
(make_video.py: cells, particles, generators; zoom follows the pair that comes closest).

## Cleanup (2026-11-27)

Deleted at the user's request: the run data of the sections above (runs/dt-refine-2026-11-27,
runs/sweep-2026-11-27-midinf) and the older runs/sweep-2026-11-26, start-2026-11-26,
splash-2026-11-26*, plus logs/; run_dt_refine.py; the --shifttol option; the alpha = infinity
midpoint step (softenedIntegrator.cpp) and its run_sweep.py method. The tables above are the only
record; the videos (experiments/pp2d/videos/) and analyze_generators.py / make_video.py remain.
