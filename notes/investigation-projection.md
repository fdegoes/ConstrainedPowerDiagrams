# Investigation: Sec. 5.2 with the correction as a projection onto C (softened primal, no gauges)

Opened on 2026-11-25 (the user's proposal: replace G in 5.2 by a primal approach with G_alpha,
which could replace the gauges). Code: src/core/constrainedIntegrator.cpp (_ProjectionStep),
IntegratorOptions::_correction, runPP2D --correction shake|projection|symmetric [--projalpha A]
[--reverse-at N].

## The projection is one G_alpha solve

By eq:regularized-projection, the maximizer of G_alpha with sites q and targets cbar has the
centroids Proj_C(cbar + q / alpha) (Vbar-weighted), exactly, for any alpha. So Proj_C(z) is the
maximizer with sites q^k and targets z - q^k / alpha; alpha and the sites only scale the
generators, p = alpha (z - Proj_C(z)), and change the conditioning. We take alpha = 1 / (kappa dt^2),
so that p ~ q (z - c ~ kappa dt^2 q). No gauge constraints, no cut-cell sides: the normal cone of C
at the solution (generators, translations, arms) comes with the solution.

The power-diagram centroids are the boundary of the convex set C, with outward normals the
generators (translations: C lies in the affine subspace sum Vbar c = |Omega| o). A tangent step from
a point of the boundary leaves C, and the dilation (1 + kappa dt^2) pushes outward, so the
prediction is outside C and its projection is on the boundary.

## The three corrections of qtilde = (1 + kappa dt^2) q^k + dt v^k (eq:flow-shake-step-pred)

- **Shake** (5.2): qtilde - s p^k - t - arms on the boundary of C: the normal at q^k.
  Variational, symplectic, reversible.
- **Projection**: q^{k+1} = Proj_C(qtilde): the normal at q^{k+1}. Always exists and is unique
  (C convex). Not symplectic, not reversible: an implicit treatment of the constraint force, which
  damps.
- **Symmetric**: q^{k+1} = qtilde + mu (n^{k-1} + n^{k+1}) + t on the boundary of C. In the two-step
  form, q^{k+1} - 2 q^k + q^{k-1} = kappa dt^2 q^k + mu (n^{k-1} + n^{k+1}) + t, symmetric under
  k - 1 <-> k + 1, hence time-reversible, and consistent with SHAKE (n^{k-1} + n^{k+1} = 2 n^k +
  O(dt^2)). The normals need a fixed scale (the constraint has no closed form): we take the gradient
  of the gauge function of C about its interior point o (every centroid at the domain centroid),
  n_i = p^c_i / sum_j Vbar_j p^c_j . (c_j - o), p^c the generators minus their Vbar-weighted mean.
  The multiplier of Proj_C(z) in these units is lambda(z) = sum_i Vbar_i (z_i - c_i) . (c_i - o), so
  mu solves mu + lambda(qtilde + mu n^{k-1}) = 0: a secant search, one projection per evaluation
  (about 4).
  Hairer's symmetric projection of a one-step map (normals at q^k and q^{k+1}) is not reversible in
  this two-step (position Verlet) form; in that form SHAKE is already the symmetric scheme, which is
  why the normals are at k - 1 and k + 1.

Warm start of each projection: the generators alpha (z - c_last), c_last the last projection, with
the weights solved for the volumes (needed by the secant search, whose z changes the scale of the
generators).

## Results: four-vortex, n = 5000, dt = 0.01 (volume and shift tolerances 1e-8)

**SHAKE** fails (Newton stall) at step 3-4 for kappa = 1 and at step 2 for kappa >= 100.

**Projection**, kinetic energy K (0.0050 at t = 0) at t = 0.3, 30 steps:

| kappa | 1 | 3 | 10 | 30 | 100 | 1000 | 1e4 |
|---|---|---|---|---|---|---|---|
| K(0.3) | fails step 4 | 0.00490 | 0.00470 | 0.00416 | 0.00273 | 0.00001 | 0.00000 |

Robust, but the damping grows with kappa: projecting from a distance d onto a boundary of
curvature A contracts the tangent motion by about 1 / (1 + d A), and the boundary of C is very
curved along the soft generator modes (d ~ kappa dt^2 |q|). PP loses 0.2% of K by t = 1.

**Symmetric**, T = 1 (100 steps), K and the total energy E = K + kappa Phi:

| kappa | breaks at | K at t = 0.2 / 0.4 / 0.6 / 0.8 | E at t = 0 / 0.2 / 0.8 |
|---|---|---|---|
| PP | - | 0.00500 / 0.00500 / 0.00499 / 0.00499 | (K) |
| 30 | t = 0.84 | 0.00498 / 0.00497 / 0.00495 / 0.00493 | 0.00597 / 0.00595 / 0.00596 |
| 100 | t = 0.82 | 0.00494 / 0.00490 / 0.00485 / 0.00479 | 0.00823 / 0.00818 / 0.00818 |
| 300 | t = 0.90 | 0.00481 / 0.00471 / 0.00458 / 0.00447 | 0.01470 / 0.01455 / 0.01456 |
| 1000 | t = 0.94 | 0.00442 / 0.00414 / 0.00386 / 0.00371 | 0.03732 / 0.03687 / 0.03688 |
| 1e4 | runs | 0.00187 / 0.00121 / 0.00083 / 0.00079 | 0.32821 / 0.32563 / 0.32599 |

At kappa = 3 it keeps K at 0.00500 to t = 0.2 and stalls at t = 0.21; at kappa = 1 at step 3.
The frames are exactly centroidal (gap 1e-11 to 1e-14, PP 1e-3) with exact volumes.

**Time reversal** (runPP2D --reverse-at N: N steps, the velocity reversed, N steps back; volume
tolerance 1e-10), largest distance to the start:

| | kappa = 100, N = 10 | kappa = 1, N = 2 |
|---|---|---|
| symmetric | 5.1e-7 h | the extra step fails |
| projection | 7.0e-2 h | 3.5e-4 h |
| SHAKE | (fails) | the extra step fails |

## Reading

- The projection makes 5.2 robust (always solvable, no gauges, one sparse solve per Newton step),
  at the cost of a damping that grows with kappa.
- The symmetric projection keeps 5.2's reversibility and its (total) energy behaviour while being
  far more robust than SHAKE (t ~ 0.8-0.9 instead of t ~ 0.03). Its kinetic energy still exchanges
  with kappa Phi: the elastic trade-off of the potential, as in Sec. 5.3.
- New properties with respect to PP: exactly centroidal frames, exact volumes, time-reversibility,
  a conserved total energy. Missing: PP's robustness and its kinetic energy (PP 0.998 K0 at t = 1).

## The stall at t ~ 0.8 (kappa = 100)

Halving the step down to dt / 32 (--retry 5) does not pass it. Frames 0-81: the largest NSM of the
cells rises from 0.175 to 0.237 (mean 0.1616 -> 0.1698), the closest particles from 0.90 h to
0.64 h, and the closest generators from 0.90 h to 0.34 h relative to their scale. The cells deform
with the flow (the Lagrangian-mesh degradation of notes/investigation-lifted.md) until the
projection's diagram degenerates; kappa = 100 does not keep them regular. The generators of the
symmetric step have half the particles' scale (rms spread 0.204 against 0.408: its multiplier is
half the projection's); alpha = 2 / (kappa dt^2), which restores the scale, fails at the first
step.

## The symmetric step with a Lloyd step (--projlloyd beta)

After each symmetric step: fit the generators to the particles by the homothety p ~ a c + b
(Vbar-weighted least squares; a ~ 0.5), phat = (p - b) / a (with the weights of the same diagram in
closed form, lhat = (1 - a) |phat|^2 - 2 b . phat + l / a), p <- phat + beta (c - phat), solve the
weights for the volumes, take the new centroids as the particles, keep the velocities (as PP).
Not reversible. Two robustness fixes were needed: the first guess of each step's projection uses
c = q + dt v (so the tangential motion does not enter the generators alpha (z - c); with c = q, the
guess was off by v / (kappa dt), 23 h at kappa = 30), and the root search for mu is bracketed in
[-lambda0, 0] (regula falsi, Illinois), with |F| <= 1e-7 lambda0.

n = 5000, dt = 0.01, analyze_frames.py (experiments/pp2d/projection/), t = 0.3 / 0.6 / 1:

| | K | velocity error | max NSM | closest pair | centroid gap |
|---|---|---|---|---|---|
| PP | 0.00500 / 0.00499 / 0.00499 | 0.8 / 1.2 / 2.1% | 0.186 / 0.203 / 0.209 | 0.82 / 0.72 / 0.70 h | 0.02 / 0.08 / 0.07 h |
| kappa 10, beta 1/2 | 0.00499 / 0.00498 / 0.00496 | 0.5 / 0.9 / 1.5% | 0.186 / 0.203 / 0.208 | 0.82 / 0.72 / 0.71 h | 0 |
| kappa 30, beta 1/2 | 0.00497 / 0.00494 / 0.00490 | 0.5 / 1.3 / 2.4% | 0.186 / 0.203 / 0.208 | 0.82 / 0.72 / 0.71 h | 0 |
| kappa 100, beta 1/2 | 0.00491 / 0.00483 / 0.00473 | 1.3 / 3.7 / 7.0% | 0.186 / 0.205 / 0.212 | 0.82 / 0.72 / 0.70 h | 0 |
| kappa 100, beta 0.1 | 0.00492 / 0.00484 / fails 0.95 | 1.3 / 3.8% | 0.186 / 0.215 | 0.81 / 0.70 h | 0 |

Largest volume error 4e-12 (PP 5e-3). kappa <= 3 stalls in the first steps (Newton of the
projection, the generators alpha (z - c) far from the particles); kappa = 30 with beta = 1 stalls at
the second step. At kappa = 10, beta = 1/2: PP's regularity and spacing, a lower velocity error,
0.8% of K lost (PP 0.2%), exact centroidal frames and volumes; about five projections per step.

Longer run, kappa 10, beta 1/2 (t = 1.5 / 2 / 2.7): K 0.00494 / 0.00492 / 0.00490 (PP 0.00498 /
0.00497 / 0.00496), velocity error 1.8 / 2.1 / 2.4% (PP 2.4 / 2.8 / 3.0%), max NSM 0.214 / 0.213 /
0.208 (PP 0.216 / 0.207 / 0.215), closest pair 0.76 / 0.72 / 0.76 h. Stops at t ~ 2.8: a projection's
Newton solve does not converge (the cells are regular, so not the degeneration of the stall without
the Lloyd step). Open: the robustness of that solve (--retry, a fallback start).

## The simple prediction q^k + dt v^k (--projforce quantization), 2026-11-25

The dilation kappa dt^2 q^k differs from the potential's force kappa dt^2 (q^k - p^k) by a normal at
q^k: equivalent for SHAKE (6e-13 h), not for the projections. Tested: q^k + dt v^k plus the
tangential part of kappa dt^2 (q^k - phat^k) (phat the generators in the particles' frame by the
homothety fit; the components along phat and the translations removed: the full force has the
normal component -kappa dt^2 |q - phat|^2 per unit normal and pulls the prediction inside C, which
made step 2 fail with push ~ 0). alpha adapted as S2 / lambda (S2 = sum Vbar |q - o|^2), with retries
x10 at the first step and x{0.1, 0.01, 0.001, 10, 100} later.
- Step 1 (centroidal start, zero force): lambda = 2.6e-7 (dilation at kappa 30: 5e-4), alpha 6.5e5
  after retries; generator offset after it 0.86 h.
- Step 2 or 3: the Newton solve stalls for every kappa in {0.3, 1, 100}, projection and symmetric,
  with and without Lloyd, for every alpha tried. The force is negligible at kappa = 0.3 (4e-7), so
  it is not the explicit stiffness kappa A dt^2.
- Reading: a target at distance delta from C needs alpha ~ 1 / delta (generators alpha (z - c) at
  the particles' scale), so the regularization 1 / alpha of the Hessian along the soft modes is
  ~ delta: the solve is as ill-conditioned as G. The dilation (delta ~ kappa dt^2 |q|) is what makes
  it well conditioned, and also what the projection contracts (the damping).
