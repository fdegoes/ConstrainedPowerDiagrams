# Implicit time discretizations of GM_alpha (2026-12-06)

Question: GM_alpha is explicit (symplectic Euler / Stormer-Verlet). Can another time discretization of the
same Lagrangian L = sum_i V_i |qdot_i|^2 - Phi_alpha(q) / eps^2 handle G_alpha better, beat GM_0, and
show the benefit of G_alpha over F?

## What any new discretization is up against

- GM_alpha fails because GM_0 lets particles cluster (closest pair 0.007-0.028 h on the four-vortex flow
  to t = 20, 0.16-0.26 h on the Beltrami flow by t = 0.8; PP_0 >= 0.45 h). The admissible alpha shrinks
  with the closest pair, and the G_alpha solve fails when two particles are closer than the difference
  of their shifts (experiments/pp2d/gm-check/GM_CHECK_REPORT.md).
- The clustering belongs to the continuous dynamics: dt / 4 fails at the same time (GMa eps 0.05, alpha 4:
  t = 0.29 vs 0.295), as did dt refinement for the exact-centroid integrators (notes/gemini-integrators-
  review.md: Newmark and the alpha = inf midpoint converge to the same failure at t ~ 0.80).
- Consequence: any consistent, non-dissipative scheme (midpoint, trapezoidal, Newmark avg. acceleration)
  converges to the same trajectories and inherits the clustering. Only a scheme that changes the dynamics
  at finite dt, i.e. damps the fast compressive modes (period ~ 2 pi eps / sqrt(1 + alpha)), can help.

## One identity makes every implicit step cost one G solve

Phi_alpha(q) = max_p Phi_0(p) - b |p - q|^2 (V-weighted norms), b = 1 + 1/alpha (flow.tex incnote), and
Phi_0(p) - |p|^2 is concave, so Phi_alpha has Hessian >= -2 b diag(V).

An implicit force evaluation of the form
    q = argmin_q  |q - qhat|^2 / H^2 + Phi_alpha(q) / eps^2        (H: the scheme's effective step)
is strictly convex iff r := b H^2 / eps^2 < 1, and then (Sion: convex in q, concave in p for b >= 1) the
min-max swaps. For fixed p the q-minimizer is q = (A qhat - B p) / (A - B), A = 1 / H^2, B = b / eps^2, and
the reduced objective is Phi_0(p) - b' |p - qhat|^2 with b' = b / (1 - r). So the step is

    1. one maximization of G_alpha' at qhat (sites = targets = qhat), with
           alpha' = 1 / (b' - 1) = (1 - r) / (1/alpha + r)          (alpha' < alpha)
    2. q = qhat + gamma (c - qhat),  c = centroids of that diagram,
           gamma = alpha r / (1 + alpha r)                          (0 < gamma < alpha / (1 + alpha))

i.e. a Power Particles step with the diagram of G_alpha' and relaxation sigma = gamma. No outer Newton
loop, no Hessian of Phi_alpha: the cost per step is the cost of GM_alpha (one G_alpha' solve). The schemes
differ only in the predictor qhat, the effective step H and the velocity update.

Check of the limits: r -> 0 (dt << eps): alpha' -> alpha, gamma -> alpha r -> 0, the explicit regime.
r -> 1: alpha' -> 0 (the diagram of F), gamma -> alpha / (1 + alpha).

## Proposals

Equation of motion: qddot = f(q) = -grad Phi_alpha(q) / (2 V eps^2) (masses 2 V, flow.tex). All schemes below
are A-stable or energy-stable for every dt with r < 1.

### P1. Implicit midpoint (2nd order, symplectic, energy-stable, no numerical damping)
    m = argmin |m - (q^k + dt v^k / 2)|^2 / (dt/2)^2 + Phi_alpha(m) / eps^2      (H = dt / 2)
    q^{k+1} = 2 m - q^k,   v^{k+1} = 2 (m - q^k) / dt - v^k
  Bound: dt < 2 eps sqrt(alpha / (1 + alpha)). Same continuous dynamics as GM_alpha.
  Chance: low. It conserves the energy that drives the clustering; the alpha = inf version (tested
  2026-11-27) failed at the same times as Newmark.

### P2. Backward Euler (1st order, L-stable, damps all modes)
    qhat = q^k + dt v^k,   H = dt,   q^{k+1} = qhat + gamma (c - qhat),   v^{k+1} = (q^{k+1} - q^k) / dt
  Bound: dt < eps sqrt(alpha / (1 + alpha)).
  = PP with the diagram of G_alpha' and sigma = gamma, except that the relocation feeds the velocity
  (a consistent force, not PP's remap). Fastest mode at the bound: omega dt < sqrt(alpha), damped by
  1 / (1 + omega^2 dt^2) per step (0.2 at alpha = 4).
  Chance: high to run (the relocation keeps the particles spread, the mechanism of PP); first-order
  damping of the slow flow too, so expect energy loss (the exact-centroid backward Euler lost 89 % of
  K by t = 1 at eps = dt). Example: eps = h / U0 = 0.141, alpha = 4, dt = 0.1: r = 0.63, alpha' = 0.41,
  gamma = 0.72.

### P3. BDF2 on (q, v) (2nd order, L-stable: damps the fast modes, accurate on the slow flow)
    (3 q^{k+1} - 4 q^k + q^{k-1}) / (2 dt) = v^{k+1},   (3 v^{k+1} - 4 v^k + v^{k-1}) / (2 dt) = f(q^{k+1})
  eliminates to q^{k+1} = qhat + (4 dt^2 / 9) f(q^{k+1}) with
    qhat = (4 q^k - q^{k-1}) / 3 + (2 dt / 9)(4 v^k - v^{k-1}),   H = 2 dt / 3,
    q^{k+1} = qhat + gamma (c - qhat),   v^{k+1} = (3 q^{k+1} - 4 q^k + q^{k-1}) / (2 dt)
  First step by P2. Bound: dt < (3/2) eps sqrt(alpha / (1 + alpha)).
  Chance: moderate to good. It damps exactly the compressive oscillations (omega dt > 1) while keeping the
  advection second-order; the open question is whether the damping it allows (omega dt up to
  1.5 sqrt(alpha)) is enough to stop the clustering, and how much energy it costs.

### P4. theta-method (dial between P1 and P2)
    q^{k+1} = q^k + dt v^{k+1},   v^{k+1} = v^k + dt f(q^{k+theta})  with q^{k+theta} = theta q^{k+1} + (1-theta) q^k
  gives q^{k+theta} = prox at qhat = q^k + theta dt v^k with H = sqrt(theta) dt; theta = 1/2 is P1-like,
  theta = 1 is P2. One knob for the energy / robustness trade-off. Chance: as P2-P3 for theta > 1/2.

## Expected comparison with GM_0 and the role of G_alpha

- All of P2-P4 relocate the particles towards the centroids at every step (gamma), which is what keeps
  PP's particles >= 0.45 h apart; GM_0 has no such term. So they should run where GM_alpha fails.
- The G_alpha benefit: with F (alpha = 0) the same implicit step is undefined (Phi_0 has no Hessian lower
  bound, r = infinity): the sup-convolution is what makes the implicit step a single convex solve. So these
  schemes need G_alpha, which is a clean argument for replacing F.
- Risk: alpha' < alpha, and alpha' -> 0 as r -> 1, so the sharpening seen by the step weakens exactly
  when the relocation is strong; the gaps must be measured. And the damping costs kinetic energy, which
  GM_0 conserves to 0.2 %.

## Tests (if chosen)

Implementation: GMIntegrator with a --scheme {explicit, be, bdf2, theta} option; the step is the predictor,
SolveSoftenedDiagram(alpha') at qhat, the relaxation, the velocity update. About 60 lines.
Runs: Beltrami (N = 900, t = 1) and four-vortex (n = 5000, t = 20), eps = h / U, alpha in {1, 2, 4, 8},
dt at 0.5 and 0.9 of each bound; against GM_0 and PP_0 / PP_alpha. Measures: t reached, rms / largest gap,
closest pair, K(t)/K(0), velocity error, cost per step.
