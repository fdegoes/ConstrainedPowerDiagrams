# Sec. 5 outline: the softened dual as a better Gallouët–Mérigot (2026-11-27, for approval)

Backup of the current section: `latex/flow_v6.tex`.

Thesis: Sec. 4.2 turns GM into a scheme with one extra parameter, alpha, that scales the centroid
residual alone. At the same time-step bound it keeps the particles 3-9x closer to their centroids
than GM, without GM's loss of kinetic energy, and keeps all of GM's properties (variational,
symplectic, reversible, exact volumes). It is not as accurate as Power Particles, but has properties
PP lacks.

## 5 (title: "Lagrangian Flows with Softened Centroids"; label sec:flow kept)
Intro: PP discretizes flows with power diagrams; GM gives the Lagrangian/variational version; we
show that Sec. 4 enables a better GM. One paragraph, no forward references.

## 5.1 Semi-discrete Lagrangian flows (rewritten from the GM perspective; replaces "Constrained Dynamics")
- Parcels as power cells with prescribed volumes (from the current 5.1, first paragraph).
- GM's potential Phi_0(q) = max_w D(w): the transport cost of the volume-constrained power
  diagram of the particles; by eq:regularized-decomposition with alpha = 0, quantization error +
  centroid residual sum V |c - q|^2. Lagrangian sum V |qdot|^2 - Phi_0/eps^2 (eq:flow-lagrangian),
  eps as the model's time scale (keep the current paragraph on eps).
- Force 2 V (q - c), Störmer-Verlet step, stability bound dt < 2 eps.
- Limitation: eps scales both terms, so tying particles to centroids needs a smaller eps, which
  also stiffens the system and drains kinetic energy into the potential.
Drops: the holonomic constraint, the gauge (s, t, s_B), cut cells, Fig. flow-blocks, eq:flow-gauge,
eq:flow-continuous.

## 5.2 Softened centroid potential (core; from the current 5.5 "Penalty-based Integrator")
- Phi_alpha = max J_alpha with sites = targets = q (eq:flow-softened-potential); decomposition
  quantization + (1 + alpha) residual: alpha scales the residual alone; GM is alpha = 0.
- Gradient eq:softened-site-gradient (no gauge), step eq:flow-softened-step, properties inherited
  from GM; one unbordered Newton solve of J_alpha per step (Algorithm alg:flow-penalty).
- Stability bound dt < 2 eps / sqrt(1 + alpha) (eq:softened-time-step) vs GM's dt < 2 eps; the
  fair comparison is GM at eps / sqrt(1 + alpha), same bound.
- Remark (2-3 sentences): the implicit midpoint rule removes the bound at the same cost and keeps the
  properties, but alpha is limited in practice by the Newton solve, not by stability (midpoint and
  explicit runs stop at the same times for alpha >= 8 at eps = 3dt).
- Choice of alpha (from results): a few units at eps = 3dt.

## 5.3 Exact centroids (alpha -> infinity) (one short subsection or a Discussion paragraph; replaces 5.2-5.4)
- alpha -> infinity gives the constrained potential Phi = max J; the particles are exact centroids,
  a holonomic constraint whose multipliers are the generator homotheties.
- All integrators we tried for it (SHAKE-type, Newmark, implicit projection, midpoint) stop at the
  same configuration: two generators merge at the wall stagnation points/corners of the four-vortex
  flow at t ~ 0.80, a time that converges as dt -> 0, i.e. a property of the model. This is why alpha
  stays finite.
Drops: the subsections Constrained Integrator, Implicit Constrained Integrator (and generalized-alpha),
Implicit Projection; the midpoint paragraph's results table; Algorithms alg:flow-constrained,
alg:flow-implicit, alg:flow-projection, alg:flow-constrained-newton (and the bordered-Newton /
branch-gauge appendices become unreferenced).

## 5.4 Discussion
- Property table: PP / GM / softened explicit / softened midpoint / exact centroids, columns:
  variational, symplectic, reversible, energy, exact volumes, centroid residual, cost per step,
  time-step bound.
- Link to PP (keep): splitting, Lloyd step, dissipation, no symplectic map; eq:flow-softened-combined
  with (1 + alpha) dt^2/eps^2 = 1 gives Lloyd + advection.
- Velocities are not divergence-free; the weights keep volumes exact (keep).
Drops: "Link to SHAKE", "Constrained vs. relaxed integrators".

## Results (Sec. 6.4) needed
- GM vs softened alpha sweep at eps = 3dt (done: run_gm_alpha.py, figure gm-vs-softened.png).
- Equal-bound table: GM at eps / sqrt(1 + alpha) vs softened (done for alpha = 2, 4).
- Still to run: one-vortex flow, a second eps, PP in the same table (velocity and volume errors),
  timings.
- Reconcile results.tex (alpha = 0.028 rule; 0.1 / 0.5 / 1 failing at steps 100 / 70 / 55).

## Open questions
1. Title of Sec. 5.
2. 5.3 as a short subsection or a Discussion paragraph.
3. What to do with the unreferenced appendices (bordered Newton, branch gauges, cut-cell algorithm).
