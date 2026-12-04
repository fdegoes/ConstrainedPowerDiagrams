# Sec. 5 outline (2026-12-03)

Agreed direction: Power Particles (PP) and Gallouët–Mérigot (GM) both compute argmax F at the sites
and keep the sites "in the orbit" of its centroids, without control on the centroid residual.
We replace argmax F with argmax G_alpha and keep everything else in each method (PPa, GMa).
All fluid experiments, statistics and timings go to Sec. 6.3 (sec:results-flows).

Before drafting: back up flow.tex -> flow_v15.tex, results.tex -> results_backup-2026-12-03.tex.
Conventions: no forward references (a plain "we report experiments in \S\ref{sec:results-flows}" is
fine), every display equation numbered and labelled, explicit volume-weighted sums, PP with sigma = 1.

---

## Sec. 5 Semi-discrete Lagrangian Flows  (\label{sec:flow})

**Opening paragraph.** PP discretizes incompressible flows as moving power diagrams with prescribed
volumes; GM is its variational counterpart. In both, each step computes the volume-constrained
diagram of the sites (argmax F) and uses its centroids: PP moves the sites onto them, GM pulls the
sites towards them. The sites stay near the centroids, but neither method controls how near.
We show that replacing argmax F with argmax G_alpha of Sec. 4.2, with both sites and prescribed
centroids at the particles, sharpens the centroids while keeping every other part of each method.
Roadmap sentence; "we report experiments in \S\ref{sec:results-flows}".

## 5.1 Power Particles Revisited  (\label{sec:flow-revisited}; replaces sec:flow-gm)

**P1 Discretization.** Parcels, cells of a power diagram with prescribed volumes, particles = sites,
unit density, mass = volume. Time step notation q^k, v^k.

**P2 Power Particles.** The three stages with sigma = 1: argmax F at q^k; velocity projection with
the divergence/gradient of that diagram; relaxation onto the centroids plus advection,
eq:flow-pp-step  q^{k+1} = c^k + dt v^{k+1}. The velocities are carried over unchanged by the
relaxation, which dissipates the energy stored in the arrangement of the sites.

**P3 GM as a variational PP.** Potential Phi_0 = max_w F (eq:flow-gm-potential) = quantization error
+ centroid residual (eq:regularized-decomposition, alpha = 0); Lagrangian eq:flow-lagrangian with
stiffness 1/eps^2; eps as a relaxation time (Brenier 2000). The force 2 Vbar_i (q_i - c_i) pulls the
sites towards the same centroids as PP, but the residual becomes a restoring force on the
velocities instead of a relaxation of the positions (one sentence; replaces the ALE paragraph).
Symplectic Euler step, variational/symplectic/time-reversible, one max of F per step; Hessian bound
-> dt < 2 eps.

**P4 The uncontrolled residual.** PP: the residual at the start of each step is of order dt |v_i|
(the sites are advected away from the previous centroids). GM: the single parameter eps scales both
terms of Phi_0, so a smaller residual requires a stiffer potential, which amplifies the quantization
error, absorbs kinetic energy (GM Thm 1.4, h^2/eps^2 term) and tightens dt < 2 eps.

## 5.2 Sharpened Centroids  (\label{sec:flow-sharpened}; keep sec:flow-penalty / sec:flow-pp-softened as extra labels or update the refs)

**P1 The substitution.** argmax G_alpha with sites and prescribed centroids at q^k; generators
p = q + s, optimal shifts s_i = alpha (q_i - c_i) (eq:regularized-gradient-shift); weight gradient is
the one of F, so the volumes are enforced to the same tolerance; alpha -> 0 recovers F. By the
decomposition, its centroids are closer to the sites: the residual is weighted by (1 + alpha).
One sentence on the size of the gain, with the numbers in \S\ref{sec:results-flows}.

**P2 Power Particles.** Same three stages with the generators and centroids of the G_alpha diagram
in the projection and in eq:flow-pp-step. The shifts absorb part of the dt |v_i| gaps, so the
relaxation moves the sites less. Energy: similar to PP (numbers in the Results: four-vortex
K(20)/K(0) 0.912 vs 0.936; splash 66% vs 48% of the dissipable energy kept at t = 1.5).

**P3 Gallouët–Mérigot.** Phi_alpha = max G_alpha (eq:flow-softened-potential); residual scaled by
(1 + alpha) alone; force eq:softened-site-gradient; step eq:flow-softened-step (labels kept for
appendix-algorithms); Algorithm alg:flow-penalty and the Newton warm start; sup-convolution
eq:flow-sup-convolution and Moreau envelope eq:flow-moreau-envelope (condensed) -> Hessian bounds
-> eq:softened-time-step dt < 2 eps / sqrt(1 + alpha). Inherits GM's properties (variational,
symplectic, time-reversible, exact volumes) as long as the generators stay distinct
(eq:regularized-distinct). Since alpha scales only the residual, eps can stay at the value the flow
needs (eps = C h/U, from the old "Choice of eps" paragraph), so GM no longer needs to be stiff.

**P4 Choice of alpha.**
- PP: eq:flow-pp-alpha alpha = c h/(dt U0), c of order one (gaps of order dt |v| relative to h);
  longer runs need c below about 0.6 (number in the Results).
- GM: bounded by eq:softened-time-step and by the convergence of the max of G_alpha, which depends
  on eps and the layout but not on dt; alpha <= 8 at eps = h/U0 (number in the Results).
- Both: distinctness of the generators, estimate eq:regularized-practical.

## 5.3 Discussion  (\label{sec:flow-discussion})

**P1 Cost.** Each Newton iteration of G_alpha solves for d + 1 unknowns per particle instead of one,
and the solve takes a few more iterations, so tighter gaps cost time per step; for GMa this is
offset by the larger time step allowed at equal gaps (numbers in the Results).

**P2 Exact centroids (alpha -> infinity).** Phi_alpha -> the joint problem with centroids at the
particles: a holonomic constraint whose only multipliers are the d + 2 global homotheties
(eq:joint-nullspace). The constrained dynamics is locally well posed, but these global modes cannot
prevent local degeneracies: on the four-vortex flow, every energy-conserving scheme we tried
(SHAKE, Newmark, midpoint) stops where two neighbouring generators merge while their particles stay
apart, at a time that converges as dt -> 0, i.e. a property of the model. Hence alpha finite.
(Keep the existing incnote numbers.)

**P3 Implicit integrators.** Phi_alpha is smooth with bounded Hessian, so implicit schemes
(backward Euler, implicit midpoint) for GMa only nest the max of G_alpha in each step's solve.
Remark only, no experiments.

**P4 Entropic regularization.** Adding an entropy term to G_alpha is straightforward (as for F in
semi-discrete -> entropic OT), so the sharpened centroids can be used in Power PIC
\cite{Qu2022PowerPIC}. Remark only; bib entry to add (marked % verify).

Dropped: property table tab:flow-integrators (and its incnote), ALE / "Link to PP" paragraph with the
remap test (Hirt1974ALE, Lind2012Shifting only used there), "Incompressibility" paragraph (one clause
in 5.1 P3 instead), combined-update eq:flow-softened-combined and the dt sqrt(1+alpha) Lloyd
equivalence, the old incnotes on eps = 3dt runs.

---

## Sec. 6.3 Incompressible Flows (results.tex, sec:results-flows)

Delete the commented-out 2026-11-30 sweep. Move from flow.tex, unchanged in substance:
1. Setup: four-vortex flow, three layouts, n = 5000, h, U0, tolerance 1e-4, gap measures (gaps of
   the diagram each method uses), velocity error, kinetic energy.
2. GM vs GMa: eps = C h/U0 x dt x alpha sweep, eps = dt (Plateau-Holleville), timings, alpha limits.
3. PP vs PPa: dt x alpha sweep, plateau in c, failure threshold, timings.
4. Long runs to t = 20: tab:flow-ppa-long, fig:flow-ppa-long-gaps, -energy, -alpha.
5. Splash with a free surface: eq:flow-free-surface-cell, tab:flow-ppa-splash,
   fig:flow-ppa-splash-energy, fig:flow-ppa-splash-frames (from pending-figures.tex).
Note: the energy test at tol 1e-8 (runs/tol-energy-test) shows PPa's extra four-vortex dissipation
is not a tolerance effect; can go in an incnote.

## Other files to update
- intro.tex line 46: contribution bullet still describes the SHAKE / penalty integrators.
- results.tex, appendix-algorithms.tex: refs to sec:flow-penalty, sec:flow-pp-softened,
  sec:flow-discussion, eq:softened-time-step.
- pending-figures.tex: refs to eq:flow-free-surface-cell, tab:flow-ppa-splash (both move to results).
- implementation.tex line 31 (commented): tolerance 1e-4 inside the time steps.
- references.bib: Qu 2022 Power PIC.
