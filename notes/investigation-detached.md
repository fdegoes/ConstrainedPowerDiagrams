# Investigation: a symplectic integrator with the velocity detached from the positions

Opened and first answered on 2026-11-25. Question: can a variational, symplectic integrator keep
the velocity and the positions detached (v not the difference of positions), like Power
Particles, using the results of Sec. 4?

## Power Particles in symplectic terms

A PP step is (i) the projection of the velocities onto those that keep the cell volumes with the
weights held fixed, and (ii) the site update q' = q + beta (c(q) - q) + dt v'.
- (i) is the velocity step of RATTLE for the holonomic constraint V(q; w) = Vbar (weights
  frozen); its gradient D = dV/dq is the shift-weight block of the Hessian of G. Inside a full
  RATTLE step (a SHAKE position step that keeps the volumes exactly, then this projection) it is
  symplectic, and the velocity is then detached from (q' - q) / dt.
- (ii) composes a drift with the point transformation phi(q) = q + beta (c(q) - q) (a Lloyd step
  for beta = 1). A point transformation is symplectic only through its cotangent lift,
  pi' = Dphi(q)^{-T} pi; Dphi needs the derivatives of the centroids and the volumes with respect
  to the sites and the weights (the blocks of the Hessian of G). PP keeps pi unchanged.

## Prototype (experiments/pp2d/detached/prototype.py), n = 200, four-vortex, dt = 0.01, T = 1

| scheme | symplectic | K/K0 | volume error | centroid gap | closest pair |
|---|---|---|---|---|---|
| PP (beta = 1/2) | no | 0.992 | 1.2e-2 | 0.09 h | 0.71 h |
| RATTLE, weights frozen, no Lloyd | yes | 0.995 | 6e-15 | 0.29 h | 0.45 h |
| cotangent-lifted Lloyd + RATTLE | yes | blows up at step 14 | | | |
| Lloyd (no lift) + RATTLE | no | 0.993 | 6e-15 | 0.09 h | 0.72 h |

(pysdot's derivatives of the centroids and volumes were checked against finite differences to
1e-9: experiments/pp2d/detached/check_derivatives.py.)

The lifted scheme multiplies the kinetic energy by 1.02 at step 1, ~2.7 per step by step 10, and
reaches 193 K0 at step 13 before the particles collide. The smallest eigenvalue of Dphi is
exactly 1 - beta = 1/2 at every step: the modes the Lloyd step contracts fully (Dc ~ 0) have
their momenta doubled by Dphi^{-T} at every step.

## Conclusion

- This is Liouville's theorem: a symplectic map preserves phase-space volume, so a step that
  contracts the positions (a Lloyd step, PP's regularization) must expand the momenta by the
  inverse factor. PP's regularization is dissipative by nature and has no symplectic version.
- A detached velocity is possible symplectically (RATTLE for the frozen-weight volume
  constraint keeps the kinetic energy and the volumes exactly), but then the regularization has
  to be a force (a potential, which stores energy: the elastic trade-off of the constrained
  Newmark scheme) or a constraint (work-free). Without one the particles cluster (0.45 h at
  T = 1).
- By-product: RATTLE + Lloyd without the lift reproduces PP (K/K0 0.993, closest pair 0.72 h)
  with exact volumes (6e-15 instead of PP's 1.2e-2): an exact, nonlinear version of PP's volume
  step, not symplectic.

## Open

A work-free regularization: a constraint that keeps the arrangement regular. The centroid
constraint of Sec. 5.2 is work-free but does not (generators drift); combined with the frozen-
weight volume constraint it would overdetermine the particles. No candidate yet.

## Making every PP frame centroidal (2026-11-25)

Two readings, both tested on the four-vortex inputs.
- **Generators = particles = centroids** (centroidal power diagrams with the prescribed
  volumes), by relaxing every PP frame with BNOT (experiments/pp2d/detached/pp_centroidal.py,
  n = 200): the flow freezes. At t = 0.5 the particles have moved by 0.000 h (PP: 0.38 h): these
  diagrams are isolated configurations (d n equations in d n unknowns), and the relaxation pulls
  each advected frame back into the same one.
- **Particles at the centroids, generators free** (the realizable set C), by the constrained
  correction with no potential after every PP step (runPP2D --centroidal-frames, n = 5000): the
  projection moves the particles by < 1e-6, and the frames are exactly centroidal (gap 8e-9 h at
  t = 0.2, PP 2e-2 h). The generators, however, are far from the particles: the max offset is
  1.2 h after one step, 2.5 h after 5, 2.8 h after 20. The offset field is smooth (neighbours
  differ by < 0.3 h at step 1, < 0.9 h at step 20), follows the four-vortex pattern (zero at
  the vortex centres and the stagnation points), is not a homothety, and is not proportional
  to v or to v rotated by 90 degrees. It is the soft-mode amplification of the inverse
  centroid map: a 0.02 h centroid gap becomes a 1-3 h generator offset. The cells themselves
  barely change, since they have the same centroids and volumes. Their shape quality equals
  PP's (I/A^2 mean 0.1625 vs 0.1623, max 0.179 for both; regular hexagon 0.160), and the
  rendered diagrams cannot be told apart. So exact centroidal frames are cheap here: the same
  cells and the same flow, but generators that are not the particles. The open question is
  whether the offset keeps growing over long runs or saturates near 3 h (it was nearly flat
  from step 10 to step 20).
- In between, m Lloyd steps (beta = 1/2) per PP frame (n = 200, t = 0.5): the centroid gap falls
  from 0.015 h (m = 1, PP) to 0.011, 0.007, 0.004, 0.003 h (m = 2, 4, 8, 16), and the particles move
  by 0.38, 0.31, 0.22, 0.13, 0.07 h (the flow moves them by ~0.48 h): more centroidal frames hold
  the particles back from the flow, while the velocities (K/K0 0.994) are unchanged.
So PP's single partial Lloyd step is already a compromise between centroidal frames and
advection; frames cannot be made centroidal without giving up the flow.
