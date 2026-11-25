# Investigation: generators as the configuration, with the kinetic energy of the cells (branch 1)

Opened on 2026-11-25. The question: if the generators (p, with the weights slaved to the
prescribed volumes; equivalently the lifted points (p, |p|^2 - w)) are the configuration, which
kinetic energy should they carry, and does a variational integrator built on it behave like PP?
Code: experiments/pp2d/lifted/ (geometry.py: exact power cells, moments up to order 2 and their
derivatives in (p, w), checked against pysdot to 1e-16 and finite differences to 1e-10; metric.py:
the metrics; lifted.py: the integrator; make_input.py: centroidal inputs).

## The kinetic energy

A generator velocity pdot, with the weights following the volumes, moves the centroids by
J_c pdot and the central second moments S_i = int_{C_i} (x - c_i)(x - c_i)^T by J_S pdot.
- **Centroid metric** M_c = J_c^T diag(V) J_c: the particles' kinetic energy.
- **Bures-Wasserstein metric** M_BW: per cell tr(X S X) with X S + S X = dS, the kinetic energy of
  the minimal affine velocity field x -> X (x - c_i) that changes the second moments by dS
  (the Wasserstein metric of the Gaussian with the cell's mean and covariance; APIC-like).

Both vanish on the gauge: the translations and the dilation of the generators (3 modes in 2D).

**With M_c alone, the variational integrator is the SHAKE step of Sec. 5.2 with no potential.**
The discrete Lagrangian (1/2dt) sum V |c(p_{k+1}) - c(p_k)|^2 gives
J_c(p_k)^T V (c_{k+1} - 2 c_k + c_{k-1}) = 0: the centroid acceleration lies in the normal space
of the realizable set at c_k (the scaled generators, translations, arms). So branch 1 is new only
through the deformation term.

**The deformation term gives the soft modes their inertia** (n = 200, the centroidal four-vortex
input, eigenvalues of the metric per unit volume-weighted generator motion, gauge excluded):

| metric | smallest | below 1e-5 | below 1e-4 | below 1e-3 | below 1e-2 | median |
|---|---|---|---|---|---|---|
| M_c | 3.9e-7 | 10 | 32 | 89 | 167 | 0.031 |
| M_c + M_BW | 1.2e-4 | 0 | 0 | 22 | 105 | 0.091 |

(397 modes.) The condition number falls from 2.6e6 to 8.7e3. The soft modes of the constrained
integrator (generator motions that barely move the centroids) do change the cells' shapes.

## The integrator

Discrete Lagrangian, with no parameter other than the optional potential U:
  L_d(p_k, p_{k+1}) = 1/(2 dt) sum_i [ V_i |c_i^{k+1} - c_i^k|^2 + BW(S_i^k, S_i^{k+1}) ] - dt U(p_k),
BW(A, B) = tr(A + B - 2 (A^1/2 B A^1/2)^1/2) (the Bures-Wasserstein cost, homogeneous in the
volume; a lower bound of the transport cost between consecutive cells by Gelbrich's inequality).
With dBW/dA = I - T(A, B), T(A, B) the linear transport map from N(0, A) to N(0, B), the discrete
Euler-Lagrange equations are
  J_c(p_k)^T V (c(p) - c_k) + 1/2 J_S(p_k)^T g(T(S_k, S(p)) - I) = dt pi_k - dt^2 grad U(p_k),
  pi_{k+1} = 1/dt [ J_c(p)^T V (c(p) - c_k) + 1/2 J_S(p)^T g(I - T(S(p), S_k)) ],
g(X) = (Xxx, 2 Xxy, Xyy), solved for p = p_{k+1} by Newton (exact derivative of T) bordered by the
gauge. Variational, hence symplectic and momentum-preserving; the particles are the centroids, the
velocity is the derivative of the centroids, and the generators move freely. Newton takes 2
iterations per step at dt = 0.01.

Initial data: generators at the centroidal input, momentum from the least-squares fit of the
centroid velocities to the four-vortex field and of the second-moment rates to its affine flow.
The four-vortex field is a steady Euler solution, so its value at the current centroids is the
reference for the velocity error.

## Results, n = 200, dt = 0.01

| scheme | breaks at | H/H0 | K at t = 0.5 / 1 / 3 | velocity error (t) | max NSM (t) |
|---|---|---|---|---|---|
| PP (beta = 1/2) | runs | (K 0.0050 -> 0.0049) | 0.0050 / 0.0050 / 0.0049 | 7% (0.25), 12% (1), 23% (3) | 0.18-0.21 |
| lifted, U = 0 | t ~ 0.47 | 1.0000 | | 0.6% (0.25), 0.7% (0.45) | 0.178 -> 0.208 (0.45) |
| lifted, kappa = 1 | t ~ 0.55 | 1.0002 | 0.0050 | 1.1% (0.5) | 0.215 (0.5) |
| lifted, kappa = 10 | t ~ 1.1 | 1.0004 | 0.0045 / 0.0037 | 7% (0.5), 23% (1) | 0.211, 0.286 (1) |
| lifted, kappa = 100 | runs | 1.0000 | 0.0018 / 0.0014 / 0.0016 | 49% (0.5), > 100% | 0.186 |

U = kappa sum_i tr S_i (the quantization error about the centroids, minimal at the centroidal
input). NSM = int |x - c|^2 / V^2 per cell (regular hexagon 0.160). "Breaks": pysdot cannot find
the weights of a Newton iterate (a cell collapses).

- **Without a potential** the scheme is exact in energy and 10x more accurate than PP in the
  velocities, but the cells are material elements: the strain of the flow (rate 2 pi s = 0.63)
  stretches them, and a cell collapses at t ~ 0.47. This is a Lagrangian mesh without remeshing.
- **With U**, the same trade-off as the earlier potentials: a weak kappa does not hold the cells, a
  strong one turns the flow into an elastic oscillation (kappa = 100 keeps regular cells and the
  total energy, but 70% of the kinetic energy is in U).

The failures are genuine (with a backtracking line search on the Newton steps): at kappa = 10 the
largest NSM grows from 0.286 (t = 1) to 0.314 (t = 1.2) while two generators approach to 0.04 h.

## n = 1000 (dt = 0.01): the window does not widen

| kappa | velocity error t = 0.25 / 0.5 | max NSM t = 0.5 | breaks at |
|---|---|---|---|
| PP | 3.2% / 4.2% | 0.208 | runs (8.9% at t = 1.5) |
| 1 | 0.2% / 0.4% | 0.227 | 0.5-0.75 |
| 3 | 0.3% / 0.8% | 0.226 | 0.5-0.75 |
| 10 | 0.6% / 2.0% | 0.223 | 0.5-0.75 |
| 30 | 1.5% / 4.9% | 0.218 | 0.75-1.0 (K down 12% at t = 0.75) |

I had predicted a window gamma^2 < kappa < v^2/h^2 widening like 1/h^2, from the shape restoring
rate sqrt(2 kappa) of a single cell. That is wrong: the restoring force acts only on the non-affine
distortion of the cells, while the flow strains the arrangement as a whole, which U resists only
through its shear modulus mu ~ kappa h^2. Holding the arrangement against a strain rate gamma over
the domain size L needs a shear wave speed sqrt(kappa) h > gamma L, i.e. kappa > (gamma L / h)^2,
and the stored energy kappa h^2 eps^2 ~ (gamma L)^2 eps^2 is then comparable to the kinetic
energy v^2 at every resolution. So the window is empty: with a conservative potential the cells
either deform with the flow until they collapse (a Lagrangian mesh) or the arrangement responds
as an elastic solid.

## The weight of the deformation inertia

L_d with eps_BW BW in place of BW (--bw), n = 200:

| eps_BW | kappa = 0 | kappa = 1 | kappa = 10 |
|---|---|---|---|
| 1 | breaks ~0.47 | breaks ~0.55 | breaks ~1.2 |
| 0.1 | generators within 0.02 h at t = 0.25, breaks | breaks ~0.8 | breaks ~1.3 |
| 0.01 | breaks before t = 0.25 | breaks ~0.8 | breaks ~1.3 |

Without the deformation inertia the generators collide through the soft modes, so the inertia is
needed; the collapse of the cells is set by kappa, not by eps_BW.

## A hybrid: the variational step plus PP's Lloyd step on the generators

After each variational step, p <- p + beta (c - p), and the velocities (the centroid velocities
and the second-moment rates, not the momentum) are fitted again at the new generators (--lloyd).
Keeping the momentum instead fails within a few steps: at the moved generators the same covector
is a large velocity along the soft modes (as for the cotangent lift in
notes/investigation-detached.md). Not variational, not symplectic; no potential.

n = 200, dt = 0.01, velocity error against the steady field:

| t | 0.5 | 1 | 1.5 | 2 | 2.5 | 3 |
|---|---|---|---|---|---|---|
| PP (beta = 1/2) | 7.9% | 11.8% | 13.6% | 17.7% | 20.9% | 23.1% |
| lifted + Lloyd, beta = 1/2 | 1.2% | 4.9% | 6.2% | 8.1% | 9.1% | 10.3% |

| lifted + Lloyd, beta = 1 | 1.3% | 4.0% | 6.7% | 7.6% | 9.8% | 10.3% |

The hybrid keeps cells as regular as PP's (beta = 1/2: max NSM 0.19-0.22, closest centroids
0.77 h; beta = 1: max NSM 0.18-0.21, mean 0.165, more regular than PP), the centroid kinetic
energy at 0.0050 (as PP), the generators within 0.12 h (beta = 1/2) or 0.02 h (beta = 1) of the
centroids, and the total energy (with the deformation term) within 0.8% (slowly increasing).
With beta = 0.1 it breaks at t ~ 1.7, with beta = 0.02 before t = 1: it needs PP's strength of
relaxation.

n = 1000, beta = 1/2 (T = 1.5):

| t | 0.25 | 0.5 | 0.75 | 1 | 1.25 | 1.5 |
|---|---|---|---|---|---|---|
| PP (beta = 1/2) | 3.2% | 4.2% | 6.2% | 7.2% | 8.1% | 8.9% |
| lifted + Lloyd, beta = 1/2 | 0.3% | 0.9% | 2.2% | 2.8% | 3.1% | 3.5% |

with the max NSM 0.205-0.216 (PP 0.198-0.219), closest centroids 0.70-0.78 h (PP 0.70-0.82 h),
H/H0 1.0006. The gain over PP (2.5x at t = 1.5) holds with resolution.

## Conclusion

- The generators need a kinetic energy of their own: without it (centroid kinetic energy only,
  i.e. Sec. 5.2) the soft modes have no inertia. The Bures-Wasserstein deformation term gives it
  to them, and the variational integrator is then well conditioned (2 Newton iterations per step)
  and conserves the energy.
- A conservative scheme still cannot keep the cells regular under a sustained strain: the cells
  are then material (they deform with the flow and collapse) or, with a potential, the
  arrangement is an elastic solid. This holds at every resolution.
- The relaxation PP uses, a Lloyd step on the generators, fixes this at a small cost in energy,
  and on top of the variational step it halves PP's velocity error (n = 200, t = 3) or better
  (2.5x, n = 1000, t = 1.5). The result is not symplectic, but it is the closest to "PP-quality
  and variational" so far: the dynamics is a discrete Lagrangian, and only the regularization is
  not.

## Open

- Cost: the prototype uses dense Jacobians (n = 1000: 8 s per step). The Newton matrix
  J_c^T V J_c + J_S^T Q J_S is a Schur complement of a sparse system in (p, w), the same structure
  as the bordered Hessian of the joint dual.
