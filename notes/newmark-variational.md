# Is the constrained Newmark step variational?

Analysis of 2026-11-25 for the implicit constrained integrator (src/core/constrainedIntegrator.cpp,
IntegratorOptions::_newmarkTheta = beta below).

## The scheme

With the Lagrangian sum_i Vbar_i |dq_i/dt|^2 - kappa Phi(q) on the realizable set (latex/flow.tex),
the force per unit mass is kappa f with f = q - p (eq:flow-potential-gradient), defined up to the
normal at q. The step implemented is

    q_{k+1} - 2 q_k + q_{k-1} = dt^2 kappa (beta f_{k+1} + (1 - 2 beta) f_k + beta f_{k-1}) - N_k,

with N_k in the span of the current generators p^k, the translations and the localized
homotheties (eq:flow-shake-step-corr), and q_{k+1} realizable. beta = 0 is Stormer-Verlet
(eq:flow-discrete), which is variational: the discrete Euler-Lagrange equations of the action with
the trapezoidal (or any endpoint) quadrature of the potential, made stationary under the
holonomic constraint, put the force and the constraint force at q_k.

## Unconstrained Newmark is variational (Kane, Marsden, Ortiz and West 2000)

Let x_k = q_k - beta dt^2 kappa f(q_k). Substituting,

    x_{k+1} - 2 x_k + x_{k-1} = dt^2 kappa f(q_k),

i.e. Stormer-Verlet in x with the force evaluated at q(x). When kappa f = -M^{-1} grad V (M the
mass matrix), x = M^{-1} grad (1/2 |q|_M^2 + beta dt^2 V(q)) is a gradient map, invertible for small
dt, and the force is a gradient in x of the modified potential

    Vt(x) = V(q(x)) + (beta dt^2 / 2) grad V^T M^{-1} grad V,

because grad_x Vt = (dq/dx)^T (I + beta dt^2 H M^{-1}) grad V = grad V. So Newmark (gamma = 1/2)
is the variational Stormer-Verlet scheme of a modified Lagrangian in the variable x: symplectic
for the canonical form in x, a non-canonical one in q.

## With the holonomic constraint

The same substitution gives

    x_{k+1} - 2 x_k + x_{k-1} = dt^2 kappa f(q_k) - N_k.

This is SHAKE in x (hence variational) only if N_k is along the normal of the constraint in the
variable x, i.e. along (dq/dx)^T p^k (and the same for the translations and localized
homotheties), with dq/dx = (I - beta dt^2 kappa Df)^{-1}. The implementation corrects along p^k,
the normal in q. The two differ by I + O(beta kappa dt^2 |Df|): small when kappa dt^2 |Df| << 1,
but Df, the response of the generator offset to the particles, is large along the soft generator
modes (amplification A ~ 4e4), and in the parameter-free regime kappa dt^2 = 1.

A second, smaller point: f_{k+1} and f_{k-1} are defined up to the normals at their own steps;
the step fixes their gauge through the linear constraints relative to p^k, a consistent choice
but not the variational one.

## Conclusion

The implemented constrained Newmark step is exactly variational only for beta = 0 (eq. 32). For
beta > 0 it is a constrained version of a variational scheme whose constraint force is taken
along the normal in q instead of the normal in x; the discrepancy is controlled by
beta kappa dt^2 |Df| and is not small for kappa dt^2 = 1. An exactly variational version corrects
along (dq/dx)^T p^k, which needs the Jacobian of the generators with respect to the particles
(from the blocks of the Hessian of G).
