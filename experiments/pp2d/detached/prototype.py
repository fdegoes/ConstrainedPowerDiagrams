#!/usr/bin/env python3
"""Prototype: Power Particles in symplectic terms, with the velocity detached from the positions.

A Power Particles step is a velocity projection onto the velocities that keep the volumes of the
cells with the weights held fixed (the tangent space of the holonomic constraint V(q; w) = Vbar)
and a site update q' = q + beta (c(q) - q) + dt v'. The projection is the velocity step of RATTLE
for that constraint. The site update composes a drift with the point transformation
phi(q) = q + beta (c(q) - q), which is symplectic only through its cotangent lift
pi' = Dphi(q)^{-T} pi (Dphi from the derivatives of the centroids and the volumes with respect to
the sites and the weights, i.e. the blocks of the Hessian of the joint dual); PP keeps pi.

Schemes (state q, v, w; masses M = diag(Vbar)):
  pp           w = argmax F(q); v' = P(q, w) v; q' = phi(q) + dt v'.  Not symplectic.
  rattle       RATTLE for V(q; w) = Vbar with the weights w of the start held fixed: a SHAKE
               position step (q' = q + dt v - dt^2 M^-1 D(q)^T lam, V(q'; w) = Vbar) and the
               projection of the velocity at q'. Symplectic; no regularization.
  rattle-lift  the cotangent-lifted point map (q, pi) -> (phi(q), Dphi^{-T} pi), the weights
               re-solved at phi(q), then one RATTLE step. Each part is symplectic.
  rattle-lloyd the same without the lift (pi kept), the non-symplectic analogue of pp with an exact
               nonlinear volume step.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/detached/prototype.py <particles.pp>
      [--scheme pp rattle rattle-lift rattle-lloyd] [--dt 0.01] [--steps 100] [--beta 0.5]
"""

import argparse
import os
import re
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "benchmarks", "bourne"))
import bourne_ref as ref  # noqa: E402
from pysdot import OptimalTransport, PowerDiagram  # noqa: E402

OM = ref.make_box(-0.5, -0.5, 0.5, 0.5)


def load(path):
    t = open(path).read()
    f = lambda tag, k: np.array(re.findall(r"<%s\s+%s\s*/>" % (tag, r"\s+".join([r"([-\d.eE+]+)"] * k)), t), float)
    q, v, w, V = f("pos", 2), f("vel", 2), f("weight", 1).ravel(), f("targetVol", 1).ravel()
    return q, v, w, V / V.sum()


def cells(q, w):
    pd = PowerDiagram(positions=q, weights=w, domain=OM)
    return np.asarray(pd.centroids()), np.asarray(pd.integrals())


def derivatives(q, w):
    """dc/dq (2n x 2n), dc/dw (2n x n), dV/dq (n x 2n), dV/dw (n x n), from pysdot."""
    n = len(w)
    r = PowerDiagram(positions=q, weights=w, domain=OM).der_centroids_and_integrals_wrt_weight_and_positions()
    J = csr_matrix((r.m_values, r.m_columns, r.m_offsets), shape=(3 * n, 3 * n)).toarray()
    rc = np.r_[np.arange(0, 3 * n, 3), np.arange(1, 3 * n, 3)].reshape(2, n).T.ravel()  # rows cx_i, cy_i
    rv = np.arange(2, 3 * n, 3)
    cq, cw = rc, rv  # same layout for the columns (x_i, y_i, w_i)
    return J[np.ix_(rc, cq)], J[np.ix_(rc, cw)], J[np.ix_(rv, cq)], J[np.ix_(rv, cw)]


def solve_weights(q, V, w0):
    ot = OptimalTransport(positions=q, masses=V, weights=w0.copy(), domain=OM, verbosity=0, linear_solver="Scipy")
    ot.set_stopping_criterion(1e-12)
    ot.adjust_weights()
    return np.asarray(ot.get_weights())


def project(q, w, v, V):
    """Velocity projection onto D(q; w) v = 0 in the metric M (PP's, and RATTLE's velocity step)."""
    _, _, D, _ = derivatives(q, w)
    Mi = np.repeat(1.0 / V, 2)
    A = D @ (Mi[:, None] * D.T)
    mu = np.linalg.lstsq(A, D @ v.ravel(), rcond=None)[0]
    return (v.ravel() - Mi * (D.T @ mu)).reshape(-1, 2)


def lloyd_map(q, w, V, beta):
    """phi(q) = q + beta (c(q) - q) with the weights solving the volumes, and its Jacobian."""
    w = solve_weights(q, V, w)
    c, _ = cells(q, w)
    cq, cw, Vq, Vw = derivatives(q, w)
    # Weights follow the volumes: Vq dq + Vw dw = 0 (Vw has the constant mode; least squares).
    dwdq = -np.linalg.lstsq(Vw, Vq, rcond=None)[0]
    Dc = cq + cw @ dwdq
    Dphi = (1 - beta) * np.eye(len(q) * 2) + beta * Dc
    return q + beta * (c - q), Dphi, w


def shake(q, v, w, V, dt, iters=30):
    """Positions of RATTLE: q' = q + dt v - dt^2 M^-1 D(q)^T lam with V(q'; w) = Vbar."""
    Mi = np.repeat(1.0 / V, 2)
    _, _, D0, _ = derivatives(q, w)
    lam = np.zeros(len(V))
    for _ in range(iters):
        qn = (q.ravel() + dt * v.ravel() - dt * dt * Mi * (D0.T @ lam)).reshape(-1, 2)
        _, Vn = cells(qn, w)
        res = Vn - V
        if np.abs(res).max() < 1e-12 * V.max():
            return qn, True
        _, _, Dn, _ = derivatives(qn, w)
        A = -dt * dt * Dn @ (Mi[:, None] * D0.T)
        lam += np.linalg.lstsq(A, -res, rcond=None)[0]
    return qn, False


def step(scheme, q, v, w, V, dt, beta):
    if scheme == "pp":
        w = solve_weights(q, V, w)
        v = project(q, w, v, V)
        c, _ = cells(q, w)
        return q + beta * (c - q) + dt * v, v, w, True
    if scheme in ("rattle-lift", "rattle-lloyd"):
        qL, Dphi, w = lloyd_map(q, w, V, beta)
        if scheme == "rattle-lift":
            pi = np.repeat(V, 2) * v.ravel()
            pi = np.linalg.solve(Dphi.T, pi)
            v = (pi / np.repeat(V, 2)).reshape(-1, 2)
        q = qL
        w = solve_weights(q, V, w)
    qn, ok = shake(q, v, w, V, dt)
    vh = (qn - q) / dt
    return qn, project(qn, w, vh, V), w, ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("particles")
    ap.add_argument("--scheme", nargs="+", default=["pp", "rattle", "rattle-lift", "rattle-lloyd"])
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--beta", type=float, default=0.5)
    args = ap.parse_args()
    q0, v0, w0, V = load(args.particles)
    h = 1 / np.sqrt(len(V))
    for scheme in args.scheme:
        q, v, w = q0.copy(), v0.copy(), solve_weights(q0, V, w0)
        K0 = np.sum(V[:, None] * v * v)
        line = []
        for k in range(1, args.steps + 1):
            try:
                q, v, w, ok = step(scheme, q, v, w, V, args.dt, args.beta)
            except Exception as e:  # noqa: BLE001
                line.append("step %d failed: %s" % (k, e)); break
            if not ok:
                line.append("step %d: volume step did not converge" % k); break
            if k % (args.steps // 5) == 0:
                K = np.sum(V[:, None] * v * v)
                c, Vc = cells(q, w)
                dd, _ = cKDTree(q).query(q, k=2)
                line.append("t %.2f K/K0 %.3f volErr %.1e gap %.2f h pair %.2f h" % (
                    k * args.dt, K / K0, np.abs(Vc / V - 1).max(), np.linalg.norm(c - q, axis=1).max() / h,
                    dd[:, 1].min() / h))
        print("%-13s %s" % (scheme, " | ".join(line)), flush=True)


if __name__ == "__main__":
    main()
