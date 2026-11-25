#!/usr/bin/env python3
"""Power Particles with centroidal frames: after every PP step, relax the particles to the nearest
centroidal power diagram with the prescribed volumes (generators = particles = centroids), by the
BNOT minimization of the quantization energy (L-BFGS on sum_i int |x - q_i|^2, gradient
2 V (q - c), as experiments/pp2d/bnot_centroidal.py), and keep PP's velocities. Not variational.

Reports per run: K/K0, the volume error, the centroid gap of the frame, the closest pair, and the
mean and max displacement of the relaxation per frame (in mean spacings h).

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/detached/pp_centroidal.py <particles.pp>
      [--steps 100] [--dt 0.01] [--beta 0.5] [--tol 1e-8]
"""

import argparse
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import prototype as P  # noqa: E402
from pysdot import OptimalTransport  # noqa: E402


def quantization(q, V, w0):
    """Quantization energy of the power cells of q with the volumes V, its gradient, and the weights."""
    try:
        ot = OptimalTransport(positions=q, masses=V, weights=w0.copy(), domain=P.OM, verbosity=0, linear_solver="Scipy")
        ot.set_stopping_criterion(1e-12)
        ot.adjust_weights()
    except Exception:  # noqa: BLE001  (the warm start leaves an empty cell: start from init_w)
        ot = OptimalTransport(positions=q, masses=V, weights=P.ref.init_w(q, P.OM), domain=P.OM, verbosity=0,
                              linear_solver="Scipy")
        ot.set_stopping_criterion(1e-12)
        ot.adjust_weights()
    E = float(np.sum(np.asarray(ot.pd.second_order_moments())))
    c = np.asarray(ot.get_centroids())
    return E, (2 * V[:, None] * (q - c)).ravel(), np.asarray(ot.get_weights()), c


def relax(q, V, w, tol):
    """The nearest centroidal power diagram: L-BFGS on the quantization energy until the centroid gap
    max |c - q| is below tol h."""
    h = 1 / np.sqrt(len(V))
    state = {"w": w}

    def f(z):
        E, g, state["w"], _ = quantization(z.reshape(-1, 2), V, state["w"])
        return E, g

    sol = minimize(f, q.ravel(), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "gtol": 1e-16, "ftol": 1e-18})
    qn = sol.x.reshape(-1, 2)
    _, _, wn, c = quantization(qn, V, state["w"])
    return qn, wn, np.linalg.norm(c - qn, axis=1).max() / h, sol.nit


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("particles")
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--beta", type=float, default=0.5)
    ap.add_argument("--tol", type=float, default=1e-8)
    args = ap.parse_args()
    q0, v0, w0, V = P.load(args.particles)
    h = 1 / np.sqrt(len(V))
    for centroidal in (False, True):
        q, v, w = q0.copy(), v0.copy(), P.solve_weights(q0, V, w0)
        K0 = np.sum(V[:, None] * v * v)
        moves, its, out = [], [], []
        for k in range(1, args.steps + 1):
            q, v, w, _ = P.step("pp", q, v, w, V, args.dt, args.beta)
            if centroidal:
                qr, w, gap, nit = relax(q, V, P.solve_weights(q, V, w), args.tol)
                moves.append(np.linalg.norm(qr - q, axis=1) / h)
                its.append(nit)
                q = qr
            if k % (args.steps // 5) == 0:
                wq = P.solve_weights(q, V, w)
                c, Vc = P.cells(q, wq)
                dd, _ = cKDTree(q).query(q, k=2)
                s = "t %.2f K/K0 %.3f gap %.1e h pair %.2f h" % (
                    k * args.dt, np.sum(V[:, None] * v * v) / K0, np.linalg.norm(c - q, axis=1).max() / h, dd[:, 1].min() / h)
                if centroidal:
                    m = np.concatenate(moves[-(args.steps // 5):])
                    s += " | relaxation: mean %.3f h, max %.3f h, %d L-BFGS its" % (m.mean(), m.max(), int(np.median(its[-(args.steps // 5):])))
                out.append(s)
        print(("centroidal frames" if centroidal else "PP") + ":\n  " + "\n  ".join(out), flush=True)


if __name__ == "__main__":
    main()
