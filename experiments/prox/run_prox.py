#!/usr/bin/env python3
"""Outer iteration of the softened dual G_alpha with the sites moved to the
generators after each maximization (q^{k+1} = p^k), i.e. the method of
multipliers on the centroid constraints with y = q / alpha.

Three kinds of targets, all with the volumes of one Voronoi diagram A:
  realizable    cbar = c_A (centroids of A)
  achievable    cbar = (c_A + c_B) / 2, with B the volume-constrained power
                diagram of other sites: a point of the convex set C that is
                generically not an exposed point, so not realizable
  unachievable  cbar = c_A + t qt_A, with qt_A the sites of A minus their
                volume-weighted mean: qt_A is an outward normal of C at c_A,
                so the closest achievable centroids are exactly c_A
Plus the perturbed and EBSD cases of Bourne et al. (benchmarks/bourne).

Per outer iteration it records the volume-weighted centroid residual
r^k = cbar - c^k, its change, the distance of c^k to c_A, the closest pair
of generators relative to their spread, and the solver status.

  external/bourne/.venv/bin/python experiments/prox/run_prox.py [--out DIR]
"""

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial.distance import pdist

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "bourne"))
import bourne_cases as bc  # noqa: E402
import bourne_ref as ref  # noqa: E402


def solve(box, v, cbar, q, alpha, maxiter=200):
    lines = ["box %r %r %r %r" % tuple(float(x) for x in box), "n %d" % v.size, "solver Halpha",
             "alpha %r" % float(alpha), "start 0", "volumetol 1e-10", "shifttol 1e-10", "maxiter %d" % maxiter,
             "notrajectory",
             "volumes " + " ".join(repr(float(x)) for x in v),
             "targets " + " ".join(repr(float(x)) for x in cbar.ravel()),
             "sites " + " ".join(repr(float(x)) for x in q.ravel())]
    with tempfile.TemporaryDirectory() as d:
        cpath, opath = os.path.join(d, "case.txt"), os.path.join(d, "out.json")
        with open(cpath, "w") as f:
            f.write("\n".join(lines) + "\n")
        subprocess.run([bc.BENCH, cpath, opath], check=True, stdout=subprocess.DEVNULL)
        with open(opath) as f:
            return json.load(f)


def wnorm(v, x):
    return float(math.sqrt(np.sum(v[:, None] * x ** 2)))


def closest_pair(p):
    """Closest generator pair over the rms spread of the generators."""
    spread = math.sqrt(np.mean(np.sum((p - p.mean(0)) ** 2, 1)))
    return float(np.min(pdist(p)) / spread)


def iterate(name, box, v, cbar, alpha, outer, cref=None, stop=False):
    """With stop: before each next step, stop if alpha is at or above the practical estimate of the
    distinctness bound at the new sites (the next maximizer may merge generators), or if the residual
    stagnates (|dr| < 1e-3 |r|, the targets are not achievable); the last diagram is kept."""
    q = cbar.copy()
    rows, prev = [], None
    for k in range(outer):
        r = solve(box, v, cbar, q, alpha)
        if not r["converged"] or not r["centroids"]:
            rows.append(dict(k=k, status=r["status"]))
            print("  %-14s k %3d  %s" % (name, k, r["status"]))
            break
        c = np.reshape(r["centroids"], (-1, 2))
        p = np.reshape(r["generators"], (-1, 2))
        res = cbar - c
        row = dict(k=k, status=r["status"], iters=r["iterations"], resid=wnorm(v, res),
                   dresid=wnorm(v, res - prev) if prev is not None else float("nan"),
                   maxerr=float(np.max(np.linalg.norm(res, axis=1) / np.sqrt(v))),
                   closest=closest_pair(p), qnorm=wnorm(v, q - np.average(q, 0, v)),
                   tocref=wnorm(v, c - cref) if cref is not None else float("nan"))
        rows.append(row)
        print("  %-14s k %3d  it %3d  |r| %.3e  |dr| %.3e  |c-cA| %.3e  closest %.3e  |q| %.3e" % (
            name, k, row["iters"], row["resid"], row["dresid"], row["tocref"], row["closest"], row["qnorm"]))
        prev = res
        q = p.copy()
        if row["resid"] < 1e-12:
            break
        if stop:
            case = bc.Case("tmp", "none", box, v, cbar, sites=q.copy(), group=bc.APPROXIMATE)
            row["alpha_max"] = bc.practical_alpha(case)
            if alpha >= row["alpha_max"]:
                row["stop"] = "bound (alpha %.3g >= estimate %.3g at the new sites)" % (alpha, row["alpha_max"])
            elif row["dresid"] < 1e-3 * row["resid"]:
                row["stop"] = "stagnation (|dr|/|r| %.1e)" % (row["dresid"] / row["resid"])
            if "stop" in row:
                print("  %-14s k %3d  STOP: %s" % (name, k, row["stop"]))
                break
    return rows


def synthetic(t):
    v, cA, XA = bc._voronoi(0, None)
    np.random.seed(7)
    XB = np.random.rand(v.size, 2)
    om = ref.make_box(0, 0, 1, 1)
    _, cB, _ = ref.solve_OT_problem(XB, v, om, relTol=1e-9)
    qt = XA - np.average(XA, 0, v)
    qt *= math.sqrt(np.sum(v)) / wnorm(v, qt)  # unit rms normal
    return v, cA, dict(realizable=cA.copy(), achievable=0.5 * (cA + cB), unachievable=cA + t * qt)


def alpha_at(box, v, cbar):
    case = bc.Case("tmp", "none", box, v, cbar, sites=cbar.copy(), group=bc.APPROXIMATE)
    return 0.99 * bc.practical_alpha(case)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--outer", type=int, default=40)
    ap.add_argument("--t", type=float, default=0.02, help="distance of the unachievable targets (rms, unit box)")
    ap.add_argument("--scale", type=float, nargs="+", default=[1.0], help="alpha as multiples of the estimate")
    ap.add_argument("--bourne", action="store_true", help="also the perturbed and EBSD cases")
    ap.add_argument("--stop", action="store_true", help="stop rules: distinctness estimate and stagnation")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    box = (0, 0, 1, 1)
    v, cA, targets = synthetic(a.t)
    runs = [(k, box, v, cb, cA) for k, cb in targets.items()]
    if a.bourne:
        for case in bc.make_cases():
            if case.group == bc.APPROXIMATE:
                runs.append((case.name, case.box, case.v, case.b, None))

    out = {}
    for name, bx, vv, cb, cref in runs:
        a0 = alpha_at(bx, vv, cb)
        for s in a.scale:
            key = "%s-x%g" % (name, s)
            print("%s: alpha %.4g (%g x estimate)" % (key, s * a0, s))
            out[key] = dict(alpha=s * a0, rows=iterate(name, bx, vv, cb, s * a0, a.outer, cref, a.stop))
    with open(os.path.join(a.out, "prox.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
