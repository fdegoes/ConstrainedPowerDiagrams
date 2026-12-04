#!/usr/bin/env python3
"""Anchored Lloyd iterations with the softened dual, from a Poisson-disk input q0.

Each iteration maximizes the softened dual with sites q and targets cbar = q0,
then moves the sites to the centroids, q <- c. This is block descent of
  E(q, C) = sum_i int_{C_i} |x - q_i|^2 + alpha sum_i Vbar_i |s_i|^2,
  s_i = (V_i / Vbar_i) (c_i - q0_i)      (eq:regularized-primal),
so alpha = 0 is Lloyd and alpha -> inf keeps the centroids at q0. At a fixed
point q = c the shifts are u = alpha (q0 - c), i.e. the generators are
p = (1 - alpha) c + alpha q0: alpha = 1 is the diagram of q0 itself (with exact
volumes: one Lloyd step of BNOT). Runs with alpha > 1 start there.

Two families:
  volume   exact volumes 1/n: solveCells Halpha (alpha = 0: F, i.e. the
           Lloyd iterations of BNOT)
  voronoi  weights fixed to zero, no volume constraint: solveCells Galpha
           (alpha = 0: Voronoi, i.e. the Lloyd iterations of CVT)
  jitter   baseline of Xin et al. 2016 (bib/levy_cpd.pdf, Sec. 5.2): Lloyd
           with exact volumes jittered as (1 + tau rand(-1, 1)) / n, then
           normalized; the "alpha" column holds tau

Per run it writes runs/<family>-a<alpha>-s<seed>.npz with the point sets at
log-spaced iterations and the last one, and a row of metrics per recorded
iteration to runs/metrics.csv.

  external/bourne/.venv/bin/python experiments/bluenoise/run_anchored.py \
      [--n 1024] [--seeds 0 1 2] [--alphas 0 0.25 ...] [--families volume voronoi]
"""

import argparse
import csv
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SOLVE = os.path.join(ROOT, "build", "solveCells")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "synthetic"))
import metrics as M  # noqa: E402
from generate import dart_throwing  # noqa: E402


def _fmt(v):
    return " ".join(repr(float(t)) for t in np.ravel(v))


def solve_cells(method, q, targets=None, alpha=None, warm=None, polygons=True, volumes=None):
    """One solveCells call; warm = (generators, shiftedWeights)."""
    n = len(q)
    lines = ["n %d" % n, "method " + method, "sites " + _fmt(q), "volumeTolerance 1e-10", "shiftTolerance 1e-10",
             "maxIterations 200"]
    if targets is not None:
        lines.append("targets " + _fmt(targets))
    if volumes is not None:
        lines.append("volumes " + _fmt(volumes))
    if alpha is not None:
        lines.append("alpha %r" % float(alpha))
    if warm is not None:
        lines += ["generators " + _fmt(warm[0]), "shiftedWeights " + _fmt(warm[1])]
    if polygons:
        lines.append("polygons 1")
    with tempfile.TemporaryDirectory() as d:
        ip, op = os.path.join(d, "in.txt"), os.path.join(d, "out.txt")
        with open(ip, "w") as f:
            f.write("\n".join(lines) + "\n")
        r = subprocess.run([SOLVE, ip, op], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        out = {"polys": {}}
        if os.path.exists(op):
            for line in open(op):
                key, *vals = line.split()
                if key == "poly":
                    out["polys"][int(vals[0])] = np.array(vals[1:], float).reshape(-1, 2)
                elif key == "status":
                    out[key] = vals[0]
                else:
                    out[key] = np.array(vals, float)
    out["ok"] = r.returncode == 0
    out["stderr"] = r.stderr.strip()
    for k, dim in (("generators", 2), ("centroids", 2), ("edges", 2)):
        if k in out:
            out[k] = out[k].reshape(-1, dim)
    if "edges" in out:
        out["edges"] = out["edges"].astype(int)
    return out


def poisson_disk(n, rho, seed):
    """n dart-throwing points in the unit square at relative radius rho
    (minimum distance rho times the hexagonal spacing)."""
    r = rho * M.hex_spacing(n)
    rng = np.random.default_rng([seed, n])
    return dart_throwing(n, rng, spacing=lambda p: np.full(np.shape(p)[:-1], r), max_tries_per_point=20000)


def energy(q, q0, A, C, I, alpha):
    """E(q, C) of the module docstring, with Vbar = 1/n."""
    n = len(q)
    quant = np.sum(I + A * np.sum((C - q) ** 2, 1))
    pen = 0.0 if alpha == 0 else alpha * np.sum((A * n) ** 2 / n * np.sum((C - q0) ** 2, 1))
    return float(quant), float(pen)


def record(row_base, k, x, q0, out, A, C, I, integrands):
    n = len(x)
    h = 1 / math.sqrt(n)
    st = M.structure(x, out["edges"], out["polys"])
    cp, nn = M.closest_pair(x)
    eg, eh = M.quadrature(x, integrands)
    bnd = M.boundary_cells(out["polys"])
    inner = np.array([i not in bnd for i in range(n)])
    row = dict(row_base)
    row.update(iteration=k, nsm=float(np.mean(I / A ** 2)), nsm_inner=float(np.mean((I / A ** 2)[inner])),
               volume_cv=float(A.std() / A.mean()), displacement=float(np.mean(np.linalg.norm(x - q0, axis=1)) / h),
               closest=cp, nearest_mean=nn, hex=st["hex"], valence_std=st["valence_std"], psi6_local=st["psi6_local"],
               psi6_global=st["psi6_global"], quad_gauss=eg, quad_half=eh,
               gen_closest=M.closest_pair(out["generators"])[0])
    return row


CONTINUATION = {}  # (family, seed) -> sites and warm start of the last fixed point with alpha >= 1


def run(family, alpha, seed, args, integrands, writer):
    n = args.n
    q0 = poisson_disk(n, args.rho, seed)
    q = q0.copy()
    h = 1 / math.sqrt(n)
    save = {0} | {2 ** j for j in range(12)}
    snaps, rows = {}, []
    warm, Eprev, status, t0 = None, None, "converged", time.time()
    key = (family, seed)
    if alpha > 1 and family in ("volume", "voronoi"):
        # Continuation: start from the fixed point of the previous alpha >= 1 of
        # this run list, or near the alpha = 1 fixed point (generators q0, sites at
        # the centroids of the diagram of q0). From q = q0 the first shifts
        # alpha (q0 - c) put the generators far beyond q0 and the first solve fails
        # for alpha >= 2.
        if key in CONTINUATION:
            q, warm = CONTINUATION[key]
            q = q.copy()
        else:
            d = solve_cells("F" if family == "volume" else "voronoi", q0, polygons=False)
            q = d["centroids"].copy()
            warm = (q0, d["shiftedWeights"])
    base = dict(family=family, alpha=alpha, seed=seed, n=n, rho=args.rho)
    vol = None
    if family == "jitter":
        vol = 1 + alpha * np.random.default_rng([seed, n, 7]).uniform(-1, 1, n)
        vol /= vol.sum()
    for k in range(args.iters + 1):
        if family == "jitter":
            out = solve_cells("F", q, warm=warm, volumes=vol)
        elif family == "volume":
            out = (solve_cells("F", q, warm=warm) if alpha == 0 else solve_cells("Halpha", q, q0, alpha, warm))
        else:
            out = (solve_cells("voronoi", q) if alpha == 0 else solve_cells("Galpha", q, q0, alpha, warm))
        if not out["ok"]:
            status = "failed at %d: %s" % (k, out["stderr"][-200:])
            break
        A, C, I = M.cell_moments(out["polys"], n)
        # the solve maximizes the dual for the current sites, i.e. minimizes E over C
        E = sum(energy(q, q0, A, C, I, 0.0 if family == "jitter" else alpha))
        if Eprev is not None and E > Eprev * (1 + 1e-9):
            print("  warning: E increased at %d: %.10e -> %.10e" % (k, Eprev, E))
        Eprev = E
        step = float(np.max(np.linalg.norm(C - q, axis=1)) / h)
        last = k == args.iters or step < args.tol
        if k in save or last:
            snaps[k] = (C.copy(), out["generators"].copy())
            row = record(base, k, C, q0, out, A, C, I, integrands)
            row.update(energy=E, step=step, solver_iterations=int(out["iterations"][0]))
            rows.append(row)
        if last:
            if alpha >= 1 and step < args.tol:
                CONTINUATION[key] = (C.copy(), (out["generators"].copy(), out["shiftedWeights"].copy()))
            break
        # warm start: Halpha from the previous diagram; Galpha from the previous
        # shifts u = p - q (a fixed-weight solve cannot reproduce the diagram);
        # F from the previous weights (generators = sites)
        if family == "jitter" or (family == "volume" and alpha == 0):
            warm = (C, out["shiftedWeights"])
        elif family == "volume":
            warm = (out["generators"], out["shiftedWeights"])
        else:
            warm = (C + out["generators"] - q, np.zeros(n))
        q = C
    seconds = time.time() - t0
    for row in rows:
        row.update(status=status, seconds=seconds, final=int(row is rows[-1]))
        writer.writerow(row)
    np.savez_compressed(os.path.join(args.out, "%s-a%g-s%d.npz" % (family, alpha, seed)), q0=q0,
                        iterations=np.array(sorted(snaps)), points=np.array([snaps[i][0] for i in sorted(snaps)]),
                        generators=np.array([snaps[i][1] for i in sorted(snaps)]))
    last = rows[-1] if rows else {}
    print("%-7s alpha %-5g seed %d: %s, %d iterations, step %.1e, hex %.3f, psi6 %.3f, nsm %.5f, disp %.3f, %.0f s"
          % (family, alpha, seed, status, last.get("iteration", -1), last.get("step", float("nan")), last.get("hex", float("nan")),
             last.get("psi6_local", float("nan")), last.get("nsm", float("nan")), last.get("displacement", float("nan")), seconds))


FIELDS = ["family", "alpha", "seed", "n", "rho", "iteration", "status", "final", "seconds", "solver_iterations", "energy", "step",
          "nsm", "nsm_inner", "volume_cv", "displacement", "closest", "nearest_mean", "gen_closest", "hex", "valence_std",
          "psi6_local", "psi6_global", "quad_gauss", "quad_half"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--rho", type=float, default=0.7)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--alphas", type=float, nargs="+", default=[0, 0.25, 0.5, 1, 2, 4, 8])
    ap.add_argument("--families", nargs="+", default=["volume", "voronoi"])
    ap.add_argument("--taus", type=float, nargs="+", default=[0, 0.1, 0.2, 0.4, 0.8],
                    help="capacity jitters of the jitter family")
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--tol", type=float, default=1e-6, help="stop when max |c - q| / h is below")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    integrands = M.make_integrands()
    path = os.path.join(args.out, "metrics.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for seed in args.seeds:
            q0 = poisson_disk(args.n, args.rho, seed)
            out = solve_cells("Halpha", q0, q0, -1.0, polygons=False)
            print("seed %d: practical alpha bound at q0 %.3g" % (seed, out["alpha"][0]))
            for family in args.families:
                for alpha in (args.taus if family == "jitter" else args.alphas):
                    run(family, alpha, seed, args, integrands, w)
                    f.flush()


if __name__ == "__main__":
    main()
