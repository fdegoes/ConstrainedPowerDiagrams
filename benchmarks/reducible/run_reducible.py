#!/usr/bin/env python3
"""Recovery of the reducible power diagrams of reducible_cases.py by our max H.

For each case, the targets are the exact volumes and centroids of its cells
(realizable to round-off), and benchBourne solves H from the sites = targets,
stopped on the common rule 3 of bourne_cases.py at --tol. The run is checked
for:
  * convergence (status, volume and shift residuals of rule 3);
  * the cells: the power diagram of the returned generators and shifted
    weights has the cells of the case, up to 1e3 --tol (largest vertex
    distance, relative to the cell size; the vertices of short facets amplify
    the residuals), while its generators may differ from those of the case by
    a null-space mode;
  * the null-space: checkHessian eig counts the zero modes of the reduced
    Hessian of H at the solution, which should be the d + 1 projected gauge
    modes plus the extra modes predicted from the dual graph.
Writes one JSON per case and summary.txt to --out.

Needs the built build/benchBourne and build/checkHessian, and the pysdot environment:
  external/bourne/.venv/bin/python benchmarks/reducible/run_reducible.py [--case NAME ...] [--tol 1e-8]
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "benchmarks", "bourne"))
import bourne_cases as bc  # noqa: E402
import reducible_cases as rc  # noqa: E402

CHECK = os.path.join(ROOT, "build", "checkHessian")


def case_file(r, tol, max_iter):
    b = r.centroids
    return "\n".join([
        "box %r %r %r %r" % tuple(float(x) for x in r.box), "n %d" % r.n, "solver H", "alpha 1e300", "start 0.0",
        "volumetol %r" % tol, "shifttol %r" % tol, "maxiter %d" % max_iter, "notrajectory",
        "volumes " + " ".join(repr(float(x)) for x in r.volumes),
        "targets " + " ".join(repr(float(x)) for x in b.ravel()),
        "sites " + " ".join(repr(float(x)) for x in b.ravel())]) + "\n"


def cell_distance(r, p, psi):
    """The largest distance between a vertex of a cell of the case and the cell of the power
    diagram (p, psi), and conversely, relative to the square root of the cell area."""
    worst = 0.0
    for i, P in enumerate(r.cells):
        Q = rc.cell(p, i, psi, r.box)
        if len(Q) < 3:
            return math.inf
        d = max(max(np.min(np.linalg.norm(Q - x, axis=1)) for x in P), max(np.min(np.linalg.norm(P - x, axis=1)) for x in Q))
        worst = max(worst, d / math.sqrt(r.volumes[i]))
    return worst


def run_case(r, args):
    out = dict(case=r.name, n=r.n, m=r.m, predictedExtra=r.extra, generalPosition=r.general_position())
    with tempfile.TemporaryDirectory() as d:
        cpath, opath, zpath = (os.path.join(d, f) for f in ("case.txt", "out.json", "z.txt"))
        with open(cpath, "w") as f:
            f.write(case_file(r, args.tol, args.max_iter))
        subprocess.run([bc.BENCH, cpath, opath], check=True)
        with open(opath) as f:
            res = json.load(f)
        p = np.reshape(res["generators"], (-1, 2))
        psi = np.asarray(res["shiftedWeights"])
        V, c = np.asarray(res["volumes"]), np.reshape(res["centroids"], (-1, 2))
        vol, shift = bc.common_residuals(argparse.Namespace(v=r.volumes, b=r.centroids), V, c, p, math.inf)
        out.update(status=res["status"], iterations=res["iterations"], seconds=res["seconds"],
                   volumeResidual=vol, shiftResidual=shift, converged=vol <= args.tol and shift <= args.tol)
        # the power cells of (p, psi): psi must be the weights of the diagram that benchBourne measured
        Vp = np.array([rc.area(rc.cell(p, i, psi, r.box)) for i in range(r.n)])
        out["weightConvention"] = float(np.max(np.abs(Vp - V) / r.volumes))
        out["cellDistance"] = cell_distance(r, p, psi)
        out["generatorDistance"] = float(np.max(np.linalg.norm(p - r.Y, axis=1)))
        z = np.column_stack([np.reshape(res["shifts"], (-1, 2)), res["weights"]])
        np.savetxt(zpath, z.ravel(), fmt="%.17g")
        txt = subprocess.run([CHECK, cpath, zpath, "eig", "12"], check=True, capture_output=True, text=True).stdout
    zeros, gauge = map(int, re.search(r"zero modes (\d+) \(gauge (\d+)\)", txt).groups())
    eig = [float(x) for x in re.findall(r"eig +\d+: ([0-9.e+-]+)", txt)]
    out.update(measuredExtra=zeros - gauge, smallestNonzero=eig[:3])
    out["ok"] = bool(out["converged"] and out["cellDistance"] < 1e3 * args.tol and out["measuredExtra"] == r.extra)
    return out


def summarize(results):
    lines = ["%-16s %4s %3s %-10s %5s %9s %9s %9s %9s %5s %5s  %s" % (
        "case", "n", "m", "status", "iter", "vol", "shift", "cells", "gens", "pred", "meas", "")]
    for o in results:
        lines.append("%-16s %4d %3d %-10s %5d %9.1e %9.1e %9.1e %9.1e %5d %5d  %s" % (
            o["case"], o["n"], o["m"], o["status"][:10], o["iterations"], o["volumeResidual"], o["shiftResidual"],
            o["cellDistance"], o["generatorDistance"], o["predictedExtra"], o["measuredExtra"],
            "ok" if o["ok"] else "FAIL"))
    lines.append("vol, shift: residuals of rule 3; cells: largest vertex distance to the true cells / cell size; "
                 "gens: largest distance to the true generators; pred, meas: extra null-space modes")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", nargs="+", choices=list(rc.CASES), default=list(rc.CASES))
    ap.add_argument("--tol", type=float, default=1e-8, help="rule 3 tolerance")
    ap.add_argument("--max-iter", type=int, default=100)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    results = []
    for name in args.case:
        r = rc.CASES[name]()
        print(r.summary(), flush=True)
        o = run_case(r, args)
        results.append(o)
        with open(os.path.join(args.out, name + ".json"), "w") as f:
            json.dump(o, f, indent=1)
        print(summarize([o]).splitlines()[1], flush=True)
    text = summarize(results)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text)
    return 0 if all(o["ok"] for o in results) else 1


if __name__ == "__main__":
    sys.exit(main())
