"""Python side of build/solveCells (benchmarks/cells/solveCells.cpp): writes a case,
runs one solve, and reads back the multipliers, the realized cells and the polygons.

Restored from experiments/apps/cells.py for the crack fits (experiments/cracks).
"""

import os
import subprocess
import tempfile

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SOLVE_CELLS = os.path.join(ROOT, "build", "solveCells")


def _record(f, key, values):
    f.write(key + " " + " ".join("%.17g" % v for v in np.ravel(values)) + "\n")


def solve(method, sites, volumes=None, targets=None, alpha=None, box=None, domain=None,
          warm=None, polygons=False, domain_sizes=None, tol=1e-10, max_iter=None, lloyd_iter=None):
    """One solve. sites/targets are (n, d) arrays, volumes (n,) (scaled to the domain
    volume by the tool), warm a previous result (its generators and shifted weights),
    domain a 2D polygon loop (m, 2) instead of the box,
    or several loops stacked, with domain_sizes their vertex counts (holes, even-odd). Returns a dict with the scalar
    records, the arrays "generators" (n, d), "shiftedWeights", "volumes", "centroids",
    "edges" (k, 2) and, with polygons, "polys" (a list of (cell, (m, d) array)); "ok"
    is False when the solve failed (the message is in "stderr")."""
    sites = np.asarray(sites, float)
    n, d = sites.shape
    with tempfile.TemporaryDirectory() as tmp:
        inp, outp = os.path.join(tmp, "in.txt"), os.path.join(tmp, "out.txt")
        with open(inp, "w") as f:
            f.write("dim %d\nn %d\nmethod %s\n" % (d, n, method))
            _record(f, "sites", sites)
            if targets is not None:
                _record(f, "targets", targets)
            if volumes is not None:
                _record(f, "volumes", volumes)
            if alpha is not None:
                _record(f, "alpha", [alpha])
            if box is not None:
                _record(f, "box", box)
            if domain is not None:
                _record(f, "domain", domain)
            if domain_sizes is not None:
                _record(f, "domainSizes", domain_sizes)
            if warm is not None and warm.get("ok", True):
                _record(f, "generators", warm["generators"])
                _record(f, "shiftedWeights", warm["shiftedWeights"])
            _record(f, "volumeTolerance", [tol])
            _record(f, "shiftTolerance", [tol])
            if max_iter is not None:
                _record(f, "maxIterations", [max_iter])
            if lloyd_iter is not None:
                _record(f, "lloydIterations", [lloyd_iter])
            if polygons:
                f.write("polygons 1\n")
        run = subprocess.run([SOLVE_CELLS, inp, outp], capture_output=True, text=True)
        res = {"ok": run.returncode == 0, "stderr": run.stderr.strip(), "polys": []}
        if not os.path.exists(outp):
            return res
        with open(outp) as f:
            for line in f:
                key, _, rest = line.strip().partition(" ")
                if key == "status":
                    res[key] = rest
                elif key == "poly":
                    vals = rest.split()
                    res["polys"].append((int(vals[0]), np.array(vals[1:], float).reshape(-1, d)))
                elif key in ("generators", "centroids"):
                    res[key] = np.array(rest.split(), float).reshape(-1, d)
                elif key == "edges":
                    res[key] = np.array(rest.split(), int).reshape(-1, 2)
                elif key in ("shiftedWeights", "volumes"):
                    res[key] = np.array(rest.split(), float)
                else:
                    res[key] = float(rest)
    return res


def polygon_area(loop):
    x, y = loop[:, 0], loop[:, 1]
    return 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)


def labels(res, pts):
    """Cell of each point (k, d): argmin_i |x - p_i|^2 - lambda_i (inside the domain)."""
    p, lam = res["generators"], res["shiftedWeights"]
    best = np.full(len(pts), np.inf)
    lab = np.zeros(len(pts), int)
    for i in range(len(p)):  # chunked over cells: memory O(k)
        e = np.sum((pts - p[i]) ** 2, axis=1) - lam[i]
        m = e < best
        best[m], lab[m] = e[m], i
    return lab
