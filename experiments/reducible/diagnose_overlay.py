#!/usr/bin/env python3
"""When does our global joint dual H recover a reducible subdivision from its children's
targets alone? (experiments/reducible/NOTE.md, section 10)

Subdivisions: overlays of a coarse power diagram (24 random cells with prescribed areas)
with a background power diagram B (Voronoi of m points: a grid, uniform random points,
or blue-noise points). Hypothesis: H fails when the overlay clips some children to
slivers (tiny areas where B's facets pass near coarse vertices). For each background we
record the smallest child (relative to the mean), H's outcome from the children's areas
and centroids, and whether the result is the subdivision (fraction of the domain in the
wrong child).

Usage: external/bourne/.venv/bin/python -I experiments/reducible/diagnose_overlay.py
"""

import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
sys.path.insert(0, os.path.join(HERE, "..", "fracture"))
import cells  # noqa: E402
import refine as R  # noqa: E402

OUT = os.path.join(HERE, "runs", "diagnose")


def overlay(coarse, qB, lB, t=1.0):
    P0, L0 = coarse["generators"], coarse["shiftedWeights"]
    G, L, par = [], [], []
    for I in range(len(P0)):
        for m in range(len(qB)):
            p = P0[I] + t * qB[m]
            G.append(p)
            L.append(p @ p + (-P0[I] @ P0[I] + L0[I]) + t * (-qB[m] @ qB[m] + lB[m]))
            par.append(I)
    G, L, par = np.array(G), np.array(L), np.array(par)
    ov = cells.solve("diagram", G, domain=R.PLATE, polygons=True, warm={"generators": G, "shiftedWeights": L})
    return ov, par


def blue_noise(m, rng, tries=20000):
    r = 0.8 * np.sqrt(2.0 / m)
    pts = []
    while r > 1e-3:
        for _ in range(tries):
            p = rng.random(2) * [2, 1]
            if all(np.linalg.norm(p - q) >= r for q in pts):
                pts.append(p)
                if len(pts) == m:
                    return np.array(pts)
        r *= 0.9
    return np.array(pts)


def main():
    os.makedirs(OUT, exist_ok=True)
    coarse = R.coarse_diagram()
    pts = np.random.default_rng(0).random((150000, 2)) * [2, 1]
    rows = []
    cases = [("grid", s) for s in range(1)] + [("uniform", s) for s in range(10)] + [("blue", s) for s in range(10)]
    for kind, seed in cases:
        rng = np.random.default_rng(100 + seed)
        if kind == "grid":
            qB = np.array([[(i + 0.5) / 6, (j + 0.5) / 6] for i in range(12) for j in range(6)])
        elif kind == "uniform":
            qB = rng.random((60, 2)) * [2, 1]
        else:
            qB = blue_noise(60, rng)
        ov, par = overlay(coarse, qB, np.zeros(len(qB)))
        keep = ov["volumes"] > 1e-12
        V, C = ov["volumes"][keep], ov["centroids"][keep]
        idx = np.where(keep)[0]
        mean = V.sum() / len(V)
        t0 = time.time()
        r = cells.solve("H", C, V, targets=C, domain=R.PLATE, polygons=False, max_iter=400)
        dt = time.time() - t0
        wrong = np.nan
        if r["ok"]:
            wrong = float(np.mean(idx[cells.labels(r, pts)] != cells.labels(ov, pts)))
        row = {"kind": kind, "seed": seed, "children": len(V), "min_rel": V.min() / mean,
               "n_below_1e-3": int(np.sum(V < 1e-3 * mean)), "n_below_1e-2": int(np.sum(V < 1e-2 * mean)),
               "H_ok": int(r["ok"]), "its": int(r.get("iterations", 0)), "seconds": dt, "wrong_child": wrong,
               "status": r.get("status", r["stderr"][:40])}
        rows.append(row)
        print("%-8s %2d: %3d children, smallest %.1e of the mean (%d below 1e-3, %d below 1e-2); H %s %4d its %5.1fs%s" % (
            kind, seed, row["children"], row["min_rel"], row["n_below_1e-3"], row["n_below_1e-2"],
            "ok    " if r["ok"] else "FAILED", row["its"], dt, "" if not r["ok"] else ", wrong child %.1e" % wrong))
    with open(os.path.join(OUT, "overlay.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
