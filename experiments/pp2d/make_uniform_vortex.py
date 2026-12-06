#!/usr/bin/env python3
"""A uniform centroidal Power Particles input with the one-vortex field of the original code, as
yesweights/uniform_5k_1vort_centroidal.pp but at any n and without pysdot: dart throwing in the box of
square.line ([-1/2, 1/2]^2, minimum distance 0.8 h), then Lloyd iterations with uniform volumes 1/n
(solveCells method centroidal, until the moves are below 1e-10) for the positions and their power
weights, and the velocity one_vortex of bnot_centroidal.py (Sim::add_1vortex_vel, scale 0.1), or with
--field beltrami the steady Beltrami flow of Gallouet & Merigot (2018, sec. 5.2),
v = U (-cos(pi x) sin(pi y), sin(pi x) cos(pi y)) on [-1/2, 1/2]^2 (--scale U, theirs 1), a steady solution of
the Euler equations (one Taylor-Green cell), unlike one_vortex.

  python experiments/pp2d/make_uniform_vortex.py --n 20000 --out experiments/pp2d/yesweights/uniform_20k_1vort_centroidal.pp
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLVE = os.environ.get("PP_SOLVECELLS", os.path.join(HERE, "..", "..", "build", "solveCells"))


def one_vortex(x, scale=0.1):
    a, b = np.pi * (x[:, 0] - 0.5), np.pi * (x[:, 1] - 0.5)
    return scale * np.c_[np.sin(a) ** 2 * np.sin(2 * b), -np.sin(b) ** 2 * np.sin(2 * a)]


def beltrami(x, scale=1.0):
    a, b = np.pi * x[:, 0], np.pi * x[:, 1]
    return scale * np.c_[-np.cos(a) * np.sin(b), np.sin(a) * np.cos(b)]


def dart_box(n, rng):
    """Dart throwing on a grid of cells of size r / sqrt(2) (at most one point per cell)."""
    r = 0.8 / np.sqrt(n)
    s = r / np.sqrt(2)
    m = int(np.ceil(1 / s))
    grid = -np.ones((m, m), int)
    pts = []
    while len(pts) < n:
        y = rng.uniform(-0.5, 0.5, 2)
        i, j = np.minimum(((y + 0.5) / s).astype(int), m - 1)
        ok = True
        for a in range(max(i - 2, 0), min(i + 3, m)):
            for b in range(max(j - 2, 0), min(j + 3, m)):
                k = grid[a, b]
                if k >= 0 and np.sum((pts[k] - y) ** 2) < r * r:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            grid[i, j] = len(pts)
            pts.append(y)
    return np.array(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lloyd", type=int, default=3000)
    ap.add_argument("--field", choices=["1vortex", "beltrami"], default="1vortex")
    ap.add_argument("--scale", type=float, help="velocity scale (default 0.1 for 1vortex, 1 for beltrami)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    x0 = dart_box(a.n, np.random.default_rng([a.seed, a.n]))
    fmt = lambda v: " ".join(repr(float(t)) for t in np.ravel(v))
    with tempfile.TemporaryDirectory() as d:
        ip, op = os.path.join(d, "in.txt"), os.path.join(d, "out.txt")
        with open(ip, "w") as f:
            f.write("dim 2\nn %d\nmethod centroidal\nbox -0.5 -0.5 0.5 0.5\nlloydIterations %d\nsites %s\n"
                    % (a.n, a.lloyd, fmt(x0)))
        subprocess.run([SOLVE, ip, op], check=True)
        rec = {}
        for line in open(op):
            key, *vals = line.split()
            if key in ("generators", "shiftedWeights", "centroids", "volumes"):
                rec[key] = np.array(vals, float)
    x = rec["generators"].reshape(-1, 2)
    w = rec["shiftedWeights"]
    gap = np.linalg.norm(rec["centroids"].reshape(-1, 2) - x, axis=1).max() * np.sqrt(a.n)
    if a.field == "beltrami":
        v = beltrami(x, 1.0 if a.scale is None else a.scale)
    else:
        v = one_vortex(x, 0.1 if a.scale is None else a.scale)
    V = 1.0 / a.n
    with open(a.out, "w") as f:
        f.write("<Fluid>\n<size %d />\n<offset 0 />\n" % a.n)
        for i in range(a.n):
            f.write("<Particle>\n<pos %.17g %.17g />\n<vel %.17g %.17g />\n<mass %.17g />\n<pres 0 />\n<temp 0 />\n"
                    "<weight %.17g />\n<targetVol %.17g />\n</Particle>\n" % (x[i, 0], x[i, 1], v[i, 0], v[i, 1], V, w[i], V))
        f.write("</End>\n")
    print("wrote %s: n %d, max centroid gap %.2e h, max volume error %.1e" % (a.out, a.n, gap, np.abs(rec["volumes"] - V).max() / V))


if __name__ == "__main__":
    main()
