#!/usr/bin/env python3
"""A centroidal equal-volume Power Particles input in the disk of radius 1/2 (a regular polygon with --sides
vertices, also written as <out>.line) with the Gresho vortex, a steady solution of the Euler equations:
angular speed u_theta(r) = 5 r (r < 0.2), 2 - 5 r (0.2 <= r < 0.4), 0 (r >= 0.4), largest speed 1 at r = 0.2.
The fluid is at rest near the wall, so the domain has no corner and no flow along its boundary.

Dart throwing in the disk (minimum distance 0.8 h, h = sqrt(area / n)), then Lloyd iterations with equal
volumes (solveCells method centroidal, polygon domain) for the positions and power weights.

  PP_SOLVECELLS=build-det/solveCells external/bourne/.venv/bin/python experiments/pp2d/gm-check/make_disk_gresho.py \\
      --n 900 --out experiments/pp2d/gm-check/gresho_900.pp
"""
import argparse
import os
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SOLVE = os.environ.get("PP_SOLVECELLS", os.path.join(HERE, "..", "..", "..", "build", "solveCells"))
R = 0.5


def gresho(x):
    r = np.hypot(x[:, 0], x[:, 1])
    s = np.where(r < 0.2, 5 * r, np.where(r < 0.4, 2 - 5 * r, 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        e = np.where(r[:, None] > 0, np.c_[-x[:, 1], x[:, 0]] / r[:, None], 0.0)
    return s[:, None] * e


def polygon(sides):
    a = 2 * np.pi * np.arange(sides) / sides
    return R * np.c_[np.cos(a), np.sin(a)]


def area(P):
    x, y = P.T
    return 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def dart_disk(n, h, rng, P):
    r = 0.8 * h
    pts = []
    inner = R * np.cos(np.pi / len(P)) - 0.25 * h  # inside the polygon, a little away from the wall
    while len(pts) < n:
        y = rng.uniform(-R, R, 2)
        if np.hypot(*y) > inner:
            continue
        if all(np.sum((p - y) ** 2) >= r * r for p in pts[-4000:]) and \
                (len(pts) < 4000 or np.min(np.sum((np.array(pts) - y) ** 2, 1)) >= r * r):
            pts.append(y)
    return np.array(pts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=900)
    ap.add_argument("--sides", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lloyd", type=int, default=3000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = polygon(a.sides)
    A = area(P)
    h = np.sqrt(A / a.n)
    x0 = dart_disk(a.n, h, np.random.default_rng([a.seed, a.n]), P)
    fmt = lambda v: " ".join(repr(float(t)) for t in np.ravel(v))
    with tempfile.TemporaryDirectory() as d:
        ip, op = os.path.join(d, "in.txt"), os.path.join(d, "out.txt")
        with open(ip, "w") as f:
            f.write("dim 2\nn %d\nmethod centroidal\ndomain %s\nlloydIterations %d\nsites %s\n" % (a.n, fmt(P), a.lloyd, fmt(x0)))
        subprocess.run([SOLVE, ip, op], check=True)
        rec = {}
        for line in open(op):
            key, *vals = line.split()
            if key in ("generators", "shiftedWeights", "centroids", "volumes"):
                rec[key] = np.array(vals, float)
    x = rec["generators"].reshape(-1, 2)
    w = rec["shiftedWeights"]
    gap = np.linalg.norm(rec["centroids"].reshape(-1, 2) - x, axis=1).max() / h
    v = gresho(x)
    V = A / a.n
    with open(a.out, "w") as f:
        f.write("<Fluid>\n<size %d />\n<offset 0 />\n" % a.n)
        for i in range(a.n):
            f.write("<Particle>\n<pos %.17g %.17g />\n<vel %.17g %.17g />\n<mass %.17g />\n<pres 0 />\n<temp 0 />\n"
                    "<weight %.17g />\n<targetVol %.17g />\n</Particle>\n" % (x[i, 0], x[i, 1], v[i, 0], v[i, 1], V, w[i], V))
        f.write("</End>\n")
    line = os.path.splitext(a.out)[0] + ".line"
    with open(line, "w") as f:
        for p in P:
            f.write("v %.17g %.17g\n" % tuple(p))
        for k in range(len(P)):
            f.write("e %d %d\n" % (k + 1, (k + 1) % len(P) + 1))
    print("wrote %s and %s: n %d, h %.4f, max centroid gap %.2e h, max volume error %.1e"
          % (a.out, line, a.n, h, gap, np.abs(rec["volumes"] - V).max() / V))


if __name__ == "__main__":
    main()
