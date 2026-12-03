#!/usr/bin/env python3
"""Optimal Voronoi tessellations with Hessian-based anisotropy (Budninskiy et al.
2016, bib/aniso.pdf) in the unit square or cube, as power diagrams: realizable
anisotropic cases for the synthetic benchmark (benchmarks/synthetic).

For a convex f with gradient g, the OVT tessellation of sites x is the power
diagram of the shifted, weighted sites (their eq. 14)
  p_i = g(x_i) / 2,   w_i = |g(x_i)|^2 / 4 + f(x_i) - g(x_i).x_i,
with cells argmin_i |x - p_i|^2 - w_i, and the OVT energy is decreased by Lloyd
iterations that move the sites to the centroids of their cells (eq. 17).

Field: f = |x|^2 / 2 + a exp(b x_1), with Hessian diag(1 + a b^2 e^{b x_1}, 1[, 1]);
a = (R - 1) / (b^2 e^b) makes the eigenvalue ratio R at x_1 = 1 and
1 + (R - 1) e^{-b} at x_1 = 0, so the cells are about sqrt(R) times shorter
along x_1 than across at x_1 = 1 and nearly isotropic at x_1 = 0.

The cases start from dart throwing (minimum distance 0.8 h) and run a fixed
number of Lloyd iterations, which do not converge in general at large n. The
targets are the volumes and centroids of the power diagram of the final shifted
sites, so they are realizable whatever the Lloyd residual (recorded per case).

  external/bourne/.venv/bin/python benchmarks/ovt/ovt.py [--n 100] [--ratio 16] [--dim 2] [--iters 100]
"""

import argparse
import math
import os
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SOLVE = os.path.join(ROOT, "build", "solveCells")

RATIOS = (4.0, 16.0, 64.0)  # Hessian eigenvalue ratio at x_1 = 1 per level (the "noise" index of the cases)
ITERS = 100
START_SPACING = 0.8  # minimum distance of the starting sites, in cell sizes h


class Field:
    """f, its gradient and the eigenvalue ratio of its Hessian at points x (N, dim)."""

    def __init__(self, ratio, b=3.0):
        self.R, self.b = float(ratio), float(b)
        self.a = (self.R - 1.0) / (self.b ** 2 * math.exp(self.b))

    def f(self, x):
        return 0.5 * np.sum(x * x, 1) + self.a * np.exp(self.b * x[:, 0])

    def grad(self, x):
        g = x.copy()
        g[:, 0] += self.a * self.b * np.exp(self.b * x[:, 0])
        return g

    def hess_eigen_ratio(self, x):
        return 1.0 + self.a * self.b ** 2 * np.exp(self.b * x[:, 0])


def shifted(field, x):
    """Generators p and (shifted) weights w of the OVT diagram of the sites x (eq. 14)."""
    g = field.grad(x)
    return 0.5 * g, 0.25 * np.sum(g * g, 1) + field.f(x) - np.sum(g * x, 1)


def diagram(p, w):
    """Volumes and centroids of the power diagram of (p, w) in the unit square/cube
    (solveCells method diagram), and its number of empty cells."""
    n, dim = p.shape
    fmt = lambda v: " ".join(repr(float(t)) for t in np.ravel(v))
    with tempfile.TemporaryDirectory() as d:
        ip, op = os.path.join(d, "in.txt"), os.path.join(d, "out.txt")
        with open(ip, "w") as f:
            f.write("dim %d\nn %d\nmethod diagram\nsites %s\nshiftedWeights %s\n" % (dim, n, fmt(p), fmt(w)))
        subprocess.run([SOLVE, ip, op], check=True, stdout=subprocess.DEVNULL)
        rec = {}
        for line in open(op):
            key, *vals = line.split()
            if key in ("volumes", "centroids", "empty"):
                rec[key] = np.array(vals, float)
    return rec["volumes"], rec["centroids"].reshape(n, dim), int(rec["empty"][0])


def relax(field, x0, iters=ITERS):
    """OVT Lloyd iterations from the sites x0; returns the final sites x, their
    shifted sites (p, w), the realized volumes V and centroids cbar of (p, w),
    the last move max |cbar - x| / h and the number of empty cells."""
    x = np.array(x0, float)
    n, dim = x.shape
    h = (1.0 / n) ** (1.0 / dim)
    for _ in range(iters):
        p, w = shifted(field, x)
        V, c, _ = diagram(p, w)
        x = c
    p, w = shifted(field, x)
    V, c, empty = diagram(p, w)
    return {"x": x, "p": p, "w": w, "V": V, "cbar": c, "residual": float(np.max(np.linalg.norm(c - x, axis=1)) / h),
            "empty": empty}


def aspect_stats(field, c):
    """Median and max of sqrt(Hessian eigenvalue ratio) at the centroids: the expected cell aspect."""
    a = np.sqrt(field.hess_eigen_ratio(c))
    return float(np.median(a)), float(a.max())


def main():
    import sys
    sys.path.insert(0, os.path.join(ROOT, "benchmarks", "synthetic"))
    from generate import dart_throwing
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--ratio", type=float, default=16.0)
    ap.add_argument("--dim", type=int, default=2, choices=[2, 3])
    ap.add_argument("--iters", type=int, default=ITERS)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    field = Field(args.ratio)
    r = START_SPACING * (1.0 / args.n) ** (1.0 / args.dim)
    x0 = dart_throwing(args.n, np.random.default_rng([args.seed, args.n]), spacing=lambda q: np.full(np.shape(q)[:-1], r),
                       dim=args.dim)
    out = relax(field, x0, args.iters)
    med, mx = aspect_stats(field, out["cbar"])
    h = (1.0 / args.n) ** (1.0 / args.dim)
    gap = np.linalg.norm(out["p"] - out["cbar"], axis=1) / h
    print("R %g, n %d, dim %d: %d Lloyd iterations, last move %.2e h, sum V %.15f, %d empty, aspect median %.2f max %.2f, "
          "|p - cbar| / h median %.2f max %.2f"
          % (args.ratio, args.n, args.dim, args.iters, out["residual"], out["V"].sum(), out["empty"], med, mx,
             np.median(gap), gap.max()))


if __name__ == "__main__":
    main()
