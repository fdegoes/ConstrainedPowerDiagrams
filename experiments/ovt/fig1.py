#!/usr/bin/env python3
"""The three examples of Figure 1 of Budninskiy et al. 2016 (bib/aniso.pdf) in the unit disk, and the
recovery of each OVT diagram by G (solveCells method H) from its volumes and centroids alone.

The caption does not give the fields; from the images:
  cvt     f = |x|^2 / 2                     (isotropic, CVT)
  const   f = (9 x^2 + y^2) / 2             (constant anisotropy, cells 3:1 along y)
  quartic f = x^4 + y^4 + |x|^2 / 4         (isotropic at the centre, stretched along the rim)
The OVT diagram of sites x is the power diagram of p = grad f(x) / 2, w = |grad f|^2 / 4 + f - grad f . x
(eq. 14, as benchmarks/ovt/ovt.py), relaxed by Lloyd iterations x <- centroids (eq. 17) from uniform
dart throwing in the disk (a 512-gon). G then solves for (p, lambda) from the realized volumes V and
centroids cbar, starting from the sites q = cbar as in the synthetic benchmark.

  /tmp/ovtvenv/bin/python experiments/ovt/fig1.py [--iters 200] [--out experiments/ovt/fig1]
"""

import argparse
import os
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SOLVE = os.path.join(ROOT, "build", "solveCells")
_T = np.linspace(0, 2 * np.pi, 512, endpoint=False)
DISK = np.stack([np.cos(_T), np.sin(_T)], 1)


class Quadratic:
    def __init__(self, a, b):
        self.A = np.array([a, b], float)

    def f(self, x):
        return 0.5 * np.sum(self.A * x * x, 1)

    def grad(self, x):
        return self.A * x

    def hess(self, x):
        return np.tile(self.A, (len(x), 1))


class Quartic:
    def __init__(self, c=0.25):
        self.c = c

    def f(self, x):
        return np.sum(x ** 4, 1) + 0.5 * self.c * np.sum(x * x, 1)

    def grad(self, x):
        return 4 * x ** 3 + self.c * x

    def hess(self, x):
        return 12 * x ** 2 + self.c


EXAMPLES = [("cvt", Quadratic(1, 1), 64), ("const", Quadratic(9, 1), 100), ("quartic", Quartic(), 150)]


def shifted(field, x):
    g = field.grad(x)
    return 0.5 * g, 0.25 * np.sum(g * g, 1) + field.f(x) - np.sum(g * x, 1)


def run(records, method):
    """solveCells on the disk; returns the parsed records and the polygons {cell: [loops]}."""
    fmt = lambda v: " ".join(repr(float(t)) for t in np.ravel(v))
    with tempfile.TemporaryDirectory() as d:
        ip, op = os.path.join(d, "in.txt"), os.path.join(d, "out.txt")
        with open(ip, "w") as f:
            f.write("dim 2\nmethod %s\ndomain %s\npolygons 1\n" % (method, fmt(DISK)))
            for k, v in records.items():
                f.write("%s %s\n" % (k, fmt(v)))
        p = subprocess.run([SOLVE, ip, op], capture_output=True, text=True)
        rec, polys = {}, {}
        if os.path.exists(op):
            for line in open(op):
                key, *vals = line.split()
                if key == "poly":
                    polys.setdefault(int(vals[0]), []).append(np.array(vals[1:], float).reshape(-1, 2))
                elif key != "status":
                    rec[key] = np.array(vals, float)
                else:
                    rec[key] = vals[0]
    return rec, polys, p.stdout.strip() + p.stderr.strip()


def dart_disk(n, rng):
    r = 0.8 * np.sqrt(np.pi / n)
    pts = []
    while len(pts) < n:
        y = rng.uniform(-1, 1, 2)
        if y @ y < 1 and all(np.sum((y - q) ** 2) > r * r for q in pts):
            pts.append(y)
    return np.array(pts)


def ovt(field, n, iters, rng):
    x = dart_disk(n, rng)
    for _ in range(iters):
        p, w = shifted(field, x)
        rec, _, _ = run({"n": [n], "sites": p, "shiftedWeights": w}, "diagram")
        x = rec["centroids"].reshape(n, 2)
    p, w = shifted(field, x)
    rec, polys, _ = run({"n": [n], "sites": p, "shiftedWeights": w}, "diagram")
    rec["x"] = x
    return rec, polys


def draw(ax, polys, n, title, pts=None):
    """The cells, in random pastel colours fixed per index (the same in both columns)."""
    import matplotlib.pyplot as plt
    cols = plt.get_cmap("tab20")(np.random.default_rng(3).permutation(n) % 20 / 19.0)
    for i, loops in polys.items():
        for L in loops:
            ax.fill(L[:, 0], L[:, 1], fc=cols[i], alpha=0.6, ec="#303060", lw=0.5)
    if pts is not None:
        ax.plot(pts[:, 0], pts[:, 1], ".", ms=2, c="k")
    ax.set_title(title, fontsize=8)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--out", default=os.path.join(HERE, "fig1"))
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(EXAMPLES), 2, figsize=(6, 3 * len(EXAMPLES)))
    for row, (name, field, n) in enumerate(EXAMPLES):
        rng = np.random.default_rng([1, n])
        o, polys = ovt(field, n, args.iters, rng)
        V, cbar, x = o["volumes"], o["centroids"].reshape(n, 2), o["x"]
        h = np.sqrt(np.pi / n)
        lloyd = np.max(np.linalg.norm(cbar - x, axis=1)) / h
        p_true = o["generators"].reshape(n, 2)
        g, gpolys, msg = run({"n": [n], "sites": cbar, "targets": cbar, "volumes": V}, "H")
        print("%-8s n %3d: OVT last Lloyd move %.1e h, %d empty, |p - cbar|/h median %.2f max %.2f"
              % (name, n, lloyd, int(o["empty"][0]), np.median(np.linalg.norm(p_true - cbar, axis=1)) / h,
                 np.max(np.linalg.norm(p_true - cbar, axis=1)) / h))
        print("          G: %s" % msg)
        if g.get("status") == "converged" and "generators" in g:
            p = g["generators"].reshape(n, 2)
            # cells argmin_i -2 y.p_i + c_i, c = |p|^2 - lambda, are invariant to p -> s p + t, c -> s c + k
            c_t = np.sum(p_true ** 2, 1) - o["shiftedWeights"]
            c = np.sum(p ** 2, 1) - g["shiftedWeights"]
            M = np.zeros((2 * n, 3))
            M[:, 0], M[0::2, 1], M[1::2, 2] = p_true.ravel(), 1, 1
            (sc, tx, ty), *_ = np.linalg.lstsq(M, p.ravel(), rcond=None)
            dp = p - (sc * p_true + [tx, ty])
            k = np.mean(c - sc * c_t)
            dc = c - (sc * c_t + k)
            print("          G vs OVT up to p -> s p + t: s %.6f, t (%.2e, %.2e), max residual |dp|/h %.2e, |dc|/h^2 %.2e"
                  % (sc, tx, ty, np.max(np.linalg.norm(dp, axis=1)) / h, np.max(np.abs(dc)) / h ** 2))
        draw(axes[row, 0], polys, n, "%s: OVT (%d Lloyd)" % (name, args.iters), cbar)
        if gpolys:
            draw(axes[row, 1], gpolys, n, "G from V, cbar (%s, %d it)" % (g.get("status"), int(g["iterations"][0])),
                 g["centroids"].reshape(n, 2))
    fig.tight_layout()
    fig.savefig(args.out + ".png", dpi=200)
    print("wrote", args.out + ".png")


if __name__ == "__main__":
    main()
