#!/usr/bin/env python3
"""Per-frame measures of runPP2D runs of the one- and four-vortex flows: the kinetic energy, the rms
velocity error against the field at the particles (four-vortex only, a steady Euler solution; the
one-vortex flow is not steady and has no reference), the normalized second moment
int |x - c|^2 / V^2 of the cells (mean and max; regular hexagon 0.160), the closest particles and
the largest centroid gap, in mean spacings h.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/projection/analyze_frames.py <run_dir> [...]
"""
import csv
import glob
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "benchmarks", "pp2d"))
import render as R  # noqa: E402


def field(x, s=0.1):
    a, b = 2 * np.pi * x[:, 0], 2 * np.pi * (x[:, 1] - 0.25)
    return s * np.c_[np.sin(a) * np.sin(b), np.cos(a) * np.cos(b)]


def velocity_error(q, v, V):
    ve = field(q)
    return np.sqrt((V[:, None] * (v - ve) ** 2).sum() / (V[:, None] * ve ** 2).sum())


def nsm(p, lam):
    out = []
    for P in R.power_cells(p, lam):
        x, y = P[:, 0], P[:, 1]
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1 - x1 * y
        A = cr.sum() / 2
        cx, cy = ((x + x1) * cr).sum() / (6 * A), ((y + y1) * cr).sum() / (6 * A)
        I = ((x * x + x * x1 + x1 * x1) * cr).sum() / 12 + ((y * y + y * y1 + y1 * y1) * cr).sum() / 12 - A * (cx * cx + cy * cy)
        out.append(I / A ** 2)
    return np.array(out)


def flow_of(run_dir):
    """'4vort' or '1vort' from the particles file recorded in run.txt (None if unknown)."""
    try:
        for line in open(os.path.join(run_dir, "run.txt")):
            if line.startswith("particles "):
                name = os.path.basename(line.split(None, 1)[1].strip())
                return "1vort" if "1vort" in name else "4vort" if "4vort" in name else None
    except OSError:
        pass
    return None


def measure(path, flow="4vort"):
    rows = list(csv.DictReader(open(path)))
    f = lambda *k: np.array([[float(r[a]) for a in k] for r in rows])
    q, v, u, c, V = f("x", "y"), f("vx", "vy"), f("ux", "uy"), f("cx", "cy"), f("volume")[:, 0]
    w = f("w")[:, 0]
    h = 1 / np.sqrt(len(q))
    G = nsm(q + u, w + (u * u).sum(1))
    dd, _ = cKDTree(q).query(q, k=2)
    return dict(K=(V[:, None] * v * v).sum(),
                err=velocity_error(q, v, V) if flow == "4vort" else float("nan"),
                nsm_mean=G.mean(), nsm_max=G.max(), pair=dd[:, 1].min() / h,
                gap=np.linalg.norm(c - q, axis=1).max() / h)


def main():
    for d in sys.argv[1:]:
        print("==", d)
        flow = flow_of(d) or "4vort"
        for p in sorted(glob.glob(os.path.join(d, "frame_*.csv"))):
            m = measure(p, flow)
            print("  %s  K %.5f  vel.err %5.1f%%  NSM %.4f/%.4f  pair %.2f h  gap %.1e h" % (
                os.path.basename(p)[6:10], m["K"], 100 * m["err"], m["nsm_mean"], m["nsm_max"], m["pair"], m["gap"]))


if __name__ == "__main__":
    main()
