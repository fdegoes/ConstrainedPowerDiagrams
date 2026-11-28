#!/usr/bin/env python3
"""Closest pairs of generators and particles over the frames of run_sweep.py runs (--keep-frames).

For each run directory, prints per frame the closest pair of generators q + u and of particles q
(in mean spacings h = 1/sqrt(n)), and summarizes the time at which the run stopped, the closest
generator pair over the run with its time, the kinetic energy and velocity error at t = 0.3 / 0.6 / 1
(four-vortex), the relative drift of the total energy and the Newton iterations per step.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/analyze_generators.py [--every N] <run_dir>...
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "projection"))
import analyze_frames as A  # noqa: E402


def pairs(path):
    rows = list(csv.DictReader(open(path)))
    q = np.array([[float(r["x"]), float(r["y"])] for r in rows])
    u = np.array([[float(r["ux"]), float(r["uy"])] for r in rows])
    h = 1 / np.sqrt(len(q))
    closest = lambda p: cKDTree(p).query(p, k=2)[0][:, 1].min() / h
    return closest(q + u), closest(q)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--every", type=int, default=10, help="print every N-th frame")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    for d in a.runs:
        frames = sorted(glob.glob(os.path.join(d, "frame_*.csv")))
        if not frames:
            continue
        print("==", os.path.basename(d))
        series = []
        for i, f in enumerate(frames):
            t = 0.01 * int(os.path.basename(f)[6:10])
            g, p = pairs(f)
            series.append((t, g, p))
            if i % a.every == 0 or i == len(frames) - 1:
                print("  t %.2f  generators %.3f h  particles %.3f h" % (t, g, p))
        tmin, gmin, _ = min(series, key=lambda s: s[1])
        rows = list(csv.DictReader(open(os.path.join(d, "energy.csv"))))
        # The last row is measured after the run (Integrator::Measure); for the midpoint runs it is not a
        # midpoint, so the drift uses the rows written by the steps.
        E = [float(r["total"]) for r in rows[:-1]] or [float(rows[0]["total"])]
        it = [int(r["iterations"]) for r in rows[1:-1]]
        m0 = A.measure(frames[0])
        out = []
        for t in (0.3, 0.6, 1.0):
            f = os.path.join(d, "frame_%04d.csv" % round(100 * t))
            if os.path.exists(f):
                m = A.measure(f)
                out.append("t %.1f: K/K0 %.2f err %.0f%%" % (t, m["K"] / m0["K"], 100 * m["err"]))
        print("  last t %.2f | closest generators %.3f h at t %.2f | max |E - E0|/E0 %.1e | iters/step %.1f"
              % (series[-1][0], gmin, tmin, max(abs(e - E[0]) for e in E) / abs(E[0]),
                 sum(it) / len(it) if it else float("nan")))
        print("  " + " | ".join(out))


if __name__ == "__main__":
    main()
