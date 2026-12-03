#!/usr/bin/env python3
"""Rows of tab:flow-ppa-long (latex/flow.tex): Power Particles on the four-vortex flow up to t = 20,
from the energy.csv and timing.csv of each run (no frames needed, so it runs on the archive
data/ppa-long-runs-energy.tgz).

Per run, over the steps k >= 1 with t <= --t-max (the diagram computed at the start of step k): the
rms gap sqrt(R_k / sum Vbar) and the largest gap max_i |c_i - q_i| in mean spacings h (mean and max),
K(t_max) / K(0), the Newton iterations per step, and the time per step of the solve and of the whole
step (ms), as run_pp_diagram.py.

  external/bourne/.venv/bin/python experiments/pp2d/table_long_runs.py --root DIR [--latex]
      DIR holds the runs as named in the archive: video5-<layout>-a{0,8} (dt 0.01) and
      vid02-<layout>-a{0,4} (dt 0.02), layouts uniform, band2, radial; or pass --run DT:ALPHA:LAYOUT:DIR.
"""
import argparse
import csv
import os

import numpy as np

H = 1 / np.sqrt(5000)  # mean spacing of the four-vortex inputs (area 1, n = 5000)
U0_OVER_H = None
LAYOUTS = (("uniform", "uniform"), ("band", "band2"), ("radial", "radial"))
DEFAULT = [(0.01, 0, "video5-%s-a0"), (0.01, 8, "video5-%s-a8"), (0.02, 0, "vid02-%s-a0"), (0.02, 4, "vid02-%s-a4")]
C = {0: 0, 8: 0.57, 4: 0.57}  # c = alpha dt U0 / h of the paper (eq. flow-pp-alpha), for these runs


def stats(d, t_max):
    rows = list(csv.DictReader(open(os.path.join(d, "energy.csv"))))
    col = lambda k: np.array([float(r[k]) for r in rows])
    t = col("t")
    m = (t <= t_max + 1e-9)
    m[0] = False  # row 0 is the initial state
    rms = np.sqrt(col("centroidResidual")[m]) / H
    gap = col("maxCentroidGap")[m] / H
    K = col("kinetic")
    end = np.nonzero(t <= t_max + 1e-9)[0][-1]
    T = np.loadtxt(os.path.join(d, "timing.csv"), delimiter=",", skiprows=1, ndmin=2)
    steps = int(m.sum())
    T = T[:steps]
    return dict(rms_mean=rms.mean(), rms_max=rms.max(), gap_mean=gap.mean(), gap_max=gap.max(), energy=K[end] / K[0],
                iters=col("iterations")[m].mean(), solve=1e3 * T[:, 2].mean(), step=1e3 * T[:, 1].mean(), t_end=t[end])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", help="directory of the runs (e.g. the extracted archive)")
    ap.add_argument("--run", action="append", default=[], help="DT:ALPHA:LAYOUT:DIR (instead of --root)")
    ap.add_argument("--t-max", type=float, default=20.0)
    ap.add_argument("--latex", action="store_true", help="print the rows in the table's LaTeX format")
    a = ap.parse_args()
    runs = [(float(x.split(":")[0]), float(x.split(":")[1]), x.split(":")[2], x.split(":", 3)[3]) for x in a.run]
    if a.root:
        runs += [(dt, al, name, os.path.join(a.root, pat % key)) for name, key in LAYOUTS for dt, al, pat in DEFAULT]
    if not a.latex:
        print("| layout | dt | alpha | rms gap mean | max | largest gap mean | max | energy | iterations | solve ms | step ms | t |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    last = None
    for dt, al, name, d in runs:
        s = stats(d, a.t_max)
        if a.latex:
            lay = name if name != last else ""
            print("    %-7s & %g & %g & %-4g & %.4f & %.4f & %.3f & %.3f & %.3f & %.2f & %.0f & %.0f \\\\"
                  % (lay, dt, al, C.get(al, float("nan")), s["rms_mean"], s["rms_max"], s["gap_mean"], s["gap_max"],
                     s["energy"], s["iters"], s["solve"], s["step"]))
        else:
            print("| %s | %g | %g | %.4f | %.4f | %.3f | %.3f | %.3f | %.2f | %.0f | %.0f | %.2f |"
                  % (name, dt, al, s["rms_mean"], s["rms_max"], s["gap_mean"], s["gap_max"], s["energy"], s["iters"],
                     s["solve"], s["step"], s["t_end"]))
        last = name


if __name__ == "__main__":
    main()
