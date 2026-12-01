#!/usr/bin/env python3
"""Solver study of GMa (GM with the G_alpha diagram; PP_GA_REPORT.md): the start of the G_alpha solve of
each step (runPP2D --gastart) and the centroid tolerance (--shifttol, with the volume tolerance kept at
1e-8; the looser volume tolerances of --volumetol are run with the shift tolerance 1e-3 only), on the four-vortex flow (uniform, n = 5000, t = 1) with eps = 10 dt.

  fstart       u = 0 and an F solve at q^k, warm-started from lambda^k (the default)
  prevdiagram  the previous diagram at the moved sites, u = p^{k-1} - q^k (no F solve)
  prevshift    the previous shifts u^{k-1}, with the previous shifted weights (no F solve)
  zeroshift    u = 0 and the previous shifted weights (no F solve)

For each run: Newton iterations per step, wall time, fallbacks to fstart, the largest volume error, the
F-diagram centroid residual R_F (mean over the frames, runPP2D --f-residual), the velocity error and
K(1)/K(0), the largest relative drift of the total energy, and the largest particle distance at t = 1
from the reference run (fstart, 1e-8), in mean spacings h.

Uses build-solver/runPP2D. Writes summary.csv to the output directory and prints the table.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/run_solver_study.py [--dt 0.01 0.001] [--alpha 2 8]
      [--start ...] [--shifttol ...] [--jobs 7] [--out DIR]
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
BIN = os.path.join(ROOT, "build-solver", "runPP2D")
INPUTS = os.path.join("experiments", "pp2d", "yesweights")
FLOW = "uniform_5k_4vort_centroidal.pp"
C = 10.0
H = 1 / np.sqrt(5000)
sys.path.insert(0, HERE)
from run_gma_dt_eps import velocity_error  # noqa: E402


def name_of(dt, alpha, start, tol, vtol):
    return os.path.join("dt%g-alpha%g" % (dt, alpha), "%s-tol%g" % (start, tol) + ("" if vtol == 1e-8 else
                                                                                   "-vtol%g" % vtol))


def run(job):
    dt, alpha, start, tol, vtol, out = job
    d = os.path.join(out, name_of(dt, alpha, start, tol, vtol))
    particles = os.path.join(INPUTS, FLOW)
    if not os.path.exists(os.path.join(d, "wall.txt")):
        os.makedirs(d, exist_ok=True)
        param = os.path.join(d, "param.txt")
        with open(param, "w") as f:
            f.write("dt: %r\ncap_tol: 1e-6\ncap_max_iters: 5\n" % dt)
        cmd = [BIN, os.path.join(INPUTS, "square.line"), particles, param, d, "--frames", str(int(round(1 / dt))),
               "--csv-every", str(int(round(0.02 / dt))), "--lloydtol", "1e-6", "--volumetol", repr(vtol),
               "--shifttol", repr(tol), "--threads", "1", "--epsdt", repr(C), "--integrator", "gm", "--gadiagram",
               "--alpha", repr(float(alpha)), "--gastart", start]
        t0 = time.time()
        with open(d + ".log", "w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        with open(os.path.join(d, "wall.txt"), "w") as f:
            f.write("%.1f %d\n" % (time.time() - t0, code))
        subprocess.call([BIN, os.path.join(INPUTS, "square.line"), particles, param, d, "--f-residual",
                         "--volumetol", "1e-8", "--threads", "1"], cwd=ROOT, stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
    base = dict(dt=dt, alpha=alpha, start=start, tol=tol, vtol=vtol, dir=d,
                wall=float(open(os.path.join(d, "wall.txt")).read().split()[0]))
    if not os.path.exists(os.path.join(d, "energy.csv")):
        # Failed before the first step (e.g. Initialize: the solve at the centroidal start).
        nan = float("nan")
        return dict(base, t_end=0.0, completed=0, iters=nan, fallbacks=-1, max_vol=nan, mean_RF=nan, max_RF=nan,
                    K_end=nan, drift=nan, err_end=nan, last=None)
    rows = list(csv.DictReader(open(os.path.join(d, "energy.csv"))))
    col = lambda k: np.array([float(r[k]) for r in rows])
    t, E, K = col("t"), col("total"), col("kinetic")
    fr = np.loadtxt(os.path.join(d, "f_residual.csv"), delimiter=",", skiprows=1, ndmin=2)
    frames = sorted(glob.glob(os.path.join(d, "frame_*.csv")))
    fb = [l for l in open(d + ".log") if l.startswith("ga start fallbacks")]
    return dict(base, t_end=t[-1],
                completed=int(t[-1] >= 1 - 1e-9), iters=col("iterations")[1:].mean(),
                fallbacks=int(fb[-1].split()[-1]) if fb else -1, max_vol=col("maxVolumeError")[1:].max(),
                mean_RF=fr[1:, 1].mean(), max_RF=fr[1:, 1].max(), K_end=K[-1] / K[0],
                drift=np.max(np.abs(E - E[0])) / abs(E[0]), err_end=velocity_error(frames[-1]),
                last=frames[-1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dt", nargs="+", type=float, default=[0.01, 0.001])
    ap.add_argument("--alpha", nargs="+", type=float, default=[2, 8])
    ap.add_argument("--start", nargs="+", default=["fstart", "prevdiagram", "prevshift", "zeroshift"])
    ap.add_argument("--shifttol", nargs="+", type=float, default=[1e-8, 1e-6, 1e-4, 1e-3, 1e-2])
    ap.add_argument("--volumetol", nargs="+", type=float, default=[1e-6, 1e-4],
                    help="looser volume tolerances, run with the shift tolerance 1e-3 only (1e-8 otherwise)")
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "pp2d", "runs", "gma-solver"))
    a = ap.parse_args()
    if not os.path.exists(BIN):
        sys.exit("missing %s" % BIN)
    out = os.path.abspath(a.out)
    jobs = [(dt, x, s, tol, 1e-8, out) for dt in a.dt for x in a.alpha for s in a.start for tol in a.shifttol]
    jobs += [(dt, x, s, 1e-3, v, out) for dt in a.dt for x in a.alpha for s in a.start for v in a.volumetol]
    jobs.sort(key=lambda j: j[0])  # the small time steps (long runs) first
    with ThreadPoolExecutor(a.jobs) as pool:
        res = list(pool.map(run, jobs))
    # Distance at t = 1 from the reference (fstart, 1e-8) of the same (dt, alpha).
    for r in res:
        ref = next((s for s in res if (s["dt"], s["alpha"], s["start"], s["tol"], s["vtol"]) ==
                    (r["dt"], r["alpha"], "fstart", 1e-8, 1e-8)), None)
        if ref is None or not (r["completed"] and ref["completed"]):
            r["dev_h"] = np.nan
            continue
        q = np.loadtxt(r["last"], delimiter=",", skiprows=1, usecols=(0, 1))
        q0 = np.loadtxt(ref["last"], delimiter=",", skiprows=1, usecols=(0, 1))
        r["dev_h"] = np.linalg.norm(q - q0, axis=1).max() / H
    keys = [k for k in res[0] if k not in ("dir", "last")] + ["dev_h"]
    with open(os.path.join(out, "summary.csv"), "w") as f:
        w = csv.DictWriter(f, keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    print("| dt | alpha | start | shift tol | vol tol | t reached | iters/step | wall s | fallbacks | max vol err | mean R_F "
          "| K(1)/K(0) | vel err (1) | energy drift | max dev / h |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(res, key=lambda r: (-r["dt"], r["alpha"], r["start"], r["tol"], r["vtol"])):
        print("| %g | %g | %s | %g | %g | %.2f | %.2f | %.0f | %d | %.1e | %.2e | %.4f | %.4f | %.1e | %.1e |" % (
            r["dt"], r["alpha"], r["start"], r["tol"], r["vtol"], r["t_end"], r["iters"], r["wall"], r["fallbacks"],
            r["max_vol"], r["mean_RF"], r["K_end"], r["err_end"], r["drift"], r["dev_h"]))


if __name__ == "__main__":
    main()
