#!/usr/bin/env python3
"""Test of the rule eps = C h / U for the time scale of the softened integrator (latex/flow.tex, sec:flow-penalty).

h = 1/sqrt(n) is the mean spacing and U the largest initial speed of the particles. For the one- and
four-vortex flows (n = 5000, dt = 0.01) and each C and alpha (alpha = 0 is Gallouet & Merigot), runs the
softened Stormer-Verlet integrator with kappa = 1/eps^2, keeping the frames, and reports the time
reached, the kinetic energy and velocity error (four-vortex) at t = 0.3 / 0.6 / 1, the largest centroid
residual, the relative drift of the total energy and the largest normalized second moment of the cells
at the last frame (regular hexagon 0.160). Prints the stability bound dt < 2 eps / sqrt(1 + alpha) of
eq:softened-time-step for each run.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/run_eps_rule.py [--C 0.25 0.5 0.75 1] [--alpha 0 2]
      [--flow 1vort 4vort] [--jobs 3] [--out DIR]
"""
import argparse
import csv
import glob
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "projection"))
import analyze_frames as A  # noqa: E402

BIN = os.path.join(ROOT, "build", "runPP2D")
INPUTS = os.path.join("experiments", "pp2d", "yesweights")
FLOWS = {"1vort": "uniform_5k_1vort_centroidal.pp", "4vort": "uniform_5k_4vort_centroidal.pp"}
DT = 0.01


def spacing_and_speed(flow):
    text = open(os.path.join(ROOT, INPUTS, FLOWS[flow])).read()
    v = np.array([[float(a), float(b)] for a, b in re.findall(r"<vel (\S+) (\S+) />", text)])
    return 1 / np.sqrt(len(v)), np.linalg.norm(v, axis=1).max()


def run(job):
    flow, C, alpha, eps, out, threads = job
    d = os.path.join(out, flow, "C%g-alpha%g" % (C, alpha))
    if not os.path.exists(os.path.join(d, "wall.txt")):
        os.makedirs(os.path.dirname(d), exist_ok=True)
        cmd = [BIN, os.path.join(INPUTS, "square.line"), os.path.join(INPUTS, FLOWS[flow]),
               os.path.join(INPUTS, "param.txt"), d, "--frames", "100", "--lloydtol", "1e-6", "--volumetol", "1e-8",
               "--threads", str(threads), "--stiffness", repr(float(1.0 / eps ** 2))]
        cmd += ["--integrator", "gm"] if alpha == 0 else ["--integrator", "softened", "--alpha", repr(alpha)]
        t0 = time.time()
        with open(d + ".log", "w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "wall.txt"), "w") as f:
            f.write("%.1f %d\n" % (time.time() - t0, code))
    return job, d


def summary(flow, C, alpha, eps, d):
    frames = sorted(glob.glob(os.path.join(d, "frame_*.csv")))
    rows = list(csv.DictReader(open(os.path.join(d, "energy.csv")))) if os.path.exists(os.path.join(d, "energy.csv")) else []
    if not frames or not rows:
        return "| %s | %g | %g | %.4f | failed at start |" % (flow, C, alpha, eps)
    m0 = A.measure(frames[0], flow)
    cols = []
    for t in (0.3, 0.6, 1.0):
        f = os.path.join(d, "frame_%04d.csv" % round(100 * t))
        if os.path.exists(f):
            m = A.measure(f, flow)
            cols.append("%.2f" % (m["K"] / m0["K"]) + ("" if flow == "1vort" else " / %.0f%%" % (100 * m["err"])))
        else:
            cols.append("-")
    last = A.measure(frames[-1], flow)
    R = max(float(r["centroidResidual"]) for r in rows)
    E = [float(r["total"]) for r in rows if float(r["total"]) != 0.0]
    drift = max(abs(e - E[0]) for e in E) / abs(E[0])
    t_end = 0.01 * int(os.path.basename(frames[-1])[6:10])
    bound = 2 * eps / np.sqrt(1 + alpha)
    return "| %s | %g | %g | %.4f | %.3f | %.2f | %s | %.1e | %.1e | %.3f |" % (
        flow, C, alpha, eps, bound, t_end, " | ".join(cols), R, drift, last["nsm_max"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--C", nargs="+", type=float, default=[0.25, 0.5, 0.75, 1.0])
    ap.add_argument("--alpha", nargs="+", type=float, default=[0.0, 2.0])
    ap.add_argument("--flow", nargs="+", choices=list(FLOWS), default=list(FLOWS))
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "pp2d", "runs", "eps-rule"))
    a = ap.parse_args()
    jobs = []
    for flow in a.flow:
        h, U = spacing_and_speed(flow)
        print("%s: h = %.4f, U = %.4f, h/U = %.4f" % (flow, h, U, h / U))
        jobs += [(flow, C, alpha, C * h / U, a.out, a.threads) for C in a.C for alpha in a.alpha]
    with ThreadPoolExecutor(a.jobs) as pool:
        done = list(pool.map(run, jobs))
    print("| flow | C | alpha | eps | dt bound | reached t | K/K0 (/ vel. err) t=0.3 | t=0.6 | t=1 | max residual | energy drift | max NSM at end |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for (flow, C, alpha, eps, _, _), d in done:
        print(summary(flow, C, alpha, eps, d), flush=True)


if __name__ == "__main__":
    main()
