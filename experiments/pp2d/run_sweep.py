#!/usr/bin/env python3
"""The epsilon sweep of the integrators of latex/flow.tex, sec:flow, on the one- and four-vortex flows.

For each flow (uniform_5k_{1vort,4vort}_centroidal.pp, n = 5000, dt = 0.01 from param.txt) and each
time scale eps = C dt, C in {1, 3, 10}, runs:
  pp           Power Particles with sigma = dt^2 / (dt^2 + eps^2), the matching fraction of
               sec:flow-pp-proximal (0.5, 0.1, 1/101)
  gm           Gallouet & Merigot
  shake        the constrained integrator (5.2), with the force form of the prediction (the default)
  shake-dilation  the same, with the dilation of eq:flow-shake-step-pred (--shake-prediction dilation)
  newmark      the implicit constrained integrator (5.3), theta = 1/4
  projection   the implicit projection (5.4)
  penalty      the penalty-based integrator (5.5), alpha = 1
  midpoint     the penalty-based integrator with the implicit midpoint rule (5.5), alpha = 10
  genalpha-rho R  the implicit constrained integrator (5.3) with generalized-alpha, spectral radius R
Each run writes <out>/<flow>/<method>-eps<C>/ (frames, energy.csv, run.txt, wall.txt) and a log
next to it; complete runs are skipped, so the sweep resumes.

Usage:
  python3 experiments/pp2d/run_sweep.py [--out DIR] [--frames N] [--jobs J] [--threads T]
                                        [--flow 1vort 4vort] [--epsdt 1 3 10] [--method ...]
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
BIN = os.path.join(ROOT, "build", "runPP2D")
INPUTS = os.path.join("experiments", "pp2d", "yesweights")
FLOWS = {"1vort": "uniform_5k_1vort_centroidal.pp", "4vort": "uniform_5k_4vort_centroidal.pp"}
EPSDT = (1, 3, 10)


def method_flags(method, C):
    eps = ["--epsdt", repr(float(C))]
    return {
        "pp": ["--integrator", "powerparticles", "--sigma", repr(1.0 / (1.0 + C * C))],
        "gm": ["--integrator", "gm"] + eps,
        "shake": ["--integrator", "constrained"] + eps,
        "shake-dilation": ["--integrator", "constrained", "--shake-prediction", "dilation"] + eps,
        "newmark": ["--integrator", "constrained", "--theta", "0.25"] + eps,
        "projection": ["--integrator", "softened", "--implicit-euler", "--alpha", "inf"] + eps,
        "penalty": ["--integrator", "softened", "--alpha", "1"] + eps,
        "midpoint": ["--integrator", "softened", "--midpoint", "--alpha", "10"] + eps,
        "genalpha-rho1": ["--integrator", "constrained", "--rho", "1"] + eps,
        "genalpha-rho0.8": ["--integrator", "constrained", "--rho", "0.8"] + eps,
        "genalpha-rho0.5": ["--integrator", "constrained", "--rho", "0.5"] + eps,
    }[method]


METHODS = ("pp", "gm", "shake", "shake-dilation", "newmark", "projection", "penalty", "midpoint",
           "genalpha-rho1", "genalpha-rho0.8", "genalpha-rho0.5")


def run(job):
    flow, method, C, out, frames, threads, keep = job
    d = os.path.join(out, flow, "%s-eps%g" % (method, C))
    if os.path.exists(os.path.join(d, "wall.txt")):
        return d, "skipped"
    cmd = [BIN, os.path.join(INPUTS, "square.line"), os.path.join(INPUTS, FLOWS[flow]),
           os.path.join(INPUTS, "param.txt"), d, "--frames", str(frames), "--lloydtol", "1e-6",
           "--volumetol", "1e-8", "--threads", str(threads)] + ([] if keep else ["--no-csv"]) + method_flags(method, C)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    t0 = time.time()
    with open(d + ".log", "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "wall.txt"), "w") as f:
        f.write("%.1f %d\n" % (wall, code))
    return d, "exit %d, %.0f s" % (code, wall)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "pp2d", "runs", "sweep-2026-11-26"))
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--flow", nargs="+", choices=list(FLOWS), default=list(FLOWS))
    ap.add_argument("--epsdt", nargs="+", type=float, default=list(EPSDT))
    ap.add_argument("--method", nargs="+", choices=list(METHODS), default=list(METHODS))
    ap.add_argument("--keep-frames", action="store_true", help="write the per-frame CSVs (off: energy.csv and logs only)")
    a = ap.parse_args()
    if not os.path.exists(BIN):
        sys.exit("missing %s; build it with: cmake --build build --target runPP2D" % BIN)
    out = os.path.abspath(a.out)
    jobs = [(f, m, C, out, a.frames, a.threads, a.keep_frames) for f in a.flow for C in a.epsdt for m in a.method]
    with ThreadPoolExecutor(a.jobs) as pool:
        for d, status in pool.map(run, jobs):
            print("%-60s %s" % (os.path.relpath(d, out), status), flush=True)


if __name__ == "__main__":
    main()
