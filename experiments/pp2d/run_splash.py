#!/usr/bin/env python3
"""The 2D splash of Power Particles (de Goes et al. 2015, data/2D/splash, copied to
experiments/pp2d/splash/) with a free surface (Domain::SetFreeSurface(): the cells are clipped by the
balls of radius sqrt(lambda_i), the air particles of the 2015 input are dropped).

Runs at eps = 3 dt (dt = 0.01 from param.txt, gravity 9.8; the viscosity is ignored):
  pp-s0.1, pp-s0.5  Power Particles with sigma = 0.1 (the matching fraction of eps = 3 dt) and 0.5
  gm                Gallouet & Merigot (Levy et al. 2022 with the free surface)
  penalty           the penalty-based integrator, alpha = 1
  midpoint          the same with the implicit midpoint rule, alpha = 10
  projection        the implicit projection
  newmark           the implicit constrained integrator at eps = dt (theta = 1/4)
Each run writes <out>/<run>/ and <out>/<run>.log; complete runs are skipped.

Usage:
  python3 experiments/pp2d/run_splash.py [--out DIR] [--frames N] [--input initial_med.pp] [--jobs J]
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
INPUTS = os.path.join("experiments", "pp2d", "splash")
RUNS = {
    "pp-s0.1": ["--integrator", "powerparticles", "--sigma", "0.1"],
    "pp-s0.5": ["--integrator", "powerparticles", "--sigma", "0.5"],
    "gm": ["--integrator", "gm", "--epsdt", "3"],
    "penalty": ["--integrator", "softened", "--alpha", "1", "--epsdt", "3"],
    "midpoint": ["--integrator", "softened", "--midpoint", "--alpha", "10", "--epsdt", "3"],
    "projection": ["--integrator", "softened", "--implicit-euler", "--alpha", "inf", "--epsdt", "3"],
    "newmark": ["--integrator", "constrained", "--theta", "0.25", "--epsdt", "1"],
}


def run(job):
    name, out, frames, particles, threads, keep = job
    d = os.path.join(out, name)
    if os.path.exists(os.path.join(d, "wall.txt")):
        return d, "skipped"
    cmd = [BIN, os.path.join(INPUTS, "rect.line"), os.path.join(INPUTS, particles), os.path.join(INPUTS, "param.txt"),
           d, "--frames", str(frames), "--lloydtol", "1e-6", "--volumetol", "1e-8", "--threads", str(threads),
           "--free-surface"] + ([] if keep else ["--no-csv"]) + RUNS[name]
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    with open(d + ".log", "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "wall.txt"), "w") as f:
        f.write("%.1f %d\n" % (time.time() - t0, code))
    return d, "exit %d, %.0f s" % (code, time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "pp2d", "runs", "splash-2026-11-26"))
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--input", default="initial_med.pp")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--run", nargs="+", choices=list(RUNS), default=list(RUNS))
    ap.add_argument("--keep-frames", action="store_true", help="write the per-frame CSVs (off: energy.csv and logs only)")
    a = ap.parse_args()
    if not os.path.exists(BIN):
        sys.exit("missing %s" % BIN)
    jobs = [(r, os.path.abspath(a.out), a.frames, a.input, a.threads, a.keep_frames) for r in a.run]
    with ThreadPoolExecutor(a.jobs) as pool:
        for d, status in pool.map(run, jobs):
            print("%-50s %s" % (os.path.basename(d), status), flush=True)


if __name__ == "__main__":
    main()
