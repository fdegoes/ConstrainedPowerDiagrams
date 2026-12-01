#!/usr/bin/env python3
"""Power Particles with and without the remap of the velocities (latex/flow.tex, Link to Power Particles).

Read as the rezoning step of an ALE scheme, the move of the sites to (a fraction sigma of the way to)
the centroids carries the velocities unchanged and neglects the advection term (q' - q) . grad v. The
--remap option of runPP2D adds it, with grad v fitted by least squares over the neighbours of each
cell. For the four-vortex flow (sigma = 1, as in the paper, and 0.5, as in the 2015 code) and the
one-vortex flow (sigma = 1), n = 5000, dt = 0.01, this reports the time reached, the kinetic energy
and velocity error (four-vortex) at t = 0.3 / 0.6 / 1, the largest relative volume error and the mean
and largest normalized second moments of the cells at the last frame (regular hexagon 0.160).

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/run_pp_remap.py [--jobs 3] [--out DIR]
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
sys.path.insert(0, os.path.join(HERE, "projection"))
import analyze_frames as A  # noqa: E402

BIN = os.path.join(ROOT, "build", "runPP2D")
INPUTS = os.path.join("experiments", "pp2d", "yesweights")
FLOWS = {"1vort": "uniform_5k_1vort_centroidal.pp", "4vort": "uniform_5k_4vort_centroidal.pp"}
CASES = [("4vort", 1.0), ("4vort", 0.5), ("1vort", 1.0)]


def run(job):
    flow, sigma, remap, out, threads = job
    d = os.path.join(out, flow, "sigma%g-%s" % (sigma, "remap" if remap else "plain"))
    if not os.path.exists(os.path.join(d, "wall.txt")):
        os.makedirs(os.path.dirname(d), exist_ok=True)
        cmd = [BIN, os.path.join(INPUTS, "square.line"), os.path.join(INPUTS, FLOWS[flow]),
               os.path.join(INPUTS, "param.txt"), d, "--frames", "100", "--lloydtol", "1e-6",
               "--threads", str(threads), "--integrator", "powerparticles", "--sigma", repr(sigma)]
        cmd += ["--remap"] if remap else []
        t0 = time.time()
        with open(d + ".log", "w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "wall.txt"), "w") as f:
            f.write("%.1f %d\n" % (time.time() - t0, code))
    return job, d


def volume_error(path):
    rows = list(csv.DictReader(open(path)))
    V = np.array([float(r["volume"]) for r in rows])
    W = np.array([float(r["cellVolume"]) for r in rows])
    return np.abs(W - V).max() / V.mean()


def summary(flow, sigma, remap, d):
    frames = sorted(glob.glob(os.path.join(d, "frame_*.csv")))
    name = "| %s | %g | %s |" % (flow, sigma, "yes" if remap else "no")
    if not frames:
        return name + " failed at start |"
    m0 = A.measure(frames[0], flow)
    cols = []
    for t in (0.3, 0.6, 1.0):
        f = os.path.join(d, "frame_%04d.csv" % round(100 * t))
        if os.path.exists(f):
            m = A.measure(f, flow)
            cols.append("%.3f" % (m["K"] / m0["K"]) + ("" if flow == "1vort" else " / %.1f%%" % (100 * m["err"])))
        else:
            cols.append("-")
    last = A.measure(frames[-1], flow)
    t_end = 0.01 * int(os.path.basename(frames[-1])[6:10])
    verr = max(volume_error(f) for f in frames)
    return name + " %.2f | %s | %.1e | %.3f | %.3f |" % (t_end, " | ".join(cols), verr, last["nsm_mean"], last["nsm_max"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "pp2d", "runs", "pp-remap"))
    a = ap.parse_args()
    jobs = [(flow, sigma, remap, a.out, a.threads) for flow, sigma in CASES for remap in (False, True)]
    with ThreadPoolExecutor(a.jobs) as pool:
        done = list(pool.map(run, jobs))
    print("| flow | sigma | remap | reached t | K/K0 (/ vel. err) t=0.3 | t=0.6 | t=1 | max vol. err | mean NSM | max NSM |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (flow, sigma, remap, _, _), d in done:
        print(summary(flow, sigma, remap, d), flush=True)


if __name__ == "__main__":
    main()
