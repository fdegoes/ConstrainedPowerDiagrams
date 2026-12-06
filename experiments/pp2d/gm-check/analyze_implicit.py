#!/usr/bin/env python3
"""Analysis of the implicit-GMa runs (run_implicit.sh, runs/implicit/<name>): per run, the time reached, the kinetic
and total energy relative to t = 0 (energy.csv: total = K + the scheme's potential), the gaps (rms of the
centroidResidual column, mean over the steps, and the largest maxCentroidGap), the velocity error against the
steady four-vortex field at the last frame, the closest pair of particles over the frames, and for the implicit
schemes the stiffness alpha' and relaxation gamma of the step (notes/implicit-gma-proposals.md) against the
practical distinctness bound (eq:regularized-practical, sites = targets = the particles, F diagram) at every frame.

Gap columns: for PP and GM, the diagram of the step at its sites; for be / bdf2, the rms of the diagram of the
returned state (G_alpha at q^{k+1}) and the largest gap of the step's diagram (G_alpha' at qhat).

  external/bourne/.venv/bin/python experiments/pp2d/gm-check/analyze_implicit.py [NAME ...] [--bound]
"""
import argparse
import csv
import glob
import os
import subprocess
import sys
import tempfile

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
RUNS = os.path.join(HERE, "runs", "implicit")
sys.path.insert(0, os.path.join(ROOT, "experiments", "pp2d"))
from run_gma_dt_eps import velocity_error  # noqa: E402

N = 5000
H = 1 / np.sqrt(N)
U0 = 0.09995799990448112
KAPPA = 1 / (H / U0) ** 2


def step_params(name):
    """alpha, alpha', gamma of an implicit run from its name (be-a4-dt0.05)."""
    parts = name.split("-")
    if parts[0] not in ("be", "bdf2"):
        return None
    a, dt = float(parts[1][1:]), float(parts[2][2:])
    Hs = dt if parts[0] == "be" else 2 * dt / 3
    r = (1 + 1 / a) * KAPPA * Hs * Hs
    return a, (1 - r) / (1 / a + r), a * r / (1 + a * r), r


def f_centroids(q):
    fmt = lambda v: " ".join(repr(float(t)) for t in np.ravel(v))
    with tempfile.TemporaryDirectory() as d:
        open(d + "/in.txt", "w").write("dim 2\nn %d\nmethod F\nbox -0.5 -0.5 0.5 0.5\nsites %s\nvolumeTolerance 1e-10\n"
                                       % (len(q), fmt(q)))
        subprocess.run([os.path.join(ROOT, "build-det", "solveCells"), d + "/in.txt", d + "/out.txt"], check=True,
                       stdout=subprocess.DEVNULL)
        for line in open(d + "/out.txt"):
            k, *v = line.split()
            if k == "centroids":
                return np.array(v, float).reshape(-1, 2)


def practical_bound(q):
    e = np.linalg.norm(f_centroids(q) - q, axis=1)
    pr = cKDTree(q).query_pairs(3 * H, output_type="ndarray")
    d = np.linalg.norm(q[pr[:, 0]] - q[pr[:, 1]], axis=1)
    return np.min(d / (e[pr[:, 0]] + e[pr[:, 1]]))


def analyze(name, bound):
    d = os.path.join(RUNS, name)
    rows = list(csv.DictReader(open(os.path.join(d, "energy.csv"))))
    col = lambda k: np.array([float(r[k]) for r in rows])
    t, K, E = col("t"), col("kinetic"), col("total")
    rms = np.sqrt(col("centroidResidual")[1:]) / H
    big = col("maxCentroidGap")[1:] / H
    frames = sorted(glob.glob(os.path.join(d, "frame_*.csv")))
    close = []
    bounds = []
    for p in frames:
        q = np.loadtxt(p, delimiter=",", skiprows=1, usecols=(0, 1))
        dd, _ = cKDTree(q).query(q, 2)
        close.append(dd[:, 1].min() / H)
        if bound:
            bounds.append(practical_bound(q))
    log = open(os.path.join(RUNS, name + ".log")).read()
    failed = "step failed" in log
    sp = step_params(name)
    tm = np.loadtxt(os.path.join(d, "timing.csv"), delimiter=",", skiprows=1, ndmin=2)
    res = dict(name=name, t=t[-1], failed=failed, K=K[-1] / K[0], E=E[-1] / E[0], Emin=E.min() / E[0],
               rms=rms.mean(), big=big.max(), err=velocity_error(frames[-1]) if frames else np.nan,
               close=min(close) if close else np.nan, ms=1e3 * tm[:, 1].mean(), sp=sp,
               bound=(min(bounds[1:]) if len(bounds) > 1 else np.nan))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*")
    ap.add_argument("--bound", action="store_true", help="also the practical bound at every frame (F solves)")
    a = ap.parse_args()
    names = a.names or sorted(os.path.basename(p) for p in glob.glob(os.path.join(RUNS, "*")) if os.path.isdir(p))
    print("| run | t reached | K(end)/K(0) | E(end)/E(0) | rms gap | largest gap | vel. err. | closest pair | alpha' | gamma | r | min practical bound | ms/step |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for n in names:
        r = analyze(n, a.bound)
        sp = r["sp"]
        print("| %s | %.2f%s | %.3f | %.4f | %.4f h | %.3f h | %.3f | %.3f h | %s | %s | %s | %s | %.0f |" % (
            n, r["t"], " (failed)" if r["failed"] else "", r["K"], r["E"], r["rms"], r["big"], r["err"], r["close"],
            "-" if sp is None else "%.3f" % sp[1], "-" if sp is None else "%.3f" % sp[2],
            "-" if sp is None else "%.3f" % sp[3], "-" if np.isnan(r["bound"]) else "%.3f" % r["bound"], r["ms"]),
            flush=True)


if __name__ == "__main__":
    main()
