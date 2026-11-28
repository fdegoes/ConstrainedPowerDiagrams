#!/usr/bin/env python3
"""Gallouet & Merigot against the softened explicit integrator (latex/flow.tex, sec:flow-penalty) at a
given time scale eps: for which alpha is the centroid residual of the softened runs below that of GM?

Runs GM and the softened Stormer-Verlet integrator for a list of alpha (default: a doubling grid up
to the stability bound dt < 2 eps / sqrt(1 + alpha) of eq:softened-time-step, i.e. alpha < 4 C^2 - 1
for eps = C dt), all from the same centroidal start (energy.csv only, no frames). Then reports, for
each run, the centroid residual R = sum_i V_i |c_i - q_i|^2 (largest and mean over t, and the fraction
of the time steps at which it is below GM's), the time it stopped and the relative drift of its total
energy, names the smallest alpha whose residual stays below GM's at every step, and plots the
residual, the kinetic energy and the drift of the total energy against t.

The total energies are those of different Lagrangians (GM is alpha = 0 of the softened potential), so
compare their drifts, and the kinetic energies directly.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/run_gm_alpha.py [--flow 4vort|1vort] [--epsdt 3]
      [--alpha 0.25 0.5 ...] [--frames 100] [--jobs 3] [--out DIR]
"""
import argparse
import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
BIN = os.path.join(ROOT, "build", "runPP2D")
INPUTS = os.path.join("experiments", "pp2d", "yesweights")
FLOWS = {"1vort": "uniform_5k_1vort_centroidal.pp", "4vort": "uniform_5k_4vort_centroidal.pp"}


def run(job):
    name, flags, flow, C, frames, threads, out = job
    d = os.path.join(out, name)
    if not os.path.exists(os.path.join(d, "wall.txt")):
        cmd = [BIN, os.path.join(INPUTS, "square.line"), os.path.join(INPUTS, FLOWS[flow]),
               os.path.join(INPUTS, "param.txt"), d, "--frames", str(frames), "--lloydtol", "1e-6",
               "--volumetol", "1e-8", "--threads", str(threads), "--no-csv", "--epsdt", repr(float(C))] + flags
        t0 = time.time()
        with open(d + ".log", "w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "wall.txt"), "w") as f:
            f.write("%.1f %d\n" % (time.time() - t0, code))
    rows = list(csv.DictReader(open(os.path.join(d, "energy.csv")))) if os.path.exists(os.path.join(d, "energy.csv")) else []
    col = lambda k: np.array([float(r[k]) for r in rows])
    return name, dict(t=col("t"), R=col("centroidResidual"), K=col("kinetic"), E=col("total"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flow", choices=list(FLOWS), default="4vort")
    ap.add_argument("--epsdt", type=float, default=3.0, help="eps = C dt")
    ap.add_argument("--alpha", nargs="+", type=float, help="default: 0.25, 0.5, 1, ... below 4 C^2 - 1")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out")
    a = ap.parse_args()
    if not os.path.exists(BIN):
        sys.exit("missing %s; build it with: cmake --build build --target runPP2D" % BIN)
    C = a.epsdt
    bound = 4 * C * C - 1
    alphas = a.alpha or [float(x) for x in 0.25 * 2.0 ** np.arange(12) if x < bound]
    for x in alphas:
        if x >= bound:
            print("warning: alpha %g violates the stability bound alpha < %g" % (x, bound))
    out = os.path.abspath(a.out or os.path.join(ROOT, "experiments", "pp2d", "runs", "gm-alpha-%s-eps%g" % (a.flow, C)))
    os.makedirs(out, exist_ok=True)
    jobs = [("gm", ["--integrator", "gm"], a.flow, C, a.frames, a.threads, out)]
    jobs += [("softened-alpha%g" % x, ["--integrator", "softened", "--alpha", repr(x)], a.flow, C, a.frames,
              a.threads, out) for x in alphas]
    with ThreadPoolExecutor(a.jobs) as pool:
        res = dict(pool.map(run, jobs))

    # The last row of energy.csv is measured after the run with one more solve; all rows are states.
    g = res["gm"]
    print("%s, eps = %g dt, stability bound alpha < %g" % (a.flow, C, bound))
    print("| run | reached t | max R | mean R | steps with R < GM | max |E - E0|/E0 |")
    print("|---|---|---|---|---|---|")
    best = None
    for name in ["gm"] + ["softened-alpha%g" % x for x in alphas]:
        r = res[name]
        if len(r["t"]) == 0:
            print("| %s | failed at start | | | | |" % name)
            continue
        n = min(len(r["R"]), len(g["R"]))
        below = np.mean(r["R"][1:n] < g["R"][1:n]) if n > 1 else float("nan")
        drift = np.max(np.abs(r["E"] - r["E"][0])) / abs(r["E"][0])
        print("| %s | %.2f | %.2e | %.2e | %.0f%% | %.1e |" % (name, r["t"][-1], r["R"].max(), r["R"].mean(),
                                                            100 * below, drift))
        if name != "gm" and best is None and below == 1.0 and r["t"][-1] >= g["t"][-1]:
            best = name
    print("smallest alpha below GM at every step: %s" % (best or "none"))

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    cmap = plt.get_cmap("viridis")
    items = [("gm", "GM (alpha = 0)", "black")] + [
        ("softened-alpha%g" % x, "softened, alpha = %g" % x, cmap(i / max(len(alphas) - 1, 1))) for i, x in enumerate(alphas)]
    for name, label, color in items:
        r = res[name]
        if len(r["t"]) == 0:
            continue
        lw = 2.0 if name in ("gm", best) else 1.0
        ax[0].semilogy(r["t"], np.maximum(r["R"], 1e-30), color=color, lw=lw, label=label)
        ax[1].plot(r["t"], r["K"] / r["K"][0], color=color, lw=lw, label=label)
        ax[2].plot(r["t"], (r["E"] - r["E"][0]) / abs(r["E"][0]), color=color, lw=lw, label=label)
    ax[0].set_title("centroid residual  sum V |c - q|^2")
    ax[1].set_title("kinetic energy  K / K(0)")
    ax[2].set_title("total energy drift  (E - E0) / |E0|  (own Lagrangian)")
    for x in ax:
        x.set_xlabel("t")
        x.grid(alpha=0.3)
    ax[0].legend(fontsize=7)
    fig.suptitle("%s, n = 5000, dt = 0.01, eps = %g dt%s" % (a.flow, C, "; smallest alpha below GM: " + best.split("alpha")[1]
                                                            if best else ""))
    fig.tight_layout()
    path = os.path.join(out, "gm-vs-softened.png")
    fig.savefig(path, dpi=130)
    print("wrote", path)


if __name__ == "__main__":
    main()
