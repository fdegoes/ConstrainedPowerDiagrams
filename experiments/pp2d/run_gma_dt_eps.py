#!/usr/bin/env python3
"""GM against GMa (GM with the diagram of G_alpha and the force kappa (1 + alpha)(c - q),
experiments/pp2d/PP_GA_REPORT.md) over the time step dt, the time scale eps = C dt and alpha.

Hypothesis: GMa reaches the centroid residual of GM with a softer eps, hence allows a larger dt.
Both integrators are stable for dt < 2 tau with tau = eps / sqrt(1 + alpha) (eq:softened-time-step;
GM is alpha = 0), so runs with alpha >= 4 C^2 - 1 are skipped, and the fair comparison is at equal tau.

Four-vortex flow, n = 5000, centroidal start, up to t = 1. energy.csv has one row per step (the
volume error, the centroid residual R = sum_i V_i |c_i - q_i|^2 and the kinetic energy), and the frame
CSVs are kept every 0.01 of time, for the rms velocity error against the steady field and for the
videos (make_video.py, one per (dt, C) with --videos).

Writes summary.csv and plots to the output directory, and prints the tables.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/run_gma_dt_eps.py [--flow uniform|band|radial] [--method gm|pp] [--dt 0.01 0.005 ...] [--C 1 2 ...]
      [--alpha 0.5 1 ...] [--jobs 7] [--out DIR] [--videos]
"""
import argparse
import csv
import glob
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
PY = os.path.join(ROOT, "external", "bourne", ".venv", "bin", "python")
INPUTS = os.path.join("experiments", "pp2d", "yesweights")
FLOWS = {"uniform": "uniform_5k_4vort_centroidal.pp", "band": "band2_5k_4vort_centroidal.pp",
         "radial": "radial_5k_4vort_centroidal.pp"}
REGULARITY_EVERY = 10  # frames between the cell-regularity measures (0.1 of time)
T_END, FRAME_DT = 1.0, 0.01


def field(x, s=0.1):
    a, b = 2 * np.pi * x[:, 0], 2 * np.pi * (x[:, 1] - 0.25)
    return s * np.c_[np.sin(a) * np.sin(b), np.cos(a) * np.cos(b)]


def velocity_error(path):
    """rms velocity error against the steady four-vortex field, relative (projection/analyze_frames.py)."""
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2, 3, 8))
    q, v, V = a[:, :2], a[:, 2:4], a[:, 4]
    ve = field(q)
    return np.sqrt((V[:, None] * (v - ve) ** 2).sum() / (V[:, None] * ve ** 2).sum())


def name_of(method, dt, C, alpha):
    if method == "pp":
        return os.path.join("dt%g" % dt, "pp" if alpha == 0 else "ppa-alpha%g" % alpha)
    return os.path.join("dt%g" % dt, "C%g" % C, "gm" if alpha == 0 else "gma-alpha%g" % alpha)


def regularity(d):
    """Cell regularity (normalized second moment), largest centroid gap and closest pair (in h) every
    REGULARITY_EVERY frames (projection/analyze_frames.py), cached in regularity.csv."""
    path = os.path.join(d, "regularity.csv")
    if not os.path.exists(path):
        sys.path.insert(0, os.path.join(HERE, "projection"))
        import analyze_frames as A
        frames = sorted(glob.glob(os.path.join(d, "frame_*.csv")))
        with open(path, "w") as f:
            f.write("frame,nsm_mean,nsm_max,gap,pair\n")
            for p in frames[::REGULARITY_EVERY] + ([frames[-1]] if (len(frames) - 1) % REGULARITY_EVERY else []):
                m = A.measure(p)
                f.write("%s,%.6g,%.6g,%.6g,%.6g\n" % (os.path.basename(p)[6:10], m["nsm_mean"], m["nsm_max"], m["gap"],
                                                     m["pair"]))
    return np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)


def run(job):
    method, flow, dt, C, alpha, out = job
    d = os.path.join(out, name_of(method, dt, C, alpha))
    particles = os.path.join(INPUTS, FLOWS[flow])
    steps, every = int(round(T_END / dt)), int(round(FRAME_DT / dt))
    if not os.path.exists(os.path.join(d, "wall.txt")):
        os.makedirs(d, exist_ok=True)
        param = os.path.join(d, "param.txt")
        with open(param, "w") as f:
            f.write("dt: %r\ncap_tol: 1e-6\ncap_max_iters: 5\n" % dt)
        cmd = [BIN, os.path.join(INPUTS, "square.line"), particles, param, d,
               "--frames", str(steps), "--csv-every", str(every), "--lloydtol", "1e-6", "--volumetol", "1e-8",
               "--threads", "1"]
        if method == "pp":
            cmd += ["--integrator", "powerparticles", "--sigma", "1"]
        else:
            cmd += ["--epsdt", repr(float(C)), "--integrator", "gm"]
        if alpha > 0:
            cmd += ["--gadiagram", "--alpha", repr(float(alpha))]
        t0 = time.time()
        with open(d + ".log", "w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        with open(os.path.join(d, "wall.txt"), "w") as f:
            f.write("%.1f %d\n" % (time.time() - t0, code))
    if not os.path.exists(os.path.join(d, "f_residual.csv")):
        # The centroid residual of the volume-constrained diagram at the particles of every frame.
        subprocess.call([BIN, os.path.join(INPUTS, "square.line"), particles, os.path.join(d, "param.txt"), d,
                         "--f-residual", "--volumetol", "1e-8", "--threads", "1"], cwd=ROOT,
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    res = dict(method=method, dt=dt, C=C, alpha=alpha, dir=d)
    path = os.path.join(d, "energy.csv")
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    col = lambda k: np.array([float(r[k]) for r in rows])
    res.update(t=col("t"), R=col("centroidResidual"), K=col("kinetic"), vol=col("maxVolumeError"),
               gap=col("maxCentroidGap"))
    errs = os.path.join(d, "velocity_error.csv")
    if not os.path.exists(errs):
        with open(errs, "w") as f:
            f.write("t,err\n")
            for p in sorted(glob.glob(os.path.join(d, "frame_*.csv"))):
                k = int(os.path.basename(p)[6:10])
                f.write("%.6g,%.6g\n" % (k * dt, velocity_error(p)))
    e = np.loadtxt(errs, delimiter=",", skiprows=1, ndmin=2)
    res.update(te=e[:, 0], err=e[:, 1], wall=float(open(os.path.join(d, "wall.txt")).read().split()[0]))
    fr = np.loadtxt(os.path.join(d, "f_residual.csv"), delimiter=",", skiprows=1, ndmin=2)
    res.update(RF=fr[:, 1], reg=regularity(d), iters=col("iterations"))
    return res


def stats(r):
    t = r["t"]
    done = len(t) > 0 and t[-1] >= T_END - 1e-9
    s = r["R"][1:] if len(t) > 1 else np.array([np.nan])
    RF = r["RF"][1:] if len(r["RF"]) > 1 else np.array([np.nan])
    reg = r["reg"][-1] if len(r["reg"]) else [np.nan] * 5
    return dict(method=r["method"], dt=r["dt"], C=r["C"], alpha=r["alpha"],
                tau_dt=r["C"] / np.sqrt(1 + r["alpha"]) if r["method"] == "gm" else np.nan,
                t_end=t[-1] if len(t) else 0.0, completed=int(done), max_R=s.max(), mean_R=s.mean(),
                max_vol=r["vol"][1:].max() if len(t) > 1 else np.nan,
                K_end=r["K"][-1] / r["K"][0] if len(t) else np.nan,
                err_end=r["err"][-1] if len(r["err"]) else np.nan, err_max=r["err"].max() if len(r["err"]) else np.nan,
                max_RF=RF.max(), mean_RF=RF.mean(), nsm_mean_end=reg[1], nsm_max_end=reg[2], gap_end=reg[3],
                pair_end=reg[4], iters_mean=r["iters"][1:].mean() if len(r["iters"]) > 1 else np.nan, wall=r["wall"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flow", choices=list(FLOWS), default="uniform")
    ap.add_argument("--method", choices=["gm", "pp"], default="gm",
                    help="gm: GM and GMa over C; pp: Power Particles (sigma = 1) and PPa, no C")
    ap.add_argument("--dt", nargs="+", type=float, default=[0.01, 0.005, 0.0025, 0.001])
    ap.add_argument("--C", nargs="+", type=float, default=[1, 2, 3, 5, 10], help="eps = C dt")
    ap.add_argument("--alpha", nargs="+", type=float, default=[0.5, 1, 2, 4, 8])
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--out")
    ap.add_argument("--videos", action="store_true", help="one video per (dt, C): GM and GMa at every alpha")
    a = ap.parse_args()
    if not os.path.exists(BIN):
        sys.exit("missing %s; build it with: cmake --build build --target runPP2D" % BIN)
    default = "gma-dt-eps" if (a.flow, a.method) == ("uniform", "gm") else "%sa-dt-eps-%s" % (a.method, a.flow)
    out = os.path.abspath(a.out or os.path.join(ROOT, "experiments", "pp2d", "runs", default))
    os.makedirs(out, exist_ok=True)
    if a.method == "pp":
        a.C = [0.0]
        jobs = [("pp", a.flow, dt, 0.0, x, out) for dt in a.dt for x in [0.0] + a.alpha]
    else:
        jobs = [("gm", a.flow, dt, C, x, out) for dt in a.dt for C in a.C for x in [0.0] + a.alpha
                if x < 4 * C * C - 1]
    # The longest runs first, so the pool ends together.
    jobs.sort(key=lambda j: -(1 + 4 * (j[4] > 0)) / j[2])
    with ThreadPoolExecutor(a.jobs) as pool:
        res = list(pool.map(run, jobs))
    S = [stats(r) for r in res]
    keys = list(S[0])
    with open(os.path.join(out, "summary.csv"), "w") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(S)

    base, ga = ("GM", "GMa") if a.method == "gm" else ("PP", "PPa")
    print("%s, %s: R of the integrator's own diagram, R_F of the volume-constrained diagram at the particles" % (
        a.flow, base))
    print("| dt | C | alpha | t reached | max R | mean R_F | max R_F | max vol err | K(1)/K(0) | vel err (1) "
          "| NSM max (end) | pair/h (end) | iters/step | wall s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in sorted(S, key=lambda s: (-s["dt"], s["C"], s["alpha"])):
        print("| %g | %g | %g | %.2f | %.2e | %.2e | %.2e | %.1e | %.3f | %.3f | %.3f | %.2f | %.1f | %.0f |" % (
            s["dt"], s["C"], s["alpha"], s["t_end"], s["max_R"], s["mean_RF"], s["max_RF"], s["max_vol"],
            s["K_end"], s["err_end"], s["nsm_max_end"], s["pair_end"], s["iters_mean"], s["wall"]))

    # Per (dt, C): R, K and the velocity error against t.
    cmap = plt.get_cmap("viridis")
    by = {(r["dt"], r["C"], r["alpha"]): r for r in res}
    for dt in a.dt:
        Cs = [C for C in a.C if (dt, C, 0.0) in by]
        fig, ax = plt.subplots(len(Cs), 3, figsize=(15, 3.2 * len(Cs)), squeeze=False)
        for i, C in enumerate(Cs):
            for x in [0.0] + a.alpha:
                r = by.get((dt, C, x))
                if r is None or len(r["t"]) == 0:
                    continue
                color = "black" if x == 0 else cmap(a.alpha.index(x) / max(len(a.alpha) - 1, 1))
                label = base if x == 0 else "%s alpha = %g" % (ga, x)
                ax[i, 0].semilogy(r["t"][1:], np.maximum(r["R"][1:], 1e-30), color=color, lw=1, label=label)
                ax[i, 1].plot(r["t"], r["K"] / r["K"][0], color=color, lw=1)
                ax[i, 2].plot(r["te"], r["err"], color=color, lw=1)
            ax[i, 0].set_ylabel("eps = %g dt" % C if a.method == "gm" else "")
            ax[i, 0].legend(fontsize=6)
        for j, title in enumerate(["centroid residual R", "K / K(0)", "rms velocity error vs steady field"]):
            ax[0, j].set_title(title)
            ax[-1, j].set_xlabel("t")
        for x in ax.flat:
            x.grid(alpha=0.3)
        fig.suptitle("4vort %s, n = 5000, dt = %g" % (a.flow, dt))
        fig.tight_layout()
        fig.savefig(os.path.join(out, "dt%g.png" % dt), dpi=110)
        plt.close(fig)

    # Hypothesis: max R and K(1) against the stability margin tau/dt, one panel per dt (GM only).
    if a.method == "pp":
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
        for x in [0.0] + a.alpha:
            pts = sorted((s["dt"], s["mean_RF"], s["err_end"]) for s in S if s["alpha"] == x and s["completed"])
            if not pts:
                continue
            p = np.array(pts)
            color = "black" if x == 0 else cmap(a.alpha.index(x) / max(len(a.alpha) - 1, 1))
            ax[0].loglog(p[:, 0], p[:, 1], "o-", color=color, ms=4, label=base if x == 0 else "%s alpha = %g" % (ga, x))
            ax[1].semilogx(p[:, 0], p[:, 2], "o-", color=color, ms=4)
        ax[0].set_ylabel("mean R_F")
        ax[1].set_ylabel("velocity error at t = 1")
        for x in ax:
            x.set_xlabel("dt")
            x.grid(alpha=0.3, which="both")
        ax[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "hypothesis.png"), dpi=120)
        print("wrote", out)
        return
    fig, ax = plt.subplots(2, len(a.dt), figsize=(4.2 * len(a.dt), 7), squeeze=False)
    for j, dt in enumerate(a.dt):
        for x in [0.0] + a.alpha:
            pts = sorted((s["tau_dt"], s["max_R"], s["K_end"], s["completed"]) for s in S
                         if s["dt"] == dt and s["alpha"] == x)
            if not pts:
                continue
            p = np.array(pts)
            color = "black" if x == 0 else cmap(a.alpha.index(x) / max(len(a.alpha) - 1, 1))
            label = "GM" if x == 0 else "GMa alpha = %g" % x
            ax[0, j].loglog(p[:, 0], p[:, 1], "o-", color=color, ms=4, label=label)
            ax[1, j].semilogx(p[:, 0], p[:, 2], "o-", color=color, ms=4)
            bad = p[:, 3] == 0
            ax[0, j].plot(p[bad, 0], p[bad, 1], "rx", ms=9)
        ax[0, j].set_title("dt = %g" % dt)
        ax[1, j].set_xlabel("tau / dt = C / sqrt(1 + alpha)")
        for x in ax[:, j]:
            x.grid(alpha=0.3, which="both")
    ax[0, 0].set_ylabel("max centroid residual (x: stopped early)")
    ax[1, 0].set_ylabel("K(t end) / K(0)")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "hypothesis.png"), dpi=120)
    print("wrote", out)

    if a.videos:
        vids = os.path.join(out, "videos")
        os.makedirs(vids, exist_ok=True)
        for dt in a.dt:
            for C in a.C:
                runs = [(by[(dt, C, x)]["dir"], base if x == 0 else "%s a=%g" % (ga, x))
                        for x in [0.0] + a.alpha if (dt, C, x) in by]
                path = os.path.join(vids, "dt%g-C%g.mp4" % (dt, C))
                if not runs or os.path.exists(path):
                    continue
                cmd = [PY, os.path.join(HERE, "make_video.py"), "--out", path, "--jobs", str(a.jobs),
                       "--title", "4vort %s, dt = %g, eps = %g dt" % (a.flow, dt, C)]
                for d, label in runs:
                    cmd += ["--run", d, label]
                subprocess.call(cmd)


if __name__ == "__main__":
    main()
