#!/usr/bin/env python3
"""Power Particles with two diagram steps: argmax F at the sites (as the original PP, shifts zero) or
argmax G_alpha at the sites (generators = sites + shifts), both solved to the same volume tolerance
(runPP2D --fdiagram [--gadiagram --alpha A]). The pressure solve and the advection (sigma = 1) then use
the generators and centroids of that diagram.

Four-vortex flow (uniform, n = 5000, t = 1; --t-end T: up to t = T). For each run, from energy.csv: the centroid residual
R = sum_i Vbar_i |c_i - q_i|^2 of the diagram right after it is computed at the sites q^k (mean and max
over the steps), the largest centroid gap max_i |c_i - q_i| (in mean spacings h), the largest volume
error, the Newton iterations per step, K(1)/K(0), and the velocity error at t = 1 against the steady
field.

With --capped, each solve stops after at most 5 Newton iterations (--maxiter 5 --accept-capped) and
the step goes on with the last iterate; the G_alpha solve then starts from the previous diagram.
Plots the mean and max residual against dt (residuals.png/.pdf), with the converged runs of
runs/pp-diagram dashed when they exist.

With --method gm, runs GM (alpha = 0) and GMa instead, for the time scales eps = C h / U0 of --epsC
(stiffness 1 / eps^2), skipping the (dt, alpha) that violate dt < 2 eps / sqrt(1 + alpha).

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/run_pp_diagram.py [--method pp|gm] [--epsC ...] [--capped] [--dt 0.01 ...]
      [--alpha 0.5 ...] [--jobs 4] [--out DIR]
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
BIN = os.environ.get("PP_RUNPP2D", os.path.join(ROOT, "build", "runPP2D"))  # PP_RUNPP2D: another build (e.g. build-det, detblas)
INPUTS = os.path.join("experiments", "pp2d", "yesweights")
FLOWS = {"uniform": "uniform_5k_4vort_centroidal.pp", "band": "band2_5k_4vort_centroidal.pp",
         "radial": "radial_5k_4vort_centroidal.pp"}
H = 1 / np.sqrt(5000)
sys.path.insert(0, HERE)
from run_gma_dt_eps import velocity_error  # noqa: E402


CAP = 5


def spacing_and_speed(flow):
    """h = 1 / sqrt(n) (the domain has area 1) and U0 = the largest initial speed of the input."""
    import re
    text = open(os.path.join(ROOT, INPUTS, FLOWS[flow])).read()
    v = np.array([[float(a), float(b)] for a, b in re.findall(r"<vel (\S+) (\S+) />", text)])
    return 1 / np.sqrt(len(v)), np.linalg.norm(v, axis=1).max()


T_END = [1.0]  # --t-end: the end time of every run
FRAME_EVERY = [0.1]  # time between the saved frames (--frame-every); the last frame gives the velocity error
CLEANUP = [False]
CFL = [None]
VIDEO = [None]  # --video: directory of the gap videos (render_gaps.py), made before the cleanup
KEEP_EVERY = 0.1  # with --cleanup: the frames kept (every 0.1 of time, for plot_gap_frames.py)  # --cfl: CFL number of runPP2D's substeps (None: the default 1); a large value disables them  # --cleanup: after its statistics are saved to stats.json, delete the frames of a run


def run(job):
    """The statistics of one run: from its stats.json if it has one, else from its outputs (running it if
    needed), then saved to stats.json; with --cleanup, its frame CSVs are deleted afterwards."""
    method, epsC, flow, dt, alpha, capped, tol, out = job
    d = _run_dir(job)
    cached = os.path.join(d, "stats.json")
    if os.path.exists(cached):
        import json
        return {k: (float("nan") if v is None and k not in ("epsC",) else v) for k, v in json.load(open(cached)).items()}
    res = _run(job)
    import json
    with open(cached, "w") as f:
        json.dump({k: (None if isinstance(v, float) and np.isnan(v) else (float(v) if isinstance(v, np.floating)
                                                                            else v)) for k, v in res.items()}, f)
    if VIDEO[0] and glob.glob(os.path.join(d, "frame_*.csv")):
        os.makedirs(VIDEO[0], exist_ok=True)
        name = os.path.relpath(d, out).replace(os.sep, "_")
        title = "%s %s dt %g%s alpha %g" % (flow, method, dt, "" if method == "pp" else " eps %.3f" % res["eps"],
                                            alpha)
        subprocess.call([sys.executable, os.path.join(HERE, "render_gaps.py"), d, "--out",
                         os.path.join(VIDEO[0], name + ".mp4"), "--title", title],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if CLEANUP[0]:
        # Keep the frames every KEEP_EVERY of time and the last one; delete the others.
        frames = sorted(glob.glob(os.path.join(d, "frame_*.csv")))
        every = max(1, int(round(KEEP_EVERY / dt)))
        for p in frames[:-1]:
            if int(os.path.basename(p)[6:10]) % every:
                os.remove(p)
    return res


def _eps(method, epsC, flow, dt):
    """eps of GM: C h / U0, or C dt for epsC = ("dt", C) (--epsdt)."""
    if method != "gm":
        return np.nan
    if isinstance(epsC, (tuple, list)):
        return epsC[1] * dt
    h, U0 = spacing_and_speed(flow)
    return epsC * h / U0


def _eps_name(epsC):
    return "Cdt%g" % epsC[1] if isinstance(epsC, (tuple, list)) else "C%g" % epsC


def _run_dir(job):
    method, epsC, flow, dt, alpha, capped, tol, out = job
    if method == "gm":
        return os.path.join(out, "dt%g" % dt, _eps_name(epsC), "F" if alpha == 0 else "Ga-alpha%g" % alpha)
    return os.path.join(out, "dt%g" % dt, "F" if alpha == 0 else "Ga-alpha%g" % alpha)


def _run(job):
    method, epsC, flow, dt, alpha, capped, tol, out = job
    h, U0 = spacing_and_speed(flow)
    eps = _eps(method, epsC, flow, dt)
    d = _run_dir(job)
    if not os.path.exists(os.path.join(d, "wall.txt")):
        os.makedirs(d, exist_ok=True)
        param = os.path.join(d, "param.txt")
        with open(param, "w") as f:
            f.write("dt: %r\ncap_tol: 1e-6\ncap_max_iters: 5\n" % dt)
            if CFL[0] is not None:
                f.write("cfl: %r\n" % CFL[0])
        cmd = [BIN, os.path.join(INPUTS, "square.line"), os.path.join(INPUTS, FLOWS[flow]), param, d,
               "--frames", str(int(round(T_END[0] / dt))), "--csv-every", str(max(1, int(round(FRAME_EVERY[0] / dt)))), "--lloydtol", "1e-6",
               "--volumetol", repr(tol), "--threads", "1"]
        if method == "gm":
            # GM (alpha = 0) or GMa, with the stiffness 1 / eps^2 of the time scale eps = C h / U0.
            cmd += ["--integrator", "gm", "--stiffness", repr(float(1.0 / (eps * eps)))]
        else:
            cmd += ["--integrator", "powerparticles", "--sigma", "1", "--fdiagram"]
        if capped:
            cmd += ["--maxiter", str(CAP), "--accept-capped"]
        if alpha > 0:
            cmd += ["--gadiagram", "--alpha", repr(float(alpha))]
        t0 = time.time()
        with open(d + ".log", "w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        with open(os.path.join(d, "wall.txt"), "w") as f:
            f.write("%.1f %d\n" % (time.time() - t0, code))
    path = os.path.join(d, "energy.csv")
    rows = list(csv.DictReader(open(path))) if os.path.exists(path) else []
    frames = sorted(glob.glob(os.path.join(d, "frame_*.csv")))
    if len(rows) < 2 or not frames:
        # Failed before the first step (e.g. Initialize), or wrote no frame: a row of NaNs.
        nan = float("nan")
        return dict(method=method, epsC=_eps_name(epsC) if method == "gm" else None, eps=eps, flow=flow, dt=dt, alpha=alpha, c=alpha * dt * U0 / h, tol=tol,
                    completed=0, rms_mean=nan, rms_max=nan, gap_mean=nan, gap_max=nan, solve_ms=nan, step_ms=nan,
                    t_end=float(rows[-1]["t"]) if rows else 0.0, at_cap=nan, mean_R=nan, max_R=nan, max_gap_h=nan,
                    max_vol=nan, iters=nan, K_end=nan, err_end=nan,
                    wall=float(open(os.path.join(d, "wall.txt")).read().split()[0]))
    col = lambda k: np.array([float(r[k]) for r in rows])
    # Row k >= 1: the diagram computed at the start of step k.
    t, R, gap, K = col("t"), col("centroidResidual")[1:], col("maxCentroidGap")[1:], col("kinetic")
    iters = col("iterations")[1:]
    substeps = col("substeps")[1:]
    tm = os.path.join(d, "timing.csv")
    T = np.loadtxt(tm, delimiter=",", skiprows=1, ndmin=2) if os.path.exists(tm) else np.full((1, 3), np.nan)
    # Per step k: the volume-weighted rms gap sqrt(R_k / sum Vbar) (sum Vbar = 1, the area) and the largest
    # gap max_i |c_i - q_i|, both in mean spacings h; then their mean and max over the steps.
    rms, big = np.sqrt(R / 1.0) / H, gap / H
    steps = int(round(T_END[0] / dt))
    return dict(method=method, epsC=_eps_name(epsC) if method == "gm" else None, eps=eps, flow=flow, dt=dt, alpha=alpha, c=alpha * dt * U0 / h, tol=tol,
                completed=int(len(t) == steps + 1 and t[-1] >= steps * dt - 1e-9), rms_mean=rms.mean(), rms_max=rms.max(), gap_mean=big.mean(),
                gap_max=big.max(), solve_ms=1e3 * T[:, 2].mean(), step_ms=1e3 * T[:, 1].mean(), t_end=t[-1], at_cap=np.mean(iters >= CAP) if capped else np.nan, mean_R=R.mean(), max_R=R.max(), max_gap_h=gap.max() / H,
                max_vol=col("maxVolumeError")[1:].max(), iters=iters.mean(), K_end=K[-1] / K[0],
                max_substeps=substeps.max(),
                err_end=velocity_error(frames[-1]), wall=float(open(os.path.join(d, "wall.txt")).read().split()[0]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dt", nargs="+", type=float, default=[0.01, 0.005, 0.0025, 0.001])
    ap.add_argument("--alpha", nargs="+", type=float, default=[0.5, 1, 2, 4, 8])
    ap.add_argument("--capped", action="store_true", help="at most %d Newton iterations per solve" % CAP)
    ap.add_argument("--flow", choices=list(FLOWS), default="uniform")
    ap.add_argument("--method", choices=["pp", "gm"], default="pp",
                    help="pp: Power Particles (F or G_alpha diagram); gm: GM (alpha = 0) or GMa over --epsC")
    ap.add_argument("--epsC", nargs="+", type=float, default=[0.125, 0.25, 0.5, 1.0],
                    help="gm: eps = C h / U0; (dt, alpha) with dt >= 2 eps / sqrt(1 + alpha) are skipped")
    ap.add_argument("--epsdt", nargs="*", type=float, default=[],
                    help="gm: also eps = C dt for these C (e.g. 1: the eps = dt of Levy's course)")
    ap.add_argument("--video", action="store_true",
                    help="a gap video per run (render_gaps.py) in <out>/videos, from the frames of --frame-every")
    ap.add_argument("--tol", type=float, default=1e-8, help="volume and centroid tolerance of the solves")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--frame-every", type=float, default=0.1,
                    help="time between the saved frames (1: the first and the last frame only)")
    ap.add_argument("--cfl", type=float, help="CFL number of the substeps (default 1; large: no substeps)")
    ap.add_argument("--cleanup", action="store_true",
                    help="delete the frames of each run once its statistics are saved to stats.json")
    ap.add_argument("--t-end", type=float, default=1.0, help="end time of the runs (default 1)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    FRAME_EVERY[0] = a.frame_every
    T_END[0] = a.t_end
    CLEANUP[0] = a.cleanup
    CFL[0] = a.cfl
    runs = os.path.join(ROOT, "experiments", "pp2d", "runs")
    name = "pp-diagram-cap%d" % CAP if a.capped else "pp-diagram"
    if a.method == "gm":
        name = "gm-diagram"
    if a.tol != 1e-8 or a.flow != "uniform" or a.method == "gm":
        name += "-tol%g-%s" % (a.tol, a.flow)
    out = os.path.abspath(a.out or os.path.join(runs, name))
    VIDEO[0] = os.path.join(out, "videos") if a.video else None
    h, U0 = spacing_and_speed(a.flow)
    if a.method == "gm":
        jobs, skipped = [], []
        for dt in a.dt:
            for C in list(a.epsC) + [("dt", c) for c in a.epsdt]:
                for x in [0.0] + a.alpha:
                    eps = _eps("gm", C, a.flow, dt)
                    (jobs if dt < 2 * eps / np.sqrt(1 + x) else skipped).append(
                        ("gm", C, a.flow, dt, x, a.capped, a.tol, out))
        print("skipped (dt >= 2 eps / sqrt(1 + alpha)): " +
              ", ".join("dt %g %s alpha %g" % (j[3], _eps_name(j[1]), j[4]) for j in skipped))
    else:
        jobs = [("pp", None, a.flow, dt, x, a.capped, a.tol, out) for dt in a.dt for x in [0.0] + a.alpha]
    jobs.sort(key=lambda j: j[3])
    with ThreadPoolExecutor(a.jobs) as pool:
        res = list(pool.map(run, jobs))
    with open(os.path.join(out, "summary.csv"), "w") as f:
        w = csv.DictWriter(f, list(res[0]))
        w.writeheader()
        w.writerows(res)
    print("%s, tolerance %g" % (a.flow, a.tol))
    print("gaps in mean spacings h = %.4f; rms gap = sqrt(R / sum Vbar), max gap = max_i |c_i - q_i|, per step, "
          "then mean / max over the steps" % H)
    print("h = %.4f, U0 = %.4f, h / (dt U0) = %s" % (h, U0, ", ".join("%.2f (dt %g)" % (h / (dt * U0), dt)
                                                                     for dt in sorted(a.dt))))
    print("| dt | eps | diagram | c | t reached | rms gap: mean | rms gap: max | max gap: mean | max gap: max "
          "| max vol err | iters/step | solve ms/step | step ms | K(T)/K(0) | vel err (T) |, T = %g" % T_END[0])
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(res, key=lambda r: (r["dt"], r["eps"] if r["method"] == "gm" else 0, r["alpha"])):
        print("| %g | %s | %s | %.2f | %.2f%s | %.4f | %.4f | %.3f | %.3f | %.1e | %.1f | %.0f | %.0f | %.4f | %.4f |" % (
            r["dt"], "-" if r["method"] == "pp" else "%.3f (%s)" % (r["eps"], r["epsC"]),
            ("F" if r["method"] == "pp" else "GM") if r["alpha"] == 0 else "G, alpha = %g" % r["alpha"], r["c"],
            r["t_end"],
            "" if r["completed"] else " (failed)", r["rms_mean"], r["rms_max"],
            r["gap_mean"], r["gap_max"], r["max_vol"], r["iters"], r["solve_ms"], r["step_ms"], r["K_end"],
            r["err_end"]))
    if not a.no_plot:
        plot(res, a, out, os.path.join(runs, "pp-diagram") if a.capped else None)


def plot(res, a, out, reference):
    """Mean and max centroid residual against dt, one line per diagram; the reference (converged) runs
    dashed. Runs that stopped before t = 1 are left out (their statistics cover a shorter time) and listed
    under the plot."""
    ink, grid = "#2b2a27", "#e4e2dc"
    blues = plt.get_cmap("Blues")
    color = lambda x: ink if x == 0 else blues(0.35 + 0.6 * a.alpha.index(x) / max(len(a.alpha) - 1, 1))
    ref = None
    if reference and os.path.exists(os.path.join(reference, "summary.csv")):
        ref = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(reference, "summary.csv")))]
    fig, ax = plt.subplots(1, 2, figsize=(8.0, 2.8))
    for j, key in enumerate(["mean_R", "max_R"]):
        for x in [0.0] + a.alpha:
            for rows, ls, lw in ([(ref, "--", 0.9)] if ref else []) + [(res, "-", 1.4)]:
                rs = sorted((r for r in rows if r["alpha"] == x and r["t_end"] >= 1 - 1e-9), key=lambda r: r["dt"])
                if not rs:
                    continue
                dts, ys = [r["dt"] for r in rs], [r[key] for r in rs]
                ax[j].loglog(dts, ys, ls=ls, lw=lw, color=color(x), marker="o", ms=2.8 if ls == "-" else 0,
                             label=("F" if x == 0 else "$G_\\alpha$, $\\alpha = %g$" % x) if ls == "-" else None)
        ax[j].set_xlabel("$\\Delta t$")
        ax[j].set_ylabel(("mean" if key == "mean_R" else "max") + " centroid residual")
        ax[j].grid(True, which="major", color=grid, lw=0.6)
        for side in ("top", "right"):
            ax[j].spines[side].set_visible(False)
    ax[1].legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5))
    title = "PP, four-vortex, n = 5000: diagram from F or $G_\\alpha$"
    if a.capped:
        title += ", at most %d Newton iterations (dashed: converged)" % CAP
    stopped = ["$\\Delta t = %g$, $\\alpha = %g$ (t = %.2f)" % (r["dt"], r["alpha"], r["t_end"]) for r in res
               if r["t_end"] < 1 - 1e-9]
    if stopped:
        title += "\nnot shown, stopped early: " + ", ".join(stopped)
    fig.suptitle(title, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, "residuals." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", os.path.join(out, "residuals.png"))


if __name__ == "__main__":
    main()
