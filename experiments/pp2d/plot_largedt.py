#!/usr/bin/env python3
"""PP0 against PPa at large time steps on the four-vortex (Taylor-Green) flow, from the runs of
run_pp_diagram.py --dt 0.03 0.05 0.1 0.2 0.3 --alpha 0.707 1.415 2.83 4.716 --t-end 5 --cfl 1e9
(runs/pp-largedt-uniform):

  largedt-frames.png  particles at t = T (--t), coloured by |v_i - v(q_i)| / U0, the velocity error against the
                      steady four-vortex field, for PP0 and PPa at each time step of --dt (PPa: the largest
                      alpha that reaches T). Not the centroid gap: the frames store the sites after the
                      advection, so |c_i - q_i| there includes the displacement dt v_i of the step.
  largedt-curves.png  rms gap and K(t)/K(0) against t for every run of --dt

  external/bourne/.venv/bin/python experiments/pp2d/plot_largedt.py [--dir runs/pp-largedt-uniform] [--t 2] [--dt 0.1 0.2 0.3]
"""
import argparse
import csv
import glob
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
H = 1 / np.sqrt(5000)
import sys  # noqa: E402
sys.path.insert(0, HERE)
from run_gma_dt_eps import field, velocity_error  # noqa: E402


def frame_at(run, t, dt):
    """The frame CSV of run at time t (None if the run did not reach it)."""
    p = os.path.join(run, "frame_%04d.csv" % int(round(t / dt)))
    return p if os.path.exists(p) else None


def load(p, U0=0.1):
    a = np.genfromtxt(p, delimiter=",", names=True)
    q = np.c_[a["x"], a["y"]]
    err = np.linalg.norm(np.c_[a["vx"], a["vy"]] - field(q), axis=1) / U0
    return a["x"], a["y"], err


def energy(run):
    rows = list(csv.DictReader(open(os.path.join(run, "energy.csv"))))
    t = np.array([float(r["t"]) for r in rows])
    K = np.array([float(r["kinetic"]) for r in rows])
    rms = np.sqrt(np.array([float(r["centroidResidual"]) for r in rows])) / H
    return t[1:], K[1:] / K[0], rms[1:]


def alpha_of(run):
    b = os.path.basename(run.rstrip("/"))
    return 0.0 if b == "F" else float(b.split("alpha")[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "runs", "pp-largedt-uniform"))
    ap.add_argument("--t", type=float, default=2.0)
    ap.add_argument("--dt", nargs="+", type=float, default=[0.1, 0.2, 0.3])
    a = ap.parse_args()
    U0 = 0.1

    fig, axes = plt.subplots(len(a.dt), 2, figsize=(7, 3.4 * len(a.dt)), squeeze=False)
    for row, dt in zip(axes, a.dt):
        runs = sorted(glob.glob(os.path.join(a.dir, "dt%g" % dt, "*/")), key=alpha_of)
        ga = [r for r in runs if alpha_of(r) > 0 and frame_at(r, a.t, dt)]
        pick = [runs[0]] + ([ga[-1]] if ga else [])
        for ax, run in zip(row, pick):
            x, y, err = load(frame_at(run, a.t, dt))
            sc = ax.scatter(x, y, c=err, s=2, cmap="magma_r", vmin=0, vmax=0.3, linewidths=0)
            al = alpha_of(run)
            name = "PP0" if al == 0 else "PPa, alpha %g (c = %.2f)" % (al, al * dt * U0 / H)
            ax.set_title("dt %g (CFL %.2f): %s\nrelative rms velocity error %.3f" % (dt, U0 * dt / H, name,
                         velocity_error(frame_at(run, a.t, dt))), fontsize=8)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for ax in row[len(pick):]:
            ax.axis("off")
    fig.colorbar(sc, ax=axes, shrink=0.5, label="|v - v_steady| / U0")
    fig.suptitle("four-vortex (Taylor-Green) flow, n = 5000, t = %g" % a.t, fontsize=10)
    fig.savefig(os.path.join(a.dir, "largedt-frames.png"), dpi=130)

    fig, axes = plt.subplots(2, len(a.dt), figsize=(4 * len(a.dt), 5.5), squeeze=False, sharex=True)
    for j, dt in enumerate(a.dt):
        for run in sorted(glob.glob(os.path.join(a.dir, "dt%g" % dt, "*/")), key=alpha_of):
            t, K, rms = energy(run)
            al = alpha_of(run)
            lab = "PP0" if al == 0 else "c = %.2f" % (al * dt * U0 / H)
            kw = dict(lw=2, color="k") if al == 0 else dict(lw=1)
            axes[0, j].plot(t, rms, label=lab, **kw)
            axes[1, j].plot(t, K, label=lab, **kw)
        axes[0, j].set_title("dt %g (CFL %.2f)" % (dt, U0 * dt / H), fontsize=9)
        axes[0, j].set_ylabel("rms gap / h"); axes[1, j].set_ylabel("K(t) / K(0)"); axes[1, j].set_xlabel("t")
        axes[0, j].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.dir, "largedt-curves.png"), dpi=130)
    print("wrote", os.path.join(a.dir, "largedt-frames.png"), "and largedt-curves.png")


if __name__ == "__main__":
    main()
