#!/usr/bin/env python3
"""Figure of the kinetic energy K(t) / K(0) of long Power Particles runs (runPP2D energy.csv), one panel per
time step, one curve per alpha (alpha = 0: the diagram of F), on a common vertical axis. The curves of the
same c = alpha dt U0 / h share a colour across the panels.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/plot_long_energy.py --out latex/figures/flow-ppa-long-energy.pdf \\
      --panel 0.01 --run DIR:ALPHA ... --panel 0.02 --run DIR:ALPHA ... [--t-max 20]
"""
import argparse
import csv
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, GRID = "#2b2a27", "#e4e2dc"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
H_OVER_U0 = 0.1414  # h / U0 of the four-vortex inputs


def load(d, t_max):
    rows = list(csv.DictReader(open(os.path.join(d, "energy.csv"))))
    t = np.array([float(r["t"]) for r in rows])
    K = np.array([float(r["kinetic"]) for r in rows])
    m = t <= t_max + 1e-9
    return t[m], K[m] / K[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--t-max", type=float, default=20.0)
    ap.add_argument("--panel", action="append", type=float, required=True, help="time step of the next runs")
    ap.add_argument("--run", action="append", required=True, help="DIR:ALPHA, after the --panel it belongs to")
    a, rest = ap.parse_known_args()
    # Group the runs by panel, in the order of the command line.
    panels, order = [], []
    import sys
    argv = sys.argv[1:]
    for i, v in enumerate(argv):
        if v == "--panel":
            panels.append((float(argv[i + 1]), []))
        elif v == "--run":
            d, alpha = argv[i + 1].rsplit(":", 1)
            panels[-1][1].append((d, float(alpha)))
    cs = sorted({round(x * dt / H_OVER_U0, 2) for dt, runs in panels for _, x in runs if x > 0})
    blues = plt.get_cmap("Blues")
    color = lambda c: INK if c == 0 else blues(0.35 + 0.6 * cs.index(c) / max(len(cs) - 1, 1))
    fig, axs = plt.subplots(1, len(panels), figsize=(7.0, 2.4), sharey=True)
    for ax, (dt, runs) in zip(np.atleast_1d(axs), panels):
        for d, x in runs:
            c = round(x * dt / H_OVER_U0, 2) if x > 0 else 0
            t, K = load(d, a.t_max)
            label = "PP$_0$" if x == 0 else "$\\alpha = %g$ ($c = %.2f$)" % (x, c)
            ax.plot(t, K, color=color(c), lw=1.4 if x else 1.2, label=label, zorder=3 if x == 0 else 2)
        ax.set_title("$\\Delta t = %g$" % dt, fontsize=8, color=INK)
        ax.set_xlabel("$t$")
        ax.set_xlim(0, a.t_max)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=6.5, loc="lower left", handlelength=1.6)
    np.atleast_1d(axs)[0].set_ylabel("$K(t) / K(0)$")
    fig.tight_layout(w_pad=1.5)
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", a.out)
    for dt, runs in panels:
        for d, x in runs:
            t, K = load(d, a.t_max)
            print("dt %g alpha %4g: K(%g)/K0 = %.4f, K(10)/K0 = %.4f" % (dt, x, t[-1], K[-1], K[np.argmin(abs(t - 10))]))


if __name__ == "__main__":
    main()
