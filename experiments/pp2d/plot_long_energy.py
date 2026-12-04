#!/usr/bin/env python3
"""Figure of the kinetic energy K(t) / K(0) of long Power Particles runs (runPP2D energy.csv), one panel per
time step, one curve per alpha (alpha = 0: the diagram of F), on a common vertical axis. The curves of the
same c = alpha dt U0 / h share a colour across the panels; a dashed line marks K(t) = K(0), the energy of the
exact steady flow.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/plot_long_energy.py --out latex/figures/flow-ppa-long-energy.pdf \\
      --panel 0.01 --run DIR:ALPHA ... --panel 0.02 --run DIR:ALPHA ... [--t-max 20]
With --row LABEL before each group of --panel, one row of panels per group (e.g. per layout), labelled on the
left; every row has the same time steps, in the same order.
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
    ap.add_argument("--steps", action="store_true", help="the step number t / dt on the horizontal axis, not t")
    ap.add_argument("--row", action="append", help="label of the next row (e.g. the layout); its panels follow")
    ap.add_argument("--panel", action="append", type=float, required=True, help="time step of the next runs")
    ap.add_argument("--run", action="append", required=True, help="DIR:ALPHA, after the --panel it belongs to")
    a, rest = ap.parse_known_args()
    # Group the runs by panel, in the order of the command line.
    panels, rows = [], []
    import sys
    argv = sys.argv[1:]
    for i, v in enumerate(argv):
        if v == "--row":
            rows.append(argv[i + 1])
        elif v == "--panel":
            panels.append((float(argv[i + 1]), []))
        elif v == "--run":
            d, alpha = argv[i + 1].rsplit(":", 1)
            panels[-1][1].append((d, float(alpha)))
    cs = sorted({round(x * dt / H_OVER_U0, 2) for dt, runs in panels for _, x in runs if x > 0})
    blues = plt.get_cmap("Blues")
    color = lambda c: INK if c == 0 else blues(0.35 + 0.6 * cs.index(c) / max(len(cs) - 1, 1))
    nr = max(len(rows), 1)
    nc = len(panels) // nr
    fig, axs = plt.subplots(nr, nc, figsize=(7.0, 2.4 + 2.0 * (nr - 1)), sharey=True, sharex=not a.steps,
                            squeeze=False)
    for j, (ax, (dt, runs)) in enumerate(zip(axs.flat, panels)):
        for d, x in runs:
            c = round(x * dt / H_OVER_U0, 2) if x > 0 else 0
            t, K = load(d, a.t_max)
            if a.steps:
                t = t / dt
            label = "PP$_0$" if x == 0 else "$\\alpha = %g$ ($c = %.2f$)" % (x, c)
            ax.plot(t, K, color=color(c), lw=1.4 if x else 1.2, label=label, zorder=3 if x == 0 else 2)
        ax.set_title(("%s, " % rows[j // nc] if rows else "") + "$\\Delta t = %g$" % dt, fontsize=8, color=INK)
        # The energy of the exact steady flow: K(t) = K(0).
        ax.axhline(1.0, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=1)
        if j // nc == nr - 1:
            ax.set_xlabel("step" if a.steps else "$t$")
        ax.set_xlim(0, a.t_max / dt if a.steps else a.t_max)
        ax.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        if j < nc:  # the rows share the alphas of each column
            ax.legend(frameon=False, fontsize=6.5, loc="lower left", handlelength=1.6)
    for ax in axs[:, 0]:
        ax.set_ylabel("$K(t) / K(0)$")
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
