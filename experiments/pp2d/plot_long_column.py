#!/usr/bin/env python3
"""Column-width figures of long Power Particles runs (runPP2D energy.csv), PP_0 (the diagram of F) against
PP_alpha on the three layouts, against the step number:
  <out>-energy.pdf  K(t) / K(0), with a dashed line at the energy of the exact steady flow, K = K(0);
  <out>-gaps.pdf    the rms gap sqrt(R / sum Vbar) and the largest gap max_i |c_i - q_i| of the diagram of each
                    step, in mean spacings h (two panels; the largest gap is noisy from step to
                    step, so it is drawn as a moving mean over --smooth steps).
Colour: the layout; line style: the diagram (PP_0 dashed, PP_alpha solid).

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/plot_long_column.py --out latex/figures/flow-ppa-long \\
      --alpha 8 --run uniform:DIR0:DIRA --run band:DIR0:DIRA --run radial:DIR0:DIRA [--t-max 20] [--smooth 50]
"""
import argparse
import csv
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, MUTED, GRID = "#2b2a27", "#6b6a63", "#e4e2dc"
LAYOUT_COLOUR = ["#2a78d6", "#eb6834", "#1baf7a"]  # categorical slots 1-3, in the order of --run
WIDTH = 3.33  # column width, inches
H = 1 / np.sqrt(5000)  # mean spacing of the four-vortex inputs (area 1, n = 5000)
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
                     "legend.fontsize": 6})


def load(d, t_max):
    """Per step k >= 1 (the diagram of step k): t, K(t) / K(0), rms gap and largest gap in h."""
    rows = list(csv.DictReader(open(os.path.join(d, "energy.csv"))))
    col = lambda k: np.array([float(r[k]) for r in rows])
    t, K = col("t"), col("kinetic")
    m = t <= t_max + 1e-9
    t, K = t[m], K[m] / K[0]
    R, gap = col("centroidResidual")[m], col("maxCentroidGap")[m]
    return t, K, np.sqrt(R[1:]) / H, gap[1:] / H


def style(ax):
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def legend(ax, layouts, alpha, loc, ncol=2, **kw):
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=c, lw=1.2) for c in LAYOUT_COLOUR[:len(layouts)]]
    h += [Line2D([], [], color=MUTED, lw=1.0, ls="--"), Line2D([], [], color=MUTED, lw=1.2)]
    ax.legend(h, list(layouts) + ["PP$_0$", "PP$_{%g}$" % alpha], frameon=False, loc=loc, ncol=ncol,
              handlelength=1.8, columnspacing=1.0, **kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="prefix of the two PDFs (and PNGs)")
    ap.add_argument("--run", action="append", required=True, help="LAYOUT:DIR_OF_PP0:DIR_OF_PPALPHA")
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--t-max", type=float, default=20.0)
    ap.add_argument("--smooth", type=int, default=50, help="moving mean of the largest gap, in steps")
    a = ap.parse_args()
    runs = [r.split(":") for r in a.run]
    data = {(L, x): load(d, a.t_max) for L, d0, da in runs for x, d in ((0, d0), (1, da))}
    steps = int(round(a.t_max / a.dt))

    fig, ax = plt.subplots(figsize=(WIDTH, 1.9))
    ax.axhline(1.0, color=INK, lw=0.6, ls=(0, (4, 3)), zorder=1)
    for c, (L, _, _) in zip(LAYOUT_COLOUR, runs):
        for x in (0, 1):
            t, K = data[(L, x)][:2]
            ax.plot(t / a.dt, K, color=c, lw=1.2 if x else 1.0, ls="-" if x else "--")
    ax.set_xlim(0, steps)
    ax.set_xlabel("step")
    ax.set_ylabel("$K(t) / K(0)$")
    style(ax)
    legend(ax, [L for L, _, _ in runs], a.alpha, "lower left")
    fig.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        fig.savefig("%s-energy.%s" % (a.out, ext), dpi=300 if ext == "png" else None)
    print("wrote %s-energy.pdf" % a.out)

    fig, axs = plt.subplots(2, 1, figsize=(WIDTH, 3.0), sharex=True)
    kernel = np.ones(a.smooth) / a.smooth
    for c, (L, _, _) in zip(LAYOUT_COLOUR, runs):
        for x in (0, 1):
            t, _, rms, big = data[(L, x)]
            k = np.arange(1, len(rms) + 1)
            kw = dict(color=c, lw=1.0 if x else 0.9, ls="-" if x else "--")
            axs[0].plot(k, rms, **kw)
            s = np.convolve(big, kernel, mode="valid")
            axs[1].plot(k[a.smooth - 1:], s, **kw)
    axs[0].set_ylabel("rms gap / $h$")
    axs[1].set_ylabel("largest gap / $h$")
    axs[1].set_xlabel("step")
    for ax in axs:
        ax.set_ylim(bottom=0)
        ax.set_xlim(0, steps)
        style(ax)
    fig.tight_layout(pad=0.2, h_pad=0.4, rect=(0, 0, 1, 0.94))
    legend(fig, [L for L, _, _ in runs], a.alpha, "upper center", ncol=5, bbox_to_anchor=(0.5, 1.0))
    for ext in ("pdf", "png"):
        fig.savefig("%s-gaps.%s" % (a.out, ext), dpi=300 if ext == "png" else None)
    print("wrote %s-gaps.pdf" % a.out)
    for L, _, _ in runs:
        for x in (0, 1):
            t, K, rms, big = data[(L, x)]
            print("%-8s alpha %4g: rms gap mean %.4f max %.4f, largest gap mean %.3f max %.3f, K(%g)/K0 %.4f" % (
                L, a.alpha if x else 0, rms.mean(), rms.max(), big.mean(), big.max(), t[-1], K[-1]))


if __name__ == "__main__":
    main()
