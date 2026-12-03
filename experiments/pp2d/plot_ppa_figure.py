#!/usr/bin/env python3
"""Figure of Power Particles with the diagram of F or G_alpha (run_pp_diagram.py --tol 1e-4, runs
pp-diagram-tol0.0001-<flow>) for latex/flow.tex, sec:flow-pp-softened: (a) the rms gap and (b) the largest
gap, averaged over the steps, against dt, one line per alpha (alpha = 0: F); (c) the rms gap against
c = alpha dt U0 / h, one line per dt. Prints the table of the paper (dt = 0.01, three inputs).

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/plot_ppa_figure.py [--flow uniform] [--out latex/figures]
"""
import argparse
import csv
import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
RUNS = os.path.join(ROOT, "experiments", "pp2d", "runs", "pp-diagram-tol0.0001-%s")
INK, GRID = "#2b2a27", "#e4e2dc"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
ALPHAS = [1, 2, 4, 8, 16, 32]
DTS = [0.005, 0.01, 0.02, 0.03]


def load(flow):
    rows = [{k: (v if k in ("flow", "method", "epsC") else float(v)) for k, v in r.items()}
            for r in csv.DictReader(open(os.path.join(RUNS % flow, "summary.csv")))]
    return [r for r in rows if r["completed"] == 1]


def style(ax):
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flow", default="uniform")
    ap.add_argument("--out", default=os.path.join(ROOT, "latex", "figures"))
    a = ap.parse_args()
    R = load(a.flow)
    blues = plt.get_cmap("Blues")
    acolor = lambda x: INK if x == 0 else blues(0.3 + 0.65 * ALPHAS.index(x) / (len(ALPHAS) - 1))
    greens = plt.get_cmap("Greens")
    dcolor = lambda dt: greens(0.4 + 0.55 * DTS.index(dt) / (len(DTS) - 1))
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.3))
    for j, key in enumerate(["rms_mean", "gap_mean"]):
        for x in [0] + ALPHAS:
            rs = sorted((r for r in R if r["alpha"] == x), key=lambda r: r["dt"])
            ax[j].loglog([r["dt"] for r in rs], [r[key] for r in rs], "-o", color=acolor(x), lw=1.3 if x else 1.1,
                         ms=2.6, mec="white", mew=0.3, zorder=3 if x == 0 else 2)
        ax[j].set_xlabel("$\\Delta t$")
        ax[j].set_ylabel(("rms" if key == "rms_mean" else "largest") + " gap / $h$")
        ax[j].set_xticks(DTS)
        ax[j].set_xticklabels(["%g" % dt for dt in DTS])
        ax[j].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for dt in DTS:
        rs = sorted((r for r in R if r["dt"] == dt and r["alpha"] > 0), key=lambda r: r["c"])
        ax[2].loglog([r["c"] for r in rs], [r["rms_mean"] for r in rs], "-o", color=dcolor(dt), lw=1.2, ms=2.6,
                     mec="white", mew=0.3)
    ax[2].axvline(1.0, color="#8a8880", lw=0.8, ls=(0, (1, 1.5)))
    ax[2].set_xlabel("$c = \\alpha\\,\\Delta t\\,U_0 / h$")
    ax[2].set_ylabel("rms gap / $h$")
    for x, tag in zip(ax, "abc"):
        style(x)
        x.text(-0.02, 1.03, "(%s)" % tag, transform=x.transAxes, ha="right", va="bottom", fontsize=8, color=INK)
    h1 = [Line2D([], [], color=acolor(0), marker="o", lw=1.1, ms=3, label="$\\dualenergy$ (PP)".replace(
        "\\dualenergy", "\\mathcal{F}"))] + [Line2D([], [], color=acolor(x), marker="o", lw=1.3, ms=3,
                                                     label="$\\alpha = %g$" % x) for x in ALPHAS]

    h2 = [Line2D([], [], color=dcolor(dt), marker="o", lw=1.2, ms=3, label="$\\Delta t = %g$" % dt) for dt in DTS]
    fig.tight_layout(w_pad=1.0, rect=(0, 0, 1, 0.86))
    fig.legend(handles=h1 + h2, frameon=False, fontsize=6.5, loc="upper center", ncol=11, handlelength=1.4,
               columnspacing=0.8, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
    path = os.path.join(a.out, "flow-ppa.pdf")
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", path)
    print("table (dt = 0.01): input, alpha, c, rms mean, largest max, iterations, solve ms")
    for flow in ("uniform", "band", "radial"):
        for r in sorted((r for r in load(flow) if r["dt"] == 0.01 and r["alpha"] in (0, 16, 32)),
                        key=lambda r: r["alpha"]):
            print("%-8s %4g %5.2f %.4f %.3f %.1f %.0f" % (flow, r["alpha"], r["c"], r["rms_mean"], r["gap_max"],
                                                       r["iters"], r["solve_ms"]))


if __name__ == "__main__":
    main()
