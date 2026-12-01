#!/usr/bin/env python3
"""Figures of the GM / softened (GMa) sweep over dt, eps and alpha (run_gma_dt_eps.py, runs/gma-dt-eps,
with f_residual.csv from runPP2D --f-residual) for latex/results.tex, sec:results-flows.

  flow-gma.pdf        (a) velocity error at t = 1 against eps, every run; (b) mean F-diagram centroid
                      residual against eps, GM and alpha in {0.5, 2, 8}; (c) the F residual against t
                      for the stiff GM run, the soft GM run and the soft softened run.
  flow-gma-cells.pdf  the cells of these three runs at t = 1 in a window, filled by their normalized
                      second moment.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/plot_gma_figures.py [--runs DIR] [--out latex/figures]
"""
import argparse
import csv
import glob
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "projection"))
import analyze_frames as A  # noqa: E402

INK = "#2b2a27"
MUTED = "#8a8880"
GRID = "#e4e2dc"
GM_COLOR = INK
BLUES = {0.5: "#a9cbf1", 2.0: "#5c9be3", 8.0: "#1d5fae"}  # ours, light to dark with alpha
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})

# The three runs of panel (c) and of the cell figure: (dt, C, alpha, label).
TRIO = [(0.01, 1, 0.0, "GM, $\\varepsilon = \\Delta t$"),
        (0.01, 10, 0.0, "GM, $\\varepsilon = 10\\,\\Delta t$"),
        (0.01, 10, 8.0, "ours, $\\varepsilon = 10\\,\\Delta t$, $\\alpha = 8$")]


def run_dir(runs, dt, C, alpha):
    return os.path.join(runs, "dt%g" % dt, "C%g" % C, "gm" if alpha == 0 else "gma-alpha%g" % alpha)


def load(runs):
    out = []
    for row in csv.DictReader(open(os.path.join(runs, "summary.csv"))):
        dt, C, alpha = float(row["dt"]), float(row["C"]), float(row["alpha"])
        d = run_dir(runs, dt, C, alpha)
        f = np.loadtxt(os.path.join(d, "f_residual.csv"), delimiter=",", skiprows=1, ndmin=2)
        e = np.loadtxt(os.path.join(d, "velocity_error.csv"), delimiter=",", skiprows=1, ndmin=2)
        out.append(dict(dt=dt, C=C, alpha=alpha, eps=C * dt, completed=row["completed"] == "1",
                        t=f[:, 0] * dt, RF=f[:, 1], err=e[-1, 1]))
    return out


def style(ax):
    ax.grid(True, which="major", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_curves(R, path):
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2))
    gm = [r for r in R if r["alpha"] == 0]
    # (a) every run: GM and all alpha collapse on one curve of eps.
    for r in R:
        if r["alpha"] == 0:
            continue
        ax[0].plot(r["eps"], r["err"], "o", ms=3.2, color=BLUES.get(r["alpha"], "#cfe0f5"), mec="white", mew=0.4,
                   zorder=2)
    for r in gm:
        ax[0].plot(r["eps"], r["err"], "o", ms=3.2, mfc="none", mec=GM_COLOR, mew=0.8, zorder=3)
    ax[0].set_xscale("log")
    ax[0].set_ylabel("velocity error at $t = 1$")
    ax[0].set_xlabel("$\\varepsilon$")
    # (b) mean F residual against eps: GM and three alphas (means of the runs at equal eps).
    for alpha, color in [(0.0, GM_COLOR)] + list(BLUES.items()):
        rs = [r for r in R if r["alpha"] == alpha and r["completed"]]
        eps = sorted(set(round(r["eps"], 12) for r in rs))
        y = [np.mean([r["RF"][1:].mean() for r in rs if round(r["eps"], 12) == e]) for e in eps]
        ax[1].plot(eps, y, "-o", color=color, lw=1.3 if alpha else 1.0, ms=2.6, mec="white", mew=0.3,
                   zorder=3 if alpha == 0 else 2)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("$\\varepsilon$")
    ax[1].set_ylabel("mean centroid residual")
    # (c) F residual against t for the trio.
    for (dt, C, alpha, label), ls in zip(TRIO, [(0, (1, 1.2)), "-", "-"]):
        r = next(r for r in R if r["dt"] == dt and r["C"] == C and r["alpha"] == alpha)
        color = GM_COLOR if alpha == 0 else BLUES[8.0]
        ax[2].plot(r["t"][1:], r["RF"][1:], ls=ls, color=color, lw=1.2)
    ax[2].set_yscale("log")
    ax[2].set_xlabel("$t$")
    ax[2].set_ylabel("centroid residual")
    for x, tag in zip(ax, "abc"):
        style(x)
        x.text(-0.02, 1.03, "(%s)" % tag, transform=x.transAxes, ha="right", va="bottom", fontsize=8, color=INK)
    handles = [Line2D([], [], color=GM_COLOR, marker="o", mfc="none", lw=1.0, ms=3.2, label="GM [2018]")]
    handles += [Line2D([], [], color=c, marker="o", mec="white", lw=1.3, ms=3.2, label="ours, $\\alpha = %g$" % a)
                for a, c in BLUES.items()]
    ax[2].legend(handles=[Line2D([], [], color=GM_COLOR, ls=(0, (1, 1.2)), lw=1.2, label=TRIO[0][3]),
                          Line2D([], [], color=GM_COLOR, lw=1.2, label=TRIO[1][3]),
                          Line2D([], [], color=BLUES[8.0], lw=1.2, label=TRIO[2][3])],
                 frameon=False, fontsize=6.5, loc="lower right", handlelength=1.6, handletextpad=0.4)
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.88))
    fig.legend(handles=handles, frameon=False, fontsize=7, loc="upper center", ncol=4, handlelength=1.6,
               columnspacing=1.0, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def plot_cells(runs, path, window=(0.0, 0.2, 0.15, 0.35)):
    x0, x1, y0, y1 = window
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.55))
    cmap = plt.get_cmap("Blues")
    vmin, vmax = 0.160, 0.20
    for a, (dt, C, alpha, label) in zip(ax, TRIO):
        d = run_dir(runs, dt, C, alpha)
        frame = sorted(glob.glob(os.path.join(d, "frame_*.csv")))[-1]
        rows = np.loadtxt(frame, delimiter=",", skiprows=1)
        q, u, w = rows[:, 0:2], rows[:, 4:6], rows[:, 6]
        p, lam = q + u, w + (u * u).sum(1)
        near = (q[:, 0] > x0 - 0.05) & (q[:, 0] < x1 + 0.05) & (q[:, 1] > y0 - 0.05) & (q[:, 1] < y1 + 0.05)
        cells = A.R.power_cells(p, lam)
        G = A.nsm(p, lam)
        polys = [cells[i] for i in np.flatnonzero(near)]
        cols = [cmap(0.05 + (min(G[i], vmax) - vmin) / (vmax - vmin) * 0.8) for i in np.flatnonzero(near)]
        a.add_collection(PolyCollection(polys, facecolors=cols, edgecolors="white", linewidths=0.5))
        a.plot(q[near, 0], q[near, 1], ".", color=INK, ms=1.6)
        a.set_xlim(x0, x1)
        a.set_ylim(y0, y1)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(label, fontsize=7.5, color=INK)
        a.text(0.02, 0.02, "largest NSM %.3f" % G.max(), transform=a.transAxes, fontsize=6.5, color=INK,
               bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0))
    fig.tight_layout(w_pad=0.6, rect=(0, 0.1, 1, 1))
    cax = fig.add_axes([0.35, 0.07, 0.3, 0.03])
    sm = plt.cm.ScalarMappable(cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", [cmap(0.05), cmap(0.85)]), norm=plt.Normalize(vmin, vmax))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("normalized second moment (hexagon 0.160)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.splitext(path)[0] + ".png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.path.join(ROOT, "experiments", "pp2d", "runs", "gma-dt-eps"))
    ap.add_argument("--out", default=os.path.join(ROOT, "latex", "figures"))
    a = ap.parse_args()
    R = load(a.runs)
    plot_curves(R, os.path.join(a.out, "flow-gma.pdf"))
    plot_cells(a.runs, os.path.join(a.out, "flow-gma-cells.pdf"))
    for dt, C, alpha, label in TRIO:
        r = next(r for r in R if r["dt"] == dt and r["C"] == C and r["alpha"] == alpha)
        print("%-40s mean R_F %.2e  max R_F %.2e  velocity error %.3f" % (label, r["RF"][1:].mean(), r["RF"][1:].max(),
                                                                          r["err"]))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
