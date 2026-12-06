#!/usr/bin/env python3
"""Centroid gaps over time of PP (sigma = 1, the diagram of F) and PPa (alpha = 8) in a 3D run directory of
run_pp3d.py, from the energy.csv of each run: the mean and the largest gap |c_i - q_i| of the diagram of each
frame, in h = (sum Vbar / n)^(1/3), on a log scale (two panels, one per measure; the ratio PP / PPa is printed).

  python3 experiments/pp3d/plot_gap_time.py experiments/pp3d/runs/<...>/full/corridor [--out FILE]
writes FILE.pdf and FILE.png (default <dir>/gap_vs_time).
"""
import argparse
import csv
import os

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import stats_pp3d  # noqa: E402  (scene_of: h of the input)

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
INK, GRID, BLUE = "#2b2a27", "#e4e2dc", "#2a78d6"  # as experiments/pp2d/plot_splash_ppa.py
RUNS = (("pp", "PP", INK), ("ppa8", "PPa, $\\alpha = 8$", BLUE))


def read(d):
    rows = list(csv.DictReader(open(os.path.join(d, "energy.csv"))))[1:]  # frame 0: the input, no diagram
    col = lambda k: np.array([float(r[k]) for r in rows])
    return col("t"), col("meanCentroidGap"), col("maxCentroidGap")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    h = stats_pp3d.scene_of(os.path.join(a.dir, "pp"))["h"]
    data = {r: read(os.path.join(a.dir, r)) for r, _, _ in RUNS}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.2), sharex=True)
    for ax, k, title in zip(axes, (1, 2), ("mean gap", "largest gap")):
        for r, label, color in RUNS:
            t, g = data[r][0], data[r][k] / h
            ax.plot(t, g, color=color, lw=1.0 if r == "pp" else 1.2, label=label)
            if k == 1:  # direct labels in the calm left panel: PP above its curve, PPa below its curve, at t = 4
                j = np.searchsorted(t, 4.0)
                ax.annotate(label, (t[j], g[j]), xytext=(0, 6 if r == "pp" else -6), textcoords="offset points",
                            ha="center", va="bottom" if r == "pp" else "top", fontsize=7, color=INK)
        ax.set_yscale("log")
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("$t$")
        ax.set_xlim(0, data["pp"][0][-1])
        ax.grid(True, which="major", color=GRID, lw=0.6)
        ax.tick_params(colors=INK)
        for s in ax.spines.values():
            s.set_color(GRID)
    axes[0].set_ylabel("gap / $h$")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7, ncol=2, loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = a.out or os.path.join(a.dir, "gap_vs_time")
    for ext in (".pdf", ".png"):
        fig.savefig(out + ext, dpi=200)
    n = min(len(data["pp"][0]), len(data["ppa8"][0]))
    for k, name in ((1, "mean"), (2, "largest")):
        ratio = data["pp"][k][:n] / data["ppa8"][k][:n]
        print("%s gap PP / PPa: median %.2f, range %.2f-%.2f" % (name, np.median(ratio), ratio.min(), ratio.max()))
    print("wrote %s.pdf, %s.png" % (out, out))


if __name__ == "__main__":
    main()
