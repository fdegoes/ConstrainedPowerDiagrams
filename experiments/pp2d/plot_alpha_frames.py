#!/usr/bin/env python3
"""Figure of one frame of long Power Particles runs across alpha (runPP2D --frames 2000 --csv-every 10,
uniform layout, dt = 0.01): the whole domain of each run, cells coloured by their centroid gap |c - q| / h
on the same linear scale up to --gap-ref, with the cell edges on top (as render_cells.py), and the rms
and largest gap of the frame under each panel.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/plot_alpha_frames.py --out latex/figures/flow-ppa-long-alpha.pdf \\
      --run DIR:LABEL [--run DIR:LABEL ...] [--t 20] [--frame-dt 0.1] [--gap-ref 0.02]
With --row LABEL before each group of --run, one row of panels per group (e.g. per layout and time step),
labelled on the left, with one colour bar for all.
"""
import argparse
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_gaps as G  # noqa: E402

EDGE, INK = "#a0161b", "#2b2a27"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--row", action="append", help="label of the next row (layout, time step); its runs follow")
    ap.add_argument("--run", action="append", required=True, help="DIR:LABEL, one per panel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--t", type=float, default=20.0, help="time of the frame")
    ap.add_argument("--frame-dt", type=float, default=0.1, help="time between the saved frames")
    ap.add_argument("--gap-ref", type=float, default=0.02, help="gap / h at the darkest colour")
    a = ap.parse_args()
    # Group the runs by row, in the order of the command line (one unlabelled row without --row).
    rows, argv = [], sys.argv[1:]
    for i, v in enumerate(argv):
        if v == "--row":
            rows.append((argv[i + 1], []))
        elif v == "--run":
            if not rows:
                rows.append((None, []))
            rows[-1][1].append(argv[i + 1])
    k = int(round(a.t / a.frame_dt)) - 1  # frames_of() skips frame 0
    n = max(len(r) for _, r in rows)
    left = 0.035 if rows[0][0] else 0.005
    side = (1 - left - 0.005 - 0.04 * (n - 1) / n) / n * 7.0  # panel side, inches
    top, gap, below, bar = 0.2, 0.32, 0.2, 0.62  # title, rms text, between rows and colour bar, inches
    height = top + len(rows) * (side + gap) + (len(rows) - 1) * below + bar
    fig = plt.figure(figsize=(7.0, height))
    for j, (row, runs) in enumerate(rows):
        y = height - top - side - j * (side + gap + below)
        for c, r in enumerate(runs):
            d, label = r.split(":", 1)
            ax = fig.add_axes([left + c * (side / 7.0 + 0.04 / n), y / height, side / 7.0, side / height])
            fr = G.load(G.frames_of(d)[k], G.run_alpha(d))
            g = np.linalg.norm(fr["c"] - fr["q"], axis=1) * np.sqrt(len(fr["q"]))
            faces = G.CMAP(np.clip(g / a.gap_ref, 0.0, 1.0))
            ax.add_collection(PolyCollection(G.R.power_cells(fr["p"], fr["lam"]), facecolors=faces, edgecolors=EDGE,
                                             linewidths=0.08))
            ax.add_patch(plt.Rectangle((-0.5, -0.5), 1, 1, fill=False, ec=EDGE, lw=0.5))
            ax.set_xlim(-0.501, 0.501)
            ax.set_ylim(-0.501, 0.501)
            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(label, fontsize=8, color=INK, pad=2)
            ax.text(0.5, -0.03, "rms %.4f$h$\nlargest %.3f$h$" % (np.sqrt(np.mean(g ** 2)), g.max()),
                    transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color=INK, linespacing=1.2)
            if c == 0 and row:
                ax.text(-0.04, 0.5, row, transform=ax.transAxes, ha="right", va="center", rotation=90, fontsize=7,
                        color=INK)
    cax = fig.add_axes([0.3, 0.34 / height, 0.4, 0.08 / height])
    sm = plt.cm.ScalarMappable(cmap=G.CMAP, norm=matplotlib.colors.Normalize(0, a.gap_ref))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="max")
    cb.set_label("centroid gap / $h$", fontsize=7, labelpad=1)
    cb.set_ticks(np.linspace(0, a.gap_ref, 5))
    cb.ax.tick_params(labelsize=6)
    fig.savefig(a.out, dpi=300)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=200)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
