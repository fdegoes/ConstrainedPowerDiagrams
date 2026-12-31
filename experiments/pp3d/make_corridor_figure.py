#!/usr/bin/env python3
"""Figure of the 3D corridor at one frame, one row per run (alpha = 0, the diagram of F, above alpha = 8): (left)
the render coloured by speed (render_karma.py, RenderMan); (right) the 3D power cells cut by the plane z = z0 in a
window, coloured by the gap |c_i - q_i| / h of their 3D cell on a log scale (plot_cell_slice.py).

  python3 experiments/pp3d/make_corridor_figure.py --render PNG_PP PNG_PPA --csv CSV_PP CSV_PPA [--crop x0,y0,x1,y1]
      [--z0 25] [--window 33,0,45,2.9] [--gap-range 1e-3,3e-2] [--h 0.25] --out FILE
writes FILE.pdf and FILE.png.
"""
import argparse

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

import plot_cell_slice as S  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
# The fonts of the paper (acmart: Linux Libertine, newtxmath), as benchmarks/synthetic/animate_solve.py.
plt.rcParams["text.usetex"] = True
plt.rcParams["text.latex.preamble"] = r"\usepackage[tt=false, type1=true]{libertine}\usepackage[libertine]{newtxmath}"
INK, GRID = "#2b2a27", "#e4e2dc"
LABELS = ("$\\alpha = 0$", "$\\alpha = 8$")
# One blue hue on the log gap scale, from a mid-light tint (never white: the page is white) to dark blue.
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "gap", ["#a6c8ef", "#5d9be3", "#2a78d6", "#14508f", "#08264a"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", nargs=2, required=True)
    ap.add_argument("--t", type=float, help="the time of the frame, written on each render")
    ap.add_argument("--csv", nargs=2, required=True)
    ap.add_argument("--crop", default="250,260,1460,1080", help="x0,y0,x1,y1 of the render, in pixels")
    ap.add_argument("--z0", type=float, default=25.0)
    ap.add_argument("--box", default="0,0,45,90")
    ap.add_argument("--window", default="33,0,45,2.9", help="x0,y0,x1,y1 of the cell sections")
    ap.add_argument("--gap-range", default="1e-3,3e-2", help="the log colour scale, in h (beyond: the end colours)")
    ap.add_argument("--h", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    crop = [int(v) for v in a.crop.split(",")]
    win = [float(v) for v in a.window.split(",")]
    box = tuple(float(v) for v in a.box.split(","))
    g0, g1 = (float(v) for v in a.gap_range.split(","))
    norm = matplotlib.colors.LogNorm(g0, g1)

    imgs = [plt.imread(f)[crop[1]:crop[3], crop[0]:crop[2]] for f in a.render]
    W = 7.0
    lab_w, gap_w = 0.22, 0.06
    # The render and the section of a row have the same height: ren_w / r_aspect = sec_w / s_aspect.
    r_aspect = imgs[0].shape[1] / imgs[0].shape[0]
    s_aspect = (win[2] - win[0]) / (win[3] - win[1])
    ren_w = (W - lab_w - gap_w) * r_aspect / (r_aspect + s_aspect)
    sec_w = W - lab_w - gap_w - ren_w
    row_h = ren_w / r_aspect
    fig = plt.figure(figsize=(W, 2 * row_h + 0.42))
    gs = fig.add_gridspec(3, 3, width_ratios=[lab_w, ren_w, sec_w], height_ratios=[row_h, row_h, 0.09],
                          hspace=0.06, wspace=0.0)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0.12)
    for k, path in enumerate(a.csv):
        ax = fig.add_subplot(gs[k, 0])
        ax.set_axis_off()
        ax.text(0.5, 0.5, LABELS[k], rotation=90, fontsize=9, color=INK, ha="center", va="center")
        ax = fig.add_subplot(gs[k, 1])
        ax.imshow(imgs[k])
        ax.set_axis_off()
        if a.t is not None:
            ax.text(0.03, 0.05, "$t = %g$" % a.t, transform=ax.transAxes, ha="left", va="bottom", fontsize=8,
                    color="white")
        p, lam, gap = S.read(path)
        cells, idx = S.section(p, lam, a.z0, box)
        g = gap[idx] / a.h
        inside = [i for i, P in enumerate(cells) if (P[:, 0] > win[0]).any()]
        ax = fig.add_subplot(gs[k, 2])
        ax.add_collection(PolyCollection(cells, facecolors=CMAP(norm(np.clip(g, g0, g1))), edgecolors="white",
                                         linewidths=0.3))
        ax.set_xlim(win[0], win[2])
        ax.set_ylim(win[1], win[3])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_color(GRID)
        print("%s: %d cells in the window; median gap %.4f h" % (LABELS[k], len(inside), np.median(g[inside])))
    cax = fig.add_subplot(gs[2, 2])
    pos = cax.get_position()
    cax.set_position([pos.x0 + 0.2 * pos.width, pos.y0, 0.6 * pos.width, pos.height])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal",
                      extend="both")
    cb.set_label("gap $\\|c_i - q_i\\| / h$ of the 3D cell", fontsize=7, color=INK, labelpad=1)
    ticks = [v for v in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1) if g0 <= v <= g1]
    cb.set_ticks(ticks)
    cb.set_ticklabels(["%g" % v for v in ticks])
    cb.ax.minorticks_off()
    cb.ax.tick_params(labelsize=7, colors=INK, which="both")
    cb.outline.set_linewidth(0.5)
    for ext in (".pdf", ".png"):
        fig.savefig(a.out + ext, dpi=300, bbox_inches="tight")
    print("wrote %s.pdf, %s.png" % (a.out, a.out))


if __name__ == "__main__":
    main()
