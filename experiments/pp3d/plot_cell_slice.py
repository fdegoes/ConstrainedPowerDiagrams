#!/usr/bin/env python3
"""The cells of a 3D power diagram cut by the plane z = z0, coloured by the gap |c_i - q_i| / h of each 3D cell,
PP against PPa, from the frame CSVs of runPP3D (the step's diagram: generators p = x + u, power weights
lambda = w + |u|^2; sites qx,qy,qz and centroids cx,cy,cz of the 3D cells).

The section of a power diagram by a plane is the power diagram of the generators projected onto the plane, with
the weights lambda_i - d_i^2 (d_i: the distance of p_i to the plane), and each cell's ball of radius
sqrt(lambda_i) (the free surface) cuts the plane in the disk of radius sqrt(lambda_i - d_i^2); the cells whose ball
misses the plane have no section. The sections are drawn with benchmarks/pp2d/render.py (power_cells, clip; the
disks as 48-gons), on the gap scale of experiments/pp2d/render_gaps.py, with a zoom on a window of each run.

  python3 experiments/pp3d/plot_cell_slice.py --run DIR/pp/frame_0272.csv:PP --run DIR/ppa8/frame_0272.csv:LABEL
      [--z0 25] [--box 0,0,45,90] [--zoom 37,0,45,4] [--gap-ref 0.04] [--h 0.25] --out FILE
writes FILE.pdf and FILE.png.
"""
import argparse
import csv
import os
import sys

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "benchmarks", "pp2d"))
import render as R  # noqa: E402  (power_cells reads its module-level BOX)

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
INK = "#2b2a27"
# One hue, light to dark, starting at a visible tint (not white: the figure's background is white).
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("gap", ["#c3dbf6", "#7fb0ea", "#2a78d6", "#0b3a75"])


def read(path):
    rows = list(csv.reader(open(path)))
    head, a = rows[0], np.array(rows[1:], float)
    if "qx" not in head:
        raise SystemExit("%s: no qx,qy,qz columns (the sites of the step's diagram; runPP3D after 2026-12-06)" % path)
    col = lambda *k: a[:, [head.index(x) for x in k]]
    x, u, w = col("x", "y", "z"), col("ux", "uy", "uz"), a[:, head.index("w")]
    q, c = col("qx", "qy", "qz"), col("cx", "cy", "cz")
    return x + u, w + (u * u).sum(1), np.linalg.norm(c - q, axis=1)


def section(p, lam, z0, box):
    """The section cells (polygons in x, y) and the indices of their 3D cells."""
    d = p[:, 2] - z0
    lam2 = lam - d * d
    idx = np.flatnonzero(lam2 > 0.0)
    p2, l2 = p[idx, :2], lam2[idx]
    R.BOX = box
    cells = R.power_cells(p2, l2)
    # A generator off the lower hull of the lifted points has an empty power cell (the plane misses its 3D cell
    # although it crosses its ball); power_cells leaves it the whole box, which the disk would cut into a disk
    # drawn over its neighbours.
    lifted = np.c_[p2, (p2 * p2).sum(1) - l2]
    hull = R.ConvexHull(lifted)
    on = np.zeros(len(p2), bool)
    for simplex, eq in zip(hull.simplices, hull.equations):
        if eq[2] < 0:
            on[simplex] = True
    cells = [P if on[k] else np.zeros((0, 2)) for k, P in enumerate(cells)]
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    out = []
    for P, g, l in zip(cells, p2, l2):
        r = np.sqrt(l)
        for a_ in t:
            n = np.array([np.cos(a_), np.sin(a_)])
            if len(P):
                P = R.clip(P, n, n @ g + r)
        out.append(P)
    keep = [k for k, P in enumerate(out) if len(P) >= 3]
    print("  %d generators meet the plane: %d with an empty cell (off the lower hull), %d cut cells" % (
        len(p2), int((~on).sum()), len(keep)))
    return [out[k] for k in keep], idx[keep]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="CSV:LABEL")
    ap.add_argument("--z0", type=float, default=25.0)
    ap.add_argument("--box", default="0,0,45,90", help="x0,y0,x1,y1 of the domain's section")
    ap.add_argument("--zoom", default="37,0,45,4", help="x0,y0,x1,y1 of the zoom window")
    ap.add_argument("--gap-ref", type=float, default=0.04)
    ap.add_argument("--h", type=float, default=0.25)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    box = tuple(float(v) for v in a.box.split(","))
    zoom = [float(v) for v in a.zoom.split(",")]
    runs = []
    for spec in a.run:
        path, label = spec.rsplit(":", 1)
        p, lam, gap = read(path)
        cells, idx = section(p, lam, a.z0, box)
        g = gap[idx] / a.h
        runs.append((label, cells, g))
        print("%s: %d section cells; their 3D gaps: rms %.4f h, largest %.3f h" % (
            label, len(cells), np.sqrt((g ** 2).mean()), g.max()))
    allpts = np.concatenate([np.concatenate(c) for _, c, _ in runs])
    lo, hi = allpts.min(0), allpts.max(0)
    width = 7.0
    strip_h = width * (hi[1] - lo[1]) / (hi[0] - lo[0])
    zoom_h = (width / 2 - 0.15) * (zoom[3] - zoom[1]) / (zoom[2] - zoom[0])
    fig = plt.figure(figsize=(width, 2 * (strip_h + 0.3) + zoom_h + 0.9))
    gs = fig.add_gridspec(4, 2, height_ratios=[strip_h + 0.3, strip_h + 0.3, zoom_h + 0.25, 0.35], hspace=0.35,
                          wspace=0.06)
    norm = matplotlib.colors.Normalize(0.0, a.gap_ref)
    for k, (label, cells, g) in enumerate(runs):
        colors = CMAP(norm(np.minimum(g, a.gap_ref)))
        for ax, window, lw in ((fig.add_subplot(gs[k, :]), (lo[0], lo[1], hi[0], hi[1]), 0.08),
                               (fig.add_subplot(gs[2, k]), zoom, 0.3)):
            ax.add_collection(PolyCollection(cells, facecolors=colors, edgecolors="white", linewidths=lw))
            ax.set_xlim(window[0], window[2])
            ax.set_ylim(window[1], window[3])
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color("#e4e2dc" if lw < 0.2 else INK)
                s.set_linewidth(0.6)
            if lw < 0.2:  # the full section: its label, its gaps, and the zoom window
                ax.set_title(label, fontsize=8, color=INK, loc="left")
                ax.set_title("3D gaps of the cut cells: rms %.4f$h$, largest %.3f$h$" % (
                    np.sqrt((g ** 2).mean()), g.max()), fontsize=7, color=INK, loc="right")
                ax.add_patch(plt.Rectangle((zoom[0], zoom[1]), zoom[2] - zoom[0], zoom[3] - zoom[1], fill=False,
                                           ec=INK, lw=0.6))
            else:
                ax.set_title(label + " (zoom)", fontsize=7, color=INK, loc="left")
    cax = fig.add_subplot(gs[3, :])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=CMAP), cax=cax, orientation="horizontal")
    cb.set_label("gap $\\|c_i - q_i\\| / h$ of the 3D cell (%g$h$ and above: darkest)" % a.gap_ref, fontsize=7,
                 color=INK)
    cb.ax.tick_params(labelsize=7, colors=INK)
    pos = cax.get_position()
    cax.set_position([pos.x0 + 0.25 * pos.width, pos.y0 + 0.4 * pos.height, 0.5 * pos.width, 0.35 * pos.height])
    for ext in (".pdf", ".png"):
        fig.savefig(a.out + ext, dpi=300, bbox_inches="tight")
    print("wrote %s.pdf, %s.png" % (a.out, a.out))


if __name__ == "__main__":
    main()
