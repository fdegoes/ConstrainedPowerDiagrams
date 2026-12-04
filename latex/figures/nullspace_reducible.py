#!/usr/bin/env python3
"""Draws the gallery of reducible power diagrams of the appendix (appendix-reducible.tex),
whose cases are built and checked by benchmarks/reducible/reducible_cases.py:
  nullspace/reducible-<case>.pdf         one panel per case: the cells tinted by the group
                                         they merge into (cut cells orange), the facets
                                         between groups bold, the centroids, and the
                                         vertices shared by four (blue) or more (red) cells
  nullspace/reducible-sym8-closeup.pdf   (--closeups) the disk around a vertex shared by four
                                         cells of sym8, with the dual graph and its 4-cycle,
  nullspace/reducible-sym8-coarse-closeup.pdf  the same disk on the eight sectors, and
  nullspace/reducible-sym8-circled.pdf   sym8 with the disk circled
The geometry helpers (clip, voronoi, area, centroid, inside, ...) are re-exported for
flow_blocks.py.
Needs numpy and matplotlib:
  external/bourne/.venv/bin/python latex/figures/nullspace_reducible.py [--case NAME ...] [--closeups]
"""

import argparse
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "benchmarks", "reducible"))
import reducible_cases as rc  # noqa: E402
from reducible_cases import (area, centroid, clip, dual_edges, facet, inside, vertices,  # noqa: E402,F401
                             voronoi)

OUT = os.path.join(HERE, "nullspace")
BLUE = np.array([66, 113, 184]) / 255      # nsBlue, nsGreen, nsPurple, nsRed, nsOrange, nsGray of nullspace-styles.tex
GREEN = np.array([60, 160, 90]) / 255
PURPLE = np.array([140, 90, 180]) / 255
RED = np.array([205, 50, 50]) / 255
ORANGE = np.array([230, 140, 40]) / 255
GRAY = np.array([150, 150, 150]) / 255
TINTS = [tuple(0.16 * c + 0.84) for c in (BLUE, GREEN, PURPLE, GRAY)]
CUT_TINT = tuple(0.4 * ORANGE + 0.6)       # nsCut of nullspace-styles.tex
FOCUS, FOCUS_R = (0.5, 0.8), 0.12           # the close-up: a disk around the vertex nearest FOCUS on the median
SQUARE_WIDTH, RECT_WIDTH = 2.0, 3.0         # inches, for a third and a half of the column width


def tints(r):
    """A tint per cell: cut cells orange, the blocks between them one tint each, and otherwise
    the groups colored greedily so that neighboring groups differ."""
    groups = sorted({g for i, g in enumerate(r.part) if i not in r.cut})
    near = {g: set() for g in groups}
    for i, j in r.edges:
        gi, gj = r.part[i], r.part[j]
        if gi != gj and i not in r.cut and j not in r.cut:
            near[gi].add(gj)
            near[gj].add(gi)
    color = {g: k % len(TINTS) for k, g in enumerate(groups)} if r.cut else {}
    for g in groups if not r.cut else ():
        color[g] = min(k for k in range(len(TINTS)) if all(color.get(h) != k for h in near[g]))
    return [CUT_TINT if i in r.cut else TINTS[color[r.part[i]]] for i in range(r.n)]


def new_axes(box, width):
    x0, y0, x1, y1 = box
    pad = 0.008 * (x1 - x0)
    fig = plt.figure(figsize=(width, width * (y1 - y0 + 2 * pad) / (x1 - x0 + 2 * pad)))
    return fig, fig.add_axes([0, 0, 1, 1])


def finish(fig, ax, name, box):
    x0, y0, x1, y1 = box
    pad = 0.008 * (x1 - x0)
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(os.path.join(OUT, name))
    plt.close(fig)


def panel(name, r, lw=0.5, focus=None):
    x0, y0, x1, y1 = r.box
    fig, ax = new_axes(r.box, SQUARE_WIDTH if x1 - x0 == y1 - y0 else RECT_WIDTH)
    for P, t in zip(r.cells, tints(r)):
        ax.add_patch(Polygon(P, closed=True, facecolor=t, edgecolor="black", linewidth=lw, joinstyle="round"))
    for e in r.edges:
        if r.part[e[0]] != r.part[e[1]]:
            ax.plot(*zip(*facet(e, r.pts, r.owners)), color="black", linewidth=2.6 * lw, solid_capstyle="round",
                    zorder=3)
    ax.plot(r.centroids[:, 0], r.centroids[:, 1], "o", color="black", markersize=1.8, markeredgewidth=0, zorder=4)
    for p, idx in r.cycles:
        big = len(idx) > 4
        ax.plot(*p, "o", color=RED if big else BLUE, markersize=4.6 if big else 3.0, markeredgewidth=0, zorder=5)
    if focus is not None:
        ax.add_patch(Circle(focus[0], focus[1], fill=False, edgecolor=ORANGE, linewidth=1.6, zorder=7))
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="black", linewidth=1.2, zorder=6))
    finish(fig, ax, name, r.box)


def closeup(name, cells, part, Y, edges, cycle, focus):
    (cx, cy), rad = focus
    fig, ax = new_axes((cx - rad, cy - rad, cx + rad, cy + rad), 1.0)
    disk = Circle((cx, cy), rad, transform=ax.transData)
    artists = [ax.add_patch(Polygon(P, closed=True, facecolor=TINTS[g % 2], edgecolor="black", linewidth=0.8,
                                    joinstyle="round")) for P, g in zip(cells, part)]
    for i, j in edges:
        artists += ax.plot(*zip(Y[i], Y[j]), color=GRAY, linewidth=1.0, solid_capstyle="round", zorder=2)
    if cycle is not None:
        p, idx = cycle
        artists.append(ax.add_patch(Polygon(Y[idx], closed=True, facecolor=(*BLUE, 0.18), edgecolor=BLUE,
                                            linewidth=1.8, joinstyle="round", zorder=3)))
        artists += ax.plot(*p, "o", color=BLUE, markersize=4.0, markeredgewidth=0, zorder=4)
    artists += ax.plot(Y[:, 0], Y[:, 1], "o", color="black", markersize=3.2, markeredgewidth=0, zorder=5)
    for a in artists:
        a.set_clip_path(disk)
    ax.add_patch(Circle((cx, cy), rad, fill=False, edgecolor=ORANGE, linewidth=2.0, zorder=6))
    finish(fig, ax, name, (cx - rad, cy - rad, cx + rad, cy + rad))


def closeups(r):
    """The close-ups of sym8 around the vertex shared by four cells on the median nearest FOCUS,
    centred between the vertex and its cycle."""
    p, idx = min(((p, i) for p, i in r.cycles if len(i) == 4), key=lambda c: np.hypot(*(c[0] - np.asarray(FOCUS))))
    focus = (0.5 * (p + r.Y[idx].mean(0)), FOCUS_R)
    panel("reducible-sym8-circled.pdf", r, 0.35, focus)
    closeup("reducible-sym8-closeup.pdf", r.cells, r.part, r.Y, r.edges, (p, idx), focus)
    coarse = voronoi(r.Yc)
    closeup("reducible-sym8-coarse-closeup.pdf", coarse, range(8), r.Yc, dual_edges(vertices(coarse)[1]), None, focus)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--case", nargs="+", choices=list(rc.CASES), default=list(rc.CASES))
    ap.add_argument("--closeups", action="store_true", help="also draw the close-ups of sym8 (not used by the paper)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for name in args.case:
        r = rc.CASES[name]()
        print(r.summary(), flush=True)
        panel("reducible-%s.pdf" % name, r)
        if args.closeups and name == "sym8":
            closeups(r)


if __name__ == "__main__":
    main()
