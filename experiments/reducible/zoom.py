#!/usr/bin/env python3
"""Infinite zoom into a recursively subdivided power diagram (tilings.py rules).

The camera zooms exponentially into a point. A cell is refined (by its design's rule:
one wedge per edge plus interior pieces, children = the power diagram of its pit in the
cell) when its on-screen size exceeds --threshold pixels, so the screen keeps a roughly
constant cell density; its children fade in over a size range of 1.6x (cross-fade), and
inherit perturbed parent colours, which keeps the colours stable across frames.

Every frame (with the fades settled) is one power diagram that reduces to the base tiling:
refining any subset of cells at each level is the construction A = A~ + eps Phi with
Phi = 0 on the cells left alone. As flat sites, the deep levels are far beyond double
precision (eps shrinks geometrically per level); the diagram is evaluated hierarchically,
each cell in its own normalized coordinates (centroid 0, area 1), which is exact by
reducibility, and only the leaves' polygons are stored in absolute coordinates.

Writes runs/zoom/zoom.mp4 (and the frames). Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/zoom.py [--seconds 10] [--zoom 2000]
"""

import argparse
import os
import subprocess
import sys
import time

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tilings as TL  # noqa: E402  (puts experiments/apps on the path)
import cells  # noqa: E402

OUT = os.path.join(HERE, "runs", "zoom")


class Node:
    __slots__ = ("cell", "kids", "leaf", "lo", "hi", "size")

    def __init__(self, cell):
        self.cell = cell
        self.kids = None
        self.leaf = False
        self.lo, self.hi = cell.loop.min(0), cell.loop.max(0)
        self.size = np.sqrt(abs(cells.polygon_area(cell.loop)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="diamonds", choices=sorted(TL.DESIGNS))
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--zoom", type=float, default=2000.0, help="total magnification")
    ap.add_argument("--centre", type=float, nargs=2, default=[0.75, 0.25],
                    help="zoom target; the centre of a square is the centre of its core at every depth")
    ap.add_argument("--threshold", type=float, default=70.0, help="refine above this on-screen size (px)")
    ap.add_argument("--ring", type=float, default=0.08, help="grout width / inradius (constant over depth)")
    ap.add_argument("--hue-drift", type=float, default=0.045, help="hue change per level")
    args = ap.parse_args()
    W, H = 1280, 720
    os.makedirs(OUT, exist_ok=True)
    design = dict(TL.DESIGNS[args.design])
    design["decay"] = 1.0  # constant relative grout width, so every depth reads alike
    design["ring"] = args.ring
    rng = np.random.default_rng(3)
    domain = design.get("domain", TL.DOMAIN)
    TL.set_lp_domain(domain)
    base = TL.base_diagram(design["base"], design["size"], domain)
    loops = TL.merged_polys(base)
    roots = []
    for i in sorted(loops):
        import colorsys
        col = np.array(colorsys.hls_to_rgb(rng.random(), 0.6, 0.55))
        roots.append(Node(TL.Cell(loops[i], "base", 0, col)))

    nframes = int(args.seconds * args.fps)
    half_h0 = 0.5 * np.ptp(domain[:, 1]) * 1.0
    target = np.array(args.centre)
    c0 = 0.5 * (domain.min(0) + domain.max(0))
    stats = {"expanded": 0, "max_depth": 0}
    t0 = time.time()

    def expand(node):
        if node.kids is None and not node.leaf:
            _, kids = TL.children_of(node.cell, design, node.cell.depth + 1, rng)
            if len(kids) == 1 and kids[0] is node.cell:
                node.leaf = True
            else:
                import colorsys
                for k in kids:
                    if k is not None and k.kind != "grout":
                        h, l, sa = colorsys.rgb_to_hls(*k.colour)
                        k.colour = np.array(colorsys.hls_to_rgb((h + args.hue_drift) % 1, l, sa))
                node.kids = [Node(k) for k in kids if k is not None]
                stats["expanded"] += 1
                stats["max_depth"] = max(stats["max_depth"], node.cell.depth + 1)

    for f in range(nframes):
        s = args.zoom ** (f / max(nframes - 1, 1))
        c = target + (c0 - target) / s  # zoom about the target, from the full view
        hh = half_h0 / s
        hw = hh * W / H
        lo, hi = c - [hw, hh], c + [hw, hh]
        px = H / (2 * hh)  # pixels per unit
        polys, colours = [], []

        def visit(node, alpha):
            if (node.hi < lo).any() or (node.lo > hi).any():
                return
            size = node.size * px
            if size > args.threshold:
                expand(node)
            if node.kids and size > args.threshold:
                a = float(np.clip((size / args.threshold - 1) / 0.6, 0, 1))
                if a < 1:
                    polys.append(node.cell.loop)
                    colours.append(np.append(node.cell.colour, alpha))
                for k in node.kids:
                    visit(k, alpha * a if a < 1 else alpha)
            else:
                polys.append(node.cell.loop)
                colours.append(np.append(node.cell.colour, alpha))

        for r in roots:
            visit(r, 1.0)
        fig = plt.figure(figsize=(W / 100, H / 100), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_facecolor((0.10, 0.09, 0.09))
        ax.add_collection(PolyCollection(polys, facecolors=colours, edgecolors=colours, linewidths=0.3))
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.axis("off")
        fig.savefig(os.path.join(OUT, "%04d.png" % f), facecolor=(0.10, 0.09, 0.09))
        plt.close(fig)
        if f % 24 == 0:
            print("frame %d/%d: zoom %.0fx, %d polygons drawn, %d cells expanded, depth %d (%.0f s)" % (
                f, nframes, s, len(polys), stats["expanded"], stats["max_depth"], time.time() - t0))
    subprocess.run(["/usr/local/bin/ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps), "-i",
                    os.path.join(OUT, "%04d.png"), "-pix_fmt", "yuv420p", "-crf", "18",
                    os.path.join(OUT, "zoom.mp4")], check=True)
    print("wrote", os.path.join(OUT, "zoom.mp4"), "; expanded %d cells, max depth %d" % (stats["expanded"],
                                                                                   stats["max_depth"]))


if __name__ == "__main__":
    main()
