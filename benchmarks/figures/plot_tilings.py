#!/usr/bin/env python3
"""Self-similar subdivisions of regular tilings (experiments/reducible/tilings.py): every
level is one power diagram that reduces to all the coarser ones. Gasket: a triangle of
16, corner triangles refined (Sierpinski); diamonds: squares, nested squares rotated by
45 degrees per level; blocks: hexagons into 3 rhombi, then 4 parallelograms each; hex
stars: hexagons, nested hexagons rotated by 30 degrees. Hexagonal designs are cropped to
their regular cells (the clipped ones along the domain are left unrefined).

  latex/figures/tilings.pdf
  external/bourne/.venv/bin/python -I benchmarks/figures/plot_tilings.py
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_intro as PI  # noqa: E402  (sets MPLCONFIGDIR and the Agg backend)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

RED = os.path.join(PI.ROOT, "experiments", "reducible")
for p in (RED, os.path.join(PI.ROOT, "experiments", "apps"), os.path.join(PI.ROOT, "experiments", "fracture")):
    sys.path.insert(0, p)
import tilings as TL  # noqa: E402

OUT = os.path.join(PI.ROOT, "latex", "figures", "tilings.pdf")
ORDER = [("gasket", "Sierpinski"), ("diamonds", "diamonds"), ("blocks", "blocks"), ("hexstars", "hexagonal stars")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--height", type=float, default=1.45, help="printed height of each panel (inches)")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    panels = []
    for name, title in ORDER:
        leaves = TL.run(name, dict(TL.DESIGNS[name]), verify=False)
        dark = [np.all(np.asarray(c.colour) < 0.15) for c in leaves]
        lit = [c.loop for c, d in zip(leaves, dark) if not d]
        pts = np.vstack(lit)
        box = (pts.min(0), pts.max(0))
        panels.append((title, leaves, box))

    widths = [args.height * np.ptp([b[0][0], b[1][0]]) / np.ptp([b[0][1], b[1][1]]) for _, _, b in panels]
    gap, title_h = 0.06, 0.15
    W, Hh = sum(widths) + gap * (len(panels) - 1), args.height + title_h
    fig = plt.figure(figsize=(W, Hh))
    x = 0.0
    for (title, leaves, (lo, hi)), w in zip(panels, widths):
        ax = fig.add_axes([x / W, 0, w / W, args.height / Hh])
        ax.add_collection(PolyCollection([c.loop for c in leaves], facecolors=[c.colour for c in leaves],
                                         edgecolors=[c.colour for c in leaves], linewidths=0.05))
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("%s (%d cells)" % (title, len(leaves)), fontsize=8, pad=2)
        x += w + gap
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
