#!/usr/bin/env python3
"""Subdivision of a power diagram into a reducible one (experiments/reducible/NOTE.md,
sections 5-6): a random irreducible power diagram of a 2:1 rectangle (24 cells with
prescribed areas), every cell subdivided at once by adding eps phi_i to its lifted
function (phi_i the offset pit of the cell: its straight skeleton and inner offset
polygon), which gives one power diagram that reduces to the input; the same children
(areas and centroids) by prescribed areas at their centroids, whose parents move; and
nested per parent, which reduces to the input but is not one power diagram. Thick lines:
the cells of the input.
Also the fractal mosaic (experiments/reducible/fractal.py, from the same input).

  latex/figures/subdivision.pdf, latex/figures/fractal.pdf
Needs build/solveCells:
  external/bourne/.venv/bin/python -I benchmarks/figures/plot_subdivision.py
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_intro as PI  # noqa: E402  (sets MPLCONFIGDIR and the Agg backend)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

GL = PI.GL
RED = os.path.join(PI.ROOT, "experiments", "reducible")
sys.path.insert(0, RED)
sys.path.insert(0, os.path.join(PI.ROOT, "experiments", "apps"))
sys.path.insert(0, os.path.join(PI.ROOT, "experiments", "fracture"))
import cells  # noqa: E402
import refine as R  # noqa: E402
import stress as T  # noqa: E402
import subdivide as S  # noqa: E402

OUT = os.path.join(PI.ROOT, "latex", "figures", "subdivision.pdf")
OUT_FRACTAL = os.path.join(PI.ROOT, "latex", "figures", "fractal.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", type=float, default=1.68, help="printed width of a panel (inches)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--no-fractal", action="store_true")
    args = ap.parse_args()

    coarse = R.coarse_diagram()
    n = len(coarse["volumes"])
    polys = R.polys_of(coarse)
    G, L, par, eps = S.subdivide(coarse, "offset", 0.55)
    ours = cells.solve("diagram", G, domain=R.PLATE, polygons=True, warm={"generators": G, "shiftedWeights": L})
    V, C = ours["volumes"], ours["centroids"]
    areas = cells.solve("F", C, V, domain=R.PLATE, polygons=True)
    nested = []
    for I in range(n):
        kids = np.where(par == I)[0]
        r = cells.solve("F", C[kids], V[kids], domain=T.ccw(polys[I]), polygons=True)
        nested += [(kids[k], l) for k, l in r["polys"]]
    pts = np.random.default_rng(0).random((200000, 2)) * [2, 1]
    wrong = np.mean(par[cells.labels(areas, pts)] != par[cells.labels(ours, pts)])
    for name, faces in [("ours", [T.ccw(l) for _, l in ours["polys"]]), ("nested", [T.ccw(l) for _, l in nested])]:
        P, edges = T.build_graph(faces)
        w, dim = T.stress(P, edges)
        print("%s: %s power diagram (stress space dim %d)" % (name, "a" if w is not None else "NOT a", dim))
    print("prescribed areas: %.1f%% of the domain in the wrong parent" % (100 * wrong))

    cols = GL.colors(n, 3)
    coarse_edges = []
    for _, l in coarse["polys"]:
        coarse_edges += [(l[k], l[(k + 1) % len(l)]) for k in range(len(l))]

    pw, ph, gap, title = args.panel, args.panel / 2, 0.04, 0.14
    width, height = 4 * pw + 3 * gap, ph + title
    fig = plt.figure(figsize=(width, height))
    panels = [("input", [(i, l) for i, l in coarse["polys"]], lambda i: i, False),
              ("ours (one power diagram)", ours["polys"], lambda i: par[i], True),
              ("prescribed areas", areas["polys"], lambda i: par[i], True),
              ("nested (not a power diagram)", nested, lambda k: par[k], True)]
    for c, (name, ps, parent_of, overlay) in enumerate(panels):
        ax = fig.add_axes([c * (pw + gap) / width, 0, pw / width, ph / height])
        ax.add_collection(PolyCollection([l for _, l in ps], facecolors=[GL.tint(cols[parent_of(i)], 0.55) for i, _ in ps],
                                         edgecolors="black", linewidths=0.25))
        if overlay:
            ax.add_collection(LineCollection(coarse_edges, colors="black", linewidths=0.9))
        ax.set_xlim(-0.005, 2.005)
        ax.set_ylim(-0.005, 1.005)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(name, fontsize=8, pad=2)
    fig.savefig(args.out)
    plt.close(fig)
    print("wrote", args.out)

    if not args.no_fractal:
        subprocess.run([sys.executable, "-I", os.path.join(RED, "fractal.py"), "--start", "random", "--levels", "4",
                        "--ring", "0.09"], check=True)
        os.replace(os.path.join(RED, "runs", "fractal-random.pdf"), OUT_FRACTAL)
        print("wrote", OUT_FRACTAL)


if __name__ == "__main__":
    main()
