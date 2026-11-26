#!/usr/bin/env python3
"""Fractal mosaics: recursive subdivision of a power diagram by the rule of NOTE.md
(sections 3 and 5), every level one power diagram that reduces to all the coarser ones.

The rule forces one wedge per edge of a cell, with cracks to its corners, and allows any
number of interior pieces. The mosaic rule makes the wedges a thin ring of "grout" (the
offset pit max(d_e) with a shallow core: ring width = ring * the depth of the centroid)
and splits the core into tiles, the flattened lifted Voronoi diagram of k points along the
principal axes of the cell (2 along the long axis of elongated cells, 2 x 2 for squarish
ones), whose tilt keeps every interior piece below 0 on the boundary. Only the tiles are
refined at the next level; the grout stays (a cell may be left unrefined).

Levels are evaluated hierarchically (each tile's children are the power diagram of its
pit in the tile: exact by reducibility); levels 1-2 are also built as one flat set of
sites (the closed-form eps of subdivide.py) and checked against the hierarchy.

Writes runs/fractal-<start>.pdf/.png. Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/fractal.py [--start square|random] [--levels 6]
"""

import argparse
import colorsys
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
sys.path.insert(0, os.path.join(HERE, "..", "fracture"))
import cells  # noqa: E402
import refine as R  # noqa: E402
from subdivide import ccw, clean  # noqa: E402


def moments(loop):
    x, y = loop[:, 0], loop[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = 0.5 * cr.sum()
    cx = ((x + x1) * cr).sum() / (6 * A)
    cy = ((y + y1) * cr).sum() / (6 * A)
    sxx = ((x * x + x * x1 + x1 * x1) * cr).sum() / 12 - A * cx * cx
    syy = ((y * y + y * y1 + y1 * y1) * cr).sum() / 12 - A * cy * cy
    sxy = ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * cr).sum() / 24 - A * cx * cy
    return A, np.array([cx, cy]), np.array([[sxx, sxy], [sxy, syy]]) / A


def mosaic_pit(loop, ring, rng):
    """Pieces (g, c) and kinds ('grout' | 'tile') of the mosaic pit of a convex cell."""
    loop = clean(ccw(loop))
    if len(loop) < 3 or cells.polygon_area(loop) < 1e-12:
        return loop, [(np.zeros(2), 0.0)], ["grout"]
    A, cen, S = moments(loop)
    pieces, kinds = [], []
    depth = np.inf
    for k in range(len(loop)):
        a, b = loop[k], loop[(k + 1) % len(loop)]
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([t[1], -t[0]])
        pieces.append((n, -n @ a))
        kinds.append("grout")
        depth = min(depth, abs(n @ (cen - a)))
    h = ring * depth
    # tile seeds along the principal axes
    ev, U = np.linalg.eigh(S)
    aspect = np.sqrt(ev[1] / ev[0])
    sd = np.sqrt(ev)
    if aspect > 1.6:
        k = 3 if aspect > 3.0 else 2
        offs = [(t, 0.0) for t in np.linspace(-1, 1, k)]
    else:
        offs = [(-0.7, -0.7), (0.7, -0.7), (0.7, 0.7), (-0.7, 0.7)] if rng.random() < 0.6 else [(-1, 0), (1, 0)]
    ys = [cen + U[:, 1] * o[0] * sd[1] + U[:, 0] * o[1] * sd[0] for o in offs]
    ys = [y + 0.15 * sd[0] * rng.standard_normal(2) for y in ys]
    # flattened lifted Voronoi of the seeds, below 0 on the boundary: kappa (2 (y - c).(v - c)
    # - |y - c|^2) <= h / 2 at every vertex v
    worst = max(max(2 * (y - cen) @ (v - cen) - (y - cen) @ (y - cen) for v in loop) for y in ys)
    kappa = 0.5 * h / max(worst, 1e-300)
    for y in ys:
        g = 2 * kappa * (y - cen)
        c = -h - kappa * (y - cen) @ (y - cen) - g @ cen
        pieces.append((g, c))
        kinds.append("tile")
    return loop, pieces, kinds


def evaluate(loop, pieces):
    g = np.array([p[0] for p in pieces])
    c = np.array([p[1] for p in pieces])
    gen = g / 2
    sub = cells.solve("diagram", gen, domain=loop, polygons=True,
                      warm={"generators": gen, "shiftedWeights": np.sum(gen * gen, 1) + c})
    return sub


def flat_level(flat, pits):
    """One flat set of sites for the next level: A = A~ + eps Phi (closed-form eps)."""
    gen, lam = flat["generators"], flat["shiftedWeights"]
    eps = np.inf
    for i, j in flat["edges"]:
        nrm = (gen[j] - gen[i]) / np.linalg.norm(gen[j] - gen[i])
        si = max(p[0] @ nrm for p in pits[i])
        sj = max(-p[0] @ nrm for p in pits[j])
        if si + sj > 0:
            eps = min(eps, 2 * np.linalg.norm(gen[i] - gen[j]) / (si + sj))
    eps = 0.5 * eps if np.isfinite(eps) else 1.0  # a single cell: any eps
    G, L, par = [], [], []
    for i in range(len(gen)):
        for g, c in pits[i]:
            p = gen[i] + eps * g / 2
            G.append(p)
            L.append(p @ p + (-gen[i] @ gen[i] + lam[i]) + eps * c)
            par.append(i)
    return np.array(G), np.array(L), np.array(par), eps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="square", choices=["square", "random"])
    ap.add_argument("--levels", type=int, default=6)
    ap.add_argument("--ring", type=float, default=0.12, help="grout width / depth of the centroid")
    ap.add_argument("--decay", type=float, default=0.8, help="grout width factor per level")
    ap.add_argument("--colour-level", type=int, default=2, help="tiles coloured by their ancestor at this level")
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    if args.start == "square":
        dom = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        cur = [(0, dom)]
        flat = cells.solve("diagram", np.array([[0.5, 0.5]]), domain=dom, polygons=True,
                           warm={"generators": np.array([[0.5, 0.5]]), "shiftedWeights": np.zeros(1)})
    else:
        coarse = R.coarse_diagram()
        dom = R.PLATE
        cur = list(coarse["polys"])
        flat = coarse
    kinds = {i: "tile" for i, _ in cur}
    ancestor = {i: (0, i) for i, _ in cur}
    depth_of = {i: 0 for i, _ in cur}
    hue0 = {}
    leaves = []  # (loop, kind, ancestor, depth)
    levels = [len(cur)]
    for lev in range(1, args.levels + 1):
        new, pits = [], {}
        nk, na, nd = {}, {}, {}
        for i, loop in cur:
            if kinds[i] != "tile":
                pits[i] = [(np.zeros(2), 0.0)]
                new.append((len(nk), loop))
                nk[len(nk)], na[len(na)], nd[len(nd)] = kinds[i], ancestor[i], depth_of[i]
                continue
            loop_c, pieces, kk = mosaic_pit(loop, args.ring * args.decay ** (lev - 1), rng)
            pits[i] = pieces
            base = len(nk)
            if len(pieces) == 1:
                new.append((base, loop))
                nk[base], na[base], nd[base] = "grout", ancestor[i], depth_of[i]
                continue
            sub = evaluate(loop_c, pieces)
            for k in range(len(pieces)):
                # the colour ancestor: the cell itself up to --colour-level, then inherited
                own = lev <= args.colour_level and args.start == "square"
                nk[base + k], na[base + k], nd[base + k] = kk[k], (lev, base + k) if own else ancestor[i], lev
            new += [(base + k, l) for k, l in sub["polys"]]
        msg = ""
        if flat is not None and len(pits) == len(flat["volumes"]):
            G, L, par, eps = flat_level(flat, pits)
            f2 = cells.solve("diagram", G, domain=dom, polygons=True, warm={"generators": G, "shiftedWeights": L})
            if f2["ok"]:
                grouped = np.zeros(len(flat["volumes"]))
                np.add.at(grouped, par, f2["volumes"])
                err = np.max(np.abs(grouped - flat["volumes"]) / np.maximum(flat["volumes"], 1e-300))
                msg = "; one flat power diagram (eps %.1e): children sum to their parent to %.1e" % (eps, err)
                flat = f2 if err < 1e-8 else None
            else:
                flat = None
        for a in na.values():
            hue0.setdefault(a, rng.random())
        kinds, ancestor, depth_of, cur = nk, na, nd, new
        print("level %d: %d cells (%d tiles)%s" % (lev, len(new), sum(v == "tile" for v in kinds.values()), msg))
        levels.append(len(new))

    # render the last level: tiles coloured by their level-1 ancestor, lighter with depth;
    # grout dark
    fig = plt.figure(figsize=(8, 8 * np.ptp(dom[:, 1]) / np.ptp(dom[:, 0])))
    ax = fig.add_axes([0, 0, 1, 1])
    polys, cols = [], []
    for i, loop in cur:
        polys.append(loop)
        if kinds[i] == "grout":
            cols.append((0.12, 0.11, 0.10))
        else:
            hcol = hue0[ancestor[i]]
            l = 0.45 + 0.07 * depth_of[i] + 0.06 * rng.random()
            cols.append(colorsys.hls_to_rgb(hcol, min(l, 0.85), 0.55))
    ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=cols, linewidths=0.05))
    ax.set_xlim(dom[:, 0].min(), dom[:, 0].max())
    ax.set_ylim(dom[:, 1].min(), dom[:, 1].max())
    ax.set_aspect("equal")
    ax.axis("off")
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    out = os.path.join(HERE, "runs", "fractal-%s" % args.start)
    fig.savefig(out + ".pdf")
    fig.savefig(out + ".png", dpi=160)
    print("wrote", out + ".png")


if __name__ == "__main__":
    main()
