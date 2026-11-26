#!/usr/bin/env python3
"""Global subdivision of a power diagram (experiments/reducible/NOTE.md, section 5):
every cell is refined at once, and the result is one power diagram that reduces to the
input; applied recursively, every level reduces to all the coarser ones.

With a_i(x) = 2 p_i.x - |p_i|^2 + lambda_i the lifted functions, the refined diagram
is A = A~ + eps Phi, with Phi = phi_i in each cell C_i a convex "pit" that vanishes on
the boundary of C_i, a max of affine pieces:
    phi_i(x) = max( max_e mu_e d_e(x),  max_j l_j(x) ),
d_e the signed distance to the line of edge e of C_i (negative inside), l_j < 0 on the
boundary. Phi is continuous, zero on every facet, with a concave crease of slope mu + mu'
across a facet (the wedges on its two sides), and A~ has a convex crease of slope
2 |p_i - p_j| there, so A is convex for
    eps < min over facets 2 |p_i - p_j| / (mu + mu').
Rules:
  star    mu_e = 1 / |d_e(c_i)| (all wedges meet at the centroid c_i): each cell becomes
          the fan of triangles from its centroid
  offset  mu_e = 1 and a central piece l = -h, h = shrink * (distance from the centroid to
          the nearest edge): the straight skeleton of the cell (cracks on the bisectors of
          its corners) and its inner offset polygon
  random  random mu_e (log-normal) and a tilted central piece l = -h + g.(x - c): skewed
          offsets and skeletons
  split   offset, with the central piece split in two (l = -h +- g.(x - c)), so that the
          core of every cell splits along a random direction: branching
(A uniform twist, every inner edge rotated by the same angle, is not in the family: it
would need mu_e n_e - g parallel to R n_e with positive mu_e for every edge at once.)
Each level is checked by building the power diagram of all its sites (solveCells
"diagram") and comparing the area of every parent with the sum of its children. The
crease of each level is weaker than the one before (eps shrinks geometrically), so the
flat sites lose double precision after a few levels; the same diagram is then evaluated
hierarchically, each parent's children as the power diagram of its pit in the parent
(exact by reducibility), which is what the figure shows.

Writes runs/subdivide-<rule>.pdf. Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/subdivide.py [--rule offset] [--levels 3]
"""

import argparse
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

PLATE = R.PLATE


def ccw(poly):
    poly = np.asarray(poly, float)
    return poly if cells.polygon_area(poly) > 0 else poly[::-1]


def clean(loop, tol=1e-12):
    """Drop repeated and collinear vertices."""
    out = []
    for p in loop:
        if not out or np.linalg.norm(p - out[-1]) > tol:
            out.append(p)
    if len(out) > 1 and np.linalg.norm(out[0] - out[-1]) <= tol:
        out.pop()
    keep = []
    m = len(out)
    for k in range(m):
        a, b, c = out[k - 1], out[k], out[(k + 1) % m]
        if abs((b - a)[0] * (c - b)[1] - (b - a)[1] * (c - b)[0]) > tol * np.linalg.norm(c - a):
            keep.append(b)
    return np.array(keep)


RNG = np.random.default_rng(11)


def pit(loop, rule, shrink):
    """Pieces (g, c, edge) of phi for the cell (edge = index of its edge, or -1)."""
    loop = clean(ccw(loop))
    if len(loop) < 3 or cells.polygon_area(loop) < 1e-14:
        return loop, [[np.zeros(2), 0.0, -1]]  # too small: kept as it is
    A = cells.polygon_area(loop)
    x, y = loop[:, 0], loop[:, 1]
    cr = x * np.roll(y, -1) - np.roll(x, -1) * y
    cen = np.array([((x + np.roll(x, -1)) * cr).sum(), ((y + np.roll(y, -1)) * cr).sum()]) / (6 * A)
    pieces, dists = [], []
    for k in range(len(loop)):
        a, b = loop[k], loop[(k + 1) % len(loop)]
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([t[1], -t[0]])  # outward
        dists.append(abs(n @ (cen - a)))
        pieces.append([n, -n @ a, k])
    for pc, d in zip(pieces, dists):
        mu = 1.0 / d if rule == "star" else (np.exp(0.35 * RNG.standard_normal()) if rule == "random" else 1.0)
        pc[0], pc[1] = mu * pc[0], mu * pc[1]
    if rule in ("offset", "random", "split"):
        # depth of the central piece below the facet pieces at the centroid
        h = shrink * min(-(pc[0] @ cen + pc[1]) for pc in pieces)
        if rule == "offset":
            pieces.append([np.zeros(2), -h, -1])
        else:
            # the tilt keeps the central piece below 0 on the whole boundary (the rule): at most
            # a fraction of h over the farthest vertex
            u = RNG.standard_normal(2)
            R_ = np.max(np.linalg.norm(loop - cen, axis=1))
            g = (0.5 if rule == "random" else 0.8) * h / R_ * u / np.linalg.norm(u)
            pieces.append([g, -h - g @ cen, -1])
            if rule == "split":
                pieces.append([-g, -h + g @ cen, -1])
    return loop, pieces


def subdivide(res, rule, shrink, safety=0.5):
    """The sites of A = A~ + eps Phi, the parent of each new site, and eps."""
    gen, lam = res["generators"], res["shiftedWeights"]
    polys = {}
    for i, l in res["polys"]:
        polys[i] = l
    pits = {i: pit(l, rule, shrink) for i, l in polys.items()}
    for i in range(len(gen)):  # empty cells (no polygon) are kept as they are
        pits.setdefault(i, (None, [[np.zeros(2), 0.0, -1]]))
    # eps: across each facet (shared edge) of cells i, j, 2 |p_i - p_j| / (mu_i + mu_j)
    eps = np.inf
    for i, j in res["edges"]:
        if i not in pits or j not in pits:
            continue
        li, pi_ = pits[i]
        lj, pj_ = pits[j]
        nrm = gen[j] - gen[i]
        nrm = nrm / np.linalg.norm(nrm)

        def wedge_slope(pieces, direction):
            # the slope of the wedge of the edge whose outward normal is along direction
            best, slope = -np.inf, 0.0
            for g, c, e in pieces:
                if e >= 0 and np.linalg.norm(g) > 0:
                    cos = g @ direction / np.linalg.norm(g)
                    if cos > best:
                        best, slope = cos, np.linalg.norm(g)
            return slope

        s = wedge_slope(pi_, nrm) + wedge_slope(pj_, -nrm)
        if s > 0:
            eps = min(eps, 2 * np.linalg.norm(gen[i] - gen[j]) / s)
    eps *= safety
    G, L, parent = [], [], []
    for i in sorted(pits):
        for g, c, e in pits[i][1]:
            p = gen[i] + eps * g / 2
            G.append(p)
            L.append(p @ p + (-gen[i] @ gen[i] + lam[i]) + eps * c)
            parent.append(i)
    return np.array(G), np.array(L), np.array(parent), eps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rule", default="offset", choices=["star", "offset", "random", "split"])
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--shrink", type=float, default=0.55, help="offset: central cell depth / inradius")
    ap.add_argument("--square", action="store_true", help="start from a single square cell")
    args = ap.parse_args()

    if args.square:
        sq = np.array([[0.25, 0.0], [1.75, 0.0], [1.75, 1.0], [0.25, 1.0]])
        res = cells.solve("diagram", np.array([[1.0, 0.5]]), domain=R.PLATE, polygons=True,
                          warm={"generators": np.array([[1.0, 0.5]]), "shiftedWeights": np.zeros(1)})
        res["polys"] = [(0, sq)]
        flat = None
    else:
        res = R.coarse_diagram()
        flat = res
    levels = [{"polys": list(res["polys"]), "n": len(res["polys"])}]
    parents = [None]
    print("level 0: %d cells" % len(res["polys"]))
    cur = levels[0]["polys"]
    for lev in range(1, args.levels + 1):
        # hierarchical: each parent's children from its pit
        polys, par = [], []
        for i, loop in cur:
            loop_c, pieces = pit(loop, args.rule, args.shrink)
            if len(pieces) == 1:
                polys.append((len(par), loop))
                par.append(i)
                continue
            g = np.array([pc[0] for pc in pieces])
            c = np.array([pc[1] for pc in pieces])
            sub = cells.solve("diagram", g / 2, domain=loop_c,
                              polygons=True, warm={"generators": g / 2, "shiftedWeights": np.sum(g * g, 1) / 4 + c})
            base = len(par)
            par += [i] * len(pieces)
            polys += [(base + k, l) for k, l in sub["polys"]]
        # flat: one power diagram of all the sites, while double precision allows
        msg = ""
        if flat is not None:
            G, L, fpar, eps = subdivide(flat, args.rule, args.shrink)
            new = cells.solve("diagram", G, domain=PLATE, polygons=True, warm={"generators": G, "shiftedWeights": L})
            if new["ok"] and len(new["volumes"]) == len(par):
                grouped = np.zeros(len(flat["volumes"]))
                np.add.at(grouped, fpar, new["volumes"])
                err = np.max(np.abs(grouped - flat["volumes"]) / np.maximum(flat["volumes"], 1e-300))
                msg = "; one flat power diagram: eps %.1e, children sum to their parent to %.1e" % (eps, err)
                flat = new if err < 1e-8 else None
            else:
                flat = None
            if flat is None:
                msg += " (flat sites beyond double precision from here)"
        areas = {}
        for k, l in polys:
            areas[k] = areas.get(k, 0.0) + abs(cells.polygon_area(l))
        print("level %d: %d cells%s" % (lev, len(par), msg))
        levels.append({"polys": polys, "n": len(par)})
        parents.append(np.array(par))
        cur = polys

    # figure: every level, each cell coloured by its ancestor at level a (the input, or
    # level 1 when the input is a single cell), tinted at random
    rng = np.random.default_rng(3)
    a = 1 if levels[0]["n"] == 1 and len(levels) > 1 else 0
    base = rng.uniform(0.35, 0.9, (levels[a]["n"], 3))
    fig, axes = plt.subplots(1, len(levels), figsize=(3.3 * len(levels), 1.9))
    for k, (ax, r) in enumerate(zip(np.atleast_1d(axes), levels)):
        anc = np.arange(r["n"])
        for j in range(k, a, -1):
            anc = parents[j][anc]
        if k < a:
            colours = [base[0] * 0 + 0.85 for _ in r["polys"]]
        else:
            colours = [np.clip(base[anc[i]] * (0.85 + 0.3 * rng.random()), 0, 1) for i, l in r["polys"]]
        ax.add_collection(PolyCollection([l for i, l in r["polys"]], facecolors=colours, edgecolors="k",
                                         linewidths=0.6 / (1 + k)))
        lo = np.min([l.min(0) for _, l in levels[0]["polys"]], 0)
        hi = np.max([l.max(0) for _, l in levels[0]["polys"]], 0)
        ax.set_xlim(lo[0] - 0.01, hi[0] + 0.01)
        ax.set_ylim(lo[1] - 0.01, hi[1] + 0.01)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("level %d: %d cells" % (k, r["n"]), fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    tag = args.rule + ("-square" if args.square else "")
    fig.savefig(os.path.join(HERE, "runs", "subdivide-%s.pdf" % tag))
    fig.savefig(os.path.join(HERE, "runs", "subdivide-%s.png" % tag), dpi=200)


if __name__ == "__main__":
    main()
