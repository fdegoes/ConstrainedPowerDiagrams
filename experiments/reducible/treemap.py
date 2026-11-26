#!/usr/bin/env python3
"""Hierarchical power-diagram treemap in which every level is ONE power diagram that
reduces to the coarser ones (experiments/reducible/NOTE.md, sections 3-6).

Data: a synthetic 3-level tree (categories > groups > items, power-law sizes), saved as
runs/treemap/data.json.

Level 0: the top categories as a centroidal power diagram of the rectangle with areas
proportional to their totals (solveCells "centroidal").
Each node's cell C is then subdivided by the rule (rule.py): its pit
    phi(x) = max( max_e mu_e d_e(x),  max_j l_j(x) )
has one wedge per edge of C (forced) and one interior piece per child. The wedges are the
padding of the group: a thin ring of width w, with a fixed fraction f of the parent's
area, whose targets are the moments of that ring (wedges only control their first moment
about their edge: area w L_e at distance w/2). The interior pieces are the children, with
target areas = their sizes scaled to the rest of the parent, and target centroids from a
layout: the centroidal power diagram of the core (the inner offset of C by w) with those
areas. The pieces start at the wedge ring (mu_e = 1) plus the core layout's lifted
functions, flattened below the ring (kappa), and are fitted by the softened restricted
joint dual (Rule.solve). Children are then subdivided in turn.

The flat sites of each level follow from the closed-form eps (fractal.flat_level): levels
1 and 2 are built as one power diagram and compared with the hierarchy.

Comparison: the standard nested Voronoi treemap, each node's children as a centroidal
power diagram of the parent polygon with the children's areas (exact areas, no padding),
independently per parent; its final tiling is tested for being one power diagram
(Maxwell-Cremona LP, stress.py).

Writes runs/treemap/{data.json, treemap.pdf/.png, levels.pdf/.png, nested.png, report.txt}.
Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/treemap.py
"""

import argparse
import colorsys
import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.path import Path  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
sys.path.insert(0, os.path.join(HERE, "..", "fracture"))
import cells  # noqa: E402
import stress as T  # noqa: E402
from fractal import flat_level, moments  # noqa: E402
from rule import Rule, edge_lines  # noqa: E402
from subdivide import ccw, clean  # noqa: E402

DOMAIN = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
OUT = os.path.join(HERE, "runs", "treemap")


# ---------------------------------------------------------------- data

def make_tree(rng, top=6, mid=(5, 7), leaves=(4, 8)):
    def size():
        return float(np.round(rng.pareto(1.3) + 1.0, 3))

    tree = {"name": "root", "children": []}
    for a in range(top):
        A = {"name": "c%d" % a, "children": []}
        for b in range(rng.integers(mid[0], mid[1] + 1)):
            B = {"name": "c%d.%d" % (a, b), "children": []}
            for c in range(rng.integers(leaves[0], leaves[1] + 1)):
                B["children"].append({"name": "c%d.%d.%d" % (a, b, c), "size": size()})
            A["children"].append(B)
        tree["children"].append(A)
    return tree


def total(node):
    return node["size"] if "size" in node else sum(total(c) for c in node["children"])


# ---------------------------------------------------------------- geometry

def clip(poly, n, c):
    """The part of the convex polygon with n.x + c <= 0."""
    out = []
    m = len(poly)
    for k in range(m):
        p, q = poly[k], poly[(k + 1) % m]
        sp, sq = n @ p + c, n @ q + c
        if sp <= 0:
            out.append(p)
        if sp * sq < 0:
            out.append(p + sp / (sp - sq) * (q - p))
    return np.array(out)


def offset(loop, w):
    core = loop.copy()
    for n, c in edge_lines(loop):
        core = clip(core, n, c + w)
        if len(core) < 3:
            return None
    return core


def ring_width(loop, frac):
    """w such that the inner offset by w has (1 - frac) of the area."""
    A = cells.polygon_area(loop)
    lo, hi = 0.0, min(abs(n @ moments(loop)[1] + c) for n, c in edge_lines(loop))
    for _ in range(60):
        w = 0.5 * (lo + hi)
        core = offset(loop, w)
        if core is None or cells.polygon_area(core) < (1 - frac) * A:
            hi = w
        else:
            lo = w
    return 0.5 * (lo + hi)


def aspect(loop):
    ev = np.linalg.eigvalsh(moments(ccw(loop))[2])
    return float(np.sqrt(ev[1] / max(ev[0], 1e-300)))


def inside_points(poly, n, rng):
    lo, hi = poly.min(0), poly.max(0)
    path = Path(poly)
    pts = []
    while len(pts) < n:
        c = lo + (hi - lo) * rng.random((4 * n, 2))
        pts += list(c[path.contains_points(c)])
    return np.array(pts[:n])


def layout(poly, sizes, rng):
    """Target centroids: the centroidal power diagram of poly with areas ~ sizes."""
    if len(sizes) == 1:
        return moments(ccw(poly))[1][None, :], None
    for attempt in range(5):
        r = cells.solve("centroidal", inside_points(poly, len(sizes), rng), np.asarray(sizes), domain=ccw(poly),
                        polygons=True, tol=1e-10, lloyd_iter=200)
        if r["ok"]:
            return r["centroids"], r
    raise RuntimeError("layout failed")


# ---------------------------------------------------------------- one subdivision

def subdivide_node(loop, sizes, frac, rng):
    """Fit the rule's pit of the cell to padding + children. Returns the pieces (wedges
    first), the cells, the kinds ('pad' / child index) and the fit residuals."""
    loop = clean(ccw(loop))
    A = cells.polygon_area(loop)
    lines = edge_lines(loop)
    m = len(lines)
    w = ring_width(loop, frac)
    core = offset(loop, w)
    Acore = cells.polygon_area(core)
    # wedge targets: a ring of width w (moment only matters)
    Vb, Cb = [], []
    for k, (n, c) in enumerate(lines):
        a, b = loop[k], loop[(k + 1) % m]
        L = np.linalg.norm(b - a)
        Vb.append(w * L)
        Cb.append(0.5 * (a + b) - 0.5 * w * n)
    # children targets: areas ~ sizes in the core, centroids from the core layout
    sizes = np.asarray(sizes, float)
    Vc = sizes / sizes.sum() * (A - np.sum(Vb))
    Cc, lay = layout(core, Vc * Acore / Vc.sum(), rng)
    Vbar = np.concatenate([Vb, Vc])
    Cbar = np.vstack([np.array(Cb), Cc])
    # start: wedges mu = 1, children = the core layout's lifted functions, flattened below
    # the ring depth -w on the core and kept < 0 on the boundary of the cell
    th = [1.0] * m
    if lay is not None:
        gen, lam = lay["generators"], lay["shiftedWeights"]
    else:
        gen, lam = Cc, np.zeros(1)
    a_v = 2 * loop @ gen.T - np.sum(gen * gen, 1)[None, :] + lam[None, :]
    a_c = 2 * core @ gen.T - np.sum(gen * gen, 1)[None, :] + lam[None, :]
    m0 = a_c.max(1).min()
    kappa = 0.3 * w / max(a_v.max(1).max() - m0, 1e-300)
    for p, l in zip(gen, lam):
        th += [kappa * 2 * p[0], kappa * 2 * p[1], kappa * (-p @ p + l - m0) - w * 0.98]
    rule = Rule(loop, len(sizes))
    th, sub, res, its = rule.solve(np.array(th), Vbar, Cbar)
    sub = rule.cells(th, polygons=True)
    pieces = [(z[:2].copy(), float(z[2])) for z in rule.pieces(th)]
    kinds = ["pad"] * m + list(range(len(sizes)))
    item_err = np.max(np.abs(sub["volumes"][m:] - Vc) / Vc)
    return pieces, sub, kinds, res, item_err, w


# ---------------------------------------------------------------- treemap

def build(tree, frac, rng, log, max_depth=2):
    tops = tree["children"]
    V0 = np.array([total(t) for t in tops])
    for attempt in range(5):
        lev0 = cells.solve("centroidal", inside_points(DOMAIN, len(tops), rng), V0, domain=DOMAIN, polygons=True,
                           tol=1e-11, lloyd_iter=300)
        if lev0["ok"]:
            break
    # per level: list of cells (loop, node or None for padding, top index, depth)
    cur = [(l, tops[i], i, 0) for i, l in lev0["polys"]]
    flat, levels, stats = lev0, [cur], {"fits": 0, "fail": 0, "item_err": [], "fit_res": []}
    flat_order = [cur[[c[0] is l for c in cur].index(True)] for _, l in lev0["polys"]]  # by flat index
    flat_order = [None] * len(lev0["volumes"])
    for k, (i, l) in enumerate(lev0["polys"]):
        flat_order[i] = (l, tops[i], i, 0)
    for depth in range(1, max_depth + 1):
        nxt, pits, nxt_flat = [], {}, []
        for fi, cell in enumerate(flat_order):
            loop, node, top, d = cell
            if node is None or "children" not in node:
                pits[fi] = [(np.zeros(2), 0.0)]
                nxt_flat.append(cell)
                nxt.append(cell)
                continue
            kids = node["children"]
            pieces, sub, kinds, res, item_err, w = subdivide_node(loop, [total(c) for c in kids], frac, rng)
            stats["fits"] += 1
            stats["item_err"].append(item_err)
            stats["fit_res"].append(Rule.score(res))
            if item_err > 1e-6:
                stats["fail"] += 1
            pits[fi] = pieces
            polys = {}
            for k, l in sub["polys"]:
                polys.setdefault(k, l)
            for k, kind in enumerate(kinds):
                child = (polys.get(k), None if kind == "pad" else kids[kind], top, depth)
                nxt_flat.append(child)
                if child[0] is not None:
                    nxt.append(child)
        # flat check
        msg = ""
        lp_faces = [c[0] for c in nxt]
        if flat is not None and len(pits) == len(flat["volumes"]):
            G, L, par, eps = flat_level(flat, pits)
            f2 = cells.solve("diagram", G, domain=DOMAIN, polygons=True, warm={"generators": G, "shiftedWeights": L})
            if f2["ok"]:
                grouped = np.zeros(len(flat["volumes"]))
                np.add.at(grouped, par, f2["volumes"])
                err = np.max(np.abs(grouped - flat["volumes"]) / np.maximum(flat["volumes"], 1e-300))
                hier = np.array([cells.polygon_area(ccw(c[0])) if c[0] is not None else 0.0 for c in nxt_flat])
                herr = np.max(np.abs(f2["volumes"] - hier)) / np.sum(hier)
                msg = ("one flat power diagram (eps %.1e): children sum to parents to %.1e, cells match the "
                       "hierarchy to %.1e (of the domain)" % (eps, err, herr))
                flat = f2 if err < 1e-7 else None
                if flat is not None:
                    lp_faces = [l for _, l in f2["polys"]]  # certify the flat diagram itself
            else:
                msg, flat = "flat build failed", None
        # certificate on this level's (hierarchical) tiling
        try:
            P, edges = T.build_graph([T.ccw(clean(ccw(l))) for l in lp_faces])
            wst, dim = T.stress(P, edges)
            msg += "; Maxwell-Cremona LP: %s (stress dim %d)" % ("power diagram" if wst is not None else
                                                              "no positive stress found", dim)
        except ValueError as e:
            msg += "; LP: graph error"
        log("level %d: %d cells; %s" % (depth, len(nxt), msg))
        levels.append(nxt)
        flat_order = nxt_flat
    return levels, stats


def nested(tree, rng):
    """Standard nested Voronoi treemap: centroidal power diagrams with exact areas, per parent."""
    tops = tree["children"]
    V0 = np.array([total(t) for t in tops])
    lev0 = cells.solve("centroidal", inside_points(DOMAIN, len(tops), rng), V0, domain=DOMAIN, polygons=True,
                       tol=1e-11, lloyd_iter=300)
    cur = [(l, tops[i], i) for i, l in lev0["polys"]]
    for depth in (1, 2):
        nxt = []
        for loop, node, top in cur:
            kids = node["children"]
            sizes = np.array([total(c) for c in kids])
            r = None
            for attempt in range(5):
                r = cells.solve("centroidal", inside_points(ccw(loop), len(kids), rng), sizes, domain=ccw(loop),
                                polygons=True, tol=1e-11, lloyd_iter=200)
                if r["ok"]:
                    break
            for k, l in r["polys"]:
                nxt.append((l, kids[k], top))
        cur = nxt
    return cur


def render(path, levels_cells, title=None, show_levels=False):
    hues = {}
    rng = np.random.default_rng(2)
    final = levels_cells[-1]
    fig = plt.figure(figsize=(8, 4.1))
    ax = fig.add_axes([0, 0, 1, 1])
    polys, cols = [], []
    for c in final:
        loop, node, top = c[0], c[1], c[2]
        d = c[3] if len(c) > 3 else 2
        hues.setdefault(top, (top * 0.618) % 1.0)
        polys.append(loop)
        if node is None:
            cols.append((0.15, 0.14, 0.13))
        else:
            cols.append(colorsys.hls_to_rgb(hues[top], 0.5 + 0.1 * d + 0.08 * rng.random(), 0.6))
    ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=[(0.15, 0.14, 0.13)] * len(cols),
                                     linewidths=0.3))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(path + ".png", dpi=170)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frac", type=float, default=0.06, help="padding fraction of each parent")
    ap.add_argument("--seed", type=int, default=4)
    ap.add_argument("--levels", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    tree = make_tree(rng)
    with open(os.path.join(OUT, "data.json"), "w") as f:
        json.dump(tree, f, indent=1)
    nleaves = sum(len(b["children"]) for a in tree["children"] for b in a["children"])
    lines = []

    def log(s):
        print(s)
        lines.append(s)

    log("data: %d categories, %d groups, %d items" % (len(tree["children"]),
                                                      sum(len(a["children"]) for a in tree["children"]), nleaves))
    levels, st = build(tree, args.frac, rng, log, args.levels)
    if args.levels < 2:
        return
    final = levels[-1]
    items = [c for c in final if c[1] is not None]
    pads = [c for c in final if c[1] is None]
    A_items = np.array([cells.polygon_area(ccw(c[0])) for c in items])
    sizes = np.array([c[1]["size"] for c in items])
    prop = A_items / A_items.sum() / (sizes / sizes.sum())
    asp = np.array([aspect(c[0]) for c in items])
    A_pad = sum(cells.polygon_area(ccw(c[0])) for c in pads)
    log("ours: %d fits, %d with item area error > 1e-6; item area error per fit: median %.1e, max %.1e" % (
        st["fits"], st["fail"], np.median(st["item_err"]), np.max(st["item_err"])))
    log("ours: final items %d, area / (size share) in [%.4f, %.4f]; padding %.1f%% of the domain; "
        "item aspect median %.2f, 90%% %.2f, max %.2f" % (len(items), prop.min(), prop.max(), 100 * A_pad / 2.0,
                                                          np.median(asp), np.quantile(asp, 0.9), asp.max()))
    faces = [T.ccw(clean(ccw(c[0]))) for c in final]
    try:
        P, edges = T.build_graph(faces)
        w, dim = T.stress(P, edges)
        log("ours: final tiling (%d faces) %s a power diagram (stress space dim %d)" % (
            len(faces), "IS" if w is not None else "is NOT", dim))
    except ValueError as e:
        log("ours: final tiling: graph error %s" % str(e)[:60])
    render(os.path.join(OUT, "treemap"), levels)

    # levels figure
    fig, axs = plt.subplots(1, 3, figsize=(12, 2.2))
    for ax, lev, t in zip(axs, levels, ["level 0: categories", "level 1: groups (+ padding)",
                                        "level 2: items (+ padding)"]):
        cols = [((0.15, 0.14, 0.13) if c[1] is None else colorsys.hls_to_rgb((c[2] * 0.618) % 1, 0.55, 0.6))
                for c in lev]
        ax.add_collection(PolyCollection([c[0] for c in lev], facecolors=cols, edgecolors="k", linewidths=0.3))
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(t, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "levels.png"), dpi=170)
    fig.savefig(os.path.join(OUT, "levels.pdf"))
    plt.close(fig)

    # comparison: nested Voronoi treemap
    nest = nested(tree, rng)
    An = np.array([cells.polygon_area(ccw(c[0])) for c in nest])
    sn = np.array([c[1]["size"] for c in nest])
    propn = An / An.sum() / (sn / sn.sum())
    aspn = np.array([aspect(c[0]) for c in nest])
    log("nested: items %d, area / (size share) in [%.4f, %.4f]; aspect median %.2f, 90%% %.2f, max %.2f" % (
        len(nest), propn.min(), propn.max(), np.median(aspn), np.quantile(aspn, 0.9), aspn.max()))
    facesn = [T.ccw(clean(ccw(c[0]))) for c in nest]
    try:
        P, edges = T.build_graph(facesn)
        w, dim = T.stress(P, edges)
        log("nested: final tiling (%d faces) %s a power diagram (stress space dim %d)" % (
            len(facesn), "IS" if w is not None else "is NOT", dim))
    except ValueError as e:
        log("nested: final tiling is not an edge-to-edge tiling (T-junctions): not a power diagram")
    render(os.path.join(OUT, "nested"), [[(c[0], c[1], c[2], 2) for c in nest]])
    with open(os.path.join(OUT, "report.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
