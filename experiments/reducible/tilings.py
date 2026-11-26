#!/usr/bin/env python3
"""Self-similar subdivisions of regular tilings (experiments/reducible/NOTE.md, sections
3-5): a regular tiling of the rectangle [0, 2] x [0, 1] (squares, hexagons or triangles,
each the Voronoi diagram of a lattice), refined recursively by the rule
    A = A~ + eps Phi,   Phi = phi_I in each cell, a convex pit vanishing on its boundary,
so that every level is one power diagram that reduces to all the coarser ones.

The pit of a cell is one wedge per edge, mu_e d_e with mu_e = 1 (a thin ring of "grout",
the cell minus its inner offset polygon Q at depth h = ring * inradius), plus interior
pieces l_j < 0 on the boundary that split the core Q:
  nest       one constant piece -h: the core is Q (a scaled copy of a regular cell)
  cornercut  -h, and one piece per vertex q_k of Q, -h + kappa l_k with l_k the signed
             distance to the line through the midpoints of the two edges of Q at q_k
             (positive towards q_k): the core splits into its midpoint polygon and one
             corner triangle per vertex (a triangle into 4 similar triangles, a square into
             a square rotated by 45 degrees and 4 right triangles, a hexagon into a hexagon
             rotated by 30 degrees and 6 triangles). The half-planes beyond the midlines
             are disjoint inside Q, which makes this a max of affine pieces.
  grid2      a parallelogram: -h + kappa (s n_1 + t n_2).x (s, t = +-1, n_1, n_2 the
             normals of two adjacent edges): max = -h + kappa (|n_1.x| + |n_2.x|), the
             2 x 2 grid of 4 similar parallelograms
  rhombi3    a hexagon: -h + kappa u_k.x, u_k towards the vertices q_0, q_2, q_4 of Q:
             3 rhombi (tumbling blocks)
kappa is small (kr h over the largest value of the piece at the cell's vertices), which
keeps every interior piece below 0 on the boundary (the rule) and the core within a hair
of Q. Each cell is evaluated in normalized coordinates (centroid at 0, area 1), and the
children are the power diagram of its pit in the cell (exact by reducibility), so the
depth is not limited by the flat sites; levels 1-2 are also built as one flat set of sites
(closed-form eps, fractal.flat_level) and compared child by child, and checked with the
Maxwell-Cremona LP (stress.py).

Designs (--design):
  gasket    a big triangle tiled by 16 triangles; cornercut, refining only the 3 corner
            triangles (Sierpinski gasket)
  blocks    hexagons; rhombi3, then grid2 on every rhombus (tumbling blocks)
  diamonds  squares; cornercut on every non-grout child (alternating 45-degree rotations)
  hexstars  hexagons; cornercut on every non-grout child (30-degree rotations, stars)

Writes runs/tilings/<design>.png/.pdf and a gallery runs/tilings/gallery.png/.pdf.
Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/tilings.py [--design all]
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
import stress as T  # noqa: E402
from fractal import flat_level, moments  # noqa: E402
from subdivide import ccw, clean  # noqa: E402

DOMAIN = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
OUT = os.path.join(HERE, "runs", "tilings")


# --------------------------------------------------------------------------- tilings
def merged_polys(res):
    """Cell -> polygon; a cell that comes back as several loops (pieces of its clipped
    boundary) is convex, so its polygon is the convex hull of all of them."""
    from scipy.spatial import ConvexHull
    acc = {}
    for k, l in res["polys"]:
        acc.setdefault(k, []).append(np.asarray(l))
    out = {}
    for k, ls in acc.items():
        if len(ls) == 1:
            out[k] = ls[0]
        else:
            P = np.vstack(ls)
            out[k] = P[ConvexHull(P).vertices]
    return out


def lattice(kind, size):
    """Sites whose Voronoi diagram is the regular tiling of the given kind."""
    pts = []
    if kind == "square":
        for i in range(int(round(2 / size))):
            for j in range(int(round(1 / size))):
                pts.append(((i + 0.5) * size, (j + 0.5) * size))
    elif kind == "hexagon":
        dy = size * np.sqrt(3) / 2
        for j in range(-1, int(1 / dy) + 2):
            for i in range(-1, int(2 / size) + 2):
                pts.append(((i + 0.5 * (j % 2)) * size + 0.13 * size, j * dy + 0.21 * size))
    elif kind == "triangle":
        # the honeycomb: Voronoi cells are equilateral triangles of side size
        a = size / np.sqrt(3)  # circumradius of the triangles = distance between sites
        dx, dy = size, size * np.sqrt(3) / 2
        for j in range(-1, int(1 / dy) + 2):
            for i in range(-1, int(2 / dx) + 2):
                x0 = i * dx + 0.5 * dx * (j % 2) + 0.07 * size
                y0 = j * dy + 0.11 * size
                pts.append((x0, y0 + a / 2))
                pts.append((x0 + dx / 2, y0 + dy - a / 2))
    pts = np.array(pts)
    keep = (pts[:, 0] > 0) & (pts[:, 0] < 2) & (pts[:, 1] > 0) & (pts[:, 1] < 1)
    return pts[keep]


BIG_TRIANGLE = np.array([[0.0, 0.0], [2.0, 0.0], [1.0, np.sqrt(3)]])


def triangle_sites(tri, k):
    """Centroids of the k^2 triangles of the regular subdivision of a triangle: their
    Voronoi diagram in the triangle is that subdivision (the honeycomb's cells)."""
    a, b, c = tri
    u, v = (b - a) / k, (c - a) / k
    pts = []
    for i in range(k):
        for j in range(k - i):
            p0 = a + i * u + j * v
            pts.append(p0 + (u + v) / 3)                  # upward triangle
            if i + j < k - 1:
                pts.append(p0 + 2 * (u + v) / 3)          # downward triangle
    return np.array(pts)


def base_diagram(kind, size, domain):
    q = triangle_sites(domain, int(round(2 / size))) if kind == "bigtriangle" else lattice(kind, size)
    res = cells.solve("diagram", q, domain=domain, polygons=True,
                      warm={"generators": q, "shiftedWeights": np.zeros(len(q))})
    assert res["ok"], res["stderr"]
    return res


# --------------------------------------------------------------------------- rules
def strict_clean(loop, tol=1e-7):
    """clean(), then drop vertices whose two edges are parallel to a relative tol (two
    wedges on one line would be the same piece)."""
    loop = clean(ccw(loop))
    changed = True
    while changed and len(loop) > 3:
        changed = False
        m = len(loop)
        for k in range(m):
            a, b, c = loop[k - 1], loop[k], loop[(k + 1) % m]
            u, v = b - a, c - b
            if abs(u[0] * v[1] - u[1] * v[0]) < tol * np.linalg.norm(u) * np.linalg.norm(v):
                loop = np.delete(loop, k, axis=0)
                changed = True
                break
    return loop


def normalize(loop):
    loop = strict_clean(loop)
    A, cen, _ = moments(loop)
    s = np.sqrt(A)
    return (loop - cen) / s, cen, s


def edge_lines(loop):
    out = []
    for k in range(len(loop)):
        a, b = loop[k], loop[(k + 1) % len(loop)]
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([t[1], -t[0]])
        out.append((n, -n @ a))
    return out


def offset_polygon(loop, h):
    """Vertices of {d_e <= -h for every edge} (consecutive offset lines intersected)."""
    lines = edge_lines(loop)
    m = len(lines)
    Q = []
    for k in range(m):
        (n1, c1), (n2, c2) = lines[k - 1], lines[k]
        A = np.array([n1, n2])
        Q.append(np.linalg.solve(A, [-h - c1, -h - c2]))
    return np.array(Q)


def is_parallelogram(loop, tol=1e-6):
    if len(loop) != 4:
        return False
    return np.linalg.norm((loop[1] - loop[0]) - (loop[2] - loop[3])) < tol * np.linalg.norm(loop[1] - loop[0])


def pit(loopn, rule, ring, kr):
    """Pieces (g, c, kind) of the pit of a normalized cell (centroid 0, area 1)."""
    lines = edge_lines(loopn)
    pieces = [(n, c, "grout") for n, c in lines]
    depth = min(abs(c) for n, c in lines)  # distance from the centroid to the edges
    h = ring * depth
    Q = offset_polygon(loopn, h)
    m = len(Q)

    def cap(fun):
        """kappa = kr h / max over the cell's vertices of the positive part of fun."""
        worst = max(max(fun(v), 0.0) for v in loopn)
        return kr * h / max(worst, 1e-300)

    if rule == "nest":
        pieces.append((np.zeros(2), -h, "core"))
    elif rule == "cornercut":
        pieces.append((np.zeros(2), -h, "core"))
        lk = []
        for k in range(m):
            mprev, mnext = (Q[k - 1] + Q[k]) / 2, (Q[k] + Q[(k + 1) % m]) / 2
            d = mnext - mprev
            u = np.array([d[1], -d[0]]) / np.linalg.norm(d)
            if u @ (Q[k] - mnext) < 0:
                u = -u
            lk.append((u, -u @ mnext))
        kappa = min(cap(lambda v, u=u, c=c: u @ v + c) for u, c in lk)
        for u, c in lk:
            pieces.append((kappa * u, -h + kappa * c, "corner"))
    elif rule == "grid2":
        n1, n2 = lines[0][0], lines[1][0]
        kappa = cap(lambda v: abs(n1 @ v) + abs(n2 @ v))
        for s in (1, -1):
            for t in (1, -1):
                pieces.append((kappa * (s * n1 + t * n2), -h, "rhomb"))
    elif rule == "rhombi3":
        us = [Q[k] / np.linalg.norm(Q[k]) for k in (0, 2, 4)]
        kappa = cap(lambda v: max(u @ v for u in us))
        for u in us:
            pieces.append((kappa * u, -h, "rhomb"))
    else:
        raise ValueError(rule)
    return pieces


DESIGNS = {
    # base tiling, tile size, levels, ring, rule(kind, nverts, parallelogram), refine kinds
    "gasket": dict(base="bigtriangle", domain=BIG_TRIANGLE, size=0.5, levels=5, ring=0.10, decay=0.75,
                   rule=lambda kind, m, par: "cornercut", refine={"base", "corner"}),
    "blocks": dict(base="hexagon", size=0.25, levels=3, regular_only=6, ring=0.07, decay=0.85,
                   rule=lambda kind, m, par: "rhombi3" if (kind == "base" and m == 6) else
                   ("grid2" if par else "cornercut"), refine={"base", "rhomb", "core", "corner"}),
    "diamonds": dict(base="square", size=0.5, levels=4, ring=0.06, decay=0.85,
                     rule=lambda kind, m, par: "cornercut", refine={"base", "core", "corner"}),
    "hexstars": dict(base="hexagon", size=0.25, levels=3, regular_only=6, ring=0.06, decay=0.85,
                     rule=lambda kind, m, par: "cornercut", refine={"base", "core", "corner"}),
}


# --------------------------------------------------------------------------- hierarchy
class Cell:
    __slots__ = ("loop", "kind", "depth", "colour", "orient")

    def __init__(self, loop, kind, depth, colour, orient=0.0):
        self.loop, self.kind, self.depth, self.colour, self.orient = loop, kind, depth, colour, orient


def children_of(cell, design, lev, rng):
    """(pieces in absolute coordinates, child cells or None for empty) of a cell; a leaf
    gives the single zero piece and itself."""
    loop = cell.loop
    if (cell.kind not in design["refine"] or loop is None or len(clean(ccw(loop))) < 3
            or cells.polygon_area(ccw(loop)) < 1e-14):
        return [(np.zeros(2), 0.0)], [cell]
    loopn, cen, s = normalize(loop)
    rule = design["rule"](cell.kind, len(loopn), is_parallelogram(loopn))
    pieces = pit(loopn, rule, design["ring"] * design["decay"] ** (lev - 1), 0.2)
    g = np.array([p[0] for p in pieces])
    c = np.array([p[1] for p in pieces])
    gen = g / 2
    sub = cells.solve("diagram", gen, domain=loopn, polygons=True,
                      warm={"generators": gen, "shiftedWeights": np.sum(gen * gen, 1) + c})
    if not sub["ok"]:
        raise RuntimeError(sub["stderr"])
    polys = merged_polys(sub)
    kids = []
    for k, (gk, ck, kind) in enumerate(pieces):
        l = polys.get(k)
        col = colour_of(cell, kind, k, l, rng)
        kids.append(None if l is None else Cell(cen + s * l, kind, lev, col))
    # absolute pieces: phi(x) = s phi'((x - cen) / s) = g.(x - cen) + s c
    absp = [(gk, s * ck - gk @ cen) for gk, ck, _ in pieces]
    return absp, kids


def colour_of(parent, kind, k, l, rng):
    if kind == "grout":
        return np.array([0.10, 0.09, 0.09])
    h, li, sa = colorsys.rgb_to_hls(*parent.colour) if parent.kind != "grout" else (0.0, 0.5, 0.5)
    if kind == "rhomb" and l is not None:
        # tumbling blocks: shade by orientation of the long diagonal
        d = l[np.argmax(np.linalg.norm(l, axis=1))]
        ang = np.degrees(np.arctan2(d[1], d[0])) % 180
        shade = [0.78, 0.55, 0.35][int(((ang + 30) % 180) // 60)]
        return np.array(colorsys.hls_to_rgb(h, shade, sa))
    if kind == "core":
        li = 0.25 + 0.6 * ((li + 0.17) % 0.6)
    elif kind == "corner":
        h = (h + 0.04 * rng.standard_normal()) % 1
        li = np.clip(li + 0.08 * rng.standard_normal(), 0.3, 0.85)
    return np.array(colorsys.hls_to_rgb(h, li, sa))


def set_lp_domain(domain):
    """stress.py's boundary test is for the 2 x 1 plate: point it at this domain."""
    edges = [(domain[k], domain[(k + 1) % len(domain)]) for k in range(len(domain))]

    def on_boundary(v, eps=1e-9):
        for a, b in edges:
            d = b - a
            t = np.clip((v - a) @ d / (d @ d), 0, 1)
            if np.linalg.norm(a + t * d - v) < eps:
                return True
        return False
    T.on_boundary = on_boundary


def lp_check(label, faces, domain):
    """Maxwell-Cremona: a positive equilibrium stress exists, and the lifted sites give
    back the cells (built on this domain)."""
    P, edges = T.build_graph(faces)
    w, dim = T.stress(P, edges)
    if w is None:
        print("%s: %d faces, NOT a power diagram (no positive stress)" % (label, len(faces)))
        return
    gen, lam = T.lift(P, edges, w, len(faces))
    res = cells.solve("diagram", gen, domain=domain, warm={"generators": gen, "shiftedWeights": lam})
    A = np.array([abs(cells.polygon_area(f)) for f in faces])
    err = np.max(np.abs(res["volumes"] - A) / A) if res["ok"] else np.inf
    print("%s: %d faces, stress space dim %d, positive stress: power diagram; lifted sites give the cells "
          "back to %.1e" % (label, len(faces), dim, err))


def run(name, design, verify=True, rng=None):
    rng = rng or np.random.default_rng(3)
    domain = design.get("domain", DOMAIN)
    set_lp_domain(domain)
    base = base_diagram(design["base"], design["size"], domain)
    loops = merged_polys(base)
    level = []
    for i in range(len(base["generators"])):
        hue = rng.random()
        l = loops.get(i)
        kind = "base"
        if design.get("regular_only") and l is not None:
            # clipped boundary cells are a dark frame, left unrefined
            ln = strict_clean(l)
            e = np.linalg.norm(np.roll(ln, -1, 0) - ln, axis=1)
            if len(ln) != design["regular_only"] or e.max() > 1.001 * e.min():
                kind = "frame"
        col = np.array(colorsys.hls_to_rgb(hue, 0.6, 0.55)) if kind == "base" else np.array([0.10, 0.09, 0.09])
        level.append(Cell(l, kind, 0, col))
    print("%s: %d base cells (%s)" % (name, len(level), design["base"]))
    if verify:
        lp_check("  level 0", [ccw(l) for _, l in base["polys"]], domain)
    flat = base
    for lev in range(1, design["levels"] + 1):
        pits, nxt = {}, []
        for i, cell in enumerate(level):
            if cell is None:
                pits[i] = [(np.zeros(2), 0.0)]
                nxt.append(None)
                continue
            absp, kids = children_of(cell, design, lev, rng)
            pits[i] = absp
            nxt += kids
        msg = ""
        if verify and flat is not None and lev <= 2:
            G, L, par, eps = flat_level(flat, pits)
            f2 = cells.solve("diagram", G, domain=domain, polygons=True, warm={"generators": G, "shiftedWeights": L})
            hier = np.array([0.0 if c is None else abs(cells.polygon_area(c.loop)) for c in nxt])
            err = (np.max(np.abs(f2["volumes"] - hier)) / abs(cells.polygon_area(domain))) if f2["ok"] else np.inf
            msg = "; one flat power diagram (eps %.1e): each child's area as the hierarchy's to %.1e of the domain" % (
                eps, err)
            flat = f2 if err < 1e-8 else None
        n_live = sum(c is not None for c in nxt)
        print("  level %d: %d cells%s" % (lev, n_live, msg))
        if verify and lev == 1:
            lp_check("  level 1", [ccw(c.loop) for c in nxt if c is not None], domain)
        level = nxt
    return [c for c in level if c is not None]


def draw(ax, leaves, title=None, domain=DOMAIN):
    ax.add_collection(PolyCollection([c.loop for c in leaves], facecolors=[c.colour for c in leaves],
                                     edgecolors=[c.colour for c in leaves], linewidths=0.08))
    ax.set_xlim(domain[:, 0].min(), domain[:, 0].max())
    ax.set_ylim(domain[:, 1].min(), domain[:, 1].max())
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--design", default="all", choices=["all"] + sorted(DESIGNS))
    ap.add_argument("--levels", type=int, default=None)
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    names = sorted(DESIGNS) if args.design == "all" else [args.design]
    results = {}
    for name in names:
        d = dict(DESIGNS[name])
        if args.levels:
            d["levels"] = args.levels
        leaves = run(name, d, verify=not args.no_verify)
        results[name] = leaves
        dom = d.get("domain", DOMAIN)
        fig = plt.figure(figsize=(10, 10 * np.ptp(dom[:, 1]) / np.ptp(dom[:, 0])))
        ax = fig.add_axes([0, 0, 1, 1])
        draw(ax, leaves, domain=dom)
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=220)
        fig.savefig(os.path.join(OUT, name + ".pdf"))
        plt.close(fig)
        print("  %d leaves -> %s" % (len(leaves), os.path.join(OUT, name + ".png")))
    if len(results) > 1:
        fig, axes = plt.subplots(2, 2, figsize=(12, 6.3))
        for ax, (name, leaves) in zip(axes.ravel(), results.items()):
            draw(ax, leaves, "%s (%d cells)" % (name, len(leaves)), DESIGNS[name].get("domain", DOMAIN))
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "gallery.png"), dpi=200)
        fig.savefig(os.path.join(OUT, "gallery.pdf"))
        plt.close(fig)


if __name__ == "__main__":
    main()
