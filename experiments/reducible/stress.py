#!/usr/bin/env python3
"""Subdivision rules for power diagrams by Maxwell-Cremona (experiments/reducible/NOTE.md).

A tiling of the (convex) domain by convex polygons is a power diagram iff its interior
edges carry an equilibrium stress w_e > 0: at every vertex inside the domain,
    sum_e w_e (u_e - v) = 0
over the edges e = (v, u_e) at v (vertices on the domain boundary are free). Given such
a stress, the lifted affine functions a_f(x) = 2 p_f.x - |p_f|^2 + lambda_f follow face
by face, across each edge (p, q) from face f to face g:
    a_g(x) = a_f(x) + w_e J(q - p).(x - p),
with J(q - p) the normal of the edge pointing into g (its length is the edge length).

A refinement rule (new cracks in the coarse cells) is admissible iff the LP
    find w >= 1 on all interior edges of the refined tiling, in equilibrium
is feasible; the lifted functions then give its generators and weights, which are
checked by building their power diagram (solveCells "diagram") and comparing the cells.

Usage: external/bourne/.venv/bin/python -I experiments/reducible/stress.py
"""

import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linprog  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
import cells  # noqa: E402
import refine as R  # noqa: E402

TOL = 1e-9


def on_boundary(v):
    return R.on_boundary(v, 1e-9)


def build_graph(faces):
    """Vertices, interior edges (v, u, face_left_of_v_to_u, face_right) of a tiling given
    by polygons (counter-clockwise), splitting edges at vertices of other faces that lie
    on them (T-junctions and crossings)."""
    pts = []

    def vid(p):
        for k, q in enumerate(pts):
            if abs(q[0] - p[0]) < TOL and abs(q[1] - p[1]) < TOL:
                return k
        pts.append(np.array(p, float))
        return len(pts) - 1

    loops = [[vid(p) for p in f] for f in faces]
    P = np.array(pts)
    # split polygon edges at vertices lying on them
    split = []
    for loop in loops:
        out = []
        for a, b in zip(loop, loop[1:] + loop[:1]):
            out.append(a)
            d = P[b] - P[a]
            L2 = d @ d
            mids = []
            for k in range(len(P)):
                if k in (a, b):
                    continue
                t = (P[k] - P[a]) @ d / L2
                if TOL < t < 1 - TOL and abs(d[0] * (P[k] - P[a])[1] - d[1] * (P[k] - P[a])[0]) < TOL * np.sqrt(L2):
                    mids.append((t, k))
            out += [k for _, k in sorted(mids)]
        split.append(out)
    half = {}
    for f, loop in enumerate(split):
        for a, b in zip(loop, loop[1:] + loop[:1]):
            half[(a, b)] = f  # face f is on the left of a -> b (counter-clockwise)
    edges = []
    for (a, b), f in half.items():
        g = half.get((b, a))
        if g is not None and a < b:
            edges.append((a, b, f, g))
        elif g is None and not (on_boundary(P[a]) and on_boundary(P[b])):
            raise ValueError("edge %s-%s has one face but is not on the boundary (T-junction?)" % (P[a], P[b]))
    return P, edges


def stress(P, edges):
    """An equilibrium stress w >= 1 on all edges, or None (and the dimension of the space
    of equilibrium stresses)."""
    interior = [k for k in range(len(P)) if not on_boundary(P[k])]
    row = {k: i for i, k in enumerate(interior)}
    A = np.zeros((2 * len(interior), len(edges)))
    for e, (a, b, f, g) in enumerate(edges):
        for v, u in ((a, b), (b, a)):
            if v in row:
                A[2 * row[v]:2 * row[v] + 2, e] += P[u] - P[v]
    dim = len(edges) - np.linalg.matrix_rank(A) if len(interior) else len(edges)
    res = linprog(np.ones(len(edges)), A_eq=A, b_eq=np.zeros(len(A)), bounds=[(1, None)] * len(edges),
                  method="highs")
    return (res.x if res.status == 0 else None), dim


def lift(P, edges, w, nfaces):
    """Generators and shifted weights of the lifted affine functions (face 0: a = 0)."""
    grad = [None] * nfaces
    const = [None] * nfaces
    grad[0], const[0] = np.zeros(2), 0.0
    adj = [[] for _ in range(nfaces)]
    for e, (a, b, f, g) in enumerate(edges):
        adj[f].append((g, a, b, w[e]))
        adj[g].append((f, a, b, w[e]))
    stack = [0]
    while stack:
        f = stack.pop()
        for g, a, b, we in adj[f]:
            if grad[g] is not None:
                continue
            p, q = P[a], P[b]
            n = np.array([-(q - p)[1], (q - p)[0]])  # J(q - p)
            # orient into g: g is on the side where a_g > a_f, i.e. away from f
            if f == edges_left(a, b, edges):
                n = -n
            grad[g] = grad[f] + we * n
            const[g] = const[f] - we * n @ p
            stack.append(g)
    gen = np.array(grad) / 2
    lam = np.array(const) + np.sum(gen * gen, 1)
    return gen, lam


def edges_left(a, b, edges):
    for (x, y, f, g) in edges:
        if (x, y) == (a, b):
            return f
        if (x, y) == (b, a):
            return g
    raise KeyError


def area(loop):
    return abs(cells.polygon_area(np.asarray(loop)))


def test(name, faces, ax=None):
    P, edges = build_graph(faces)
    w, dim = stress(P, edges)
    msg = "%-34s %3d faces %3d edges, stress space dim %d: " % (name, len(faces), len(edges), dim)
    if w is None:
        print(msg + "NOT a power diagram (no positive stress)")
        ok = False
    else:
        gen, lam = lift(P, edges, w, len(faces))
        res = cells.solve("diagram", gen, domain=R.PLATE, warm={"generators": gen, "shiftedWeights": lam})
        A = np.array([area(f) for f in faces])
        err = np.max(np.abs(res["volumes"] - A) / A) if res["ok"] else np.inf
        print(msg + "power diagram; lifted sites reproduce the cells to %.1e" % err)
        ok = err < 1e-8
    if ax is not None:
        rng = np.random.default_rng(1)
        for f in faces:
            ax.add_patch(Polygon(f, closed=True, fc=rng.uniform(0.5, 0.95, 3), ec="k", lw=0.4))
        ax.set_xlim(-0.01, 2.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("%s: %s" % (name, "yes" if ok else "no"), fontsize=8)
    return ok


def ccw(poly):
    poly = np.asarray(poly, float)
    return poly if cells.polygon_area(poly) > 0 else poly[::-1]


def split_by_line(poly, a, n):
    """The two parts of a convex polygon on either side of the line n.(x - a) = 0."""
    s = (poly - a) @ n
    parts = [[], []]
    m = len(poly)
    for k in range(m):
        p, q, sp, sq = poly[k], poly[(k + 1) % m], s[k], s[(k + 1) % m]
        for side, sign in ((0, 1), (1, -1)):
            if sign * sp >= -1e-14:
                parts[side].append(p)
        if sp * sq < 0:
            x = p + sp / (sp - sq) * (q - p)
            parts[0].append(x)
            parts[1].append(x)
    return [ccw(np.array(pp)) for pp in parts if len(pp) >= 3 and area(pp) > 1e-12]


def main():
    coarse = R.coarse_diagram()
    polys = R.polys_of(coarse)
    n = len(polys)
    base = [ccw(polys[i]) for i in range(n)]
    interior = [J for J, l in polys.items() if not any(R.on_boundary(v) for v in l)]
    I = max(interior, key=lambda k: coarse["volumes"][k])
    cI = coarse["centroids"][I]
    loop = base[I]
    others = [base[k] for k in range(n) if k != I]
    m = len(loop)

    fig, axes = plt.subplots(2, 4, figsize=(13, 3.6))
    axes = axes.ravel()
    cases = []
    cases.append(("coarse", base))
    # star from an interior point to every vertex of I (vertices shared by 4 cells)
    cases.append(("star to all vertices", others + [ccw([cI, loop[k], loop[(k + 1) % m]]) for k in range(m)]))
    # star to every other vertex
    sub = [ccw([cI] + [loop[(k + j) % m] for j in range(3)]) for k in range(0, m - m % 2, 2)]
    if m % 2:
        sub.append(ccw([cI, loop[m - 1], loop[0]]))
    cases.append(("star to every other vertex", others + sub))
    # one diagonal of I between two vertices
    half = m // 2
    cases.append(("one diagonal", others + [ccw(loop[:half + 1]), ccw(np.vstack([loop[half:], loop[:1]]))]))
    # star to the edge midpoints (T-junctions on the coarse facets)
    mids = [(loop[k] + loop[(k + 1) % m]) / 2 for k in range(m)]
    tj = []
    for k in range(m):
        tj.append(ccw([cI, mids[k - 1], loop[k], mids[k]]))
    cases.append(("star to facet midpoints", others + tj))
    # a straight crack across the plate (overlay with a line)
    a, nrm = np.array([1.0, 0.5]), np.array([1.0, 0.35])
    line = []
    for f in base:
        line += split_by_line(f, a, nrm)
    cases.append(("straight line across", line))
    # a crack from a vertex of I to the plate boundary along a straight line through I
    v0 = loop[0]
    d = cI - v0
    nrm2 = np.array([-d[1], d[0]])
    ray = []
    for f in base:
        if f is loop:
            ray += split_by_line(f, v0, nrm2)
        else:
            parts = split_by_line(f, v0, nrm2)
            # only on the far side of v0 along d (a ray starting at v0)
            if len(parts) == 2 and np.all(((f - v0) @ d) > -1e-12):
                ray += parts
            else:
                ray.append(f)
    cases.append(("ray from a vertex through I", ray))
    for ax, (name, faces) in zip(axes, cases):
        test(name, faces, ax)
    for ax in axes[len(cases):]:
        ax.axis("off")
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "runs", "stress.pdf"))


if __name__ == "__main__":
    main()
