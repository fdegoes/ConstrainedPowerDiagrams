#!/usr/bin/env python3
"""Reducible power diagrams built from a coarse one (experiments/reducible/NOTE.md).

With a(x) = 2 p.x - |p|^2 + lambda the lifted affine function of a weighted site, the
cell of site k is where a_k is the largest.

  pocket   refine one coarse cell I that meets the domain boundary: solve a sub-diagram
           (prescribed areas and centroids, H_alpha) on the domain C_I, in which one
           sub-cell c contains every interior facet of C_I, and embed it as
              a_k = a~_I + s (a'_k - a'_c),   0 < s < s_max,
           i.e. p_k = p~_I + s (p'_k - p'_c), so that c keeps the coarse function (the
           cut cell) and s is the localized homothety. s_max is the smallest
           (a~_J(v) - a~_I(v)) / b_k(v) over the vertices v of the other coarse cells
           with b_k(v) = a'_k(v) - a'_c(v) > 0.
  interior the same for a cell that does not meet the boundary: b_k > 0 at a vertex of
           an interior facet, so s_max = 0, and no embedding exists.
  overlay  a~_I + t b_m for a second power diagram B (straight cracks): the cells are
           the intersections, with vertices shared by four cells where the cracks cross
           the coarse facets.

Each construction is checked by building the power diagram of the embedded generators
(solveCells "diagram") and comparing its cells with the intended ones, and the cut cells
of its dual graph are listed.

Writes runs/refine.pdf. Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/refine.py
"""

import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
sys.path.insert(0, os.path.join(HERE, "..", "fracture"))
import cells  # noqa: E402
import design  # noqa: E402

PLATE = design.DOMAINS["plate"]


def lifted(p, lam, pts):
    """a_k(x) at the points, (len(pts), len(p))."""
    return 2 * pts @ p.T - np.sum(p * p, 1)[None, :] + lam[None, :]


def cut_cells(n, edges):
    """Articulation points of the dual graph (Tarjan)."""
    adj = [[] for _ in range(n)]
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)
    disc, low, cuts, t = [-1] * n, [0] * n, set(), [0]

    def dfs(u, parent):
        disc[u] = low[u] = t[0]
        t[0] += 1
        kids = 0
        for v in adj[u]:
            if disc[v] < 0:
                kids += 1
                dfs(v, u)
                low[u] = min(low[u], low[v])
                if parent >= 0 and low[v] >= disc[u]:
                    cuts.add(u)
            elif v != parent:
                low[u] = min(low[u], disc[v])
        if parent < 0 and kids > 1:
            cuts.add(u)

    sys.setrecursionlimit(10000)
    for u in range(n):
        if disc[u] < 0:
            dfs(u, -1)
    return sorted(cuts)


def coarse_diagram(seed=2, n=24):
    rng = np.random.default_rng(seed)
    q = np.column_stack([2 * rng.random(n), rng.random(n)])
    V = rng.lognormal(0, 0.4, n)
    res = cells.solve("F", q, V, domain=PLATE, polygons=True)
    assert res["ok"], res["stderr"]
    return res


def polys_of(res):
    out = {}
    for i, loop in res["polys"]:
        out[i] = loop
    return out


def on_boundary(v, eps=1e-9):
    return (abs(v[0]) < eps or abs(v[0] - 2) < eps or abs(v[1]) < eps or abs(v[1] - 1) < eps)


def interior_distance(loop, centre):
    """Distance from centre to the facets of the cell that are not on the plate boundary."""
    best = np.inf
    for v, w in zip(loop, np.roll(loop, -1, 0)):
        if on_boundary(v) and on_boundary(w) and (abs(v[0] - w[0]) < 1e-9 or abs(v[1] - w[1]) < 1e-9):
            continue
        d = w - v
        t = np.clip((centre - v) @ d / (d @ d), 0, 1)
        best = min(best, np.linalg.norm(v + t * d - centre))
    return best


def cap_targets(loop, centre, height, rays=6, seed=1, res=1500):
    """Targets in a cell C_I that meets the bottom edge: the cap y < height cut off by a
    straight line, split into a fan of sectors about centre (a point of the bottom edge)
    and an inner half-ring, and the rest (convex) as one sub-cell (the future cut cell).
    The rest must be convex: the cut cell of a refinement is a power cell."""
    rng = np.random.default_rng(seed)
    P, pixel = design.grid(loop, res)
    d = P - centre
    r, th = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    jit = 1 + 0.3 * rng.uniform(-0.5, 0.5, rays)
    edges = np.concatenate([[0], np.cumsum(jit) / np.sum(jit)]) * np.pi
    j = np.clip(np.searchsorted(edges, th) - 1, 0, rays - 1)
    inner = r < 0.5 * height
    lab = np.where(P[:, 1] >= height, 0, np.where(inner, 1 + j // 2, 1 + rays + j))
    C, A, inv = design.measure(P, pixel, lab)
    c_index = int(inv[np.argmax(lab == 0)])
    return C, A, c_index


def corner_fan(loop, corner, keep=0.6, rays=5, bulge=0.25, seed=1):
    """A sub-diagram of a cell C_I that contains a corner of the plate, built directly: the
    rest c (lifted function 0) and a fan of pockets about the corner, pocket k with the
    lifted function b_k that is 0 on the line u_{k-1} u_k of a convex chain from the
    bottom edge to the side edge (inside the region beyond the chord of the interior
    facets of C_I) and 1 at the corner, so that consecutive pockets meet on the line
    through u_k and the corner. Returns generators and shifted weights (c first)."""
    rng = np.random.default_rng(seed)
    on_x = loop[np.abs(loop[:, 0] - corner[0]) < 1e-9]
    on_y = loop[np.abs(loop[:, 1] - corner[1]) < 1e-9]
    e1 = on_y[np.argmax(np.abs(on_y[:, 0] - corner[0]))]
    e2 = on_x[np.argmax(np.abs(on_x[:, 1] - corner[1]))]
    a, b = corner + keep * (e1 - corner), corner + keep * (e2 - corner)
    # chain: from a to b, bulging towards the corner, so that c (beyond it) stays convex
    t = np.sort(np.concatenate([[0, 1], rng.uniform(0.1, 0.9, rays - 1)]))
    mid = 0.5 * (a + b)
    out = corner - mid
    u = a[None] + t[:, None] * (b - a)[None] + (bulge * 4 * t * (1 - t))[:, None] * out[None] * 0.5
    gens, lams = [np.zeros(2)], [0.0]
    for k in range(1, len(u)):
        d = u[k] - u[k - 1]
        n = np.array([d[1], -d[0]])
        g = n / (n @ (corner - u[k - 1]))  # b_k(x) = g.(x - u_{k-1}), b_k(corner) = 1
        pk = 0.5 * g
        gens.append(pk)
        lams.append(pk @ pk - g @ u[k - 1])
    return np.array(gens), np.array(lams), u


def corner_targets(loop, corner, keep=0.7, rays=5, seed=1, res=1500):
    """Targets in a cell C_I that contains a corner of the plate: the region beyond the
    chord between the two points where its interior facets meet the plate boundary (the
    only room for new cells in general position, since the cut cell contains the convex
    hull of the interior facets), shrunk towards the corner by the factor keep, split into
    a fan of sectors about the corner and an inner ring; the rest as one sub-cell."""
    rng = np.random.default_rng(seed)
    on_x = loop[np.abs(loop[:, 0] - corner[0]) < 1e-9]  # on the vertical side
    on_y = loop[np.abs(loop[:, 1] - corner[1]) < 1e-9]  # on the horizontal side
    e1 = on_y[np.argmax(np.abs(on_y[:, 0] - corner[0]))]
    e2 = on_x[np.argmax(np.abs(on_x[:, 1] - corner[1]))]
    a, b = corner + keep * (e1 - corner), corner + keep * (e2 - corner)
    P, pixel = design.grid(loop, res)
    d = P - corner
    r, th = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    t0, t1 = np.arctan2(*(a - corner)[::-1]), np.arctan2(*(b - corner)[::-1])
    lo, hi = min(t0, t1), max(t0, t1)
    jit = 1 + 0.3 * rng.uniform(-0.5, 0.5, rays)
    edges = lo + np.concatenate([[0], np.cumsum(jit) / np.sum(jit)]) * (hi - lo)
    j = np.clip(np.searchsorted(edges, th) - 1, 0, rays - 1)
    # c is bounded by a convex chain with one segment per sector: the chord of each
    # sector's arc of radius R (and likewise an inner ring of radius R / 2), since the
    # sectors cannot all border c along a single line
    R = min(np.linalg.norm(a - corner), np.linalg.norm(b - corner))

    def inside_chain(radius):
        u0 = corner + radius * np.stack([np.cos(edges[j]), np.sin(edges[j])], 1)
        u1 = corner + radius * np.stack([np.cos(edges[j + 1]), np.sin(edges[j + 1])], 1)
        # on the corner's side of the chord u0 u1
        cr = (u1[:, 0] - u0[:, 0]) * (P[:, 1] - u0[:, 1]) - (u1[:, 1] - u0[:, 1]) * (P[:, 0] - u0[:, 0])
        crc = (u1[:, 0] - u0[:, 0]) * (corner[1] - u0[:, 1]) - (u1[:, 1] - u0[:, 1]) * (corner[0] - u0[:, 0])
        return cr * crc > 0

    beyond = inside_chain(R) & (th >= lo) & (th <= hi)
    inner = inside_chain(0.5 * R)
    lab = np.where(~beyond, 0, np.where(inner, 1 + j // 2, 1 + rays + j))
    C, A, inv = design.measure(P, pixel, lab)
    return C, A, int(inv[np.argmax(lab == 0)])


def sub_targets(loop, centre, radius, rings=3, rays=6, seed=1, res=1500):
    """Targets in the cell C_I: glass sectors in the disk about centre, and the rest as
    one sub-cell (label 0, the future cut cell); unrealizable when the disk does not
    leave a convex rest (an interior disk, or a disk notching the boundary)."""
    rng = np.random.default_rng(seed)
    P, pixel = design.grid(loop, res)
    d = P - centre
    r, th = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    radii = radius * (np.arange(rings + 1) / rings) ** 0.8
    k = np.clip(np.searchsorted(radii, r) - 1, 0, rings - 1)
    j = np.floor(((th - rng.uniform(0, 2 * np.pi)) % (2 * np.pi)) / (2 * np.pi) * rays).astype(int)
    lab = np.where(r < radius, 1 + k * rays + j, 0)
    C, A, inv = design.measure(P, pixel, lab)
    c_index = int(inv[np.argmax(lab == 0)])  # the rest
    return C, A, c_index


def embed(coarse, I, sub, c, s):
    """Generators and shifted weights of the coarse diagram with cell I replaced by the
    sub-diagram, a_k = a~_I + s (a'_k - a'_c)."""
    P, L = coarse["generators"], coarse["shiftedWeights"]
    p1, l1 = sub["generators"], sub["shiftedWeights"]
    pI, lI = P[I], L[I]
    pk = pI + s * (p1 - p1[c])
    # constant terms: -|p_k|^2 + lambda_k = (-|pI|^2 + lI) + s ((-|p'_k|^2 + l'_k) - (-|p'_c|^2 + l'_c))
    ck = (-pI @ pI + lI) + s * ((-np.sum(p1 * p1, 1) + l1) - (-p1[c] @ p1[c] + l1[c]))
    lk = np.sum(pk * pk, 1) + ck
    others = [J for J in range(len(P)) if J != I]
    gens = np.vstack([P[others], pk])
    lams = np.concatenate([L[others], lk])
    return gens, lams, others


def s_max(coarse, I, sub, c, polys):
    """Largest s keeping every other coarse cell, and the largest b_k at the vertices of
    the interior facets of C_I (must be <= 0)."""
    p1, l1 = sub["generators"], sub["shiftedWeights"]
    P, L = coarse["generators"], coarse["shiftedWeights"]
    best = np.inf
    for J, loop in polys.items():
        if J == I:
            continue
        b = lifted(p1, l1, loop) - lifted(p1[c:c + 1], l1[c:c + 1], loop)  # b_k(v)
        gap = lifted(P[J:J + 1], L[J:J + 1], loop) - lifted(P[I:I + 1], L[I:I + 1], loop)  # a~_J - a~_I
        m = b > 1e-12
        if np.any(m):
            best = min(best, np.min((np.repeat(gap, b.shape[1], 1))[m] / b[m]))
    loop = polys[I]
    inner = np.array([v for v, w in zip(loop, np.roll(loop, -1, 0)) if not (on_boundary(v) and on_boundary(w)
                                                                             and (abs(v[0] - w[0]) < 1e-9 or abs(v[1] - w[1]) < 1e-9))]
                     + [w for v, w in zip(loop, np.roll(loop, -1, 0)) if not (on_boundary(v) and on_boundary(w)
                                                                                and (abs(v[0] - w[0]) < 1e-9 or abs(v[1] - w[1]) < 1e-9))])
    binner = (lifted(p1, l1, inner) - lifted(p1[c:c + 1], l1[c:c + 1], inner))
    binner[:, c] = -np.inf
    return max(best, 0.0), float(binner.max())


def check(gens, lams, intended):
    """Build the diagram of the embedded sites and compare its cells with the intended
    areas; return the max relative area error, the cut cells and the result."""
    res = cells.solve("diagram", gens, domain=PLATE, polygons=True, warm={"generators": gens, "shiftedWeights": lams})
    if not res["ok"]:
        return np.inf, [], res
    err = np.max(np.abs(res["volumes"] - intended) / intended)
    return err, cut_cells(len(gens), res["edges"]), res


def pocket(coarse, polys, I, centre, radius, label, kind="disk"):
    loop = polys[I]
    if kind == "corner":
        x, V, c = corner_targets(loop, centre)
    elif kind == "cap":
        x, V, c = cap_targets(loop, centre, radius)
    else:
        x, V, c = sub_targets(loop, centre, radius)
    sub = cells.solve("H", x, V, targets=x, domain=loop, polygons=True, max_iter=400)
    for a in (100.0, 10.0, -0.99):
        if sub["ok"]:
            break
        sub = cells.solve("Halpha", x, V, targets=x, alpha=a, domain=loop, polygons=True, max_iter=400)
    assert sub["ok"], sub["stderr"]
    e = np.linalg.norm(sub["centroids"] - x, axis=1) / np.sqrt(V)
    sm, binner = s_max(coarse, I, sub, c, polys)
    print("%s: cell %d, %d sub-cells, sub-solve alpha %g, |c - x| / sqrt(V) rms %.4f; max b_k on interior facets "
          "%.3g, s_max %.4g" % (label, I, len(x), sub["alpha"], np.sqrt(np.mean(e ** 2)), binner, sm))
    out = []
    for f in ((0.5, 1.5) if sm > 0 else (1e-3,)):
        s = f * sm if sm > 0 else f
        gens, lams, others = embed(coarse, I, sub, c, s)
        intended = np.concatenate([coarse["volumes"][others], sub["volumes"]])
        err, cuts, res = check(gens, lams, intended)
        nc = len(others) + c
        print("  s = %.3g s_max: max rel. area error vs intended %.2e; cut cells %s (c = %d)%s" % (
            f, err, cuts, nc, "" if nc in cuts else ", c is NOT a cut cell"))
        out.append((f, res, err, nc))
    return sub, out


def main():
    out_dir = os.path.join(HERE, "runs")
    os.makedirs(out_dir, exist_ok=True)
    coarse = coarse_diagram()
    polys = polys_of(coarse)
    n = len(coarse["volumes"])
    print("coarse: %d cells, cut cells %s" % (n, cut_cells(n, coarse["edges"])))

    # a cell meeting the bottom edge, refined about the midpoint of its bottom side
    def bottom_cell():
        best = None
        for I, loop in polys.items():
            b = loop[np.abs(loop[:, 1]) < 1e-9]
            if len(b) >= 2:
                w = np.ptp(b[:, 0])
                if best is None or w > best[0]:
                    best = (w, I, np.array([b[:, 0].mean(), 0.0]))
        return best[1], best[2], 0.7 * interior_distance(polys[best[1]], best[2])
    I, centre, radius = bottom_cell()
    sub_c, emb_c = pocket(coarse, polys, I, centre, radius, "edge cap", kind="cap")
    corner = np.array([2.0, 0.0])
    K = next(k for k, l in polys.items() if np.any(np.linalg.norm(l - corner, axis=1) < 1e-9))
    sub_t, emb_t = pocket(coarse, polys, K, corner, None, "corner pocket from targets", kind="corner")
    # the corner pocket built directly (no solve), then embedded
    g, l, chain = corner_fan(polys[K], corner)
    sub_p = cells.solve("diagram", g, domain=polys[K], polygons=True, warm={"generators": g, "shiftedWeights": l})
    sm, binner = s_max(coarse, K, sub_p, 0, polys)
    print("corner fan (built): %d pockets, areas %s; max b_k on interior facets %.3g, s_max %.4g" % (
        len(g) - 1, np.array2string(sub_p["volumes"][1:], precision=5), binner, sm))
    emb_p = []
    for f in (0.5, 0.99, 1.01, 2.0):
        # s_max = inf when no b_k is positive on the other cells: any s > 0
        gens_, lams_, others = embed(coarse, K, sub_p, 0, f * (sm if np.isfinite(sm) else 1.0))
        intended = np.concatenate([coarse["volumes"][others], sub_p["volumes"]])
        err, cuts, res = check(gens_, lams_, intended)
        nc = len(others)
        print("  s = %.2f s_max: max rel. area error vs intended %.2e; cut cells %s (c = %d)" % (f, err, cuts, nc))
        emb_p.append((f, res, err, nc))
    emb_p = [emb_p[0], emb_p[3]]

    # an interior cell refined about its centroid, with pockets that reach its facets
    interior = [J for J, l in polys.items() if not any(on_boundary(v) for v in l)]
    J = max(interior, key=lambda k: coarse["volumes"][k])
    loopJ = polys[J]
    rJ = 0.6 * interior_distance(loopJ, coarse["centroids"][J])
    sub_i, emb_i = pocket(coarse, polys, J, coarse["centroids"][J], rJ, "interior")

    # overlay with straight cracks: B = power diagram of three sites
    qB = np.array([[0.6, 0.2], [1.2, 0.85], [1.5, 0.3]])
    lB = np.zeros(3)
    t = 0.7
    P, L = coarse["generators"], coarse["shiftedWeights"]
    gens, lams, pairs = [], [], []
    for I_ in range(n):
        for m in range(3):
            p = P[I_] + t * qB[m]
            const = (-P[I_] @ P[I_] + L[I_]) + t * (-qB[m] @ qB[m] + lB[m])
            gens.append(p)
            lams.append(p @ p + const)
            pairs.append((I_, m))
    gens, lams = np.array(gens), np.array(lams)
    ov = cells.solve("diagram", gens, domain=PLATE, polygons=True, warm={"generators": gens, "shiftedWeights": lams})
    # the intended cells: C_I intersected with D_m, measured on a grid
    G, pixel = design.grid(PLATE, 600)
    lc = np.argmax(lifted(P, L, G), 1)
    lb = np.argmax(lifted(qB, lB, G), 1)
    intended = np.bincount(lc * 3 + lb, minlength=3 * n) * pixel
    ok = ov["ok"]
    if ok:
        nz = intended > 50 * pixel
        err = np.max(np.abs(ov["volumes"][nz] - intended[nz]) / intended[nz])
        merged = np.zeros(n)
        np.add.at(merged, [I_ for I_, _ in pairs], ov["volumes"])
        print("overlay: %d nonempty fine cells; grouped areas vs coarse max rel. error %.2e; fine vs C_I & D_m %.2e "
              "(grid)" % (int(np.sum(ov["volumes"] > 1e-12)), np.max(np.abs(merged - coarse["volumes"]) /
                                                                  coarse["volumes"]), err))
    else:
        print("overlay:", ov["stderr"])

    # figure
    fig, axes = plt.subplots(1, 4, figsize=(12, 1.9))
    rng = np.random.default_rng(3)
    col = rng.uniform(0.45, 0.95, (4 * n + 200, 3))

    def draw(ax, res, hi=(), title=""):
        for i, loop in res["polys"]:
            ax.add_patch(Polygon(loop, closed=True, facecolor=col[i] if i not in hi else (1, 0.6, 0.2),
                                 edgecolor="k", lw=0.4))
        ax.set_xlim(-0.01, 2.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=8)

    draw(axes[0], coarse, title="coarse")
    for ax, (f, res, err, nc) in zip(axes[1:3], emb_p):
        draw(ax, res, hi=(nc,), title="corner pocket, s = %.1f s_max%s" % (f, "" if err < 1e-6 else ": cells changed"))
    if ok:
        draw(axes[3], ov, title="overlay with straight cracks")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "refine.pdf"))
    plt.close(fig)


if __name__ == "__main__":
    main()
