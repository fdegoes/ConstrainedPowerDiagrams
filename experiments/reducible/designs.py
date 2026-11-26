#!/usr/bin/env python3
"""Subdivision designs with control over the children, tested for degeneracy and for
recovery by our global joint dual H from the children's targets
(experiments/reducible/NOTE.md, section 11).

  density   overlay of the coarse diagram with a background power diagram whose cell sizes
            follow a density rho(x) (two hot spots): centroidal, areas ~ 1 / rho at the
            sites; the children are the background cells clipped by the coarse ones
  tiles     a trace on the facets (crossing points, as trace.py), and in each cell one
            affine piece per boundary segment (between consecutive crossings/corners)
            that matches the trace on its segment and dips inside with slope sigma, plus
            interior tiles (flattened lifted Voronoi of a few seeds) that win in the
            middle: cracks run from every crossing point to the tiles and meet at
            trivalent junctions. (The lower convex envelope of the trace, used in
            trace.py, is the largest convex function with that trace, so no interior
            piece can win against it: only fans.)
For each design: one flat power diagram (closed-form eps), children summing to their
parents, the stress-space dimension (1 + the extra null modes of H), and H from the
children's areas and centroids (fraction of the domain in the wrong child).

Writes runs/designs/*.png. Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/designs.py
"""

import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
sys.path.insert(0, os.path.join(HERE, "..", "fracture"))
import cells  # noqa: E402
import certify as K  # noqa: E402
import diagnose_overlay as D  # noqa: E402
import refine as R  # noqa: E402
import trace as TR  # noqa: E402
from subdivide import ccw, clean  # noqa: E402

OUT = os.path.join(HERE, "runs", "designs")
PTS = np.random.default_rng(0).random((150000, 2)) * [2, 1]


def rho(x):
    c1, c2 = np.array([0.55, 0.6]), np.array([1.45, 0.35])
    return 1 + 8 * np.exp(-np.sum((x - c1) ** 2, -1) / 0.03) + 5 * np.exp(-np.sum((x - c2) ** 2, -1) / 0.05)


def density_background(m, rng):
    # sites sampled from rho, then a centroidal diagram with areas ~ 1 / rho at the sites
    pts = []
    while len(pts) < m:
        x = rng.random(2) * [2, 1]
        if rng.random() < rho(x) / 9.0:
            pts.append(x)
    q = np.array(pts)
    V = 1.0 / rho(q)
    r = cells.solve("centroidal", q, V, domain=R.PLATE, lloyd_iter=60)
    assert r["ok"], r["stderr"]
    return r["generators"], r["shiftedWeights"]


def tiles_pit(loop, traces, sigma, ntiles, rng, tilt=0.05):
    """Pieces of the 'tiles' design for one cell (see the module), and whether they
    reproduce the trace on the whole boundary (the continuity of Phi)."""
    loop = clean(ccw(loop))
    A = cells.polygon_area(loop)
    size = np.sqrt(A)
    nodes = []  # boundary nodes with trace values, in order
    for k in range(len(loop)):
        a, b = loop[k], loop[(k + 1) % len(loop)]
        nodes.append((a, 0.0))
        key = tuple(sorted([TR.vkey(a), TR.vkey(b)]))
        for p, z in sorted(traces.get(key, []), key=lambda t: np.linalg.norm(t[0] - a)):
            nodes.append((p, z))
    pieces = []
    for k in range(len(nodes)):
        (p0, z0), (p1, z1) = nodes[k], nodes[(k + 1) % len(nodes)]
        t = p1 - p0
        L = np.linalg.norm(t)
        t = t / L
        nout = np.array([t[1], -t[0]])
        # trace along the segment: z0 + (z1 - z0) s / L; dips inside: + sigma d(x), d < 0 inside
        g = t * (z1 - z0) / L + sigma / size * nout
        c = z0 - g @ p0
        pieces.append((g, c))
    # interior tiles: flattened lifted Voronoi of seeds about the centroid, at a depth below
    # the boundary pieces (checked below)
    cen = loop.mean(0)
    zmin = min(z for _, z in nodes)
    h = zmin - 0.3 * sigma
    seeds = cen + 0.25 * size * rng.standard_normal((ntiles, 2))
    for y in seeds:
        kap = tilt * sigma / size ** 2
        g = 2 * kap * (y - cen)
        c = h - kap * (y - cen) @ (y - cen) - g @ cen
        pieces.append((g, c))
    # validity: on the boundary, the max of the pieces is the trace (the boundary pieces win)
    ok = True
    for k in range(len(nodes)):
        (p0, z0), (p1, z1) = nodes[k], nodes[(k + 1) % len(nodes)]
        for s in np.linspace(0, 1, 7):
            x = (1 - s) * p0 + s * p1
            z = (1 - s) * z0 + s * z1
            vals = [g @ x + c for g, c in pieces]
            if max(vals) > z + 1e-9 * (1 + abs(z)):
                ok = False
    return loop, pieces, ok


def analyse(name, coarse, fine, par, out_png, extra=""):
    n = len(coarse["volumes"])
    V, C = fine["volumes"], fine["centroids"]
    grouped = np.zeros(n)
    np.add.at(grouped, par, V)
    keep = V > 1e-12
    faces = [ccw(l) for _, l in fine["polys"]]
    P, edges = K.graph(faces, R.PLATE)
    Aeq = K.equilibrium_matrix(P, edges, K.make_boundary_test(R.PLATE))
    s = np.linalg.svd(Aeq, compute_uv=False)
    dim = Aeq.shape[1] - int(np.sum(s > 1e-9 * s[0]))
    mean = V[keep].mean()
    r = cells.solve("H", C[keep], V[keep], targets=C[keep], domain=R.PLATE, polygons=True, max_iter=400)
    idx = np.where(keep)[0]
    msg = "%-8s %s%d children (smallest %.1e of the mean); parents to %.1e; stress dim %d; H " % (
        name, extra, keep.sum(), V[keep].min() / mean, np.max(np.abs(grouped - coarse["volumes"]) / coarse["volumes"]), dim)
    if r["ok"]:
        wrong = np.mean(idx[cells.labels(r, PTS)] != cells.labels(fine, PTS))
        msg += "recovers %s in %d its (wrong child %.1e)" % ("it" if wrong < 1e-3 else "something else", int(r["iterations"]), wrong)
    else:
        msg += "FAILED (%s)" % r["stderr"][:50]
    print(msg)
    # figure
    coarse_edges = []
    for _, l in coarse["polys"]:
        coarse_edges += [(l[k], l[(k + 1) % len(l)]) for k in range(len(l))]
    rng = np.random.default_rng(2)
    col = rng.uniform(0.5, 0.95, (n, 3))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.add_collection(PolyCollection([l for _, l in fine["polys"]],
                                     facecolors=[np.clip(col[par[i]] * (0.9 + 0.2 * rng.random()), 0, 1)
                                                 for i, _ in fine["polys"]], edgecolors="k", linewidths=0.3))
    ax.add_collection(LineCollection(coarse_edges, colors="black", linewidths=1.3))
    ax.set_xlim(-0.01, 2.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("%s: %d children, stress dim %d, H %s" % (name, keep.sum(), dim, "recovers it" if r["ok"] else "fails"),
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
    return dim, r["ok"]


def main():
    os.makedirs(OUT, exist_ok=True)
    coarse = R.coarse_diagram()
    n = len(coarse["volumes"])
    polys = R.polys_of(coarse)

    # density overlay
    for m, seed in ((120, 1), (250, 2)):
        rng = np.random.default_rng(seed)
        qB, lB = density_background(m, rng)
        ov, par = D.overlay(coarse, qB, lB)
        analyse("density", coarse, ov, par, os.path.join(OUT, "density-%d.png" % m), "background %d: " % m)

    # tiles
    for crossings, ntiles, sigma, seed in ((1, 2, 1.0, 1), (2, 3, 1.0, 2), (2, 1, 2.0, 3)):
        rng = np.random.default_rng(seed)
        traces = TR.make_traces(polys, rng, crossings, crossings)
        # scale the traces so that they stay shallow relative to the dips
        for key in traces:
            traces[key] = [(p, 0.05 * z) for p, z in traces[key]]
        pits, bad = {}, 0
        for i in range(n):
            _, pc, ok = tiles_pit(polys[i], traces, sigma, ntiles, rng)
            pits[i] = pc
            bad += not ok
        G, L, par, eps = TR.embed(coarse, pits)
        fine = cells.solve("diagram", G, domain=R.PLATE, polygons=True, warm={"generators": G, "shiftedWeights": L})
        analyse("tiles", coarse, fine, par, os.path.join(OUT, "tiles-c%d-t%d.png" % (crossings, ntiles)),
                "%d crossings/facet, %d tiles/cell, %d cells failing the trace check: " % (crossings, ntiles, bad))


if __name__ == "__main__":
    main()
