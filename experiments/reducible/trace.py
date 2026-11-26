#!/usr/bin/env python3
"""General reducible subdivision of any power diagram by a trace on its facets
(experiments/reducible/NOTE.md, section 9).

A refinement of the coarse lifted function A~ is A = A~ + eps Phi, with Phi continuous
and convex piecewise linear in each coarse cell (concave bends allowed across facets);
for eps below 2 |p_I - p_J| / (bend of Phi across F_IJ) on every facet it is one power
diagram that reduces to the coarse one (and every reducible refinement has this form).
Phi is designed by its trace on the coarse facets, shared by the two neighbours:
  - on each facet, a convex piecewise-linear trace (here: the interpolation of the convex
    parabola c_F s (s - L) at chosen crossing points s_k), zero at the coarse vertices;
    its kinks are where new cracks cross the facet, and they continue into both cells;
  - in each cell, phi_I = the lower convex envelope of its boundary trace (the lower
    hull of the points (x, y, trace)), whose creases are straight cracks joining the
    crossing points, plus optional interior pieces below it.
The pits of section 3 are the zero trace, the overlays of section 1 the trace of one
global power diagram.

Checks: one flat set of sites (the closed-form eps) reproduces, cell by cell, the
hierarchy (each child = a piece of phi_I in its parent); children sum to their parent;
the tiling is edge-to-edge at the crossings (no T-junction); the Gordan test finds no
certificate of non-power. Then the same children (areas and centroids) are given to our
global joint dual H, to see whether it recovers the subdivision from the targets alone
(as on the cross of Bourne et al.).

Writes runs/trace/*.png/pdf. Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/trace.py [--crossings 2] [--seed 1]
"""

import argparse
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import ConvexHull, QhullError  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
sys.path.insert(0, os.path.join(HERE, "..", "fracture"))
import cells  # noqa: E402
import certify as K  # noqa: E402
import refine as R  # noqa: E402
from subdivide import ccw, clean  # noqa: E402

OUT = os.path.join(HERE, "runs", "trace")
TOL = 1e-9


def vkey(p):
    return (round(p[0] / 1e-9), round(p[1] / 1e-9))


def make_traces(polys, rng, crossings, boundary_crossings):
    """Kink points and trace values on every coarse edge, keyed by the (unordered) pair of
    its endpoints: a list of (point, value) strictly inside the edge. Interior facets get
    `crossings` kinks (random positions, random curvature), boundary edges
    `boundary_crossings`."""
    edges = {}
    for i, loop in polys.items():
        for k in range(len(loop)):
            a, b = loop[k], loop[(k + 1) % len(loop)]
            key = tuple(sorted([vkey(a), vkey(b)]))
            edges.setdefault(key, []).append((i, a, b))
    traces = {}
    for key, owners in edges.items():
        _, a, b = owners[0]
        L = np.linalg.norm(b - a)
        k = crossings if len(owners) == 2 else boundary_crossings
        if k == 0 or L < 1e-6:
            traces[key] = []
            continue
        s = np.sort(rng.uniform(0.15, 0.85, k)) * L
        c = rng.uniform(0.5, 1.5)
        pts = [(a + (si / L) * (b - a), c * si * (si - L)) for si in s]
        traces[key] = pts
    return traces


def cell_pit(loop, traces):
    """Affine pieces (g, c) of the lower convex envelope of the boundary trace of a cell."""
    loop = clean(ccw(loop))
    P, Z = [], []
    for k in range(len(loop)):
        a, b = loop[k], loop[(k + 1) % len(loop)]
        P.append(a)
        Z.append(0.0)
        key = tuple(sorted([vkey(a), vkey(b)]))
        kinks = sorted(traces.get(key, []), key=lambda t: np.linalg.norm(t[0] - a))
        for p, z in kinks:
            P.append(p)
            Z.append(z)
    P, Z = np.array(P), np.array(Z)
    if np.max(np.abs(Z)) < 1e-14:
        return loop, [(np.zeros(2), 0.0)]
    try:
        hull = ConvexHull(np.column_stack([P, Z]))
    except QhullError:
        return loop, [(np.zeros(2), 0.0)]
    planes = []
    for eq in hull.equations:  # n.x + d = 0 with outward n: lower faces have n_z < 0
        nx, ny, nz, d = eq
        if nz < -1e-9:
            g = -np.array([nx, ny]) / nz
            c = -d / nz
            if not any(np.linalg.norm(g - g2) < 1e-9 and abs(c - c2) < 1e-9 for g2, c2 in planes):
                planes.append((g, c))
    return loop, planes


def embed(coarse, pits):
    gen, lam = coarse["generators"], coarse["shiftedWeights"]
    eps = np.inf
    for i, j in coarse["edges"]:
        nrm = (gen[j] - gen[i]) / np.linalg.norm(gen[j] - gen[i])
        # the largest concave bend of Phi across the facet: slopes of i's pieces minus j's
        bend = max(g @ nrm for g, _ in pits[i]) - min(g @ nrm for g, _ in pits[j])
        if bend > 0:
            eps = min(eps, 2 * np.linalg.norm(gen[i] - gen[j]) / bend)
    eps = 0.5 * eps if np.isfinite(eps) else 1.0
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
    ap.add_argument("--crossings", type=int, default=2, help="crossings per interior facet")
    ap.add_argument("--boundary-crossings", type=int, default=1)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    coarse = R.coarse_diagram()
    n = len(coarse["volumes"])
    polys = R.polys_of(coarse)
    traces = make_traces(polys, rng, args.crossings, args.boundary_crossings)
    pits = {}
    for i in range(n):
        _, pits[i] = cell_pit(polys[i], traces)
    G, L, par, eps = embed(coarse, pits)
    fine = cells.solve("diagram", G, domain=R.PLATE, polygons=True, warm={"generators": G, "shiftedWeights": L})
    assert fine["ok"], fine["stderr"]
    V, C = fine["volumes"], fine["centroids"]

    # hierarchy: each parent's children as the diagram of its pieces in the parent
    hier = np.zeros(len(G))
    k0 = 0
    for i in range(n):
        g = np.array([p[0] for p in pits[i]])
        c = np.array([p[1] for p in pits[i]])
        if len(g) > 1:
            sub = cells.solve("diagram", g / 2, domain=ccw(polys[i]),
                              warm={"generators": g / 2, "shiftedWeights": np.sum(g * g, 1) / 4 + c})
            hier[k0:k0 + len(g)] = sub["volumes"]
        else:
            hier[k0] = coarse["volumes"][i]
        k0 += len(g)
    grouped = np.zeros(n)
    np.add.at(grouped, par, V)
    nonempty = int(np.sum(V > 1e-14))
    print("coarse: %d cells; trace: %d crossings per interior facet, %d per boundary edge" % (
        n, args.crossings, args.boundary_crossings))
    print("refinement: %d children (%d nonempty), eps %.2e" % (len(G), nonempty, eps))
    print("  one flat power diagram: each child as in the hierarchy to %.1e of the domain; children sum to "
          "their parent to %.1e" % (np.max(np.abs(V - hier)) / 2.0,
                                    np.max(np.abs(grouped - coarse["volumes"]) / coarse["volumes"])))
    faces = [ccw(l) for _, l in fine["polys"]]
    cert = K.certify_not(faces, R.PLATE)
    print("  Gordan test: %s" % ("certificate of NON-power found (unexpected)" if cert["not"] else
                                 "no certificate of non-power (r_max %.1e), as for a power diagram" % cert.get("r_max", 0)))

    # our global H on the children's targets
    keep = V > 1e-12
    res = {}
    for name, kw in [("H", dict(method="H", max_iter=400)), ("H_alpha 100", dict(method="Halpha", alpha=100.0, max_iter=400)),
                     ("F (areas)", dict(method="F"))]:
        m = kw.pop("method")
        r = cells.solve(m, C[keep], V[keep], targets=C[keep] if m != "F" else None, domain=R.PLATE, polygons=True, **kw)
        res[name] = r
        if not r["ok"]:
            print("  %-12s failed: %s" % (name, r["stderr"][:70]))
            continue
        pts = np.random.default_rng(0).random((200000, 2)) * [2, 1]
        lab_t = cells.labels(fine, pts)
        lab = cells.labels(r, pts)
        idx = np.where(keep)[0]
        wrong_parent = np.mean(par[idx[lab]] != par[lab_t])
        wrong_child = np.mean(idx[lab] != lab_t)
        ec = np.linalg.norm(r["centroids"] - C[keep], axis=1) / np.sqrt(V[keep])
        print("  %-12s %3d its: children centroid rms %.1e; domain in the wrong parent %.4f, wrong child %.4f" % (
            name, int(r.get("iterations", 0)), np.sqrt(np.mean(ec ** 2)), wrong_parent, wrong_child))

    # figure
    coarse_edges = []
    for _, l in coarse["polys"]:
        coarse_edges += [(l[k], l[(k + 1) % len(l)]) for k in range(len(l))]
    kinks = np.array([p for t in traces.values() for p, _ in t]) if any(traces.values()) else np.zeros((0, 2))
    col = rng.uniform(0.5, 0.95, (n, 3))
    panels = [("coarse + crossing points", coarse, lambda i: i)]
    panels.append(("ours: one power diagram (%d children)" % nonempty, fine, lambda i: par[i]))
    for name in ("H", "F (areas)"):
        if res[name]["ok"]:
            idx = np.where(keep)[0]
            panels.append(("%s from the children's targets" % name, res[name], lambda i, idx=idx: par[idx[i]]))
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 2.3))
    for ax, (title, r, owner) in zip(np.atleast_1d(axes), panels):
        ax.add_collection(PolyCollection([l for _, l in r["polys"]], facecolors=[col[owner(i)] for i, _ in r["polys"]],
                                         edgecolors="k", linewidths=0.3))
        ax.add_collection(LineCollection(coarse_edges, colors="black", linewidths=1.0))
        if r is coarse and len(kinks):
            ax.plot(kinks[:, 0], kinks[:, 1], "o", ms=2.2, color="crimson")
        ax.set_xlim(-0.01, 2.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=8)
    fig.tight_layout()
    tag = "c%d-b%d-s%d" % (args.crossings, args.boundary_crossings, args.seed)
    fig.savefig(os.path.join(OUT, "trace-%s.pdf" % tag))
    fig.savefig(os.path.join(OUT, "trace-%s.png" % tag), dpi=170)
    print("wrote", os.path.join(OUT, "trace-%s.png" % tag))


if __name__ == "__main__":
    main()
