#!/usr/bin/env python3
"""Why the subdivision needs our characterization (experiments/reducible/NOTE.md, section 6).

A random irreducible power diagram (24 cells with prescribed areas) is subdivided by the
global rule (subdivide.py, offset: every cell into its inner offset polygon and a ring
of trapezoids). The result is one power diagram that reduces to the input. The same
children (their areas and centroids) are then sought by the alternatives:
  Voronoi     of the children's centroids
  areas       prescribed areas at the children's centroids (F)
  Lloyd       prescribed areas, sites relaxed to the centroids
  H           our global joint dual on the children's targets: the subdivision is its
              unique solution, but it sits on a flat of maximizers (one localized
              homothety per parent, generators within eps of their parent's), where the
              global solve fails
  nested      areas per parent, each in its own diagram (reducible, but not one power
              diagram: no positive equilibrium stress, stress.py)
For each: whether it is one power diagram (Maxwell-Cremona LP), the parents' areas
(grouped children vs input) and the fraction of the domain in the wrong parent.

Then (softened restricted solve, rule.py): every cell is subdivided towards *designed*
children (the offset design with areas perturbed by 25%), which no member of the family
realizes exactly; ours is exactly reducible with the best children it can reach.

Writes runs/examples.pdf. Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/examples.py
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
import refine as R  # noqa: E402
import stress as T  # noqa: E402
import subdivide as S  # noqa: E402
from rule import Rule  # noqa: E402


def is_power_diagram(faces):
    try:
        P, edges = T.build_graph(faces)
    except ValueError:
        return False, 0
    w, dim = T.stress(P, edges)
    return w is not None, dim


def main():
    coarse = R.coarse_diagram()
    n = len(coarse["volumes"])
    polys = R.polys_of(coarse)
    G, L, par, eps = S.subdivide(coarse, "offset", 0.55)
    fine = cells.solve("diagram", G, domain=R.PLATE, polygons=True, warm={"generators": G, "shiftedWeights": L})
    V, C = fine["volumes"], fine["centroids"]
    rng = np.random.default_rng(0)
    pts = rng.random((200000, 2)) * [2, 1]
    truth = cells.labels(fine, pts)

    results = {"ours": fine}
    for name, kw in [("Voronoi", dict(method="voronoi")), ("areas", dict(method="F", volumes=V)),
                     ("Lloyd", dict(method="centroidal", volumes=V)),
                     ("H (global)", dict(method="H", volumes=V, targets=C, max_iter=400))]:
        m = kw.pop("method")
        results[name] = cells.solve(m, C, domain=R.PLATE, polygons=True, **kw)
    nested = []
    for I in range(n):
        kids = np.where(par == I)[0]
        r = cells.solve("F", C[kids], V[kids], domain=T.ccw(polys[I]), polygons=True)
        nested += [(kids[k], l) for k, l in r["polys"]]
    results["nested"] = {"ok": True, "polys": nested}

    print("%-12s %8s %10s %12s %14s" % ("method", "one PD", "stress dim", "parent area", "wrong parent"))
    for name, r in results.items():
        if not r["ok"]:
            print("%-12s failed: %s" % (name, r["stderr"][:60]))
            continue
        faces = [T.ccw(l) for _, l in r["polys"]]
        pd, dim = is_power_diagram(faces)
        if name == "nested":
            grouped = np.zeros(n)
            for k, l in nested:
                grouped[par[k]] += abs(cells.polygon_area(l))
            wrong = 0.0
        else:
            grouped = np.zeros(n)
            np.add.at(grouped, par, r["volumes"])
            wrong = np.mean(par[cells.labels(r, pts)] != par[truth])
        print("%-12s %8s %10d %12.1e %14.4f" % (name, "yes" if pd else "no", dim,
                                                 np.max(np.abs(grouped - coarse["volumes"]) / coarse["volumes"]), wrong))

    # designed children: the offset design with areas perturbed, fitted per parent by the
    # softened restricted solve, embedded at once
    pieces_all, parent_all, fits = [], [], []
    for I in range(n):
        kids = np.where(par == I)[0]
        loop, base = S.pit(polys[I], "offset", 0.55)
        nint = 1
        rule = Rule(loop, nint)
        if rule.m != len(kids) - nint:
            raise SystemExit("cell %d: the rule and the design disagree on the children" % I)
        Vd = V[kids] * np.exp(0.25 * rng.standard_normal(len(kids)))
        Vd *= V[kids].sum() / Vd.sum()
        Cd = C[kids]
        th0 = rule.start(Cd[-1], Cd[-1:], Vd[-1:])
        th, sub, res, its = rule.solve(th0, Vd, Cd)
        fits.append(res)
        for b in rule.pieces(th):
            pieces_all.append(b)
            parent_all.append(I)
    pieces_all, parent_all = np.array(pieces_all), np.array(parent_all)
    # eps for the whole diagram: as subdivide(), from the wedge slopes |b| of each side
    epsd = np.inf
    gen0 = coarse["generators"]
    for i, j in coarse["edges"]:
        nrm = (gen0[j] - gen0[i]) / np.linalg.norm(gen0[j] - gen0[i])
        si = max((b[:2] @ nrm for b in pieces_all[parent_all == i]), default=0)
        sj = max((-b[:2] @ nrm for b in pieces_all[parent_all == j]), default=0)
        if si + sj > 0:
            epsd = min(epsd, 2 * np.linalg.norm(gen0[i] - gen0[j]) / (si + sj))
    epsd *= 0.5
    Gd = gen0[parent_all] + epsd * pieces_all[:, :2] / 2
    Ld = (np.sum(Gd * Gd, 1) + (-np.sum(gen0[parent_all] ** 2, 1) + coarse["shiftedWeights"][parent_all])
          + epsd * pieces_all[:, 2])
    designed = cells.solve("diagram", Gd, domain=R.PLATE, polygons=True, warm={"generators": Gd, "shiftedWeights": Ld})
    grouped = np.zeros(n)
    np.add.at(grouped, parent_all, designed["volumes"])
    print("designed children (areas perturbed 25%%): one power diagram, parent areas to %.1e; children: "
          "central area error median %.1e, wedge area error median %.2f (wedges: moments only)" % (
              np.max(np.abs(grouped - coarse["volumes"]) / coarse["volumes"]),
              np.median([f["int_area"] for f in fits]), np.median([f["wedge_area"] for f in fits])))

    # figure: coarse, ours, areas only, nested; the coarse boundaries in red
    coarse_edges = []
    for _, l in coarse["polys"]:
        coarse_edges += [(l[k], l[(k + 1) % len(l)]) for k in range(len(l))]
    col = rng.uniform(0.45, 0.95, (n, 3))
    fig, axes = plt.subplots(1, 5, figsize=(16, 1.9))
    for ax, (name, r, title) in zip(axes, [("coarse", coarse, "random power diagram (24)"),
                                          ("ours", fine, "ours: one power diagram, reduces to it"),
                                          ("areas", results["areas"], "prescribed areas: parents move"),
                                          ("nested", results["nested"], "nested: not one power diagram"),
                                          ("designed", designed, "ours, designed children")]):
        if name == "coarse":
            colours = [col[i] for i, _ in r["polys"]]
        elif name == "nested":
            colours = [col[par[k]] for k, _ in r["polys"]]
        elif name == "designed":
            colours = [col[parent_all[i]] for i, _ in r["polys"]]
        else:
            colours = [col[par[i]] for i, _ in r["polys"]]
        ax.add_collection(PolyCollection([l for _, l in r["polys"]], facecolors=colours, edgecolors="k",
                                         linewidths=0.3))
        if name != "coarse":
            ax.add_collection(LineCollection(coarse_edges, colors="red", linewidths=0.8))
        ax.set_xlim(-0.01, 2.01)
        ax.set_ylim(-0.01, 1.01)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "runs", "examples.pdf"))
    fig.savefig(os.path.join(HERE, "runs", "examples.png"), dpi=170)


if __name__ == "__main__":
    main()
