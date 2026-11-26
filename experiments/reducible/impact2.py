#!/usr/bin/env python3
"""Impact fracture within one power diagram (polished; experiments/reducible/NOTE.md,
sections 3-6): a plate fractured into 24 fragments (prescribed areas), then three impacts
in different fragments and a recursive impact in one of their fragments. Each impacted
fragment is subdivided by the rule: one wedge per edge (cracks to its corners) and the
fragments of a small glass about the impact point (areas and centroids), fitted by the
softened restricted joint dual (rule.Rule.solve; wedges match their moments). All
impacts are embedded at once with the closed-form eps, so the result is one power diagram
in which every other fragment keeps its cell exactly.

Writes runs/impact2/impact.png (plate, close-ups, exploded view) and summary.txt.
Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/impact2.py
"""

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
import impact as M  # noqa: E402
import refine as R  # noqa: E402
from rule import Rule  # noqa: E402
from subdivide import ccw, clean  # noqa: E402
from subgrains import embed, polys_of  # noqa: E402

OUT = os.path.join(HERE, "runs", "impact2")


def fit_impact(loop, x1, radius, rays, seed):
    """Targets about x1 in the cell and the fitted pieces (rows g_x, g_y, c)."""
    loop = clean(ccw(loop))
    facets = [(loop[k], loop[(k + 1) % len(loop)]) for k in range(len(loop))]
    labels, C, A, _, m = M.design_targets(loop, facets, x1, radius, rays=rays, seed=seed)
    if not np.all(labels[:m] == np.arange(m)):
        raise SystemExit("a wedge of the design is empty")
    rule = Rule(loop, len(labels) - m)
    th0 = rule.start(x1, C[m:], A[m:])
    th, sub, res, its = rule.solve(th0, A, C)
    return rule.pieces(th), res, its, m, len(labels) - m, A, C


def radius_in(loop, x):
    loop = clean(ccw(loop))
    d = min(abs((np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)) @ (x - a))
            for a, b in zip(loop, np.roll(loop, -1, 0)))
    return d


def main():
    os.makedirs(OUT, exist_ok=True)
    coarse = R.coarse_diagram()
    n = len(coarse["volumes"])
    polys = polys_of(coarse)
    interior = [J for J, l in polys.items() if not any(R.on_boundary(v) for v in l)]
    chosen = sorted(interior, key=lambda k: -coarse["volumes"][k])[:3]
    rng = np.random.default_rng(4)
    lines = []
    pieces, impacts = {}, {}
    for s, I in enumerate(chosen):
        x1 = coarse["centroids"][I] + 0.15 * np.sqrt(coarse["volumes"][I]) * rng.standard_normal(2) * 0.5
        rad = min(0.3 * np.sqrt(coarse["volumes"][I]), 0.4 * radius_in(polys[I], x1))
        z, res, its, m, ni, A, C = fit_impact(polys[I], x1, rad, 6, seed=s + 1)
        pieces[I] = z
        impacts[I] = x1
        lines.append("impact in fragment %d: %d wedges + %d impact fragments; impact areas err %.1e, centroids rms "
                     "%.1e, wedge moments %.1e (wedge areas %.2f); %d outer / %d Newton steps" % (
                         I, m, ni, res["int_area"], res["int_centroid"], res["wedge_moment"], res["wedge_area"], *its))
    lev1, par1, eps1 = embed(coarse, pieces)
    keep = [k for k in range(len(par1)) if par1[k] not in pieces]
    err1 = np.max(np.abs(lev1["volumes"][keep] - coarse["volumes"][par1[keep]]) / coarse["volumes"][par1[keep]])
    tile = max(abs(np.sum(lev1["volumes"][par1 == I]) / coarse["volumes"][I] - 1) for I in pieces)
    lines.append("level 1: one power diagram (eps %.1e): the %d other fragments unchanged to %.1e; children tile "
                 "their parents to %.1e" % (eps1, n - len(pieces), err1, tile))

    # recursion: the largest impact fragment of the first impact, about a point near its centroid
    p1 = polys_of(lev1)
    I0 = chosen[0]
    kids = np.where(par1 == I0)[0]
    nwedge = len(clean(ccw(polys[I0])))
    inner = kids[nwedge:]
    K = int(inner[np.argmax(lev1["volumes"][inner])])
    x2 = lev1["centroids"][K]
    rad2 = min(0.3 * np.sqrt(lev1["volumes"][K]), 0.4 * radius_in(p1[K], x2))
    z2, res2, its2, m2, ni2, _, _ = fit_impact(p1[K], x2, rad2, 4, seed=9)
    lines.append("recursive impact in fragment %d: %d wedges + %d impact fragments; impact areas err %.1e, centroids "
                 "rms %.1e, wedge moments %.1e; %d outer / %d Newton steps" % (
                     K, m2, ni2, res2["int_area"], res2["int_centroid"], res2["wedge_moment"], *its2))
    lev2, par2, eps2 = embed(lev1, {K: z2})
    keep2 = [k for k in range(len(par2)) if par2[k] != K]
    err2 = np.max(np.abs(lev2["volumes"][keep2] - lev1["volumes"][par2[keep2]]) / lev1["volumes"][par2[keep2]])
    lines.append("level 2: one power diagram (eps %.1e): all other fragments unchanged to %.1e; children tile "
                 "their parent to %.1e" % (eps2, err2, abs(np.sum(lev2["volumes"][par2 == K]) / lev1["volumes"][K] - 1)))
    print("\n".join(lines))
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    # colours: original fragments pastel grey-blue; children of each impact a hue
    root = par1[par2]  # level-0 parent of every level-2 cell
    hues = {I: h for I, h in zip(chosen, [(0.95, 0.55, 0.25), (0.35, 0.7, 0.4), (0.45, 0.55, 0.9)])}
    base = np.random.default_rng(2).uniform(0.78, 0.92, (n, 3))
    jitter = np.random.default_rng(5).uniform(0.75, 1.0, len(par2))

    def colour(k):
        r = root[k]
        if r in hues:
            c = np.array(hues[r]) * jitter[k]
            if par2[k] == K:
                c = np.array([0.85, 0.2, 0.3]) * jitter[k]
            return np.clip(c, 0, 1)
        return base[r]

    fig = plt.figure(figsize=(12, 7.2))
    ax = fig.add_axes([0.0, 0.42, 0.6, 0.56])
    ax.add_collection(PolyCollection([l for _, l in lev2["polys"]], facecolors=[colour(k) for k, _ in lev2["polys"]],
                                     edgecolors="k", linewidths=0.4))
    for I, x1 in impacts.items():
        ax.plot(*x1, "*", c="gold", mec="k", ms=10, mew=0.6)
    ax.plot(*x2, "*", c="gold", mec="k", ms=7, mew=0.5)
    ax.set_xlim(-0.01, 2.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("one power diagram: 3 impacts + 1 recursive impact; all other fragments unchanged", fontsize=9)
    # exploded view
    ax = fig.add_axes([0.6, 0.42, 0.4, 0.56])
    shift_rng = np.random.default_rng(7)
    centres = list(impacts.values())
    for k, l in lev2["polys"]:
        c = l.mean(0)
        src = min(centres, key=lambda y: np.linalg.norm(c - y))
        d = c - src
        r = np.linalg.norm(d) + 1e-9
        mv = 0.07 * d / r * np.exp(-r / 0.25) + 0.003 * shift_rng.standard_normal(2)
        th = 0.25 * shift_rng.standard_normal() * np.exp(-r / 0.15)
        Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        moved = (l - c) @ Rm.T + c + mv
        ax.add_patch(plt.Polygon(moved + (0.006, -0.006), closed=True, fc="0.7", ec="none", zorder=1))
        ax.add_patch(plt.Polygon(moved, closed=True, fc=colour(k), ec="k", lw=0.3, zorder=2))
    ax.set_xlim(-0.04, 2.04)
    ax.set_ylim(-0.04, 1.04)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("exploded", fontsize=9)
    # close-ups
    for s, I in enumerate(chosen):
        ax = fig.add_axes([0.02 + 0.33 * s, 0.0, 0.3, 0.4])
        ax.add_collection(PolyCollection([l for _, l in lev2["polys"]], facecolors=[colour(k) for k, _ in lev2["polys"]],
                                         edgecolors="k", linewidths=0.5))
        loop = polys[I]
        lo, hi = loop.min(0), loop.max(0)
        pad = 0.08 * np.max(hi - lo)
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.plot(*impacts[I], "*", c="gold", mec="k", ms=10, mew=0.6)
        if I == I0:
            ax.plot(*x2, "*", c="gold", mec="k", ms=7, mew=0.5)
        ax.set_title("fragment %d" % I, fontsize=8)
    fig.savefig(os.path.join(OUT, "impact.png"), dpi=160)
    fig.savefig(os.path.join(OUT, "impact.pdf"))
    print("wrote", os.path.join(OUT, "impact.png"))


if __name__ == "__main__":
    main()
