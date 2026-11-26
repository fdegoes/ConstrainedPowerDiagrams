#!/usr/bin/env python3
"""Art-directed fracture of a 2D plate (experiments/fracture): a designed crack pattern
(glass: ring sectors about an impact point, design.py; by default long radial shards,
4 rings x 32 rays, for which prescribed areas alone visibly miss the design) whose fragment areas and
centroids are the targets of convex fragments, by methods without centroid constraints
(Voronoi of the target centroids, prescribed areas at the target centroids) and by ours
(H_alpha, sites at the targets).

Rows: the whole plate; a close-up about the impact; a second impact that re-fractures
the fragments of our result near it (each within its fragment, nested), and an exploded
view of the final fragments. Each fragment keeps the colour of its design fragment, so
that a fragment that is misplaced or has the wrong size shows against the design; thin
grey lines are the cracks of the design, dots the target centroids, circles the realized
ones.

  latex/figures/fracture.pdf
Needs numpy, matplotlib and build/solveCells (cmake --build build --target solveCells):
  external/bourne/.venv/bin/python -I benchmarks/figures/plot_fracture.py
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_intro as PI  # noqa: E402  (sets MPLCONFIGDIR and the Agg backend)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

GL = PI.GL
sys.path.insert(0, os.path.join(PI.ROOT, "experiments", "apps"))
sys.path.insert(0, os.path.join(PI.ROOT, "experiments", "fracture"))
import cells  # noqa: E402
import design  # noqa: E402

OUT = os.path.join(PI.ROOT, "latex", "figures", "fracture.pdf")
COLUMNS = [("design", "target cracks"), ("voronoi", "Voronoi"), ("F", "prescribed areas"),
           ("ours", "ours")]


def design_cracks(P, inv, res):
    """Segments of the boundaries between design fragments, from the pixel labels."""
    idx = {tuple(k): i for i, k in enumerate(np.round(P * res - 0.5).astype(int))}
    segs = []
    h = 0.5 / res
    for (i, j), a in idx.items():
        for di, dj in ((1, 0), (0, 1)):
            b = idx.get((i + di, j + dj))
            if b is not None and inv[a] != inv[b]:
                x, y = (i + 0.5) / res + h * di, (j + 0.5) / res + h * dj
                segs.append(((x, y - h), (x, y + h)) if di else ((x - h, y), (x + h, y)))
    return segs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--impact", type=float, nargs=2, default=[0.7, 0.45])
    ap.add_argument("--second", type=float, nargs=2, default=[1.5, 0.6])
    ap.add_argument("--radius", type=float, default=0.3)
    ap.add_argument("--alpha", type=float, default=100.0)
    ap.add_argument("--rings", type=int, default=4)
    ap.add_argument("--rays", type=int, default=32)
    ap.add_argument("--growth", type=float, default=2.6)
    ap.add_argument("--r0", type=float, default=0.06)
    ap.add_argument("--zoom", type=float, nargs=4, default=[0.35, 0.275, 1.05, 0.625],
                    help="close-up box x0 y0 x1 y1 (2:1)")
    ap.add_argument("--panel", type=float, default=1.68, help="printed width of a panel (inches)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    domain = design.DOMAINS["plate"]
    impact = np.array(args.impact)
    x, V, (P, inv) = design.glass(domain, impact, rings=args.rings, rays=args.rays, growth=args.growth, r0=args.r0)
    n = len(x)
    runs = {"voronoi": cells.solve("voronoi", x, domain=domain, polygons=True),
            "F": cells.solve("F", x, V, domain=domain, polygons=True),
            "ours": cells.solve("Halpha", x, V, targets=x, alpha=args.alpha, domain=domain, polygons=True,
                                max_iter=400)}
    for m, r in runs.items():
        if not r["ok"]:
            raise SystemExit("%s: %s" % (m, r["stderr"]))
        Vs = V * r["volumes"].sum() / V.sum()
        err = np.linalg.norm(r["centroids"] - x, axis=1) / np.sqrt(Vs)
        agree = np.mean(cells.labels(r, P[::4]) == inv[::4])
        print("%-8s max |A - V| / V %.1e, |c - x| / sqrt(V) rms %.4f max %.4f, agreement %.3f" % (
            m, np.max(np.abs(r["volumes"] - Vs) / Vs), np.sqrt(np.mean(err ** 2)), err.max(), agree))
    cols = GL.colors(n, 3)
    cracks = design_cracks(P, inv, 1500)

    # second impact: nested glass designs in the fragments of ours near it, solved by
    # prescribed areas and by ours
    parent = runs["ours"]
    x1 = np.array(args.second)
    hit = set(np.where(np.linalg.norm(parent["centroids"] - x1, axis=1) < args.radius)[0])
    nested = []
    for i, loop in parent["polys"]:
        if i not in hit:
            continue
        A = abs(cells.polygon_area(loop))
        xs, Vs, (Ps, invs) = design.glass(loop, x1, rings=2, rays=12, r0=0.3 * np.sqrt(A), growth=2.6, seed=1 + i,
                                          res=int(1500 / np.sqrt(A / 0.05) + 600))
        sub = {"F": cells.solve("F", xs, Vs, domain=loop, polygons=True),
               "ours": cells.solve("Halpha", xs, Vs, targets=xs, alpha=-0.99, domain=loop, polygons=True,
                                   max_iter=400)}
        # the largest alpha that converges, from the practical bound up
        for a in (10.0, 100.0):
            r = cells.solve("Halpha", xs, Vs, targets=xs, alpha=a, domain=loop, polygons=True, max_iter=400)
            if r["ok"]:
                sub["ours"] = r
        nested.append((i, loop, xs, Vs, sub, design_cracks(Ps, invs, int(1500 / np.sqrt(A / 0.05) + 600))))
        for m, r in sub.items():
            e = np.linalg.norm(r["centroids"] - xs, axis=1) / np.sqrt(Vs * r["volumes"].sum() / Vs.sum())
            print("  fragment %d, %-4s: %d children, area sum / parent - 1 = %.1e, |c - x| / sqrt(V) rms %.4f (alpha %g)"
                  % (i, m, len(xs), r["volumes"].sum() / A - 1, np.sqrt(np.mean(e ** 2)), r.get("alpha", 0)))

    pw = args.panel
    ph = pw / 2
    gap = 0.04
    title = 0.14
    width = 4 * pw + 3 * gap
    height = 3 * (ph + title) + 2 * gap
    fig = plt.figure(figsize=(width, height))

    def axes(col, row):
        x0 = col * (pw + gap)
        y0 = height - (row + 1) * (ph + title) - row * gap
        ax = fig.add_axes([x0 / width, y0 / height, pw / width, ph / height])
        ax.set_aspect("equal")
        ax.axis("off")
        return ax

    def draw_cells(ax, polys, colours, lw):
        for i, loop in polys:
            ax.add_patch(Polygon(loop, closed=True, facecolor=GL.tint(colours[i], 0.55), edgecolor="black",
                                 linewidth=lw, joinstyle="round"))

    def draw_design(ax, lw):
        # the pixels, then the cracks
        ax.scatter(P[::3, 0], P[::3, 1], c=[GL.tint(cols[k], 0.55) for k in inv[::3]], s=0.25, marker="s",
                   linewidths=0, rasterized=True)
        ax.add_collection(plt.matplotlib.collections.LineCollection(cracks, colors="black", linewidths=lw))

    def plate_outline(ax, lw=0.8):
        ax.add_patch(Polygon(domain, closed=True, fill=False, edgecolor="black", linewidth=lw, zorder=6))

    def frame(ax, box):
        ax.set_xlim(box[0], box[2])
        ax.set_ylim(box[1], box[3])

    full = (-0.01, -0.005, 2.01, 1.005)
    zoom = tuple(args.zoom)
    for c, (key, name) in enumerate(COLUMNS):
        for row, (box, lw, ms) in enumerate([(full, 0.25, 0.9), (zoom, 0.4, 2.0)]):
            ax = axes(c, row)
            if key == "design":
                draw_design(ax, lw)
            else:
                r = runs[key]
                draw_cells(ax, r["polys"], cols, lw)
                if row == 1:
                    ax.add_collection(plt.matplotlib.collections.LineCollection(
                        cracks, colors="0.45", linewidths=0.35, zorder=4))
                    for i in range(n):
                        ax.plot(*zip(x[i], r["centroids"][i]), color="black", linewidth=0.5, zorder=5)
                    ax.plot(r["centroids"][:, 0], r["centroids"][:, 1], "o", mfc="white", mec="black",
                            ms=ms, mew=0.35, zorder=6)
            if row == 1:
                ax.plot(x[:, 0], x[:, 1], "o", color="black", ms=0.7 * ms, mew=0, zorder=7)
            plate_outline(ax)
            if row == 0:
                ax.add_patch(Polygon([(zoom[0], zoom[1]), (zoom[2], zoom[1]), (zoom[2], zoom[3]), (zoom[0], zoom[3])],
                                     closed=True, fill=False, edgecolor="black", linewidth=0.5, ls="--", zorder=7))
                ax.set_title(name, fontsize=8, pad=2)
            frame(ax, box)

    # third row: second impact
    sub_cols = GL.colors(sum(len(s[2]) for s in nested), 5)
    keep = [(i, l) for i, l in parent["polys"] if i not in hit]

    def draw_second(ax, key):
        draw_cells(ax, keep, cols, 0.25)
        k = 0
        for i, loop, xs, Vs, sub, cr in nested:
            if key == "design":
                ax.add_patch(Polygon(loop, closed=True, facecolor=GL.tint(cols[i], 0.55), edgecolor="black",
                                     linewidth=0.25))
                ax.add_collection(plt.matplotlib.collections.LineCollection(cr, colors="black", linewidths=0.25))
            else:
                r = sub[key]
                draw_cells(ax, r["polys"], {j: sub_cols[k + j] for j in range(len(xs))}, 0.25)
            k += len(xs)
        ax.plot(*x1, "*", color="gold", mec="black", ms=5, mew=0.4, zorder=8)
        plate_outline(ax)
        frame(ax, full)

    for c, (key, name) in enumerate([("design", "second impact: target cracks"), ("F", "prescribed areas"),
                                     ("ours", "ours")]):
        ax = axes(c, 2)
        draw_second(ax, key)
        ax.set_title(name, fontsize=8, pad=2)

    # exploded view of our final fragments: pushed away from the nearest impact
    ax = axes(3, 2)
    rng = np.random.default_rng(7)
    pieces = [(cols[i], l) for i, l in keep]
    k = 0
    for i, loop, xs, Vs, sub, cr in nested:
        pieces += [(sub_cols[k + j], l) for j, l in sub["ours"]["polys"]]
        k += len(xs)
    for col, loop in pieces:
        c = loop.mean(0)
        src = impact if np.linalg.norm(c - impact) < np.linalg.norm(c - x1) else x1
        d = c - src
        r = np.linalg.norm(d) + 1e-9
        shift = 0.06 * d / r * np.exp(-r / 0.6) + 0.004 * rng.standard_normal(2)
        th = 0.08 * rng.standard_normal() * np.exp(-r / 0.4)
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        moved = (loop - c) @ R.T + c + shift
        ax.add_patch(Polygon(moved + (0.008, -0.008), closed=True, facecolor="0.75", edgecolor="none", zorder=1))
        ax.add_patch(Polygon(moved, closed=True, facecolor=GL.tint(col, 0.55), edgecolor="black", linewidth=0.25,
                             zorder=2))
    frame(ax, (-0.06, -0.06, 2.06, 1.06))
    ax.set_title("exploded (ours)", fontsize=8, pad=2)

    fig.savefig(args.out, dpi=args.dpi)
    plt.close(fig)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
