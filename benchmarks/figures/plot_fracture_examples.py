#!/usr/bin/env python3
"""2D fracture examples (experiments/fracture/fracture_lib.py): a designed crack pattern
gives the target mass (area) and centre of mass (centroid) of every fragment, and the
fragments are the cells of a power diagram with exactly these areas and, as closely as a
power diagram allows, these centroids (ours: H_alpha with sites at the targets, alpha
continued from the practical bound). Compared with prescribed areas at the target
centroids (F). Each fragment keeps the colour of its design fragment.

Rows: radial shards about an impact (plate); the same pattern on a plate with a hole and
on a vase (non-convex); a sequential crack pattern (cracks splitting the largest fragment,
with T-junctions, as in drying mud). Thin dark lines on the results: the target cracks. Then the multi-impact sequence: three
impacts, each re-fracturing the fragments near it inside its parent fragment, and an
exploded view.

  latex/figures/fracture-examples.pdf, latex/figures/fracture-sequence.pdf
  external/bourne/.venv/bin/python -I benchmarks/figures/plot_fracture_examples.py
"""

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_intro as PI  # noqa: E402  (sets MPLCONFIGDIR and the Agg backend)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402

GL = PI.GL
for p in (os.path.join(PI.ROOT, "experiments", "fracture"), os.path.join(PI.ROOT, "experiments", "apps")):
    sys.path.insert(0, p)
import cells  # noqa: E402
import fracture_lib as FL  # noqa: E402

OUT = os.path.join(PI.ROOT, "latex", "figures", "fracture-examples.pdf")
OUT_SEQ = os.path.join(PI.ROOT, "latex", "figures", "fracture-sequence.pdf")


def examples():
    rng = np.random.default_rng(150)
    out = []
    d = FL.plate()
    out.append(("radial shards", d, FL.glass_on(d, np.array([0.7, 0.45]))))
    d = FL.plate_with_hole()
    out.append(("plate with a hole", d, FL.glass_on(d, np.array([0.7, 0.55]))))
    d = FL.vase()
    out.append(("vase", d, FL.glass_on(d, np.array([1.08, 0.75]), r0=0.05, growth=2.4)))
    d = FL.plate()
    out.append(("sequential cracks", d, FL.from_polygons(d, FL.sequential_cracks(d.outer, 150, rng))))
    return out


def colour_of_target(raster, n, seed):
    cols = GL.colors(n, seed)
    return [GL.tint(c, 0.6) for c in cols]


def label_image(raster):
    """The design's labels as an image on its grid (-1 outside the domain), its extent, and
    a mask of the crack pixels (label changes)."""
    P, inv = raster
    xs, ix = np.unique(np.round(P[:, 0], 9), return_inverse=True)
    ys, iy = np.unique(np.round(P[:, 1], 9), return_inverse=True)
    img = np.full((len(ys), len(xs)), -1)
    img[iy, ix] = inv
    h = 0.5 * (xs[1] - xs[0])
    crack = np.zeros(img.shape, bool)
    crack[:-1, :] |= (img[:-1, :] != img[1:, :]) & (img[:-1, :] >= 0) & (img[1:, :] >= 0)
    crack[:, :-1] |= (img[:, :-1] != img[:, 1:]) & (img[:, :-1] >= 0) & (img[:, 1:] >= 0)
    return img, (xs[0] - h, xs[-1] + h, ys[0] - h, ys[-1] + h), crack


def draw_design(ax, dom, raster, cols):
    img, ext, crack = label_image(raster)
    rgb = np.ones(img.shape + (4,))
    rgb[..., 3] = 0
    inside = img >= 0
    rgb[inside, :3] = np.array(cols)[img[inside]]
    rgb[inside, 3] = 1
    rgb[crack] = (0, 0, 0, 1)
    ax.imshow(rgb, origin="lower", extent=ext, interpolation="nearest")


def draw_cracks(ax, raster):
    img, ext, crack = label_image(raster)
    ov = np.zeros(img.shape + (4,))
    ov[crack] = (0.45, 0.0, 0.0, 0.8)
    ax.imshow(ov, origin="lower", extent=ext, interpolation="nearest", zorder=4)


def draw_cells(ax, res, cols, lw=0.25):
    ax.add_collection(PolyCollection([l for _, l in res["polys"]], facecolors=[cols[i] for i, _ in res["polys"]],
                                     edgecolors="black", linewidths=lw))


def outline(ax, dom, lw=0.7):
    for l in dom.loops():
        ax.add_patch(Polygon(l, closed=True, fill=False, edgecolor="black", linewidth=lw, zorder=5))


def frame(ax, dom):
    lo, hi = dom.outer.min(0), dom.outer.max(0)
    pad = 0.01 * np.ptp(dom.outer[:, 0])
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", type=float, default=2.2, help="printed width of a 2:1 panel (inches)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--out-seq", default=OUT_SEQ)
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    rows = []
    print("%-18s %5s | %-24s | %-24s | %-30s" % ("example", "n", "Voronoi (area, com, agree)",
                                                  "areas F (com rms, agree)", "ours (com rms/max, agree, alpha)"))
    for name, dom, (x, V, raster) in examples():
        vor = dom.solve("voronoi", x, polygons=True)
        F = dom.solve("F", x, volumes=V, polygons=True)
        t0 = time.time()
        ours, alpha = FL.solve_ours(dom, x, V)
        dt = time.time() - t0
        kv, kf, ko = (FL.metrics(r, x, V, raster) for r in (vor, F, ours))
        print("%-18s %5d | %6.1fx %6.3f %6.3f   | %6.3f %6.3f            | %6.4f %5.3f %6.3f  a=%-5g %.1fs" % (
            name, len(x), kv["area"], kv["com_rms"], kv["agree"], kf["com_rms"], kf["agree"],
            ko["com_rms"], ko["com_max"], ko["agree"], alpha, dt))
        rows.append((name, dom, x, V, raster, F, ours))

    # examples figure: rows of design | prescribed areas | ours
    pw = args.panel
    title_h, gap = 0.15, 0.05
    aspects = [np.ptp(d.outer[:, 1]) / np.ptp(d.outer[:, 0]) for _, d, *_ in rows]
    heights = [min(pw * a, 0.8 * pw) for a in aspects]
    pws = [h / a for h, a in zip(heights, aspects)]
    # tall shapes (the vase) are drawn at the same height as a 2:1 panel would be... keep width
    width = 3 * pw + 2 * gap
    height = sum(h + title_h for h in heights) + gap * (len(rows) - 1)
    fig = plt.figure(figsize=(width, height))
    y = height
    for (name, dom, x, V, raster, F, ours), h, w in zip(rows, heights, pws):
        y -= title_h + h
        x0 = 0.5 * (pw - w)
        cols = colour_of_target(raster, len(x), 3)
        for c, (title, fn) in enumerate([
                ("%s: target cracks" % name, lambda ax: draw_design(ax, dom, raster, cols)),
                ("prescribed areas", lambda ax: (draw_cells(ax, F, cols), draw_cracks(ax, raster))),
                ("ours", lambda ax: (draw_cells(ax, ours, cols), draw_cracks(ax, raster)))]):
            ax = fig.add_axes([(c * (pw + gap) + x0) / width, y / height, w / width, h / height])
            fn(ax)
            outline(ax, dom)
            frame(ax, dom)
            ax.set_title(title, fontsize=8, pad=2)
        y -= gap
    fig.savefig(args.out, dpi=args.dpi)
    plt.close(fig)
    print("wrote", args.out)

    # multi-impact sequence on the radial shards
    name, dom, x, V, raster, F, ours = rows[0]
    impacts = [np.array([1.45, 0.62]), np.array([0.35, 0.25]), np.array([1.15, 0.2])]
    state = [(i, l, None) for i, l in ours["polys"]]  # (parent id, polygon, colour)
    base_cols = colour_of_target(raster, len(x), 3)
    state = [(i, l, base_cols[i]) for i, l, _ in state]
    stages = [list(state)]
    seq_cols = GL.colors(400, 11)
    used = 0
    for k, xi in enumerate(impacts):
        nxt = []
        hit = {q for q, s in enumerate(state) if np.linalg.norm(s[1].mean(0) - xi) < 0.3}
        for q, s in enumerate(state):
            if q not in hit:
                nxt.append(s)
                continue
            sub = FL.Domain(s[1])
            A = sub.area()
            xs, Vs, rs = FL.glass_on(sub, xi, rings=2, rays=12, r0=0.3 * np.sqrt(A), growth=2.6, seed=7 + k,
                                     res=int(900 / np.sqrt(A / 0.05)) + 400)
            if len(xs) < 2:
                nxt.append(s)
                continue
            r, a = FL.solve_ours(sub, xs, Vs)
            if not r["ok"]:
                nxt.append(s)
                continue
            m = FL.metrics(r, xs, Vs, rs)
            print("impact %d: fragment of area %.3f -> %d children (alpha %g, com rms %.3f, area sum / parent - 1 = %.1e)" % (
                k + 1, A, len(xs), a, m["com_rms"], r["volumes"].sum() / A - 1))
            for j, l in r["polys"]:
                nxt.append((None, l, GL.tint(seq_cols[used % len(seq_cols)], 0.6)))
                used += 1
        state = nxt
        stages.append(list(state))

    n_st = len(stages) + 1
    w1 = pw
    h1 = pw / 2
    width = n_st * w1 + (n_st - 1) * gap
    fig = plt.figure(figsize=(width, h1 + title_h))
    titles = ["fracture"] + ["impact %d" % (k + 1) for k in range(len(impacts))] + ["exploded"]
    rng = np.random.default_rng(5)
    for c in range(n_st):
        ax = fig.add_axes([c * (w1 + gap) / width, 0, w1 / width, h1 / (h1 + title_h)])
        st = stages[min(c, len(stages) - 1)]
        if c < len(stages):
            ax.add_collection(PolyCollection([l for _, l, _ in st], facecolors=[col for _, _, col in st],
                                             edgecolors="black", linewidths=0.25))
            for k in range(min(c, len(impacts))):
                ax.plot(*impacts[k], "*", color="gold", mec="black", ms=5, mew=0.4, zorder=6)
            outline(ax, dom)
            frame(ax, dom)
        else:
            for _, l, col in st:
                cc = l.mean(0)
                src = min([np.array([0.7, 0.45])] + impacts, key=lambda p: np.linalg.norm(cc - p))
                dvec = cc - src
                rr = np.linalg.norm(dvec) + 1e-9
                shift = 0.05 * dvec / rr * np.exp(-rr / 0.6) + 0.003 * rng.standard_normal(2)
                th = 0.08 * rng.standard_normal() * np.exp(-rr / 0.4)
                R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
                mv = (l - cc) @ R.T + cc + shift
                ax.add_patch(Polygon(mv + (0.006, -0.006), closed=True, facecolor="0.75", edgecolor="none", zorder=1))
                ax.add_patch(Polygon(mv, closed=True, facecolor=col, edgecolor="black", linewidth=0.25, zorder=2))
            ax.set_xlim(-0.06, 2.06)
            ax.set_ylim(-0.06, 1.06)
            ax.set_aspect("equal")
            ax.axis("off")
        ax.set_title(titles[c], fontsize=8, pad=2)
    fig.savefig(args.out_seq, dpi=args.dpi)
    plt.close(fig)
    print("wrote", args.out_seq)


if __name__ == "__main__":
    main()
