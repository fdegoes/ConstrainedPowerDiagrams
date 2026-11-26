#!/usr/bin/env python3
"""Art-directed fracture in 2D: convex fragments whose areas V_i and centroids x_i are
those of a designed crack pattern (design.py), by existing methods without centroid
constraints and by ours.

Methods, all from the same targets (x, V):
  voronoi     Voronoi diagram of the seeds x (areas not controlled)
  F           power diagram of the seeds x with the areas V
  centroidal  areas V, then Lloyd iterations until the sites are the centroids
              (capacity-constrained centroidal diagram; the sites leave x)
  H           areas V and centroids x (exact; fails when no power diagram realizes them)
  Halpha<a>   softened centroids, sites q = x, stiffness a (negative: that fraction of
              the practical bound)
Metrics per method:
  area        max_i |A_i - V_i| / V_i
  com         rms and max_i |c_i - x_i| / sqrt(V_i) (centroid error relative to the
              size of the fragment itself)
  elongation  mean sqrt(l_max / l_min) of the second moments of the fragments
  agree       fraction of the domain in the same fragment as in the design (main run)

With --second, a second impact re-fractures the fragments of our result (the largest
alpha that converged) whose centroids are within --radius of it: each such fragment is
the domain of a nested design (glass about the second impact) and of nested solves by
every method; the other fragments are unchanged.

Writes runs/<domain>-<design>/metrics.txt, fragments.pdf and, with --second,
nested.txt and nested.pdf.

Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/fracture/run_fracture.py --domain plate --design glass
"""

import argparse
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
import cells  # noqa: E402
import design  # noqa: E402

LABELS = {"voronoi": "Voronoi (seeds)", "F": "areas (seeds)", "centroidal": "areas + Lloyd",
          "H": "ours, exact"}
BASELINES = ("voronoi", "F", "centroidal")


def label(m):
    if m in LABELS:
        return LABELS[m]
    a = float(m[6:])
    return r"ours, softened ($\alpha$ = %s)" % ("%g $\\times$ bound" % -a if a < 0 else "%g" % a)


def poly_moments(loop):
    """Area, centroid and central second moment of a simple counter-clockwise polygon."""
    x, y = loop[:, 0], loop[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = 0.5 * cr.sum()
    cx = ((x + x1) * cr).sum() / (6 * A)
    cy = ((y + y1) * cr).sum() / (6 * A)
    sxx = ((x * x + x * x1 + x1 * x1) * cr).sum() / 12 - A * cx * cx
    syy = ((y * y + y * y1 + y1 * y1) * cr).sum() / 12 - A * cy * cy
    sxy = ((x * y1 + 2 * x * y + 2 * x1 * y1 + x1 * y) * cr).sum() / 24 - A * cx * cy
    return A, np.array([cx, cy]), np.array([[sxx, sxy], [sxy, syy]])


def elongation(polys, n):
    acc = [np.zeros((2, 2)) for _ in range(n)]
    for i, loop in polys:
        acc[i] += poly_moments(loop)[2]
    vals = [np.sqrt(ev[1] / ev[0]) for ev in map(np.linalg.eigvalsh, acc) if ev[0] > 0]
    return float(np.mean(vals))


def solve_all(domain, x, V, alphas, exact=True):
    runs = {"voronoi": cells.solve("voronoi", x, domain=domain, polygons=True),
            "F": cells.solve("F", x, V, domain=domain, polygons=True),
            "centroidal": cells.solve("centroidal", x, V, domain=domain, polygons=True)}
    if exact:
        runs["H"] = cells.solve("H", x, V, targets=x, domain=domain, polygons=True, max_iter=400)
    for a in alphas:
        runs["Halpha%g" % a] = cells.solve("Halpha", x, V, targets=x, alpha=a, domain=domain, polygons=True,
                                           max_iter=400)
    return runs


def metrics(res, x, V):
    Vs = V * res["volumes"].sum() / V.sum()
    err = np.linalg.norm(res["centroids"] - x, axis=1) / np.sqrt(Vs)
    return {"area": float(np.max(np.abs(res["volumes"] - Vs) / Vs)),
            "com_rms": float(np.sqrt(np.mean(err ** 2))), "com_max": float(err.max()),
            "elongation": elongation(res["polys"], len(x)), "iterations": int(res.get("iterations", 0)),
            "seconds": res.get("seconds", 0.0), "alpha": res.get("alpha", 0.0)}


def table(runs, x, V, raster=None):
    lines = ["%-14s %9s %8s %8s %6s %6s %5s %8s %8s" % ("method", "area", "com rms", "com max", "elong", "agree",
                                                        "its", "ms", "alpha")]
    for m, res in runs.items():
        if not res["ok"]:
            lines.append("%-14s failed: %s" % (m, res["stderr"][:70]))
            continue
        k = metrics(res, x, V)
        agree = np.nan
        if raster is not None:
            P, inv = raster
            agree = float(np.mean(cells.labels(res, P[::4]) == inv[::4]))
        lines.append("%-14s %9.2e %8.4f %8.4f %6.3f %6.3f %5d %8.1f %8.3g" % (
            m, k["area"], k["com_rms"], k["com_max"], k["elongation"], agree, k["iterations"], 1e3 * k["seconds"],
            k["alpha"]))
    return "\n".join(lines)


def draw(ax, outline, res, x, V, lw=0.4):
    """Fragments coloured by log2 of realized / target area, with segments from the
    target centroids (red squares) to the realized ones."""
    if not res["ok"]:
        ax.text(0.5, 0.5, "failed", transform=ax.transAxes, ha="center", va="center")
    else:
        Vs = V * res["volumes"].sum() / V.sum()
        rel = res["volumes"] / Vs
        pc = PolyCollection([loop for _, loop in res["polys"]], array=np.log2([rel[i] for i, _ in res["polys"]]),
                            cmap="coolwarm", clim=(-1, 1), edgecolors="k", linewidths=lw)
        ax.add_collection(pc)
        for i in range(len(x)):
            ax.plot([x[i, 0], res["centroids"][i, 0]], [x[i, 1], res["centroids"][i, 1]], "-", c="k", lw=0.7)
    for loop in outline:
        ax.plot(*np.vstack([loop, loop[:1]]).T, "-", c="k", lw=1.0)
    ax.plot(x[:, 0], x[:, 1], "s", mfc="none", mec="tab:red", ms=1.8, mew=0.4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def draw_design(ax, domain, x, raster):
    P, inv = raster
    rng = np.random.default_rng(0)
    col = rng.uniform(0.35, 0.95, (inv.max() + 1, 3))
    ax.scatter(P[::7, 0], P[::7, 1], c=col[inv[::7]], s=0.3, marker="s", linewidths=0)
    ax.plot(*np.vstack([domain, domain[:1]]).T, "-", c="k", lw=1.0)
    ax.plot(x[:, 0], x[:, 1], "s", mfc="none", mec="tab:red", ms=1.8, mew=0.4)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def figure(path, panels, domain):
    cols = 3
    rows = (len(panels) + cols - 1) // cols
    w = np.ptp(domain[:, 0]) / np.ptp(domain[:, 1])
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * w * cols, 2.3 * rows + 0.3), squeeze=False)
    for a, (title, fn) in enumerate(panels):
        ax = axes[a // cols, a % cols]
        fn(ax)
        ax.set_title(title, fontsize=8)
    for a in range(len(panels), rows * cols):
        axes[a // cols, a % cols].axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--domain", default="plate", choices=sorted(design.DOMAINS))
    ap.add_argument("--design", default="glass", choices=sorted(design.DESIGNS))
    ap.add_argument("--impact", type=float, nargs=2, default=[0.7, 0.45])
    ap.add_argument("--alphas", type=float, nargs="+", default=[-0.99, 10, 100])
    ap.add_argument("--second", type=float, nargs=2, default=None, help="second impact point")
    ap.add_argument("--radius", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    domain = design.DOMAINS[args.domain]
    x, V, raster = design.DESIGNS[args.design](domain, np.array(args.impact), seed=args.seed)
    name = "%s-%s" % (args.domain, args.design)
    out_dir = os.path.join(HERE, "runs", name)
    os.makedirs(out_dir, exist_ok=True)
    print("%s: %d fragments, areas %.2g to %.2g of the domain" % (name, len(x), V.min() / V.sum(), V.max() / V.sum()))

    runs = solve_all(domain, x, V, args.alphas)
    text = table(runs, x, V, raster)
    print(text)
    with open(os.path.join(out_dir, "metrics.txt"), "w") as f:
        f.write(text + "\n")
    panels = [("design (target partition)", lambda ax: draw_design(ax, domain, x, raster))]
    panels += [(label(m), lambda ax, m=m: draw(ax, [domain], runs[m], x, V)) for m in runs]
    figure(os.path.join(out_dir, "fragments.pdf"), panels, domain)

    if args.second is None:
        return
    # the parent: our result with the largest converged alpha
    ours = [m for m in runs if m.startswith("Halpha") and runs[m]["ok"]]
    parent = runs[max(ours, key=lambda m: runs[m]["alpha"])]
    x1 = np.array(args.second)
    hit = np.where(np.linalg.norm(parent["centroids"] - x1, axis=1) < args.radius)[0]
    loops = {i: l for i, l in parent["polys"] if i in set(hit)}
    print("second impact: %d fragments re-fractured (parent %s)" % (len(loops), label(max(ours, key=lambda m: runs[m]["alpha"]))))
    nested = {m: [] for m in list(BASELINES) + ["Halpha%g" % a for a in args.alphas]}
    targets = []
    lines = []
    for i, loop in loops.items():
        A = abs(cells.polygon_area(loop))
        xs, Vs, _ = design.glass(loop, x1, rings=4, rays=7, r0=0.25 * np.sqrt(A), growth=1.6,
                                 seed=args.seed + i, res=int(1500 / np.sqrt(A / 0.05) + 600))
        if len(xs) < 3:
            continue
        sub = solve_all(loop, xs, Vs, args.alphas, exact=False)
        targets.append((loop, xs, Vs))
        for m, r in sub.items():
            nested[m].append(r)
            if r["ok"]:
                # the children tile their parent
                lines.append("parent %3d %-14s children %2d, area sum / parent - 1 = %.1e" % (
                    i, m, len(xs), r["volumes"].sum() / A - 1))
    with open(os.path.join(out_dir, "nested.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
        for m, rs in nested.items():
            ks = [metrics(r, xs, Vs) for r, (_, xs, Vs) in zip(rs, targets) if r["ok"]]
            if ks:
                f.write("%-14s %d/%d ok, com rms %.4f, com max %.4f, area max %.1e\n" % (
                    m, len(ks), len(rs), np.sqrt(np.mean([k["com_rms"] ** 2 for k in ks])),
                    max(k["com_max"] for k in ks), max(k["area"] for k in ks)))
    print(open(os.path.join(out_dir, "nested.txt")).read().split("\n", len(lines))[-1])

    def draw_nested(ax, m):
        keep = {i: l for i, l in parent["polys"] if i not in loops}
        ax.add_collection(PolyCollection(list(keep.values()), facecolors="0.9", edgecolors="k", linewidths=0.4))
        for r, (loop, xs, Vs) in zip(nested[m], targets):
            draw(ax, [loop], r, xs, Vs, lw=0.3)
        ax.plot(*np.vstack([domain, domain[:1]]).T, "-", c="k", lw=1.0)
        ax.plot(*x1, "*", c="gold", mec="k", ms=8, mew=0.5)
    figure(os.path.join(out_dir, "nested.pdf"), [(label(m), lambda ax, m=m: draw_nested(ax, m)) for m in nested],
           domain)


if __name__ == "__main__":
    main()
