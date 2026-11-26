#!/usr/bin/env python3
"""Two-scale microstructure recovery (experiments/reducible/subgrains.py): a synthetic
ground truth of grains split into subgrains that is one power diagram reducing to the
grains, measured with noise (subgrain areas and centroids, and grain membership), and
recovered by ours (the grains by our joint dual on their grouped measurements, then each
grain's subgrains by the subdivision rule fitted with the restricted joint dual), by our
global H_alpha on all the subgrains at once, and by prescribed areas at the measured
centroids. Thick lines: the true grains; cells coloured by the grain they were fitted to.

  latex/figures/subgrains.pdf
Needs build/solveCells (about 8 minutes):
  external/bourne/.venv/bin/python -I benchmarks/figures/plot_subgrains.py [--sigma 0.01]
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plot_intro as PI  # noqa: E402  (sets MPLCONFIGDIR and the Agg backend)

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

GL = PI.GL
RED = os.path.join(PI.ROOT, "experiments", "reducible")
for p in (RED, os.path.join(PI.ROOT, "experiments", "apps"), os.path.join(PI.ROOT, "experiments", "fracture")):
    sys.path.insert(0, p)
import cells  # noqa: E402
import subgrains as SG  # noqa: E402

OUT = os.path.join(PI.ROOT, "latex", "figures", "subgrains.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sigma", type=float, default=0.01)
    ap.add_argument("--grains", type=int, default=30)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--panel", type=float, default=1.68)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    n = args.grains
    coarse, kids, truth, tpar, _, _ = SG.make_truth(n, rng)
    meas = SG.measure(kids, args.sigma, np.random.default_rng(100 + int(1000 * args.sigma)))
    grains, used = SG.fit_grains(meas, n)
    pieces, maps, fits = SG.fit_subgrains(grains, meas, n)
    ours, opar, _ = SG.embed(grains, pieces)
    Vall = np.concatenate([meas[I]["V"] for I in range(n)])
    Call = np.vstack([meas[I]["C"] for I in range(n)])
    gr = np.array([I for I in range(n) for _ in range(len(meas[I]["V"]))])
    glob = None
    for a in (100.0, 10.0, -0.99):
        glob = cells.solve("Halpha", Call, Vall, targets=Call, alpha=a, domain=SG.PLATE, polygons=True, max_iter=400)
        if glob["ok"]:
            break
    areas = cells.solve("F", Call, Vall, domain=SG.PLATE, polygons=True)

    pts = np.random.default_rng(0).random((200000, 2)) * [2, 1]
    true_grain = tpar[cells.labels(truth, pts)]
    for name, r, owner in [("ours", ours, opar), ("global H_alpha", glob, gr), ("prescribed areas", areas, gr)]:
        print("%-17s domain in the right grain: %.4f" % (name, np.mean(owner[cells.labels(r, pts)] == true_grain)))

    cols = GL.colors(n, 7)
    grain_edges = []
    for _, l in coarse["polys"]:
        grain_edges += [(l[i], l[(i + 1) % len(l)]) for i in range(len(l))]
    pw, ph, gap, title = args.panel, args.panel / 2, 0.04, 0.14
    width, height = 4 * pw + 3 * gap, ph + title
    fig = plt.figure(figsize=(width, height))
    for c, (name, r, owner) in enumerate([("ground truth", truth, tpar), ("ours", ours, opar),
                                          ("our global solve", glob, gr), ("prescribed areas", areas, gr)]):
        ax = fig.add_axes([c * (pw + gap) / width, 0, pw / width, ph / height])
        ax.add_collection(PolyCollection([l for _, l in r["polys"]],
                                         facecolors=[GL.tint(cols[owner[i]], 0.55) for i, _ in r["polys"]],
                                         edgecolors="black", linewidths=0.2))
        ax.add_collection(LineCollection(grain_edges, colors="black", linewidths=0.9))
        ax.set_xlim(-0.005, 2.005)
        ax.set_ylim(-0.005, 1.005)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(name, fontsize=8, pad=2)
    fig.savefig(args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
