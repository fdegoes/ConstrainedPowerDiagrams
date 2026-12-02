#!/usr/bin/env python3
"""Figure comparing the centroid gaps of one frame across alpha (run_pp_diagram.py --cleanup keeps the
frames every 0.1 of time). For each time step (one row per --dt), the reference is the run with alpha = 0
(the diagram of F): its saved frame with the largest gap, and the particle of that gap, fix the frame and
the zoom window; every column shows that frame and window for one alpha, with the cells coloured by
their gap / h, the sites as squares and the centroids as dots at q + M (c - q) (render_gaps.py).

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/plot_gap_frames.py --runs DIR --out fig.pdf
      [--dt 0.01] [--eps C1] [--alpha 0 2 8 32] [--zoom 3] [--magnify 20]
DIR is the output directory of one run_pp_diagram.py sweep (e.g. runs/pp-diagram-tol0.0001-uniform);
--eps selects the GM time scale (the run directory name, e.g. C1 or Cdt1) and is omitted for PP.
Instead of --eps / --alpha, the columns can be given one by one with --col EPS:ALPHA:LABEL (EPS empty
for PP), e.g. --col "Cdt1:0:GM, eps = dt" --col "C1:0:GM, eps = h/U0" --col "C1:4:ours, alpha = 4";
the first column is the reference.
"""
import argparse
import glob
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_gaps as G  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})


def run_dir(runs, dt, eps, alpha):
    parts = [runs, "dt%g" % dt] + ([eps] if eps else []) + ["F" if alpha == 0 else "Ga-alpha%g" % alpha]
    return os.path.join(*parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dt", nargs="+", type=float, default=[0.01])
    ap.add_argument("--eps", help="GM: the eps directory (C1, Cdt1, ...)")
    ap.add_argument("--alpha", nargs="+", type=float, default=[0, 2, 8, 32])
    ap.add_argument("--zoom", type=float, default=3.0)
    ap.add_argument("--magnify", type=float, default=20.0)
    ap.add_argument("--vmin", type=float, default=1e-3)
    ap.add_argument("--vmax", type=float, default=0.3)
    ap.add_argument("--label", default="ours", help="name of the alpha > 0 columns")
    ap.add_argument("--base", default="PP", help="name of the alpha = 0 column")
    ap.add_argument("--col", action="append", help="EPS:ALPHA:LABEL, one per column (the first: the reference)")
    a = ap.parse_args()
    cols = []
    for c in a.col or []:
        e, x, label = c.split(":", 2)
        cols.append((e or None, float(x), label))
    if not cols:
        cols = [(a.eps, x, a.base if x == 0 else "%s, $\\alpha = %g$" % (a.label, x)) for x in a.alpha]
    nr, nc = len(a.dt), len(cols)
    fig, axes = plt.subplots(nr, nc, figsize=(1.75 * nc, 1.9 * nr + 0.5), squeeze=False)
    for i, dt in enumerate(a.dt):
        ref = run_dir(a.runs, dt, cols[0][0], cols[0][1])
        frame, track = G.largest_gap(ref, G.run_alpha(ref))
        if frame is None:
            sys.exit("no saved frames in " + ref)
        name = os.path.basename(frame)
        center = G.load(frame, G.run_alpha(ref))["q"][track]
        for j, (eps, alpha, col) in enumerate(cols):
            ax = axes[i, j]
            d = run_dir(a.runs, dt, eps, alpha)
            path = os.path.join(d, name)
            if not os.path.exists(path):
                ax.text(0.5, 0.5, "no frame\n(run stopped)", ha="center", va="center", transform=ax.transAxes)
                ax.set_axis_off()
                continue
            fr = G.load(path, G.run_alpha(d))
            h = 1 / np.sqrt(len(fr["q"]))
            G.draw(None, ax, fr, h, a.vmin, a.vmax, center, a.zoom, a.magnify, show_full=False)
            ax.set_title("%s\nrms %.4f$h$, largest %.3f$h$" % (col, np.sqrt(np.mean(fr["gap"] ** 2)) / h,
                                                             fr["gap"].max() / h), fontsize=7)
            if j == 0:
                ax.set_ylabel("$\\Delta t = %g$, step %d" % (dt, int(name[6:10])), fontsize=7)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    cax = fig.add_axes([0.3, 0.05, 0.4, 0.022])
    sm = plt.cm.ScalarMappable(cmap=G.CMAP, norm=G.norm(a.vmin, a.vmax))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_label("centroid gap / $h$ (segments magnified $\\times$%g)" % a.magnify, fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.savefig(a.out, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
