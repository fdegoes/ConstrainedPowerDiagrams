#!/usr/bin/env python3
"""Cross-section of a 3D frame coloured by the centroid gap |c_i - q_i| / h of each particle, PP against PPa,
from the frame CSVs of runPP3D (qx,qy,qz: the site q of the step's diagram; cx,cy,cz: the centroid c of its
cell; x,y,z are the advected positions, not the sites): the particles of
the slab |z - z0| <= thickness / 2, drawn in x (along the corridor) and y (up), one panel per run on the
gap scale of experiments/pp2d/render_gaps.py (white at 0, darkest blue at --gap-ref and above). Under each
panel, the rms and largest gap of the frame (all the particles).

  python3 experiments/pp3d/plot_gap_slice.py --run DIR/pp/frame_0272.csv:PP --run DIR/ppa8/frame_0272.csv:LABEL
      [--z0 25] [--thickness 0.5] [--gap-ref 0.04] [--h 0.25] [--out FILE]
writes FILE.pdf and FILE.png. With --points DIR, also DIR/<run>/frame_NNNN.f32 for render_karma.py: the
centroids with cz <= z0 (the cut) and gap / gap-ref (clipped to 1) in place of the speed.
"""
import argparse
import csv
import os

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
INK = "#2b2a27"
# The gap scale of plot_cell_slice.py (one hue, light to dark, not white).
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("gap", ["#c3dbf6", "#7fb0ea", "#2a78d6", "#0b3a75"])


def read(path):
    with open(path) as f:
        r = csv.reader(f)
        head = next(r)
        a = np.array([[float(v) for v in row] for row in r])
    if "qx" not in head:
        raise SystemExit("%s: no qx,qy,qz columns (the sites of the step's diagram; runPP3D after 2026-12-06)" % path)
    col = {k: a[:, head.index(k)] for k in ("qx", "qy", "qz", "cx", "cy", "cz")}
    q = np.c_[col["qx"], col["qy"], col["qz"]]
    c = np.c_[col["cx"], col["cy"], col["cz"]]
    return q, c, np.linalg.norm(c - q, axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="CSV:LABEL")
    ap.add_argument("--z0", type=float, default=25.0)
    ap.add_argument("--thickness", type=float, default=0.5)
    ap.add_argument("--gap-ref", type=float, default=0.04)
    ap.add_argument("--h", type=float, default=0.25)
    ap.add_argument("--points", help="also write the cut render points under this directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = [(p.rsplit(":", 1)[0], p.rsplit(":", 1)[1]) for p in a.run]
    data = [(label, path) + read(path) for path, label in runs]
    xs = np.concatenate([q[:, 0] for _, _, q, _, _ in data])
    ys = np.concatenate([q[:, 1] for _, _, q, _, _ in data])
    span = (xs.max() - xs.min(), ys.max() - ys.min())
    width = 7.0
    panel_h = width * span[1] / span[0]
    fig, axes = plt.subplots(len(data), 1, figsize=(width, len(data) * (panel_h + 0.45) + 0.35), squeeze=False)
    for ax, (label, path, q, c, gap) in zip(axes[:, 0], data):
        g = gap / a.h
        m = np.abs(q[:, 2] - a.z0) <= a.thickness / 2
        order = np.argsort(g[m])  # the largest gaps on top
        ax.scatter(c[m, 0][order], c[m, 1][order], c=g[m][order], cmap=CMAP, vmin=0.0, vmax=a.gap_ref, s=3,
                   linewidths=0)
        ax.set_xlim(xs.min() - 0.2, xs.max() + 0.2)
        ax.set_ylim(ys.min() - 0.2, ys.max() + 0.2)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(label, fontsize=8, color=INK, loc="left")
        ax.set_title("rms gap %.4f$h$, largest gap %.3f$h$" % (np.sqrt((g ** 2).mean()), g.max()), fontsize=7,
                     color=INK, loc="right")
        print("%s: %d particles, %d in the slab; rms gap %.4f h, mean %.4f h, largest %.3f h" % (
            label, len(g), m.sum(), np.sqrt((g ** 2).mean()), g.mean(), g.max()))
        if a.points:
            run = os.path.basename(os.path.dirname(path))
            d = os.path.join(a.points, run)
            os.makedirs(d, exist_ok=True)
            cut = c[:, 2] <= a.z0
            np.c_[c[cut], np.clip(g[cut] / a.gap_ref, 0.0, 1.0)].astype(np.float32).tofile(
                os.path.join(d, os.path.basename(path)[:-4] + ".f32"))
            src = os.path.join(os.path.dirname(path), "run.txt")
            open(os.path.join(d, "run.txt"), "w").write(open(src).read())
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0.0, a.gap_ref), cmap=CMAP)
    cb = fig.colorbar(sm, ax=axes[:, 0].tolist(), orientation="horizontal", fraction=0.05, pad=0.08, aspect=40)
    cb.set_label("gap $\\|c_i - q_i\\| / h$ (%g$h$ and above: darkest)" % a.gap_ref, fontsize=7, color=INK)
    cb.ax.tick_params(labelsize=7, colors=INK)
    for ext in (".pdf", ".png"):
        fig.savefig(a.out + ext, dpi=300, bbox_inches="tight")
    print("wrote %s.pdf, %s.png" % (a.out, a.out))


if __name__ == "__main__":
    main()
