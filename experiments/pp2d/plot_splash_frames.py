#!/usr/bin/env python3
"""Figure of the splash with a free surface: a grid with one column per run and one row per frame, each
panel drawn as in the close-up video (render_cells.py --layout big): the cells coloured by their centroid
gap / h on one linear scale, with close-ups of the free surface and of the bulk in the upper left (clear of
the wall jet), where the sites are dots and the gaps c - q arrows from them, M times longer. The view is cut at
y = --ymax (the air above the fluid; the count of particles above it is printed). The figure has no
colour bar and no labels on the close-ups: the scale and the gaps of the close-ups (printed) go in the
caption.

The close-ups are those of the video: the free surface of each run above x = --surface-x, and the
particle of each run that stays the farthest from its free surface and the walls (render_cells "bulk").

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/plot_splash_frames.py --out latex/figures/flow-ppa-splash-frames
      --run DIR:LABEL --run DIR:LABEL --frame K --frame K [--frame-dt 0.02] [--gap-ref 0.04] [--zoom 3]
K indexes the saved frames after frame 0 (as render_cells.py), at time (K + 1) --frame-dt.
"""
import argparse
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_cells as C  # noqa: E402
import render_gaps as G  # noqa: E402

INK, GREY = C.INK, C.GREY
plt.rcParams.update({"font.size": 8})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="DIR:LABEL, one per column")
    ap.add_argument("--frame", action="append", type=int, required=True, help="frame index, one per row")
    ap.add_argument("--out", required=True, help="output path without extension (.pdf and .png)")
    ap.add_argument("--frame-dt", type=float, default=0.02)
    ap.add_argument("--gap-ref", type=float, default=0.04)
    ap.add_argument("--zoom", type=float, default=3.0)
    ap.add_argument("--magnify", type=float, default=20.0)
    ap.add_argument("--surface-x", type=float, default=-0.3)
    ap.add_argument("--ymax", type=float, default=0.65, help="top of the view")
    ap.add_argument("--window-colors", default="#e8590c,#1b5e20",
                    help="colours of the free-surface and bulk windows (box and close-up frame)")
    a = ap.parse_args()
    G.BOX[0] = (-0.5, -0.5, 1.0, 1.0)
    G.FREE_SURFACE[0] = True
    a.windows = [C.parse_window("surface:%g=free surface" % a.surface_x), C.parse_window("bulk=bulk")]
    a.gap_arrows = 0.02  # the gaps as arrows from the sites, a.magnify times longer (no key: in the caption)
    runs = []
    for r in a.run:
        d, label = r.split(":", 1)
        frames, alpha = G.frames_of(d), G.run_alpha(d)
        runs.append((frames, alpha, label, [C.window_centers(frames, alpha, w, a.zoom) for w in a.windows]))
    nr, nc = len(a.frame), len(runs)
    side, gap, left, bottom, top = 3.3, 0.12, 0.25, 0.05, 0.22
    x0, y0, x1, _ = G.BOX[0]
    height = side * (a.ymax - y0) / (x1 - x0)  # panel height of the cut view
    fig = plt.figure(figsize=(left + nc * side + (nc - 1) * gap + 0.05, bottom + nr * (height + 0.42) + top))
    W, H = fig.get_size_inches()
    s = 0.45  # line widths of render_cells at this size
    for i, k in enumerate(a.frame):
        y = bottom + (nr - 1 - i) * (height + 0.42) + 0.42
        fig.text(0.08 / W, (y + height / 2) / H, "$t = %.2f$" % ((k + 1) * a.frame_dt), rotation=90, ha="left",
                 va="center", fontsize=9, color=INK)
        for j, (frames, alpha, label, centers) in enumerate(runs):
            fr = G.load(frames[k], alpha)
            half = a.zoom * fr["h"]
            windows = [(c[k] - half, c[k] + half) for c in centers]
            cells = G.cells_of(fr)
            g = C.gap_h(fr)
            x = left + j * (side + gap)
            ax = fig.add_axes([x / W, y / H, side / W, height / H])
            C.draw_domain(ax, fr, cells, a, s, windows)
            ax.set_ylim(y0 - 0.002 * (x1 - x0), a.ymax)
            above = int((fr["q"][:, 1] > a.ymax).sum())
            if above:
                print("%s, frame %d: %d particles above y = %g, not shown" % (label, k, above, a.ymax))
            if i == 0:
                ax.set_title(label, fontsize=9, color=INK, pad=3)
            fig.text((x + side / 2) / W, (y - 0.04) / H, "rms gap %.4f$h$\nlargest gap %.3f$h$" % (
                np.sqrt(np.mean(g ** 2)), g.max()), ha="center", va="top", fontsize=7.5, color=GREY,
                linespacing=1.25)
            for m, (window, (_, _, name)) in enumerate(zip(windows, a.windows)):
                inside = np.all((fr["q"] > window[0]) & (fr["q"] < window[1]), axis=1)
                isz, pad = 0.34 * side, 0.02 * side
                ix = x + pad + m * (isz + 0.1 * side)
                iy = y + height - isz - pad
                iax = fig.add_axes([ix / W, iy / H, isz / W, isz / H])
                iax.add_patch(plt.Rectangle(tuple(window[0]), *(window[1] - window[0]), fc="white", ec="none",
                                            zorder=0))
                C.draw_window(iax, fr, cells, a, s * 0.9, window)
                iax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=iax.transAxes, fill=False,
                                            ec=C.window_color(a, m), lw=1.4, clip_on=False))
                print("%s, t = %.2f, %s close-up: rms gap %.4fh, largest %.3fh" % (
                    label, (k + 1) * a.frame_dt, name, np.sqrt(np.mean(g[inside] ** 2)), g[inside].max()))
    for ext in (".pdf", ".png"):
        fig.savefig(a.out + ext, dpi=300)
    plt.close(fig)
    print("wrote", a.out + ".pdf")


if __name__ == "__main__":
    main()
