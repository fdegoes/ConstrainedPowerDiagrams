#!/usr/bin/env python3
"""Video of the power cells of runPP2D runs, side by side, in the style of the 2015 Power Particles video
(the four-vortex "Adaptive initialization" clip): thin dark-red cell edges in a red frame and a caption
under each panel.

Two layouts:
- without --window, one row of whole-domain panels with white cells, each site drawn as a dark dot and
  the centroid of its cell as a blue dot at q + M (c - q), joined to the site (M: --magnify; the gaps are
  about 1% of a spacing), and a title block at the top right;
- with --window CX,CY, one row with the whole domain of every run followed by the fixed window of
  half-width --zoom spacings about (CX, CY) of every run (outlined on the whole-domain panels). The
  whole-domain cells are coloured by their centroid gap |c - q| / h, divided by the fixed value
  --gap-ref (the same for every run and frame, clipped at 1), with the edges on top; the windows show
  the sites as squares and the centroids as circles at q + M (c - q). The title is a line at the top;
- with --layout big (two runs), two large whole-domain panels coloured by gap as above, and with
  --window the two windows as insets over their outer top corners, joined to the outlined window.

The frames of the runs (runPP2D --csv-every) are matched by their index; --last limits the frames used.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/render_cells.py --out video.mp4 \\
      --run DIR:CAPTION [--run DIR:CAPTION ...] [--title "Power Particles" --title "5k particles"]
      [--dt 0.01] [--frame-dt 0.1] [--magnify 20] [--fps 24] [--size 1280x720] [--last N]
      [--window CX,CY --zoom 3 --gap-ref 0.02] [--layout row|big] [--stride N] [--stills K K ...]
--stills writes the frames K as PNG files next to --out instead of the video.
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_gaps as G  # noqa: E402

EDGE, SITE, CENTROID, INK, GREY = "#a0161b", "#3a0a0c", "#1f3fd6", "#111111", "#555555"


def gap_h(fr):
    return np.linalg.norm(fr["c"] - fr["q"], axis=1) * np.sqrt(len(fr["q"]))


def frame_box(ax, lo, hi, s):
    ax.add_patch(plt.Rectangle(tuple(lo), *(hi - lo), fill=False, ec=EDGE, lw=0.8 * s))
    pad = 0.002 * (hi - lo)[0]
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.axis("off")


def draw_domain(ax, fr, cells, a, s, window=None):
    """The whole domain: white cells with sites and centroids, or (--gap-ref) cells coloured by gap."""
    if a.gap_ref:
        faces = G.CMAP(np.clip(gap_h(fr) / a.gap_ref, 0.0, 1.0))
        ax.add_collection(PolyCollection(cells, facecolors=faces, edgecolors=EDGE, linewidths=0.3 * s))
    else:
        shown = fr["q"] + a.magnify * (fr["c"] - fr["q"])
        ax.add_collection(PolyCollection(cells, facecolors="white", edgecolors=EDGE, linewidths=0.35 * s))
        ax.add_collection(LineCollection(np.stack([fr["q"], shown], axis=1), colors=CENTROID, linewidths=0.3 * s))
        ax.plot(fr["q"][:, 0], fr["q"][:, 1], ".", ms=0.9 * s, color=SITE, mew=0)
        ax.plot(shown[:, 0], shown[:, 1], ".", ms=0.9 * s, color=CENTROID, mew=0)
    if window is not None:
        ax.add_patch(plt.Rectangle(tuple(window[0]), *(window[1] - window[0]), fill=False, ec=INK, lw=1.2 * s))
    frame_box(ax, np.array([-0.5, -0.5]), np.array([0.5, 0.5]), s)


def draw_window(ax, fr, cells, a, s, window):
    """The window: white cells, sites as squares, centroids as circles at q + M (c - q)."""
    lo, hi = window
    h = 1 / np.sqrt(len(fr["q"]))
    keep = np.flatnonzero(np.all((fr["q"] > lo - 2 * h) & (fr["q"] < hi + 2 * h), axis=1))
    q = fr["q"][keep]
    shown = q + a.magnify * (fr["c"][keep] - q)
    ax.add_collection(PolyCollection([cells[i] for i in keep], facecolors="white", edgecolors=EDGE,
                                     linewidths=0.9 * s))
    ax.add_collection(LineCollection(np.stack([q, shown], axis=1), colors=CENTROID, linewidths=0.8 * s))
    ax.plot(q[:, 0], q[:, 1], "s", ms=4.0 * s, mfc="white", mec=SITE, mew=0.9 * s)
    ax.plot(shown[:, 0], shown[:, 1], "o", ms=3.4 * s, color=CENTROID, mew=0)
    frame_box(ax, lo, hi, s)


def stats_line(g):
    return "rms gap %.4f h, largest %.3f h" % (np.sqrt(np.mean(g ** 2)), g.max())


def figure_row(runs, k, a, size):
    """Without --window: one row of whole-domain panels, title block at the top right."""
    w, h = size
    s = h / 720.0
    fig = plt.figure(figsize=(w / 100.0, h / 100.0), dpi=100)
    n = len(runs)
    side_h = min(0.82 / n * w / h, 0.47)
    side = side_h * h / w
    gap = (0.94 - n * side) / max(n - 1, 1)
    for j, (frames, alpha, caption) in enumerate(runs):
        fr = G.load(frames[k], alpha)
        x0 = 0.03 + j * (side + gap)
        draw_domain(fig.add_axes([x0, 0.2, side, side_h]), fr, G.R.power_cells(fr["p"], fr["lam"]), a, s)
        fig.text(x0 + side / 2, 0.165, caption, ha="center", va="top", fontsize=11 * s, color=INK)
        fig.text(x0 + side / 2, 0.125, stats_line(gap_h(fr)), ha="center", va="top", fontsize=8.5 * s, color=GREY)
    lines = list(a.title) + ["dt = %g,  t = %.1f" % (a.dt, a.t0 + k * a.frame_dt)]
    for i, line in enumerate(lines):
        fig.text(0.95, 0.93 - i * 0.05, line, ha="right", va="top", color=INK,
                 fontsize=(17 if i == 0 else 13) * s, fontweight="bold" if i == 0 else "normal")
    y = 0.93 - len(lines) * 0.05
    fig.text(0.95, y, "dark dots: sites", ha="right", va="top", fontsize=9 * s, color=SITE)
    fig.text(0.95, y - 0.035, "blue dots: centroids, gaps magnified x%g" % a.magnify, ha="right", va="top",
             fontsize=9 * s, color=CENTROID)
    return fig


def figure_window(runs, k, a, size):
    """With --window: the whole domain of every run, then the window of every run, in one row."""
    w, h = size
    s = h / 720.0
    fig = plt.figure(figsize=(w / 100.0, h / 100.0), dpi=100)
    n = len(runs)
    frs = [G.load(frames[k], alpha) for frames, alpha, _ in runs]
    hq = 1 / np.sqrt(len(frs[0]["q"]))
    center = np.array([float(v) for v in a.window.split(",")])
    window = (center - a.zoom * hq, center + a.zoom * hq)
    m, gap, big_gap = 2 * n, 0.012, 0.03
    side = (0.96 - (m - 2) * gap - big_gap) / m
    side_h = side * w / h
    y0 = 0.5 - side_h / 2 + 0.02
    fig.text(0.02, 0.95, "   ·   ".join(a.title + ["dt = %g" % a.dt, "t = %.2f" % (a.t0 + k * a.frame_dt)]),
             ha="left", va="top", fontsize=15 * s, color=INK)
    for j, (fr, (_, _, caption)) in enumerate(zip(frs, runs)):
        cells = G.R.power_cells(fr["p"], fr["lam"])
        g = gap_h(fr)
        inside = np.all((fr["q"] > window[0]) & (fr["q"] < window[1]), axis=1)
        for col, zoomed in ((j, False), (n + j, True)):
            x0 = 0.02 + col * (side + gap) + (big_gap - gap if col >= n else 0.0)
            ax = fig.add_axes([x0, y0, side, side_h])
            if zoomed:
                draw_window(ax, fr, cells, a, s, window)
                label, line = "%s, window %gh x %gh" % (caption, 2 * a.zoom, 2 * a.zoom), stats_line(g[inside])
            else:
                draw_domain(ax, fr, cells, a, s, window)
                label, line = "%s, whole domain" % caption, stats_line(g)
            fig.text(x0 + side / 2, y0 - 0.015, label, ha="center", va="top", fontsize=11 * s, color=INK)
            fig.text(x0 + side / 2, y0 - 0.055, line, ha="center", va="top", fontsize=9 * s, color=GREY)
    # Colour bar under the whole-domain panels, legend under the windows.
    cax = fig.add_axes([0.02 + 0.1 * side, y0 - 0.16, n * side + (n - 1) * gap - 0.2 * side, 0.018])
    sm = plt.cm.ScalarMappable(cmap=G.CMAP, norm=matplotlib.colors.Normalize(0, a.gap_ref))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="max")
    cb.set_label("centroid gap / h (cells above %g h at the darkest colour)" % a.gap_ref, fontsize=9 * s)
    cb.ax.tick_params(labelsize=8 * s)
    xl = 0.02 + n * (side + gap) + big_gap - gap + side * 0.1
    fig.text(xl, y0 - 0.13, "□  sites", ha="left", va="top", fontsize=11 * s, color=SITE)
    fig.text(xl, y0 - 0.17, "●  centroids, at q + %g (c − q)" % a.magnify, ha="left", va="top",
             fontsize=11 * s, color=CENTROID)
    return fig


def figure_big(runs, k, a, size):
    """--layout big: two large whole-domain panels; with --window, the windows as insets over their outer
    top corners (the first run's at the top left, the second's at the top right)."""
    w, h = size
    s = h / 720.0
    fig = plt.figure(figsize=(w / 100.0, h / 100.0), dpi=100)
    frs = [G.load(frames[k], alpha) for frames, alpha, _ in runs]
    window = None
    if a.window:
        hq = 1 / np.sqrt(len(frs[0]["q"]))
        center = np.array([float(v) for v in a.window.split(",")])
        window = (center - a.zoom * hq, center + a.zoom * hq)
    side_h, gap, y0 = 0.75, 0.02, 0.175
    side = side_h * h / w
    x_first = 0.5 - side - gap / 2
    fig.text(0.5, 0.975, "   ·   ".join(a.title + ["dt = %g" % a.dt, "t = %.2f" % (a.t0 + k * a.frame_dt)] +
                                        ([a.note] if a.note else [])),
             ha="center", va="top", fontsize=15 * s, color=INK)
    for j, (fr, (_, _, caption)) in enumerate(zip(frs, runs)):
        cells = G.R.power_cells(fr["p"], fr["lam"])
        g = gap_h(fr)
        x0 = x_first + j * (side + gap)
        ax = fig.add_axes([x0, y0, side, side_h])
        draw_domain(ax, fr, cells, a, s, window)
        fig.text(x0 + side / 2, y0 - 0.012, caption, ha="center", va="top", fontsize=13 * s, color=INK)
        fig.text(x0 + side / 2, y0 - 0.048, stats_line(g), ha="center", va="top",
                 fontsize=9.5 * s, color=GREY)
        if window is None:
            continue
        inside = np.all((fr["q"] > window[0]) & (fr["q"] < window[1]), axis=1)
        isz, pad = 0.36 * side, 0.012 * side
        ix = x0 + pad if j == 0 else x0 + side - isz - pad
        iy = y0 + side_h - isz * w / h - pad * w / h
        iax = fig.add_axes([ix, iy, isz, isz * w / h])
        iax.add_patch(plt.Rectangle(tuple(window[0]), *(window[1] - window[0]), fc="white", ec="none", zorder=0))
        draw_window(iax, fr, cells, a, s * 0.7, window)
        iax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=iax.transAxes, fill=False, ec=INK, lw=1.4 * s,
                                    clip_on=False))
        iax.text(0.5, -0.02, "close-up %gh x %gh\n%s" % (2 * a.zoom, 2 * a.zoom, stats_line(g[inside])),
                 transform=iax.transAxes, ha="center", va="top", fontsize=7.5 * s, color=INK, linespacing=1.3,
                 bbox=dict(fc="white", ec="none", pad=1.5))
        if ("left", "right")[j] not in a.connect.split(","):
            continue
        corner = (window[1][0], window[1][1]) if j == 0 else (window[0][0], window[1][1])
        target = (1.0, 0.0) if j == 0 else (0.0, 0.0)
        fig.add_artist(matplotlib.patches.ConnectionPatch(corner, target, coordsA=ax.transData,
                                                          coordsB=iax.transAxes, color=INK, lw=0.9 * s))
    cax = fig.add_axes([0.5 - 0.17, 0.055, 0.34, 0.014])
    sm = plt.cm.ScalarMappable(cmap=G.CMAP, norm=matplotlib.colors.Normalize(0, a.gap_ref))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="max")
    cb.set_label("centroid gap / h", fontsize=9 * s, labelpad=1)
    cb.ax.tick_params(labelsize=7.5 * s)
    if window is not None:
        fig.text(0.5 + 0.19, 0.062, "close-ups:  □ sites    ● centroids, at q + %g (c − q)" % a.magnify,
                 ha="left", va="center", fontsize=10 * s, color=INK)
    return fig


def frame_figure(runs, k, a, size):
    if a.layout == "big":
        return figure_big(runs, k, a, size)
    return figure_window(runs, k, a, size) if a.window else figure_row(runs, k, a, size)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="DIR:CAPTION, one per panel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", action="append", default=[])
    ap.add_argument("--dt", type=float, default=0.01, help="time step of the runs (title)")
    ap.add_argument("--frame-dt", type=float, default=0.1, help="time between the saved frames")
    ap.add_argument("--t0", type=float, help="time of the first frame used (default: --frame-dt)")
    ap.add_argument("--magnify", type=float, default=20.0)
    ap.add_argument("--window", help="CX,CY: also show this fixed window of every run")
    ap.add_argument("--zoom", type=float, default=3.0, help="half-width of the window in spacings h")
    ap.add_argument("--gap-ref", type=float, help="colour the whole-domain cells by gap / h up to this value "
                                                  "(default 0.02 with --window)")
    ap.add_argument("--layout", choices=["row", "big"], default="row",
                    help="big: two large whole-domain panels, the windows (--window) as corner insets")
    ap.add_argument("--note", help="appended to the title line (--layout big), e.g. the playback speed")
    ap.add_argument("--connect", default="left,right", help="--layout big: insets joined to the window by a line")
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--last", type=int, help="number of frames used")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th saved frame (--frame-dt is the time "
                                                         "between the frames used)")
    ap.add_argument("--stills", type=int, nargs="*", help="write these frames as PNG instead of the video")
    a = ap.parse_args()
    if a.t0 is None:
        a.t0 = a.frame_dt
    if (a.window or a.layout == "big") and a.gap_ref is None:
        a.gap_ref = 0.02
    size = tuple(int(v) for v in a.size.split("x"))
    runs = []
    for r in a.run:
        d, caption = r.split(":", 1)
        runs.append((G.frames_of(d)[a.stride - 1::a.stride], G.run_alpha(d), caption))
    n = min(len(f) for f, _, _ in runs)
    if a.last:
        n = min(n, a.last)
    if a.stills is not None:
        base = os.path.splitext(a.out)[0]
        for k in a.stills:
            fig = frame_figure(runs, k, a, size)
            fig.savefig("%s_frame%04d.png" % (base, k), dpi=100)
            plt.close(fig)
            print("wrote %s_frame%04d.png" % (base, k))
        return
    tmp = tempfile.mkdtemp(prefix="cells_")
    try:
        for k in range(n):
            fig = frame_figure(runs, k, a, size)
            fig.savefig(os.path.join(tmp, "f%05d.png" % k), dpi=100)
            plt.close(fig)
        subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-framerate", repr(a.fps), "-i",
                               os.path.join(tmp, "f%05d.png"), "-pix_fmt", "yuv420p", "-c:v", "libx264",
                               "-crf", "18", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", a.out])
        print("wrote %s (%d frames, %.1f s)" % (a.out, n, n / a.fps))
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
