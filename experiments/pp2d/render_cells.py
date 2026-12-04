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

Other domains (--box) and free surfaces (--free-surface: the cells clipped by their discs, as
render_gaps.py), with the spacing h of each frame (the square root of the mean prescribed volume). With
--layout big, --window can be given twice (one inset in each top corner of every panel), and a window
can move: "track:I" follows particle I of each run, "bulk" the particle of each run that stays the
farthest from its free surface and the walls over the frames (its smallest distance, the depth below the
surface of its column of width 2h), "surface:X" sits at the free surface of each run
above x = X (the top of the column of particles within 2h of X that is connected to the floor, gaps
below 3h, smoothed over 5 frames, with 2h of the window above it); "=LABEL" names the close-up.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/render_cells.py --out video.mp4 \\
      --run DIR:CAPTION [--run DIR:CAPTION ...] [--title "Power Particles" --title "5k particles"]
      [--dt 0.01] [--frame-dt 0.1] [--magnify 20] [--fps 24] [--size 1280x720] [--last N]
      [--window CX,CY --zoom 3 --gap-ref 0.02] [--layout row|big] [--stride N] [--stills K K ...]
      [--box XMIN YMIN XMAX YMAX] [--free-surface] [--window track:I=LABEL --window surface:X=LABEL]
      [--dt-text TEXT] [--jobs J]
--stills writes the frames K as PNG files next to --out instead of the video.
"""
import argparse
import multiprocessing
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
    return np.linalg.norm(fr["c"] - fr["q"], axis=1) / fr["h"]


def box_corners():
    x0, y0, x1, y1 = G.BOX[0]
    return np.array([x0, y0]), np.array([x1, y1])


def frame_box(ax, lo, hi, s):
    ax.add_patch(plt.Rectangle(tuple(lo), *(hi - lo), fill=False, ec=EDGE, lw=0.8 * s))
    pad = 0.002 * (hi - lo)[0]
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_aspect("equal")
    ax.axis("off")


def window_color(a, m):
    """Colour of window m: --window-colors (box and close-up frame, no connecting line), else INK."""
    colors = a.window_colors.split(",") if getattr(a, "window_colors", None) else []
    return colors[m] if m < len(colors) else INK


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
    for m, w in enumerate(window if isinstance(window, list) else [window]):
        if w is not None:
            colored = window_color(a, m) != INK
            ax.add_patch(plt.Rectangle(tuple(w[0]), *(w[1] - w[0]), fill=False, ec=window_color(a, m),
                                       lw=(2.0 if colored else 1.2) * s, zorder=5))
    frame_box(ax, *box_corners(), s)


def draw_window(ax, fr, cells, a, s, window, key_fontsize=None):
    """The window: white cells and the sites as squares; the gaps either as centroids (circles) at
    q + M (c - q), or with --gap-arrows K as the gap vectors c - q drawn M times longer from the sites, with
    a key arrow of the gap K h at the same scale (no marker claims to be a centroid)."""
    lo, hi = window
    h = fr["h"]
    keep = np.flatnonzero(np.all((fr["q"] > lo - 2 * h) & (fr["q"] < hi + 2 * h), axis=1))
    q = fr["q"][keep]
    ax.add_collection(PolyCollection([cells[i] for i in keep], facecolors="white", edgecolors=EDGE,
                                     linewidths=0.9 * s))
    if getattr(a, "gap_arrows", None):
        d = fr["c"][keep] - q
        arrows = ax.quiver(q[:, 0], q[:, 1], d[:, 0], d[:, 1], angles="xy", scale_units="xy", scale=1.0 / a.magnify,
                           color=CENTROID, width=0.007, headwidth=3.5, headlength=4, headaxislength=3.6,
                           minlength=0, zorder=3)
        # Small site dots, so that the short arrows of small gaps show beyond them.
        ax.plot(q[:, 0], q[:, 1], "o", ms=2.0 * s, color=SITE, mew=0, zorder=4)
        if key_fontsize:  # a key arrow in the window (else the caller draws one, see figure_big)
            key = ax.quiverkey(arrows, 0.1, 0.93, a.gap_arrows * h, "%g$h$" % a.gap_arrows, labelpos="E",
                               coordinates="axes", color=CENTROID, labelcolor=INK, fontproperties={"size": key_fontsize})
            key.set_zorder(6)
    else:
        shown = q + a.magnify * (fr["c"][keep] - q)
        ax.add_collection(LineCollection(np.stack([q, shown], axis=1), colors=CENTROID, linewidths=0.8 * s))
        ax.plot(q[:, 0], q[:, 1], "s", ms=4.0 * s, mfc="white", mec=SITE, mew=0.9 * s)
        ax.plot(shown[:, 0], shown[:, 1], "o", ms=3.4 * s, color=CENTROID, mew=0)
    frame_box(ax, lo, hi, s)


def stats_lines(g):
    return "rms gap %.4f h\nlargest gap %.3f h" % (np.sqrt(np.mean(g ** 2)), g.max())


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
    for j, (frames, alpha, caption, _) in enumerate(runs):
        fr = G.load(frames[k], alpha)
        x0 = 0.03 + j * (side + gap)
        draw_domain(fig.add_axes([x0, 0.2, side, side_h]), fr, G.cells_of(fr), a, s)
        fig.text(x0 + side / 2, 0.165, caption, ha="center", va="top", fontsize=11 * s, color=INK)
        fig.text(x0 + side / 2, 0.125, stats_line(gap_h(fr)), ha="center", va="top", fontsize=8.5 * s, color=GREY)
    lines = list(a.title) + ["%s,  t = %.1f" % (dt_text(a), a.t0 + k * a.frame_dt)]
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
    frs = [G.load(frames[k], alpha) for frames, alpha, _, _ in runs]
    hq = frs[0]["h"]
    center = np.array([float(v) for v in a.window[0].split("=")[0].split(",")])
    window = (center - a.zoom * hq, center + a.zoom * hq)
    m, gap, big_gap = 2 * n, 0.012, 0.03
    side = (0.96 - (m - 2) * gap - big_gap) / m
    side_h = side * w / h
    y0 = 0.5 - side_h / 2 + 0.02
    fig.text(0.02, 0.95, "   ·   ".join(a.title + [dt_text(a), "t = %.2f" % (a.t0 + k * a.frame_dt)]),
             ha="left", va="top", fontsize=15 * s, color=INK)
    for j, (fr, (_, _, caption, _)) in enumerate(zip(frs, runs)):
        cells = G.cells_of(fr)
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


def dt_text(a):
    return a.dt_text if a.dt_text else "dt = %g" % a.dt


def parse_window(spec):
    """(kind, value, label) of a --window spec: CX,CY | track:I | surface:X, with an optional =LABEL."""
    body, _, label = spec.partition("=")
    if body.startswith("track:"):
        return "track", int(body[6:]), label
    if body.startswith("surface:"):
        return "surface", float(body[8:]), label
    if body == "bulk":
        return "bulk", None, label
    return "fixed", np.array([float(v) for v in body.split(",")]), label


def surface_height(q, x, h):
    """Top of the column of particles within 2h of x that is connected to the floor (gaps below 3h)."""
    ys = np.sort(q[np.abs(q[:, 0] - x) < 2 * h, 1])
    floor = G.BOX[0][1]
    if len(ys) == 0 or ys[0] > floor + 3 * h:
        return np.nan
    top = ys[0]
    for y in ys[1:]:
        if y - top > 3 * h:
            break
        top = y
    return top


def deepest_particle(frs):
    """The particle whose smallest distance to the free surface (of its column) and to the walls over the
    frames is the largest."""
    lo, hi = box_corners()
    best = np.full(len(frs[0]["q"]), np.inf)
    for fr in frs:
        q, h = fr["q"], fr["h"]
        bins = np.arange(lo[0] + h, hi[0], 2 * h)
        top = np.array([surface_height(q, x, h) for x in bins])
        j = np.clip(np.round((q[:, 0] - bins[0]) / (2 * h)).astype(int), 0, len(bins) - 1)
        depth = np.nan_to_num(top[j], nan=-np.inf) - q[:, 1]
        wall = np.minimum.reduce([q[:, 0] - lo[0], hi[0] - q[:, 0], q[:, 1] - lo[1], hi[1] - q[:, 1]])
        best = np.minimum(best, np.minimum(depth, wall) / h)
    return int(np.argmax(best)), float(best.max())


def window_centers(frames, alpha, spec, zoom):
    """The centre of a window in every frame of one run (moving windows are kept inside the domain)."""
    kind, value, _ = spec
    frs = [G.load(f, alpha) for f in frames]
    h = frs[0]["h"]
    if kind == "fixed":
        c = np.tile(value, (len(frs), 1))
    elif kind == "track":
        c = np.array([fr["q"][value] for fr in frs])
    elif kind == "bulk":
        i, depth = deepest_particle(frs)
        print("bulk window: particle %d, at least %.1fh from the free surface and the walls" % (i, depth))
        c = np.array([fr["q"][i] for fr in frs])
    else:
        H = np.array([surface_height(fr["q"], value, fr["h"]) for fr in frs])
        H = np.interp(np.arange(len(H)), np.flatnonzero(np.isfinite(H)), H[np.isfinite(H)])
        H = np.convolve(np.pad(H, 2, mode="edge"), np.ones(5) / 5, mode="valid")
        c = np.stack([np.full(len(H), value), H - (zoom - 2) * h], axis=1)
    lo, hi = box_corners()
    half = zoom * h
    return np.clip(c, lo + half, hi - half)


def figure_big(runs, k, a, size):
    """--layout big: two large whole-domain panels; with --window, the windows as insets over their outer
    top corners (the first run's at the top left, the second's at the top right); with two windows, the
    first in the top left and the second in the top right corner of every panel."""
    w, h = size
    s = h / 720.0
    fig = plt.figure(figsize=(w / 100.0, h / 100.0), dpi=100)
    frs = [G.load(frames[k], alpha) for frames, alpha, _, _ in runs]
    side_h, gap, y0 = 0.75, 0.02, 0.175
    side = side_h * h / w
    x_first = 0.5 - side - gap / 2
    fig.text(0.5, 0.975, "   ·   ".join(a.title + [dt_text(a), "t = %.2f" % (a.t0 + k * a.frame_dt)] +
                                        ([a.note] if a.note else [])),
             ha="center", va="top", fontsize=15 * s * a.text_scale, color=INK)
    for j, (fr, (_, _, caption, centers)) in enumerate(zip(frs, runs)):
        half = a.zoom * fr["h"]
        windows = [(c[k] - half, c[k] + half) for c in centers]
        cells = G.cells_of(fr)
        g = gap_h(fr)
        x0 = x_first + j * (side + gap)
        ax = fig.add_axes([x0, y0, side, side_h])
        draw_domain(ax, fr, cells, a, s, windows if windows else None)
        fig.text(x0 + side / 2, y0 - 0.012, caption, ha="center", va="top", fontsize=13 * s * a.text_scale, color=INK)
        fig.text(x0 + side / 2, y0 - 0.048, stats_lines(g), ha="center", va="top",
                 fontsize=9.5 * s * a.text_scale, color=GREY, linespacing=1.3)
        for m, window in enumerate(windows):
            # One window: outer corner of each panel; two: left and right corners of every panel.
            left = (j == 0) if len(windows) == 1 else (m == 0)
            label = a.windows[m][2]
            inside = np.all((fr["q"] > window[0]) & (fr["q"] < window[1]), axis=1)
            isz, pad = 0.36 * side, 0.012 * side
            ix = x0 + pad if left else x0 + side - isz - pad
            iy = y0 + side_h - isz * w / h - pad * w / h
            iax = fig.add_axes([ix, iy, isz, isz * w / h])
            iax.add_patch(plt.Rectangle(tuple(window[0]), *(window[1] - window[0]), fc="white", ec="none",
                                        zorder=0))
            draw_window(iax, fr, cells, a, s * 0.7, window)
            iax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=iax.transAxes, fill=False, ec=window_color(a, m),
                                        lw=(2.4 if a.window_colors else 1.4) * s, clip_on=False, zorder=10))
            iax.text(0.5, -0.02, "%sclose-up %gh x %gh\n%s" % (label + ", " if label else "", 2 * a.zoom,
                                                                2 * a.zoom, stats_lines(g[inside])),
                     transform=iax.transAxes, ha="center", va="top", fontsize=7.5 * s * a.text_scale, color=INK,
                     linespacing=1.3, bbox=dict(fc="white", ec="none", pad=1.5))
            if a.window_colors or (len(windows) == 1 and ("left", "right")[j] not in a.connect.split(",")):
                continue
            corner = (window[1][0], window[1][1]) if left else (window[0][0], window[1][1])
            target = (1.0, 0.0) if left else (0.0, 0.0)
            fig.add_artist(matplotlib.patches.ConnectionPatch(corner, target, coordsA=ax.transData,
                                                              coordsB=iax.transAxes, color=INK, lw=0.9 * s))
    cax = fig.add_axes([0.5 - 0.17, 0.055, 0.34, 0.014])
    sm = plt.cm.ScalarMappable(cmap=G.CMAP, norm=matplotlib.colors.Normalize(0, a.gap_ref))
    cb = fig.colorbar(sm, cax=cax, orientation="horizontal", extend="max")
    cb.set_label("centroid gap / h", fontsize=9 * s * a.text_scale, labelpad=1)
    cb.ax.tick_params(labelsize=7.5 * s * a.text_scale)
    if a.windows and a.gap_arrows:
        # Legend of the close-ups: the sites, and a key arrow drawn at their scale (the gap a.gap_arrows h).
        x, y, fs = 0.5 + 0.19, 0.062, 10 * s * a.text_scale
        fig.text(x, y, "\u25cf sites", ha="left", va="center", fontsize=fs, color=SITE)
        isz = 0.36 * side  # width of a close-up, in figure units
        length = isz * a.magnify * a.gap_arrows / (2 * a.zoom)
        ax0 = x + 0.065
        fig.add_artist(matplotlib.patches.FancyArrowPatch((ax0, y), (ax0 + length, y), transform=fig.transFigure,
                                                          arrowstyle="-|>,head_length=4,head_width=2.2",
                                                          color=CENTROID, lw=1.6 * s, shrinkA=0, shrinkB=0))
        fig.text(ax0 + length + 0.006, y, "(c \u2212 q) / %gh" % a.gap_arrows, ha="left", va="center", fontsize=fs,
                 color=INK)
    elif a.windows:
        fig.text(0.5 + 0.19, 0.062, "close-ups:  \u25a1 sites    \u25cf centroids, at q + %g (c \u2212 q)" % a.magnify,
                 ha="left", va="center", fontsize=10 * s * a.text_scale, color=INK)
    return fig


def frame_figure(runs, k, a, size):
    if a.layout == "big":
        return figure_big(runs, k, a, size)
    return figure_window(runs, k, a, size) if a.window else figure_row(runs, k, a, size)


def render_frame(job):
    runs, k, a, size, path = job
    fig = frame_figure(runs, k, a, size)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="DIR:CAPTION, one per panel")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", action="append", default=[])
    ap.add_argument("--dt", type=float, default=0.01, help="time step of the runs (title)")
    ap.add_argument("--frame-dt", type=float, default=0.1, help="time between the saved frames")
    ap.add_argument("--t0", type=float, help="time of the first frame used (default: --frame-dt)")
    ap.add_argument("--magnify", type=float, default=20.0)
    ap.add_argument("--window", action="append", default=[],
                    help="CX,CY (fixed), track:I or surface:X, with =LABEL; twice with --layout big")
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
    ap.add_argument("--box", nargs=4, type=float, default=[-0.5, -0.5, 0.5, 0.5], help="xmin ymin xmax ymax")
    ap.add_argument("--free-surface", action="store_true", help="clip the cells by their discs (splash)")
    ap.add_argument("--dt-text", help="replaces 'dt = DT' in the title (e.g. for CFL substeps)")
    ap.add_argument("--jobs", type=int, default=1, help="frames rendered in parallel")
    ap.add_argument("--include-start", action="store_true", help="start with the initial state (frame 0, t = 0)")
    ap.add_argument("--gap-arrows", type=float, help="K: draw the gaps c - q in the close-ups as arrows from the "
                                                     "sites, with a key arrow of the gap K h (instead of centroids)")
    ap.add_argument("--window-colors", help="C1,C2: colour each window's box and close-up frame instead of "
                                            "joining them by a line (--layout big)")
    ap.add_argument("--text-scale", type=float, default=1.0, help="--layout big: scale of the text (e.g. for a figure)")
    ap.add_argument("--sheet", type=int, nargs="+", help="also write these frames side by side at half size, as "
                                                         "<out>-sheet.png (with the video or the stills)")
    a = ap.parse_args()
    G.BOX[0] = tuple(a.box)
    G.FREE_SURFACE[0] = a.free_surface
    a.windows = [parse_window(w) for w in a.window]
    if a.layout != "big" and (len(a.windows) > 1 or any(w[0] != "fixed" for w in a.windows)):
        sys.exit("two or moving windows need --layout big")
    if a.t0 is None:
        a.t0 = 0.0 if a.include_start else a.frame_dt
    if (a.window or a.layout == "big") and a.gap_ref is None:
        a.gap_ref = 0.02
    size = tuple(int(v) for v in a.size.split("x"))
    runs = []
    for r in a.run:
        d, caption = r.split(":", 1)
        frames, alpha = G.frames_of(d)[a.stride - 1::a.stride], G.run_alpha(d)
        if a.include_start:  # the initial state first (the same diagram for every run), at t = 0
            frames = [os.path.join(d, "frame_0000.csv")] + frames
        centers = [window_centers(frames, alpha, w, a.zoom) for w in a.windows] if a.layout == "big" else []
        runs.append((frames, alpha, caption, centers))
    n = min(len(f) for f, _, _, _ in runs)
    if a.last:
        n = min(n, a.last)
    if a.stills is not None:
        base = os.path.splitext(a.out)[0]
        jobs = [(runs, k, a, size, "%s_frame%04d.png" % (base, k)) for k in a.stills]
    else:
        tmp = tempfile.mkdtemp(prefix="cells_")
        jobs = [(runs, k, a, size, os.path.join(tmp, "f%05d.png" % k)) for k in range(n)]
    if a.jobs > 1:
        with multiprocessing.get_context("fork").Pool(a.jobs) as pool:
            pool.map(render_frame, jobs, chunksize=1)
    else:
        for job in jobs:
            render_frame(job)
    if a.sheet:
        from PIL import Image
        base = os.path.splitext(a.out)[0]
        sheet_jobs = [(runs, k, a, size, "%s_sheet%04d.png" % (base, k)) for k in a.sheet]
        for job in sheet_jobs:
            render_frame(job)
        half = (size[0] // 2, size[1] // 2)
        sheet = Image.new("RGB", (half[0] * len(sheet_jobs), half[1]), "white")
        for i, job in enumerate(sheet_jobs):
            sheet.paste(Image.open(job[4]).convert("RGB").resize(half, Image.LANCZOS), (i * half[0], 0))
            os.remove(job[4])
        sheet.save(base + "-sheet.png")
        print("wrote", base + "-sheet.png")
    if a.stills is not None:
        for job in jobs:
            print("wrote", job[4])
        return
    try:
        subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-framerate", repr(a.fps), "-i",
                               os.path.join(tmp, "f%05d.png"), "-pix_fmt", "yuv420p", "-c:v", "libx264",
                               "-crf", "18", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", a.out])
        print("wrote %s (%d frames, %.1f s)" % (a.out, n, n / a.fps))
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
