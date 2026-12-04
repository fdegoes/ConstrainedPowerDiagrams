#!/usr/bin/env python3
"""Centroid gaps of the diagrams of a runPP2D run (PP / PPa / GM / GMa, square domain): a video of its
frames, or one frame for a figure (see plot_gap_frames.py).

Each frame CSV holds the diagram of step k (generators p = x + u, power weights w + |u|^2, centroids c)
next to the advected sites x = q^{k+1}. The sites of that diagram are recovered from the optimality of
its shifts, u = alpha (q^k - c), as q^k = (p + alpha c) / (1 + alpha) (q^k = p for the diagram of F).

Each frame has two panels: the whole domain, with the cells coloured by their gap |c_i - q_i| / h (log
scale), and a zoom window that follows one particle (by default the one with the largest gap over the
run), where the sites are drawn as squares and the centroids as dots joined to them by segments. The gaps
are about 1% of a spacing, so the zoom draws each centroid at q + M (c - q), with the same magnification
M (--magnify, default 20) for every run, stated on the panel.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/render_gaps.py <run_dir> --out video.mp4
      [--vmin 1e-3] [--vmax 0.3] [--zoom 3] [--magnify 20] [--track I] [--fps 12] [--title TEXT]
"""
import argparse
import glob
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
sys.path.insert(0, os.path.join(HERE, "..", "..", "benchmarks", "pp2d"))
import render as R  # noqa: E402  (power_cells reads its module-level BOX, set by cells_of)

INK = "#2b2a27"
CMAP = matplotlib.colors.LinearSegmentedColormap.from_list("gap", ["#f4f8fd", "#9cc3ee", "#2a78d6", "#0b3a75"])


def run_alpha(run_dir):
    """alpha of the diagram of a run: 0 for the diagram of F (no --gadiagram)."""
    info = dict(l.split(None, 1) for l in open(os.path.join(run_dir, "run.txt")).read().splitlines() if " " in l)
    return float(info["alpha"]) if info.get("gadiagram", "no").strip() == "yes" else 0.0


def frames_of(run_dir):
    return sorted(glob.glob(os.path.join(run_dir, "frame_*.csv")))[1:]  # frame 0 is the start, no step


BOX = [(-0.5, -0.5, 0.5, 0.5)]  # --box: the rectangular domain
FREE_SURFACE = [False]         # --free-surface: cells clipped by the balls of radius sqrt(lambda)


def load(path, alpha):
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(4, 5, 6, 0, 1, 9, 10, 8))
    u, w, x, c, V = a[:, 0:2], a[:, 2], a[:, 3:5], a[:, 5:7], a[:, 7]
    p = x + u
    # The sites of a G_alpha diagram from its shifts u = alpha (q - c); a diagram without shifts (F, or the
    # initial diagram of a G_alpha run in frame 0) has its generators at the sites.
    q = (p + alpha * c) / (1.0 + alpha) if np.any(u) else p
    return dict(p=p, lam=w + (u * u).sum(1), q=q, c=c, gap=np.linalg.norm(c - q, axis=1), h=np.sqrt(V.mean()))


def cells_of(fr):
    """The power cells of a frame in BOX, clipped by the balls with a free surface (48-gons, drawing only)."""
    R.BOX = BOX[0]
    cells = R.power_cells(fr["p"], fr["lam"])
    if FREE_SURFACE[0]:
        t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        out = []
        for P, g, l in zip(cells, fr["p"], fr["lam"]):
            r = np.sqrt(max(l, 0.0))
            for a_ in t:
                n = np.array([np.cos(a_), np.sin(a_)])
                if len(P):
                    P = R.clip(P, n, n @ g + r)
            out.append(P)
        cells = out
    return cells


def largest_gap(run_dir, alpha):
    """(frame path, particle) of the largest gap over the saved frames."""
    best = (-1.0, None, 0)
    for f in frames_of(run_dir):
        g = load(f, alpha)["gap"]
        i = int(np.argmax(g))
        if g[i] > best[0]:
            best = (g[i], f, i)
    return best[1], best[2]


def norm(vmin, vmax):
    return matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax, clip=True)


def window(center, zoom, h):
    """The zoom window about center, moved inside the domain BOX."""
    x0, y0, x1, y1 = BOX[0]
    half = min(zoom * h, 0.5 * (x1 - x0), 0.5 * (y1 - y0))
    c = np.clip(center, [x0 + half, y0 + half], [x1 - half, y1 - half])
    return c - half, c + half


def draw(ax_full, ax_zoom, fr, h, vmin, vmax, center, zoom, magnify, show_full=True):
    """Cells coloured by gap / h; in the zoom, sites (squares) and centroids (dots, at q + M (c - q))."""
    cells = cells_of(fr)
    colors = CMAP(norm(vmin, vmax)(np.maximum(fr["gap"] / h, vmin)))
    lo, hi = window(center, zoom, h)
    if show_full and ax_full is not None:
        ax_full.add_collection(PolyCollection(cells, facecolors=colors, edgecolors="none"))
        ax_full.set_xlim(BOX[0][0], BOX[0][2])
        ax_full.set_ylim(BOX[0][1], BOX[0][3])
        ax_full.add_patch(plt.Rectangle(tuple(lo), *(hi - lo), fill=False, ec="#eb6834", lw=1.0))
    near = np.flatnonzero(np.all((fr["q"] > lo - 2 * h) & (fr["q"] < hi + 2 * h), axis=1))
    ax_zoom.add_collection(PolyCollection([cells[i] for i in near], facecolors=colors[near], edgecolors="white",
                                          linewidths=0.6))
    shown = fr["q"][near] + magnify * (fr["c"][near] - fr["q"][near])
    ax_zoom.add_collection(LineCollection(np.stack([fr["q"][near], shown], axis=1), colors=INK, linewidths=1.0))
    ax_zoom.plot(fr["q"][near, 0], fr["q"][near, 1], "s", ms=3.6, mfc="white", mec=INK, mew=0.8)
    ax_zoom.plot(shown[:, 0], shown[:, 1], "o", ms=2.6, color=INK)
    ax_zoom.set_xlim(lo[0], hi[0])
    ax_zoom.set_ylim(lo[1], hi[1])
    for ax in (ax_full, ax_zoom):
        if ax is not None:
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", required=True, help="video (.mp4; .gif without ffmpeg)")
    ap.add_argument("--vmin", type=float, default=1e-3, help="gap / h at the lightest colour (log scale)")
    ap.add_argument("--vmax", type=float, default=0.3, help="gap / h at the darkest colour (log scale)")
    ap.add_argument("--zoom", type=float, default=3.0, help="half-width of the zoom window in spacings h")
    ap.add_argument("--magnify", type=float, default=20.0, help="magnification M of the gaps in the zoom")
    ap.add_argument("--track", type=int, help="particle followed by the zoom (default: largest gap)")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--title", default="")
    ap.add_argument("--box", nargs=4, type=float, default=[-0.5, -0.5, 0.5, 0.5], help="xmin ymin xmax ymax")
    ap.add_argument("--free-surface", action="store_true", help="clip the cells by their balls (splash)")
    a = ap.parse_args()
    BOX[0] = tuple(a.box)
    FREE_SURFACE[0] = a.free_surface
    alpha = run_alpha(a.run)
    frames = frames_of(a.run)
    if not frames:
        sys.exit("no frames in " + a.run)
    h = load(frames[0], alpha)["h"]
    track = a.track if a.track is not None else largest_gap(a.run, alpha)[1]
    tmp = tempfile.mkdtemp(prefix="gaps_")
    try:
        for k, f in enumerate(frames):
            fr = load(f, alpha)
            fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.6, 5.0))
            draw(ax0, ax1, fr, h, a.vmin, a.vmax, fr["q"][track], a.zoom, a.magnify)
            step = int(os.path.basename(f)[6:10])
            if a.title:
                fig.suptitle(a.title, fontsize=9, x=0.125, ha="left")
            ax0.set_title("step %d   rms gap %.4f h, largest %.3f h" % (
                step, np.sqrt(np.mean(fr["gap"] ** 2)) / h, fr["gap"].max() / h), fontsize=8, loc="left")
            ax1.set_title("zoom: sites (squares), centroids (dots), gaps magnified x%g" % a.magnify, fontsize=8)
            sm = plt.cm.ScalarMappable(cmap=CMAP, norm=norm(a.vmin, a.vmax))
            fig.colorbar(sm, ax=[ax0, ax1], orientation="horizontal", fraction=0.04, pad=0.03,
                         label="centroid gap / h")
            fig.savefig(os.path.join(tmp, "f%05d.png" % k), dpi=100)
            plt.close(fig)
        if shutil.which("ffmpeg") and not a.out.endswith(".gif"):
            subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                                   os.path.join(tmp, "f%05d.png"), "-pix_fmt", "yuv420p",
                                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", a.out])
        else:
            from PIL import Image
            out = os.path.splitext(a.out)[0] + ".gif"
            imgs = [Image.open(os.path.join(tmp, "f%05d.png" % k)) for k in range(len(frames))]
            imgs[0].save(out, save_all=True, append_images=imgs[1:], duration=int(1000 / a.fps), loop=0)
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
