#!/usr/bin/env python3
"""Side-by-side video of runPP2D runs (frames written with --keep-frames / without --no-csv).

Each run gets a column: on top the whole domain, below a zoom that follows the pair of generators
that comes closest over the run (found by scanning all frames), so the approach of the merging pair is
visible. The power cells (generators q + u, power weights w + |u|^2) are outlined, the particles q drawn
in black and the generators in red; the tracked pair is circled in orange. A run that stopped early
keeps its last frame, marked "stopped". For the midpoint runs (midpoint-inf) the frames hold the
endpoint particles q^{k+1} with the diagram of the midpoint, so the particles are not at the cell
centroids there.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/make_video.py --out video.mp4
      --run <dir> <label> [--run <dir> <label> ...] [--title TEXT] [--fps 12] [--zoom 4] [--jobs 4]
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
from multiprocessing import Pool

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "benchmarks", "pp2d"))
import render as R  # noqa: E402


def frames_of(d):
    return sorted(glob.glob(os.path.join(d, "frame_*.csv")))


def closest_pair(path):
    q, u, _ = R.read_frame(path)
    p = q + u
    dd, ii = cKDTree(p).query(p, k=2)
    i = int(np.argmin(dd[:, 1]))
    return dd[i, 1], i, int(ii[i, 1])


def tracked_pair(frames):
    """The generator pair (i, j) closest over all frames."""
    return min(closest_pair(f) for f in frames)[1:]


def panel(ax_full, ax_zoom, path, label, stopped, zoom, pair):
    q, u, w = R.read_frame(path)
    p = q + u
    h = 1 / np.sqrt(len(q))
    cells = [c for c in R.power_cells(p, w + (u * u).sum(1)) if len(c) >= 3]
    i, j = pair
    gap = np.linalg.norm(p[i] - p[j]) / h
    closest = cKDTree(p).query(p, k=2)[0][:, 1].min() / h
    mid = 0.5 * (p[i] + p[j])
    for ax, lw, ms in ((ax_full, 0.15, 0.6), (ax_zoom, 0.6, 3.0)):
        ax.add_collection(PolyCollection(cells, facecolors="none", edgecolors="0.55", linewidths=lw))
        ax.plot(q[:, 0], q[:, 1], ".", color="black", markersize=ms, label="particles")
        ax.plot(p[:, 0], p[:, 1], ".", color="red", markersize=ms, label="generators")
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    ax_full.set_xlim(R.BOX[0], R.BOX[2])
    ax_full.set_ylim(R.BOX[1], R.BOX[3])
    r = zoom * h
    ax_full.add_patch(plt.Rectangle(mid - r, 2 * r, 2 * r, fill=False, edgecolor="orange", linewidth=1.0))
    ax_zoom.set_xlim(mid[0] - r, mid[0] + r)
    ax_zoom.set_ylim(mid[1] - r, mid[1] + r)
    ax_zoom.add_patch(plt.Circle(mid, max(0.5 * gap, 0.15) * 2.5 * h, fill=False, edgecolor="orange", linewidth=1.5))
    t = 0.01 * int(os.path.basename(path)[6:10])
    ax_full.set_title("%s\nt = %.2f%s" % (label, t, "  (stopped)" if stopped else ""), fontsize=10,
                      color="firebrick" if stopped else "black")
    ax_zoom.set_title("tracked pair: %.3f h   (closest pair: %.3f h)" % (gap, closest), fontsize=9,
                      color="firebrick" if gap < 0.1 else "black")


def render(job):
    k, runs, title, zoom, path = job
    fig, axes = plt.subplots(2, len(runs), figsize=(5.2 * len(runs), 10.4), squeeze=False,
                             gridspec_kw=dict(height_ratios=[1, 1]))
    for c, (frames, label, pair) in enumerate(runs):
        f = frames[min(k, len(frames) - 1)]
        panel(axes[0, c], axes[1, c], f, label, k >= len(frames), zoom, pair)
    axes[1, 0].legend(loc="lower left", fontsize=8, markerscale=3, framealpha=0.8)
    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", nargs=2, action="append", metavar=("DIR", "LABEL"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--zoom", type=float, default=4.0, help="half-width of the zoom window, in mean spacings h")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    runs = []
    for d, label in a.run:
        frames = frames_of(d)
        runs.append((frames, label, tracked_pair(frames)))
    n = max(len(r[0]) for r in runs) + 12  # hold the end for about a second
    tmp = tempfile.mkdtemp(prefix="ppvideo")
    jobs = [(k, runs, a.title, a.zoom, os.path.join(tmp, "f%04d.png" % k)) for k in range(n)]
    # close() + join() rather than the context manager, whose terminate() signals the workers (not
    # permitted in the sandbox).
    pool = Pool(a.jobs)
    for i, _ in enumerate(pool.imap(render, jobs)):
        if i % 20 == 0:
            print("frame %d/%d" % (i, n), flush=True)
    pool.close()
    pool.join()
    subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                           os.path.join(tmp, "f%04d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", a.out])
    shutil.rmtree(tmp)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
