#!/usr/bin/env python3
"""Video of the cells of one runPP2D run coloured by material: each particle keeps the colour of its
starting position (angular sectors about the centre, alternating in shade by radial ring), so the
advection is visible, unlike the gap-coloured videos of near-uniform cells (render_gaps.py). Under the
panel: the mean and largest centroid gap |c - q| / h of the frame's diagram (as render_gaps.py), the
mean rotation of the particles about the centre since t = 0, and the wall time (from the modification
times of the frame files, so it includes the CSV output) and the mean time per step.

  python experiments/pp2d/render_material.py <run_dir> --out video.mp4 [--title TEXT] [--fps 24] [--stills 0 100 ...]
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
from matplotlib.collections import PolyCollection  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import render_gaps as G  # noqa: E402

SECTORS, RINGS = 12, 5


def material_colors(x0):
    th = np.arctan2(x0[:, 1], x0[:, 0])
    s = np.floor((th + np.pi) / (2 * np.pi) * SECTORS).astype(int) % SECTORS
    ring = np.minimum((np.hypot(x0[:, 0], x0[:, 1]) / 0.5 * RINGS).astype(int), RINGS)
    c = plt.get_cmap("hsv")(s / SECTORS)
    shade = np.where(ring % 2 == 0, 1.0, 0.55)[:, None]
    c[:, :3] = 1.0 - shade * (1.0 - c[:, :3]) * 0.75  # pastel, darker on odd rings
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--stills", type=int, nargs="*")
    args = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(args.run, "frame_*.csv")))
    info = dict(l.split(None, 1) for l in open(os.path.join(args.run, "run.txt")).read().splitlines() if " " in l)
    dt = float(info["dt"])
    alpha = G.run_alpha(args.run)  # GMa: recover the sites of the G_alpha diagram for the gaps
    x0 = np.loadtxt(paths[0], delimiter=",", skiprows=1, usecols=(0, 1))
    th0 = np.arctan2(x0[:, 1], x0[:, 0])
    colors = material_colors(x0)
    mt = np.array([os.path.getmtime(p) for p in paths])
    unwrap = np.zeros(len(x0))
    prev = th0.copy()
    picks = range(len(paths)) if args.stills is None else sorted(args.stills)
    tmp = tempfile.mkdtemp()
    out_frames = []
    k = 0
    for idx, path in enumerate(paths):
        step = int(os.path.basename(path)[6:10])
        x = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1))
        th = np.arctan2(x[:, 1], x[:, 0])
        unwrap += (th - prev + np.pi) % (2 * np.pi) - np.pi
        prev = th
        if idx not in picks:
            continue
        fr = G.load(path, alpha)
        cells = G.cells_of(fr)
        gap = fr["gap"] / fr["h"] if step > 0 else np.zeros(len(x))
        r = np.hypot(x0[:, 0], x0[:, 1])
        inner = r < 0.25
        fig = plt.figure(figsize=(7.2, 8.0), dpi=150)
        ax = fig.add_axes([0.04, 0.16, 0.92, 0.78])
        ax.add_collection(PolyCollection([c for c in cells if len(c)], facecolors=[colors[i] for i, c in enumerate(cells) if len(c)],
                                         edgecolors="#5a2a2a", linewidths=0.15))
        ax.set_xlim(-0.5, 0.5)
        ax.set_ylim(-0.5, 0.5)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        wall = mt[idx] - mt[0]
        fig.text(0.5, 0.965, "%s   t = %.2f" % (args.title, step * dt), ha="center", fontsize=12)
        fig.text(0.5, 0.11, "centroid gap |c - q| / h:  mean %.4f   max %.4f" % (gap.mean(), gap.max()), ha="center", fontsize=10)
        fig.text(0.5, 0.075, "mean rotation since t = 0:  r < 0.25  %.2f turns,  all  %.2f turns"
                 % (unwrap[inner].mean() / (2 * np.pi), unwrap.mean() / (2 * np.pi)), ha="center", fontsize=10)
        fig.text(0.5, 0.04, "wall time %.1f s   (%.1f ms / step, n = %d)" % (wall, 1e3 * wall / max(step, 1), len(x)),
                 ha="center", fontsize=10, color="#444")
        f = os.path.join(tmp, "f%05d.png" % k)
        fig.savefig(f)
        plt.close(fig)
        out_frames.append((step, f))
        k += 1
    if args.stills is not None:
        base = os.path.splitext(args.out)[0]
        for step, f in out_frames:
            shutil.copy(f, "%s_%04d.png" % (base, step))
    else:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(args.fps), "-i", os.path.join(tmp, "f%05d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-pix_fmt", "yuv420p", "-c:v", "libx264", "-crf", "18",
                        args.out], check=True)
    shutil.rmtree(tmp)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
