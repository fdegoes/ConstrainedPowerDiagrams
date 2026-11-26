#!/usr/bin/env python3
"""Metrics, figures and videos of the runs of run_textures.py.

Per frame and method, with h = sqrt(1/n) the cell size:
  slip        rms_i |c_i(t) - X(c_i(t-1))| / h, X the flow over the frame: how much the
              cells move other than with the flow (texture "swimming")
  drift       rms_i |c_i(t) - a_i(t)| / h, a_i the initial sites advected over the run
  area        max_i |V_i - Vbar_i| / Vbar_i
  flicker     fraction of the pixels x whose cell at t differs from the cell at t-1 of
              X^-1(x), the point the flow brings to x: changes the flow does not explain
  flips       dual edges gained or lost over the frame
  elongation  mean_i sqrt(l_max / l_min) of the second moments of the cells
  iterations  Newton iterations of the frame; seconds of the solve
(rms weighted by the areas). Writes runs/<case>/metrics.csv, metrics.pdf,
frames.pdf (a few frames per method) and, with --video, <method>.mp4 and all.mp4.

Usage: external/bourne/.venv/bin/python -I experiments/textures/analyze.py <case> [--video]
"""

import argparse
import csv
import os
import subprocess
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
import fields  # noqa: E402
from run_textures import METHODS  # noqa: E402

LABELS = {"voronoi": "Voronoi (seeds)", "F": "areas (seeds)", "F-lag": "areas (advected centroids)",
          "centroidal": "areas + Lloyd", "H": "ours, exact", "Halpha": r"ours, softened"}
OURS = ("H", "Halpha")


def label_image(p, lam, res):
    """Cell of each pixel center of a res x res grid of the unit square."""
    g = (np.arange(res) + 0.5) / res
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    best = np.full(len(pts), np.inf)
    lab = np.zeros(len(pts), int)
    for i in range(len(p)):
        e = (pts[:, 0] - p[i, 0]) ** 2 + (pts[:, 1] - p[i, 1]) ** 2 - lam[i]
        m = e < best
        best[m], lab[m] = e[m], i
    return lab.reshape(res, res), pts


def elongation(lab, pts, n):
    flat = lab.ravel()
    w = np.bincount(flat, minlength=n).astype(float)
    mx = np.bincount(flat, pts[:, 0], n) / np.maximum(w, 1)
    my = np.bincount(flat, pts[:, 1], n) / np.maximum(w, 1)
    dx, dy = pts[:, 0] - mx[flat], pts[:, 1] - my[flat]
    sxx = np.bincount(flat, dx * dx, n)
    syy = np.bincount(flat, dy * dy, n)
    sxy = np.bincount(flat, dx * dy, n)
    tr, det = sxx + syy, sxx * syy - sxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    lmax, lmin = tr / 2 + disc, np.maximum(tr / 2 - disc, 1e-300)
    ok = w > 4
    return float(np.mean(np.sqrt(lmax[ok] / lmin[ok])))


def edge_set(e):
    return set(map(tuple, np.sort(np.asarray(e).reshape(-1, 2), axis=1)))


def colors(c0):
    """A colour per cell from its initial centroid, so the mixing by the flow shows."""
    x, y = c0[:, 0], c0[:, 1]
    rgb = np.stack([0.25 + 0.7 * x, 0.35 + 0.4 * (1 - np.abs(x - y)), 0.25 + 0.7 * y], 1)
    return np.clip(rgb, 0, 1)


def render(ax, lab, rgb):
    img = rgb[lab]
    edge = np.zeros(lab.shape, bool)
    edge[:-1, :] |= lab[:-1, :] != lab[1:, :]
    edge[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    img[edge] = 0.12
    ax.imshow(img, origin="lower", extent=(0, 1, 0, 1), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def load(case_dir):
    runs = {}
    for m in METHODS:
        path = os.path.join(case_dir, m + ".npz")
        if os.path.exists(path):
            runs[m] = dict(np.load(path, allow_pickle=True))
    return runs


def metrics(run, res):
    field = str(run["field"])
    V, t = run["V"], run["times"]
    n = len(V)
    h = np.sqrt(1.0 / n)
    C, P, L = run["centroids"], run["generators"], run["shiftedWeights"]
    rows = []
    prev_lab = None
    for f in range(len(t)):
        lab, pts = label_image(P[f], L[f], res)
        row = {"frame": f, "time": t[f],
               "area": float(np.max(np.abs(run["volumes"][f] - V) / V)),
               "drift": float(np.sqrt(V @ np.sum((C[f] - run["ref"][f]) ** 2, 1)) / h),
               "elongation": elongation(lab, pts, n),
               "iterations": float(run["iterations"][f]), "seconds": float(run["seconds"][f])}
        if f > 0:
            Xc = fields.advect(field, C[f - 1], t[f - 1], t[f])
            row["slip"] = float(np.sqrt(V @ np.sum((C[f] - Xc) ** 2, 1)) / h)
            back = fields.advect(field, pts, t[f], t[f - 1])
            ij = np.clip((back * res).astype(int), 0, res - 1)
            row["flicker"] = float(np.mean(prev_lab[ij[:, 1], ij[:, 0]] != lab.ravel()))
            row["flips"] = len(edge_set(run["edges"][f]) ^ edge_set(run["edges"][f - 1]))
        else:
            row.update(slip=0.0, flicker=0.0, flips=0)
        rows.append(row)
        prev_lab = lab
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--res", type=int, default=256, help="pixels per side for the metrics")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--snapshots", type=int, default=5)
    args = ap.parse_args()
    case_dir = os.path.join(HERE, "runs", args.case)
    runs = load(case_dir)
    if not runs:
        sys.exit("no runs in " + case_dir)

    # metrics
    table, keys = {}, ["slip", "drift", "area", "flicker", "flips", "elongation", "iterations", "seconds"]
    with open(os.path.join(case_dir, "metrics.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "frame", "time"] + keys)
        for m, run in runs.items():
            rows = metrics(run, args.res)
            table[m] = rows
            for r in rows:
                w.writerow([m, r["frame"], "%.6g" % r["time"]] + ["%.6g" % r[k] for k in keys])
    print("%-12s %7s %7s %9s %8s %6s %6s %6s %8s  %s" % ("method", "slip", "drift", "area", "flicker", "flips",
                                                         "elong", "its", "ms", "frames"))
    for m, rows in table.items():
        rs = rows[1:] or rows
        mean = {k: np.mean([r[k] for r in rs]) for k in keys}
        print("%-12s %7.4f %7.4f %9.2e %8.4f %6.1f %6.3f %6.1f %8.1f  %d/%d%s" % (
            m, mean["slip"], rows[-1]["drift"], max(r["area"] for r in rows), mean["flicker"], mean["flips"],
            mean["elongation"], mean["iterations"], 1e3 * mean["seconds"], len(rows) - 1,
            len(runs[m]["times"]) - 1 if bool(runs[m]["completed"]) else -1,
            "" if bool(runs[m]["completed"]) else " (failed)"))

    # metric curves
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, k, title in zip(axes.ravel(), ["slip", "flicker", "drift", "area", "elongation", "flips"],
                            ["slip (rms / h)", "flicker (pixel fraction)", "drift from reference (rms / h)",
                             "max rel. area error", "mean elongation", "dual edge flips"]):
        for m, rows in table.items():
            ax.plot([r["time"] for r in rows[1:]], [r[k] for r in rows[1:]], label=LABELS[m],
                    lw=2.0 if m in OURS else 1.2, ls="-" if m in OURS else "--")
        ax.set_title(title, fontsize=10)
        if k in ("area",):
            ax.set_yscale("symlog", linthresh=1e-10)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(case_dir, "metrics.pdf"))
    plt.close(fig)

    # snapshots
    ms = list(runs)
    nt = len(next(iter(runs.values()))["times"])
    frames = np.linspace(0, nt - 1, args.snapshots).astype(int)
    rgb = colors(next(iter(runs.values()))["centroids"][0])
    fig, axes = plt.subplots(len(ms), len(frames), figsize=(2.2 * len(frames), 2.2 * len(ms)), squeeze=False)
    for a, m in enumerate(ms):
        run = runs[m]
        for b, f in enumerate(frames):
            ax = axes[a, b]
            if f < len(run["times"]):
                lab, _ = label_image(run["generators"][f], run["shiftedWeights"][f], 400)
                render(ax, lab, rgb.copy())
            else:
                ax.axis("off")
            if a == 0:
                ax.set_title("t = %.2f" % run["times"][min(f, len(run["times"]) - 1)], fontsize=9)
            if b == 0:
                ax.set_ylabel(LABELS[m], fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(case_dir, "frames.pdf"), dpi=200)
    plt.close(fig)

    if args.video:
        frame_dir = os.path.join(case_dir, "video")
        os.makedirs(frame_dir, exist_ok=True)
        cols = min(len(ms), 3)
        rws = (len(ms) + cols - 1) // cols
        for f in range(nt):
            fig, axes = plt.subplots(rws, cols, figsize=(3.2 * cols, 3.4 * rws), squeeze=False)
            for a, m in enumerate(ms):
                ax = axes[a // cols, a % cols]
                run = runs[m]
                if f < len(run["times"]):
                    lab, _ = label_image(run["generators"][f], run["shiftedWeights"][f], 300)
                    render(ax, lab, rgb.copy())
                else:
                    ax.text(0.5, 0.5, "failed", ha="center", va="center")
                    ax.set_xticks([])
                    ax.set_yticks([])
                ax.set_title(LABELS[m], fontsize=9)
            for a in range(len(ms), rws * cols):
                axes[a // cols, a % cols].axis("off")
            fig.tight_layout()
            fig.savefig(os.path.join(frame_dir, "%04d.png" % f), dpi=100)
            plt.close(fig)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i",
                        os.path.join(frame_dir, "%04d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                        "-pix_fmt", "yuv420p", os.path.join(case_dir, "all.mp4")], check=True)


if __name__ == "__main__":
    main()
