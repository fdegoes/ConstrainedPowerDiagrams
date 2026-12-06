#!/usr/bin/env python3
"""Animates the iterates of our solver (max G with H, benchBourne) on a 2D synthetic case: one frame
per step, held --hold seconds (the first two and the last --hold-ends). Step 0 is (u, w) = 0, the
Voronoi diagram of the sites; step 1 is the solver's start, with u = 0 and the weights w that give
the prescribed volumes; the later steps are its Newton iterates on (u, w). Each frame has
  - the cells of the power diagram (generators p = q + u, shifted weights lambda), clipped to the
    unit square and tinted per cell (colours as gallery.py);
  - the sites q (fixed, the target centroids; black dots) and the centroids c of the cells (white
    dots), which meet as the solve converges;
  - the weights w (the unknowns, not lambda = w + |u|^2 + 2 u . (q - cbar)) as disks about the
    generators (schematic, as in gallery.py: radius R0 + R1 (w_i - mean w) / max |w - mean w|, in
    mean cell sizes h, the max over the whole solve so that the radii compare across frames);
  - the shifts u = p - q as arrows from the sites to the generators;
  - with --homothety (the default), the generators and shifted weights of each iterate replaced by
    the homothety p -> s p + t, lambda -> |s p + t|^2 - s (|p|^2 - lambda) closest to the sites
    (least squares weighted by the prescribed volumes), which leaves the power diagram unchanged but undoes the contraction of the
    generators;
  - an inset with the volume and centroid residuals of rule 3 against the step, and a counter;
  - with --note, a paragraph above the inset; {umed} and {umax} in it become the median and the
    largest final shift |u_i| in mean cell sizes h (as drawn, i.e. after the homothety).
All text is typeset by LaTeX with the fonts of acmart (Libertine, newtxmath), as in the paper.

  external/bourne/.venv/bin/python benchmarks/synthetic/animate_solve.py --n 36 --noise 2 --volumes voronoi
      [--seed 1] [--hold 0.5] [--hold-ends 1.5] [--no-homothety] [--note TEXT] [--out latex/videos]

Writes <out>/solve-<case>.mp4 (1920 x 1080); the case and its benchBourne JSON go to a temporary
directory. Needs build/benchBourne, build/makeSynthetic (and build/solveCells for OVT), and LaTeX.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
matplotlib.rcParams["text.usetex"] = True
matplotlib.rcParams["text.latex.preamble"] = r"\usepackage[tt=false, type1=true]{libertine}\usepackage[libertine]{newtxmath}"
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gallery as GA  # noqa: E402
import generate as G  # noqa: E402
import run_synthetic as RS  # noqa: E402

DISK_R0, DISK_R1 = 0.22, 0.16  # disk radius of the mean weight and its change, in mean cell sizes h
TOL = 1e-8
NOISE = {"uniform": ["low noise", "mid noise", "high noise"], "voronoi": ["low noise", "mid noise", "high noise"],
         "ovt": ["R = 2", "R = 4", "R = 8"]}


def solve(case_dir, n, noise, volumes, seed):
    """Generates the case and runs benchBourne with its trajectory; returns (case, result JSON)."""
    c = G.make_case(case_dir, n, noise, volumes, seed)
    path = os.path.join(case_dir, c["name"] + ".txt")
    RS.write_case_file(path, c, 400, trajectory="")
    out = os.path.join(case_dir, c["name"] + ".json")
    subprocess.run([RS.BENCH, path, out], check=True, stdout=subprocess.DEVNULL)
    return c, json.load(open(out))


def homothety(P, lam, q, Vbar):
    """The generators and shifted weights after the homothety p -> s p + t closest to the sites q
    (least squares weighted by the prescribed volumes), with lambda' = |p'|^2 - s (|p|^2 - lambda): every power function
    |x - p_i|^2 - lambda_i becomes s times itself plus the common term -2 x . t, so the diagram is
    the same."""
    m = Vbar[:, None] / Vbar.sum()
    Pm, qm = np.sum(m * P, 0), np.sum(m * q, 0)
    dP, dq = P - Pm, q - qm
    sc = np.sum(m * dP * dq) / np.sum(m * dP * dP)
    Ph = sc * P + (qm - sc * Pm)
    return Ph, np.sum(Ph * Ph, 1) - sc * (np.sum(P * P, 1) - lam)


def residuals(V, C, Vbar, q):
    """The volume and centroid residuals of the solver (JointDual::GetResiduals, d = 2)."""
    return np.max(np.abs(V - Vbar) / Vbar), np.max(V * np.linalg.norm(q - C, axis=1) / Vbar ** 1.5)


def voronoi_step(q, Vbar):
    """Step 0, (u, w) = 0: the Voronoi diagram of the sites, its volumes, centroids and residuals."""
    V, C = [], []
    for poly in GA.power_cells(q, np.zeros(len(q))):
        x, y = np.array(poly).T
        cr = x * np.roll(y, -1) - np.roll(x, -1) * y
        a = cr.sum() / 2
        V.append(a)
        C.append([((x + np.roll(x, -1)) * cr).sum() / (6 * a), ((y + np.roll(y, -1)) * cr).sum() / (6 * a)])
    V, C = np.array(V), np.array(C)
    vr, sr = residuals(V, C, Vbar, q)
    return {"P": q.copy(), "lam": np.zeros(len(q)), "C": C, "vol": vr, "sh": sr}


def sci(x):
    m, e = ("%.1e" % x).split("e")
    return r"$%s \times 10^{%d}$" % (m, int(e))


def counter(j, J):
    if j == 0:
        return r"step 0 of %d: $\mathbf{u} = 0$, $w = 0$ (the Voronoi diagram of the sites)" % J
    if j == 1:
        return r"step 1 of %d: $\mathbf{u} = 0$, $w$ solved for the volumes" % J
    return r"step %d of %d: Newton iteration on $(\mathbf{u}, w)$" % (j, J)


def draw_frame(path, j, steps, q, cols, wscale, h, title, note):
    st = steps[j]
    P, lam, c = st["P"], st["lam"], st["C"]
    w = lam - np.sum((P - q) ** 2, 1)  # the sites are the target centroids, so lambda = w + |u|^2
    cells = GA.power_cells(P, lam)
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    ax = fig.add_axes([0.03, 0.04, 0.92 * 1080 / 1920, 0.92])
    for poly, col in zip(cells, cols):
        if poly:
            ax.add_patch(Polygon(poly, closed=True, facecolor=GA.tint(col, GA.CELL_TINT), edgecolor="black",
                                 linewidth=1.0, joinstyle="round"))
    square = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)], closed=True, transform=ax.transData)
    radii = h * (DISK_R0 + DISK_R1 * (w - w.mean()) / wscale)
    for i in np.argsort(-radii):
        d = Circle(tuple(P[i]), max(radii[i], 0.02 * h), facecolor=(*GA.tint(cols[i], GA.DISK_TINT), GA.DISK_ALPHA),
                   edgecolor=tuple(GA.DISK_SHADE * cols[i]), linewidth=1.2)
        d.set_clip_path(square)
        ax.add_patch(d)
    for i in range(len(q)):
        if np.linalg.norm(P[i] - q[i]) > 0.03 * h:
            a = FancyArrowPatch(tuple(q[i]), tuple(P[i]), arrowstyle="-|>", mutation_scale=11, color="#1f3a93",
                                linewidth=1.3, shrinkA=0, shrinkB=0)
            a.set_clip_path(square)
            ax.add_patch(a)
    ax.add_patch(Polygon([(0, 0), (1, 0), (1, 1), (0, 1)], closed=True, fill=False, edgecolor="black", linewidth=2))
    ax.plot(c[:, 0], c[:, 1], "o", markersize=6.5, markerfacecolor="white", markeredgecolor="black",
            markeredgewidth=1.1, zorder=5)
    ax.plot(q[:, 0], q[:, 1], "o", markersize=3.6, color="black", markeredgewidth=0, zorder=6)
    ax.set_xlim(-0.004, 1.004)
    ax.set_ylim(-0.004, 1.004)
    ax.set_aspect("equal")
    ax.axis("off")

    # Right column: title, counter, legend and the residual inset.
    x0 = 0.60
    J = len(steps) - 1
    fig.text(x0, 0.95, title, fontsize=28, va="top")
    fig.text(x0, 0.885, counter(j, J), fontsize=21, va="top")
    fig.text(x0, 0.835, "volume residual %s \\qquad centroid residual %s" % (sci(st["vol"]), sci(st["sh"])),
             fontsize=19, va="top")
    lx, ly = x0, 0.77
    lg = fig.add_axes([lx, ly - 0.19, 0.38, 0.19])
    lg.axis("off")
    lg.set_xlim(0, 10)
    lg.set_ylim(0, 4)
    lg.plot([0.4], [3.4], "o", markersize=4, color="black")
    lg.text(0.9, 3.4, r"site $\mathbf{q}_i$ (the prescribed centroid)", fontsize=19, va="center")
    lg.plot([0.4], [2.4], "o", markersize=7, markerfacecolor="white", markeredgecolor="black")
    lg.text(0.9, 2.4, r"centroid $\mathbf{c}_i$ of the cell", fontsize=19, va="center")
    lg.add_patch(FancyArrowPatch((0.1, 1.4), (0.8, 1.4), arrowstyle="-|>", mutation_scale=11, color="#1f3a93", lw=1.3))
    lg.text(0.9, 1.4, r"shift $\mathbf{u}_i$: site to generator $\mathbf{p}_i = \mathbf{q}_i + \mathbf{u}_i$",
            fontsize=19, va="center")
    lg.plot([0.4], [0.4], "o", markersize=17, markerfacecolor=(0.6, 0.6, 0.6, 0.45), markeredgecolor="0.35",
            markeredgewidth=1.2)
    lg.text(0.9, 0.4, r"weight $w_i$ (disk about $\mathbf{p}_i$, schematic radius)", fontsize=19, va="center")

    if note:
        fig.text(x0, 0.555, r"\parbox{17.5cm}{\raggedright %s}" % note, fontsize=17, va="top", color="0.2")
    r = fig.add_axes([x0 + 0.03, 0.08, 0.34, 0.32 if note else 0.36])
    x = np.arange(J + 1)
    vol = np.array([t["vol"] for t in steps])
    sh = np.array([t["sh"] for t in steps])
    r.semilogy(x, sh, "-", color="#1f3a93", lw=1.5, alpha=0.35)
    r.semilogy(x, vol, "-", color="#c0392b", lw=1.5, alpha=0.35)
    r.semilogy(x[:j + 1], sh[:j + 1], "o-", color="#1f3a93", lw=2.2, ms=6, label="centroid")
    r.semilogy(x[:j + 1], vol[:j + 1], "s-", color="#c0392b", lw=2.2, ms=6, label="volume")
    r.axhline(TOL, color="0.4", ls=":", lw=1.4)
    r.text(2.2, TOL * 1.6, r"tolerance $10^{-8}$", ha="left", va="bottom", fontsize=17, color="0.35")
    r.set_xlim(-0.3, J + 0.3)
    r.set_xticks(x)
    lo = min(sh.min(), vol.min(), TOL) / 10
    r.set_ylim(lo, max(sh.max(), vol.max()) * 5)
    r.set_xlabel("step", fontsize=19)
    r.set_ylabel("residual", fontsize=19)
    r.tick_params(labelsize=17)
    r.legend(fontsize=17, loc="upper right", frameon=False)
    r.spines[["top", "right"]].set_visible(False)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--noise", type=int, default=2)
    ap.add_argument("--volumes", default="uniform", choices=list(NOISE))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hold", type=float, default=0.5, help="seconds per step")
    ap.add_argument("--hold-ends", type=float, default=1.5, help="seconds of the first two and the last steps")
    ap.add_argument("--no-homothety", dest="homothety", action="store_false",
                    help="draw the solver's generators and weights as they are")
    ap.add_argument("--note", default="", help="LaTeX paragraph above the residual inset ({umed}, {umax}: final shifts / h)")
    ap.add_argument("--out", default=os.path.join(G.ROOT, "latex", "videos"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix="animate-solve-")
    try:
        c, res = solve(tmp, a.n, a.noise, a.volumes, a.seed)
        traj = res["trajectory"]
        q = c["targets"]
        h = (1.0 / a.n) ** 0.5
        cols = GA.colors(a.n, a.seed)
        Vbar = np.array(c["volumes"])
        steps = [voronoi_step(q, Vbar)]
        for t in traj:
            P, lam = np.array(t["generators"]).reshape(-1, 2), np.array(t["shiftedWeights"])
            if a.homothety:
                P, lam = homothety(P, lam, q, Vbar)
            steps.append({"P": P, "lam": lam, "C": np.array(t["centroids"]).reshape(-1, 2),
                          "vol": t["volumeResidual"], "sh": t["shiftResidual"]})
        W = [st["lam"] - np.sum((st["P"] - q) ** 2, 1) for st in steps]
        wscale = max(np.abs(w - w.mean()).max() for w in W) or 1.0
        vol = {"uniform": "uniform volumes", "voronoi": "Voronoi volumes", "ovt": "anisotropic cells"}[a.volumes]
        title = r"\textbf{max $\mathcal{G}$ with %s, $n = %d$}" % (vol, a.n)
        u = np.linalg.norm(steps[-1]["P"] - q, axis=1) / h
        note = a.note.replace("{umed}", "%.1f" % np.median(u)).replace("{umax}", "%.1f" % u.max())
        listing = []
        for j in range(len(steps)):
            p = os.path.join(tmp, "frame_%03d.png" % j)
            draw_frame(p, j, steps, q, cols, wscale, h, title, note)
            listing.append((p, a.hold_ends if j in (0, 1, len(steps) - 1) else a.hold))
        with open(os.path.join(tmp, "frames.txt"), "w") as f:
            for p, d in listing:
                f.write("file '%s'\nduration %g\n" % (p, d))
            f.write("file '%s'\n" % listing[-1][0])  # the concat demuxer drops the last duration otherwise
        video = os.path.join(a.out, "solve-%s.mp4" % c["name"])
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", os.path.join(tmp, "frames.txt"),
                        "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "18", video], check=True)
        print("wrote %s: %s, %d iterations (%s), %.1f s" % (video, c["name"], res["iterations"], res["status"],
                                                              sum(d for _, d in listing)))
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
