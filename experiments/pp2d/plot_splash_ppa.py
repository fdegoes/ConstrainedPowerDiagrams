#!/usr/bin/env python3
"""Summary and kinetic-energy figure of the PP / PPa splash runs (run_splash.py --keep-frames).

For each run (a subdirectory of a --runs directory with energy.csv, timing.csv and the frame CSVs, and
the CFL factor of the directory's param.txt): the time reached,
the steps (CFL substeps), Newton iterations and wall time per step, the time of its diagram solve per step
(F for pp, G_alpha for ppa*; for pp-2015 only the build, its weight solve is in the rest of the step), the
largest volume error, and the centroid gaps of the diagram each step uses (render_gaps.load: the sites of a
G_alpha diagram from u = alpha (q - c)), in units of h: the root-mean-square gap averaged over the frames,
and the largest gap averaged and maximized over the frames, also after the start-up (t >= T_START: the
fluid starts at rest, so the CFL bound does not shorten the first steps, and the diagram of frame 2,
t = 0.02, has gaps up to 0.29h).

Writes <out>.md (table) and <out>.json, the figure --fig (PDF and PNG: kinetic energy against time, one
panel per alpha, PPa against PP), and prints the options for render_gaps.py that make the videos
comparable: one colour range for all runs (up to the largest gap over all frames) and the particle of
the largest gap of the reference run of the first directory. Each panel takes the run of its alpha from
the first directory where it completed (else the first where it exists), with the reference run of that
directory, so that both have the same CFL factor.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/plot_splash_ppa.py --runs DIR [DIR ...] [--ref pp]
      [--alpha 1 2 4 8] [--out FILE] [--fig latex/figures/flow-ppa-splash-energy]
"""
import argparse
import csv
import json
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

INK, GRID, BLUE = "#2b2a27", "#e4e2dc", "#2a78d6"
T_START = 0.1  # end of the start-up
FRAME_DT = 0.01  # time between frames (param.txt)
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def cfl_of(runs_dir):
    for line in open(os.path.join(runs_dir, "param.txt")):
        if line.startswith("cfl:"):
            return float(line.split()[1])
    return 1.0


def summarize(d, t_end=None):
    """The measures of run d, up to time t_end (all of it by default)."""
    alpha = G.run_alpha(d)
    keep = lambda frame: t_end is None or int(frame) * FRAME_DT <= t_end + 1e-9
    energy = [r for r in rows(os.path.join(d, "energy.csv")) if keep(r["frame"])]
    timing = [r for r in rows(os.path.join(d, "timing.csv")) if keep(r["frame"])]
    steps = sum(int(r["substeps"]) for r in energy)
    iters = sum(int(r["iterations"]) for r in energy)
    step_s = sum(float(r["stepSeconds"]) for r in timing)
    diag_s = sum(float(r["diagramSeconds"]) for r in timing)
    frames = [f for f in G.frames_of(d) if keep(os.path.basename(f)[6:10])]
    rms, big, late, track = [], [], [], (-1.0, None)
    for f in frames:
        fr = G.load(f, alpha)
        g = fr["gap"] / fr["h"]
        rms.append(np.sqrt(np.mean(g ** 2)))
        big.append(g.max())
        if int(os.path.basename(f)[6:10]) * FRAME_DT >= T_START - 1e-9:
            late.append(g.max())
            if g.max() > track[0]:
                track = (g.max(), int(np.argmax(g)))
    wall = open(os.path.join(d, "wall.txt")).read().split() if os.path.exists(os.path.join(d, "wall.txt")) else []
    return dict(
        name=os.path.basename(d), cfl=cfl_of(os.path.dirname(d)), alpha=alpha, t_end=float(energy[-1]["t"]), frames=len(frames), steps=steps,
        completed=bool(wall) and wall[1] == "0", iters_per_step=iters / max(steps, 1),
        ms_per_step=1e3 * step_s / max(steps, 1), solve_ms_per_step=1e3 * diag_s / max(steps, 1),
        max_volume_error=max(float(r["maxVolumeError"]) for r in energy),
        rms_gap_mean=float(np.mean(rms)), max_gap_mean=float(np.mean(big)), max_gap_max=float(np.max(big)),
        max_gap_max_late=float(np.max(late)) if late else float("nan"),
        track=track[1], t=[float(r["t"]) for r in energy], kinetic=[float(r["kinetic"]) for r in energy])


def table(runs):
    head = ("| run | cfl | alpha | t reached | steps | iterations / step | ms / step | solve ms / step | max volume error "
            "| rms gap (mean) | largest gap (mean) | largest gap (max) | largest gap (max, t >= %g) |\n|" % T_START
            + "---|" * 13)
    lines = [head]
    for r in runs:
        lines.append("| %s | %g | %g | %.2f%s | %d | %.1f | %.0f | %.0f | %.1e | %.4f | %.3f | %.3f | %.3f |" % (
            r["name"], r["cfl"], r["alpha"], r["t_end"], "" if r["completed"] else " (stopped)", r["steps"],
            r["iters_per_step"], r["ms_per_step"], r["solve_ms_per_step"], r["max_volume_error"],
            r["rms_gap_mean"], r["max_gap_mean"], r["max_gap_max"], r["max_gap_max_late"]))
    return "\n".join(lines)


def figure(panels, path, mark_stops=True):
    """panels: (reference run, PPa run) pairs with the same CFL factor."""
    size = (3.3, 2.0) if len(panels) == 1 else (7.0, 1.9)  # one panel: a column-wide figure
    fig, axes = plt.subplots(1, len(panels), figsize=size, sharey=True)
    axes = np.atleast_1d(axes)
    cfl0 = panels[0][1]["cfl"]
    for ax, (ref, r) in zip(axes, panels):
        ax.plot(ref["t"], ref["kinetic"], color=INK, lw=1.0, label="$\\alpha = 0$")
        ax.plot(r["t"], r["kinetic"], color=BLUE, lw=1.3, label="$\\alpha = %g$" % r["alpha"])
        if mark_stops and not r["completed"]:
            ax.plot(r["t"][-1], r["kinetic"][-1], "x", color=BLUE, ms=5, mew=1.3)
            ax.annotate("stops at $t = %.2f$" % r["t_end"], (r["t"][-1], r["kinetic"][-1]), xytext=(4, 6),
                        textcoords="offset points", fontsize=7, color=INK)
        title = "$\\alpha = %g$" % r["alpha"] + ("" if r["cfl"] == cfl0 else " (CFL factor %g)" % r["cfl"])
        if len(panels) > 1:
            ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel("$t$")
        ax.set_xlim(0, ref["t"][-1])
        ax.grid(True, color=GRID, lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("kinetic energy")
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    for ext in (".pdf", ".png"):
        fig.savefig(path + ext, dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--ref", default="pp")
    ap.add_argument("--alpha", nargs="*", type=float, default=[1, 2, 4, 8])
    ap.add_argument("--extra", nargs="*", default=["pp-2015"], help="more runs for the table (if present)")
    ap.add_argument("--t-end", type=float, help="measure every run up to this time (e.g. a stall of one run)")
    ap.add_argument("--out")
    ap.add_argument("--fig", default=os.path.join(HERE, "..", "..", "latex", "figures", "flow-ppa-splash-energy"))
    a = ap.parse_args()
    G.BOX[0] = (-0.5, -0.5, 1.0, 1.0)
    G.FREE_SURFACE[0] = True
    names = [a.ref] + ["ppa%g" % x for x in a.alpha] + a.extra
    runs = []  # summaries, in the order of the directories and of names
    for d in a.runs:
        for n in names:
            if os.path.exists(os.path.join(d, n, "energy.csv")):
                runs.append(summarize(os.path.join(d, n), a.t_end) | dict(dir=os.path.abspath(d)))
    out = a.out or os.path.join(a.runs[0], "summary")
    text = table(runs)
    print(text)
    with open(out + ".md", "w") as f:
        f.write(text + "\n")
    with open(out + ".json", "w") as f:
        json.dump([{k: v for k, v in r.items() if k not in ("t", "kinetic")} for r in runs], f, indent=1)
    panels = []
    for x in a.alpha:
        cands = [r for r in runs if r["name"] == "ppa%g" % x]
        if not cands:
            continue
        r = next((c for c in cands if c["completed"]), cands[0])
        ref = next((q for q in runs if q["name"] == a.ref and q["dir"] == r["dir"]), None)
        if ref is not None:
            panels.append((ref, r))
    if panels:
        figure(panels, os.path.abspath(a.fig), mark_stops=a.t_end is None)
        print("figure:", os.path.abspath(a.fig) + ".pdf")
    vmax = max(r["max_gap_max"] for r in runs)
    first = next((r for r in runs if r["name"] == a.ref), None)
    if first is not None:
        print("videos: render_gaps.py RUN --box -0.5 -0.5 1.0 1.0 --free-surface --vmin 1e-3 --vmax %.3g --track %d"
              % (vmax, first["track"]))


if __name__ == "__main__":
    main()
