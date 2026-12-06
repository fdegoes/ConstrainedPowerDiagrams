#!/usr/bin/env python3
"""Statistics of the 3D free-surface runs of run_pp3d.py (PP against PPa), from the energy.csv, timing.csv,
run.txt and wall.txt of each run (no frame CSVs needed), as the splash table of the paper
(tab:flow-ppa-splash, experiments/pp2d/table_long_runs.py).

Per run, over the frames k >= 1 up to the end of the shortest run of the directory (the "common" span; a
run that stopped early also gets a row over its own span):
  steps      the substeps of the run (CFL), status: done or the t at which it stopped
  gaps       mean, rms (sqrt(R / sum Vbar), R = centroidResidual) and largest gap |c_i - q_i| of the diagram
             of each frame, in h = (sum Vbar / n)^(1/3), averaged over the frames; "max" is the largest gap
             over the frames with t >= 0.1 (after the start-up)
  energy     the fraction of the energy the fluid can lose that it keeps, (E - E_rest) / (E_0 - E_rest), with
             E = kinetic + gravity and E_rest the flat layer at rest over the footprint of the domain in x-z
             (its components span the whole height), at t = 1, 1.5, 3 and at the end of the span
  cost       Newton iterations, diagram solve (F or G_alpha) and whole step in ms, per substep; wall time
The gravitational energy of energy.csv is calibrated against g sum Vbar_i y_i of the input (unit density).
--start K starts the spans at frame K instead of 1, with the energy kept relative to frame K,
(E - E_rest) / (E_K - E_rest), e.g. to leave out a start-up transient of the input; the "max" gap is then
over t >= max(0.1, t_K).

  python3 experiments/pp3d/stats_pp3d.py experiments/pp3d/runs/corridor-cfl0.25 [--runs pp ppa8] [--start K]
writes <dir>/stats.md (with --start K > 1: <dir>/stats-startK.md) and prints it.
"""
import argparse
import csv
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
TIMES = (1.0, 1.5, 3.0)


def read_info(d):
    return dict(l.split(None, 1) for l in open(os.path.join(d, "run.txt")).read().splitlines() if " " in l)


def read_fluid(path):
    """Target volumes and heights y of the fluid particles of a .pp input (the <Air> block is dropped)."""
    s = open(path).read()
    if "<Air>" in s:
        s = s[:s.index("<Air>")]
    ys = [float(m) for m in re.findall(r"<pos \S+ (\S+) \S+ />", s)]
    vs = [float(m) for m in re.findall(r"<targetVol (\S+) />", s)]
    assert len(ys) == len(vs), path
    return vs, ys


def footprint(vol_path):
    """(area of the domain's footprint in x-z, its floor y) of a .vol domain (bounding box or <bbox> union)."""
    nums = lambda l: [float(t) for t in l.replace("/>", "").split()[1:]]
    with open(vol_path) as f:
        lines = [l.strip() for l in f if l.strip()]
    lo, hi = [float(t) for t in lines[0].split()], [float(t) for t in lines[1].split()]
    boxes = [nums(l) for l in lines[2:] if l.startswith("<bbox")]
    if not boxes:
        return (hi[0] - lo[0]) * (hi[2] - lo[2]), lo[1]
    for b in boxes:
        if b[1] != lo[1] or b[4] != hi[1]:
            raise SystemExit("%s: a component does not span the height; no flat rest state" % vol_path)
    xs = sorted({b[0] for b in boxes} | {b[3] for b in boxes})
    zs = sorted({b[2] for b in boxes} | {b[5] for b in boxes})
    area = 0.0
    for x0, x1 in zip(xs, xs[1:]):
        for z0, z1 in zip(zs, zs[1:]):
            mx, mz = 0.5 * (x0 + x1), 0.5 * (z0 + z1)
            if any(b[0] < mx < b[3] and b[2] < mz < b[5] for b in boxes):
                area += (x1 - x0) * (z1 - z0)
    return area, lo[1]


def status(d):
    log = d + ".log"
    if not os.path.exists(log):
        return "?"
    last = [l for l in open(log).read().splitlines() if l.strip()][-1]
    return "done" if re.match(r"frame (\d+)/\1 ", last) else last.strip()


def stats(d, t_span, scene, start=1):
    rows = list(csv.DictReader(open(os.path.join(d, "energy.csv"))))
    col = lambda k: [float(r[k]) for r in rows]
    t, K, G = col("t"), col("kinetic"), col("gravity")
    R, gmax, sub, its = col("centroidResidual"), col("maxCentroidGap"), col("substeps"), col("iterations")
    gmean = col("meanCentroidGap") if "meanCentroidGap" in rows[0] else None
    fb = col("fallback") if "fallback" in rows[0] else [0.0] * len(rows)
    V, h, E_rest = scene["sumV"], scene["h"], scene["E_rest"]
    ks = [k for k in range(start, len(rows)) if t[k] <= t_span + 1e-9]
    if not ks:
        return None
    E = [K[k] + G[k] for k in range(len(rows))]
    k0 = start if start > 1 else 0  # the reference frame of the energy kept
    kept = lambda k: (E[k] - E_rest) / (E[k0] - E_rest)
    at = {}
    for T in TIMES + (t[ks[-1]],):
        k = min(range(len(rows)), key=lambda j: abs(t[j] - T))
        at[T] = kept(k) if abs(t[k] - T) < 1e-6 and t[k] <= t_span + 1e-9 else float("nan")
    timing = {}
    tp = os.path.join(d, "timing.csv")
    if os.path.exists(tp):
        for r in csv.DictReader(open(tp)):
            timing[int(r["frame"])] = (float(r["stepSeconds"]), float(r["diagramSeconds"]))
    frames = [int(float(rows[k]["frame"])) for k in ks]
    nsub = sum(sub[k] for k in ks)
    step_s = sum(timing[f][0] for f in frames if f in timing)
    diag_s = sum(timing[f][1] for f in frames if f in timing)
    late = [k for k in ks if t[k] >= max(0.1, t[ks[0]]) - 1e-9]
    wall = os.path.join(d, "wall.txt")
    return dict(
        t_end=t[ks[-1]], steps=int(nsub),
        mean=sum(gmean[k] for k in ks) / len(ks) / h if gmean else float("nan"),
        rms=sum(math.sqrt(R[k] / V) for k in ks) / len(ks) / h,
        largest=sum(gmax[k] for k in ks) / len(ks) / h,
        largest_max=max(gmax[k] for k in late) / h if late else float("nan"),
        kept=at, iters=sum(its[k] for k in ks) / nsub,
        fb1=sum(1 for k in ks if fb[k] == 1), fb2=sum(1 for k in ks if fb[k] == 2),
        diag_ms=1e3 * diag_s / nsub, step_ms=1e3 * step_s / nsub,
        wall=float(open(wall).read().split()[0]) if os.path.exists(wall) else float("nan"))


def scene_of(d):
    info = read_info(d)
    vs, ys = read_fluid(os.path.join(ROOT, info["particles"].strip()))
    g = float(info["gravity"])
    sumV = sum(vs)
    G0 = float(next(csv.DictReader(open(os.path.join(d, "energy.csv"))))["gravity"])
    scale = G0 / (g * sum(v * y for v, y in zip(vs, ys)))  # the convention of energy.csv (2 for sum m |v|^2)
    area, floor = footprint(os.path.join(ROOT, info["domain"].strip()))
    depth = sumV / area
    return dict(sumV=sumV, n=len(vs), h=(sumV / len(vs)) ** (1 / 3), scale=scale, depth=depth,
                E_rest=scale * g * sumV * (floor + 0.5 * depth))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="output directory of run_pp3d.py (one subdirectory per run)")
    ap.add_argument("--runs", nargs="+", default=["pp", "ppa8"])
    ap.add_argument("--start", type=int, default=1, help="first frame of the spans (energy kept relative to it)")
    a = ap.parse_args()
    runs = [r for r in a.runs if os.path.exists(os.path.join(a.dir, r, "energy.csv"))]
    if not runs:
        raise SystemExit("no runs with an energy.csv in %s" % a.dir)
    dirs = {r: os.path.join(a.dir, r) for r in runs}
    scene = scene_of(dirs[runs[0]])
    ends = {r: float(list(csv.DictReader(open(os.path.join(dirs[r], "energy.csv"))))[-1]["t"]) for r in runs}
    common = min(ends.values())
    out = ["# %s" % os.path.abspath(a.dir) + (" (from frame %d)" % a.start if a.start > 1 else ""), "",
           "n = %d, sum Vbar = %.6g, h = %.4g, rest depth %.4g, energy scale %.4g (E_rest = %.6g)" % (
               scene["n"], scene["sumV"], scene["h"], scene["depth"], scene["scale"], scene["E_rest"]), "",
           "| run | span | status | steps | mean gap | rms gap | largest gap | max (t >= 0.1) | kept t=1 | t=1.5 | t=3 "
           "| end | Newton it. | diagram ms | step ms | wall s | frames F / reset |",
           "|" + "---|" * 17]
    for r in runs:
        spans = [("common", common)] + ([("own", ends[r])] if ends[r] > common + 1e-9 else [])
        for name, span in spans:
            s = stats(dirs[r], span, scene, a.start)
            if s is None:
                continue
            k = s["kept"]
            st = status(dirs[r]) + (" (RESET DIAGRAMS USED)" if s["fb2"] else "")
            out.append("| %s | %s t <= %.2f | %s | %d | %.4f | %.4f | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f | %.2f | %.0f | %.0f | %.0f | %d / %d |" % (
                r, name, s["t_end"], st, s["steps"], s["mean"], s["rms"], s["largest"], s["largest_max"],
                k[1.0], k[1.5], k[3.0], k[s["t_end"]], s["iters"], s["diag_ms"], s["step_ms"], s["wall"], s["fb1"], s["fb2"]))
    out += ["", "Gaps in h, averaged over the frames of the span; energy kept: (E - E_rest) / (E_0 - E_rest)"
            + (" with E_0 the energy of frame %d" % a.start if a.start > 1 else "") + "; "
            "Newton iterations and times per substep; wall: the whole run (wall.txt); frames F / reset: frames with "
            "a substep on the F diagram instead of G_alpha / on the reset diagram (--fallback)."]
    text = "\n".join(out) + "\n"
    open(os.path.join(a.dir, "stats.md" if a.start <= 1 else "stats-start%d.md" % a.start), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
