#!/usr/bin/env python3
"""Summary of a run_sweep.py sweep: one row per run with, at t = 0.3 / 0.6 / 1 (or the last frame),
the kinetic energy relative to t = 0, the velocity error (four-vortex only), the largest normalized
second moment of the cells, the closest pair and the largest centroid gap (in mean spacings h), plus
the largest volume error, the relative drift of the total energy, the Newton iterations per step,
the wall time and the time at which a run stopped early.

Writes <sweep>/summary.csv and prints a markdown table per flow.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/summarize_sweep.py [<sweep_dir>]
"""
import csv
import glob
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "projection"))
import analyze_frames as A  # noqa: E402

TIMES = (0.3, 0.6, 1.0)


def summarize(d, flow):
    rows = list(csv.DictReader(open(os.path.join(d, "energy.csv")))) if os.path.exists(os.path.join(d, "energy.csv")) else []
    frames = sorted(glob.glob(os.path.join(d, "frame_*.csv")))
    last = int(os.path.basename(frames[-1])[6:10]) if frames else 0
    wall, code = (open(os.path.join(d, "wall.txt")).read().split() + ["nan", "nan"])[:2]
    log = open(d + ".log").read().splitlines() if os.path.exists(d + ".log") else []
    failure = next((l for l in log if "failed" in l or "error" in l.lower()), "")
    out = dict(run=os.path.basename(d), last_t=0.01 * last, exit=code, wall_s=float(wall), failure=failure[:80])
    if rows:
        K0, E0 = float(rows[0]["kinetic"]), float(rows[0]["total"])
        out["vol_err"] = max(float(r["maxVolumeError"]) for r in rows)
        out["energy_drift"] = (float(rows[-1]["total"]) - E0) / E0
        it = [int(r["iterations"]) for r in rows[1:]]
        out["iters"] = sum(it) / len(it) if it else float("nan")
    else:
        K0 = float("nan")
    m0 = A.measure(frames[0], flow) if frames else None
    if not frames and rows:
        # Without frames (--no-csv): the kinetic energy and centroid gap from energy.csv only.
        for t in TIMES:
            r = next((r for r in rows if abs(float(r["t"]) - t) < 1e-9), None)
            if r is not None:
                out["K_%g" % t] = float(r["kinetic"]) / K0
                out["gap_%g" % t] = float(r["maxCentroidGap"])  # absolute (frames give it in h)
        last = int(float(rows[-1]["t"]) * 100 + 0.5)
        out["last_t"] = 0.01 * last
    for t in TIMES:
        f = os.path.join(d, "frame_%04d.csv" % round(100 * t))
        tag = "%g" % t
        if not os.path.exists(f):
            continue
        m = A.measure(f, flow)
        out["K_" + tag] = m["K"] / m0["K"] if m0 else float("nan")
        out["err_" + tag] = m["err"]
        out["nsm_" + tag] = m["nsm_max"]
        out["pair_" + tag] = m["pair"]
        out["gap_" + tag] = m["gap"]
    return out


def fmt(x, spec):
    return "—" if x is None or (isinstance(x, float) and math.isnan(x)) else spec % x


def main():
    sweep = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "runs", "sweep-2026-11-26")
    table = []
    for flow in ("1vort", "4vort"):
        for d in sorted(glob.glob(os.path.join(sweep, flow, "*"))):
            if os.path.isdir(d):
                r = summarize(d, flow)
                r["flow"] = flow
                table.append(r)
    keys = sorted({k for r in table for k in r}, key=lambda k: (k not in ("flow", "run"), k))
    with open(os.path.join(sweep, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(table)
    for flow in ("1vort", "4vort"):
        print("\n### %s\n" % flow)
        print("| run | reached t | K/K0 (0.3/0.6/1) | vel. err %s | max NSM at end | closest pair | max gap | vol. err | E drift | iters | wall |"
              % ("(0.3/0.6/1)" if flow == "4vort" else "(n/a)"))
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for r in (r for r in table if r["flow"] == flow):
            g = lambda k: r.get(k)
            K = "/".join(fmt(g("K_%g" % t), "%.3f") for t in TIMES)
            E = "/".join(fmt(100 * g("err_%g" % t) if g("err_%g" % t) is not None else None, "%.1f") for t in TIMES)
            tl = "%g" % TIMES[-1] if g("nsm_1") is not None else next((("%g" % t) for t in reversed(TIMES) if g("nsm_%g" % t) is not None), None)
            print("| %s | %.2f | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                r["run"], r["last_t"], K, E if flow == "4vort" else "—",
                fmt(g("nsm_" + tl) if tl else None, "%.3f"), fmt(g("pair_" + tl) if tl else None, "%.2f"),
                fmt(g("gap_" + tl) if tl else None, "%.1e"), fmt(g("vol_err"), "%.0e"),
                fmt(100 * g("energy_drift") if g("energy_drift") is not None else None, "%+.2f%%"),
                fmt(g("iters"), "%.1f"), fmt(g("wall_s"), "%.0f s")))


if __name__ == "__main__":
    main()
