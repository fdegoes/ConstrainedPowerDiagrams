#!/usr/bin/env python3
"""Animated cellular textures: a power diagram of the unit square whose cells follow a
velocity field (experiments/textures/fields.py), with fixed areas.

All methods start from the same centroidal diagram with the prescribed areas. Each
frame, a method only sees the flow over the frame and its own previous diagram.

Without centroid constraints (existing methods):
  voronoi     advect the seeds; Voronoi diagram of the seeds (areas drift)
  F           advect the seeds; power diagram of the seeds with the prescribed areas
  F-lag       sites at the advected centroids of the previous cells; prescribed areas
  centroidal  advect the sites; prescribed areas, then K Lloyd iterations (--lloyd), and
              the relaxed sites carry on (capacity-constrained relaxation, as blue noise)
With centroid constraints (ours), targets at the advected centroids of the previous
cells (semi-Lagrangian), and sites q = targets:
  H           prescribed areas and centroids (fails: advected centroids are generically
              not realized by a power diagram)
  Halpha      softened centroids (--alpha: the stiffness, or, if negative, that fraction
              of the practical bound, recomputed at every frame)
Each frame is warm-started from the previous diagram. The points a_i(t) advected from
the initial sites over the whole run are kept as the reference motion.

Writes runs/<field>-<volumes>-<n>/<method>.npz with, per frame, the generators,
shifted weights, centroids, volumes, seeds (the points the method advects), the
reference points a(t), the dual edges, the Newton iterations and the solve time.

Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/textures/run_textures.py --field stir
"""

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
import cells  # noqa: E402
import fields  # noqa: E402

METHODS = ["voronoi", "F", "F-lag", "centroidal", "H", "Halpha"]


def initial_state(n, volumes, seed):
    rng = np.random.default_rng(seed)
    if volumes == "uniform":
        V = np.ones(n)
    else:  # lognormal, sigma 0.5
        V = rng.lognormal(0.0, 0.5, n)
    V /= V.sum()
    res = cells.solve("centroidal", rng.random((n, 2)), V, tol=1e-12)
    if not res["ok"]:
        sys.exit("initial centroidal diagram: " + res["stderr"])
    return V, res


def run(method, field, V, start, frames, alpha, lloyd, edges_only=False):
    T = fields.FIELDS[field][2]
    times = np.linspace(0.0, T, frames + 1)
    ref = start["centroids"].copy()  # a(0): sites = centroids of the start
    seeds = ref.copy()
    prev = start
    out = {k: [] for k in ("generators", "shiftedWeights", "centroids", "volumes", "seeds", "ref",
                           "iterations", "seconds", "edges", "ok", "alphas")}
    for f, t in enumerate(times):
        if f > 0:
            ref = fields.advect(field, ref, times[f - 1], t)
            if method in ("F-lag", "H", "Halpha"):
                seeds = fields.advect(field, prev["centroids"], times[f - 1], t)
            else:
                seeds = fields.advect(field, seeds, times[f - 1], t)
        if f == 0:
            res = start
        elif method == "voronoi":
            res = cells.solve("voronoi", seeds)
        elif method in ("F", "F-lag"):
            res = cells.solve("F", seeds, V, warm=prev)
        elif method == "centroidal":
            res = cells.solve("centroidal", seeds, V, warm=prev, lloyd_iter=lloyd)
        elif method == "H":
            res = cells.solve("H", seeds, V, targets=seeds, warm=prev)
        else:
            res = cells.solve("Halpha", seeds, V, targets=seeds, alpha=alpha, warm=prev)
        if not res["ok"]:
            print("  %s frame %d: %s" % (method, f, res["stderr"]))
            out["ok"].append(False)
            break
        if method == "centroidal" and f > 0:
            seeds = res["generators"].copy()  # the relaxed sites carry on
        out["ok"].append(True)
        for k in ("generators", "shiftedWeights", "centroids", "volumes"):
            out[k].append(res[k])
        out["seeds"].append(seeds.copy())
        out["ref"].append(ref.copy())
        out["iterations"].append(res.get("iterations", 0))
        out["alphas"].append(res.get("alpha", 0.0))
        out["seconds"].append(res.get("seconds", 0.0))
        out["edges"].append(res["edges"])
        prev = res
    return times[: len(out["generators"])], out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--field", default="stir", choices=sorted(fields.FIELDS))
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--volumes", default="uniform", choices=["uniform", "lognormal"])
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--alpha", type=float, default=-0.99)
    ap.add_argument("--lloyd", type=int, default=1, help="Lloyd iterations per frame (centroidal)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--methods", nargs="+", default=METHODS, choices=METHODS)
    args = ap.parse_args()

    name = "%s-%s-%d" % (args.field, args.volumes, args.n)
    out_dir = os.path.join(HERE, "runs", name)
    os.makedirs(out_dir, exist_ok=True)
    V, start = initial_state(args.n, args.volumes, args.seed)

    alpha = args.alpha
    print("%s: n %d, %d frames, alpha %g" % (name, args.n, args.frames, alpha))

    for method in args.methods:
        t0 = time.time()
        times, out = run(method, args.field, V, start, args.frames, alpha, args.lloyd)
        np.savez_compressed(
            os.path.join(out_dir, method + ".npz"), times=times, V=V, alpha=alpha, field=args.field,
            completed=all(out["ok"]),
            **{k: np.array(out[k]) for k in ("generators", "shiftedWeights", "centroids", "volumes",
                                             "seeds", "ref", "iterations", "seconds")},
            edges=np.array(out["edges"] + [None], dtype=object)[:-1], alphas=np.array(out["alphas"]))
        print("  %-10s %3d/%d frames, %.1f s, mean Newton iterations %.1f" % (
            method, len(times) - 1, args.frames, time.time() - t0, np.mean(out["iterations"][1:] or [0])))


if __name__ == "__main__":
    main()
