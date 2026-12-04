#!/bin/sh
# The 3D drop (drop/make_drop.py), 104241 particles (initial_100k.pp), t = 3: PP and PPa with
# alpha = 8 (the diagram of G_8), CFL factor 0.25, then their statistics (stats_pp3d.py -> $OUT/stats.md).
# Solve tolerance 1e-4, at most 20 Newton iterations per solve. Per frame: the scalars (energy.csv,
# timing.csv) and the render points frame_NNNN.f32 (cell centroid and |v|, float32, 1.7 MB); no frame
# CSVs. Complete runs are skipped, so the script can be restarted.
# A failed G_alpha solve falls back to F, a failed F solve to the reset diagram (--fallback).
# LINEAR_SOLVER: pcg (default) or cholesky. RUNS selects the runs (default "pp ppa8"), e.g. to give them different THREADS:
#   THREADS=16 JOBS=2 sh experiments/pp3d/run_drop.sh     (from the project root)
set -e
cd "$(dirname "$0")/../.."
OUT=${OUT:-experiments/pp3d/runs/drop100k-cfl0.25}
python3 experiments/pp3d/run_pp3d.py --scene drop --input initial_100k.pp --frames 300 --cfl 0.25 --run ${RUNS:-pp ppa8} \
    --volumetol 1e-4 --maxiter 20 --fallback --linear-solver "${LINEAR_SOLVER:-pcg}" --points-every 1 \
    --threads "${THREADS:-8}" --jobs "${JOBS:-2}" --out "$OUT"
python3 experiments/pp3d/stats_pp3d.py "$OUT" --runs pp ppa8   # the runs found so far
