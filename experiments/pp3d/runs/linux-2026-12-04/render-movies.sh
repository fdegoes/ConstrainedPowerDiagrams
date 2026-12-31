#!/bin/sh
# Movies of a scene (Tasks 8, 9): both runs in one call (shared vmax.txt), 960x540, 32 samples, beauty only,
# with the VFX python3 (no hython license) inside Pixar's Houdini env (husk). render_karma.py stops at the
# first failed frame (often a refused license) and skips the rendered ones, so it is rerun until both
# movies exist.   usage: sh render-movies.sh corridor|drop JOBS THREADS
S=$1; JOBS=${2:-2}; THREADS=${3:-3}
cd /pixar/ws/users/fernando/ConstrainedPowerDiagrams || exit 1
OUT=experiments/pp3d/runs/linux-2026-12-04/full
R=$OUT/render/$S
attempt=0
while [ ! -f $R/pp.mp4 ] || [ ! -f $R/ppa8.mp4 ]; do
  attempt=$((attempt + 1))
  echo "== attempt $attempt $(date '+%F %T'), frames done: pp $(ls $R/pp/png/*.png 2>/dev/null | wc -l), ppa8 $(ls $R/ppa8/png/*.png 2>/dev/null | wc -l)"
  mkdir -p $R
  mc -s dev-daily run pixhrun /pixar/d2/sets/vfx2025.002/bin/python3 experiments/pp3d/render_karma.py $OUT/$S \
      --runs pp ppa8 --out $R --res 960x540 --samples 32 --jobs $JOBS --threads $THREADS > $R/attempt.log 2>&1
  grep -E 'scene |/ [0-9]+ frames|wrote|husk failed|No licenses' $R/attempt.log | tail -4
  [ -f $R/pp.mp4 ] && [ -f $R/ppa8.mp4 ] || sleep 60
done
echo "done $(date '+%F %T'): $(ls $R/*.mp4)"
