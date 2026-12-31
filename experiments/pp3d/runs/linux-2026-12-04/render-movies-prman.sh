#!/bin/sh
# Final movies of a scene with RenderMan (usdrecord, RenderMan RIS; no license): both runs in one call
# (shared vmax.txt), 960x540, every saved frame. Rendered frames are skipped, so it can be restarted
# (e.g. with more threads once the runs are done); retried up to 5 times on a failed frame.
#   usage: sh render-movies-prman.sh corridor|drop JOBS THREADS
S=$1; JOBS=${2:-1}; THREADS=${3:-8}
cd /pixar/ws/users/fernando/ConstrainedPowerDiagrams || exit 1
OUT=experiments/pp3d/runs/linux-2026-12-04/full
R=$OUT/render-prman/$S
for i in 1 2 3 4 5; do
  echo "== attempt $i $(date '+%F %T')"
  /pixar/d2/sets/vfx2025.002/bin/python3 experiments/pp3d/render_karma.py $OUT/$S --runs pp ppa8 --out $R \
      --res 960x540 --renderer prman --jobs $JOBS --threads $THREADS 2>&1 | grep -v -i -e 'qt:' -e opencolorio
  [ -f $R/pp.mp4 ] && [ -f $R/ppa8.mp4 ] && break
  sleep 60
done
ls -l $R/*.mp4; cat $R/vmax.txt
