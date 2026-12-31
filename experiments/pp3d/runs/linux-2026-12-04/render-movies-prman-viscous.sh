#!/bin/sh
# Movies of the viscous runs with RenderMan, as render-movies-prman.sh, on the speed scale of the inviscid
# movies of the same scene (their vmax.txt), so that the two are comparable.   usage: sh ... corridor|drop JOBS THREADS
S=$1; JOBS=${2:-1}; THREADS=${3:-8}
cd /pixar/ws/users/fernando/ConstrainedPowerDiagrams || exit 1
OUT=experiments/pp3d/runs/linux-2026-12-04
R=$OUT/full-viscous/render-prman/$S
V=$(cat $OUT/full/render-prman/$S/vmax.txt)
for i in 1 2 3 4 5; do
  echo "== attempt $i $(date '+%F %T')"
  /pixar/d2/sets/vfx2025.002/bin/python3 experiments/pp3d/render_karma.py $OUT/full-viscous/$S --runs pp ppa8 --out $R \
      --res 960x540 --renderer prman --vmax $V --jobs $JOBS --threads $THREADS 2>&1 | grep -v -i -e 'qt:' -e opencolorio
  [ -f $R/pp.mp4 ] && [ -f $R/ppa8.mp4 ] && break
  sleep 60
done
ls -l $R/*.mp4
