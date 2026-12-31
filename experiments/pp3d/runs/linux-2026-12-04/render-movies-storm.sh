#!/bin/sh
# Movies of a scene with Storm (USD's OpenGL renderer, GPU, no license): both runs in one call (shared
# vmax.txt), 960x540, every saved frame.   usage: sh render-movies-storm.sh corridor|drop
cd /pixar/ws/users/fernando/ConstrainedPowerDiagrams || exit 1
OUT=experiments/pp3d/runs/linux-2026-12-04/full
/usr/bin/time -p /pixar/d2/sets/vfx2025.002/bin/python3 experiments/pp3d/render_karma.py $OUT/$1 --runs pp ppa8 \
    --out $OUT/render/$1 --res 960x540 --renderer storm --jobs 2 --threads 2 2>&1 | grep -v -i -e 'qt:' -e opencolorio
ls -l $OUT/render/$1/*.mp4
cat $OUT/render/$1/vmax.txt
