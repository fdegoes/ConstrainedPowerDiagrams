#!/bin/bash
# The splash comparison video (render_cells.py --layout big, as the four-vortex ones in sweeps-videos):
# PP0 against PP8, CFL factor 0.25, t in [0, 8.04] (PP8 stalls at t = 8.04; the video ends with the shorter run) (run_splash.py --cfl 0.25 --frames 1000 --csv-every 2),
# close-ups of the free surface above x = -0.3 and of the deepest particle of each run.
cd "$(dirname "$0")/../.."  # the project root
PY=external/bourne/.venv/bin/python
R=experiments/pp2d/runs/splash-pp-cfl0.25-t10; V=experiments/pp2d/videos
$PY experiments/pp2d/render_cells.py --layout big --size 1920x1080 --box -0.5 -0.5 1.0 1.0 --free-surface \
  --frame-dt 0.02 --include-start --gap-ref 0.04 --jobs 7 \
  --title "Power Particles" --title "splash with 3687 particles" --dt-text "CFL = 0.25" \
  --note "playback 2x slower" --run $R/pp:PP0 --run $R/ppa8:PP8 \
  --window "surface:-0.3=free surface" --window "bulk=bulk" --window-colors "#e8590c,#1b5e20" --gap-arrows 0.02 --out $V/pp0-vs-pp8-splash-closeup.mp4
