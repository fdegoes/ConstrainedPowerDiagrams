#!/bin/bash
# Sec. 5.3 (latex/flow.tex), Power Particles with the softened diagram on the free-surface splash:
# Table tab:flow-ppa-splash and Figs. flow-ppa-splash-energy, flow-ppa-splash-frames, and the video.
#
#   reproduce/splash.sh run       PP_0 and PP_8, CFL factor 0.25, 1000 frames (t = 20), frames kept every
#                                 2 (~25 min and ~40 min, run together; ~830 MB). PP_8 stalls at t = 8.04.
#   reproduce/splash.sh figures   the table and figures from the runs of "run" (OUT=... to pick them)
#   reproduce/splash.sh video     the PP_0 / PP_8 comparison video (render_cells.py; minutes)
#
# Needs the deterministic-BLAS build (reproduce/setup.sh --detblas ...): the chaotic splash amplifies
# the run-to-run round-off of Accelerate/MKL, and whether PP_8 stalls depends on it. The paper's runs:
# Mac, 2026-12-03, experiments/pp2d/runs/splash-pp-cfl0.25-t10 (inputs experiments/pp2d/splash).
source "$(dirname "$0")/common.sh"
P=experiments/pp2d
O=${OUT:-$P/runs/splash-pp-cfl0.25-$DATE}

case ${1:-} in
run)
    need runPP2D
    if [ "$(uname -s)" = Darwin ] && otool -L build/runPP2D | grep -qi accelerate; then
        echo "warning: build/runPP2D links Accelerate, so the runs are not reproducible (reproduce/setup.sh --detblas)" >&2
    fi
    environment "$O"
    run "$O/run.log" "$PY" $P/run_splash.py --cfl 0.25 --frames 1000 --csv-every 2 --keep-frames --run pp ppa8 \
        --jobs 2 --out "$O"
    ;;
figures)
    need
    run "$O/figures.log" "$PY" $P/plot_splash_ppa.py --runs "$O" --alpha 8 --t-end 8.04
    run "$O/frames.log" "$PY" $P/plot_splash_frames.py --out latex/figures/flow-ppa-splash-frames \
        --run "$O/pp:PP\$_0\$" --run "$O/ppa8:PP\$_8\$" --frame 47 --frame 344
    echo "table: $O/summary.md (tab:flow-ppa-splash); figures: latex/figures/flow-ppa-splash-{energy,frames}.pdf"
    ;;
video)
    need
    mkdir -p $P/videos
    run "$O/video.log" "$PY" $P/render_cells.py --layout big --size 1920x1080 --box -0.5 -0.5 1.0 1.0 --free-surface \
        --frame-dt 0.02 --t0 0.02 --gap-ref 0.04 --jobs 7 --sheet 0 79 159 239 319 399 \
        --title "Power Particles" --title "splash with a free surface, 3687 particles" --dt-text "CFL factor 0.25" \
        --note "playback 2.1x slower" --run "$O/pp:PP0" --run "$O/ppa8:PP8" \
        --window "surface:-0.3=free surface" --window "bulk=bulk" --window-colors "#e8590c,#862e9c" \
        --out $P/videos/pp0-vs-pp8-splash-closeup.mp4
    ;;
*) sed -n '2,13p' "$0"; exit 2 ;;
esac
