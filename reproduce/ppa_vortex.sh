#!/bin/bash
# Sec. 5.3 (latex/flow.tex), Power Particles with the softened diagram (PPa) on the four-vortex flow up to
# t = 20: Table tab:flow-ppa-long and Figs. flow-ppa-long-gaps, flow-ppa-long-energy, flow-ppa-long-alpha.
#
#   reproduce/ppa_vortex.sh figures   the table and the gap/energy figures from the archive
#                                     experiments/pp2d/data/ppa-long-runs-energy.tgz (seconds)
#   reproduce/ppa_vortex.sh quick     the same runs up to t = 0.2 (a few minutes)
#   reproduce/ppa_vortex.sh run       the runs (single-threaded runPP2D, n = 5000, 2000 or 1000 steps;
#                                     ~6 min (alpha = 0) to ~15 min (alpha = 8) per run at dt = 0.01,
#                                     about 3 h for all with JOBS=3)
#
# The runs, per layout (uniform, band, radial), with the diagram of F (alpha = 0) and of G_alpha:
#   dt = 0.01: alpha = 8 (and 1, 2, 4, 16, 32 on the uniform layout), frames every 0.05;
#   dt = 0.02: alpha = 4 (and 0.5, 1, 2, 8 on the uniform layout), frames every 0.1;
# volume tolerance 1e-4, Lloyd tolerance 1e-6, sigma = 1 (experiments/pp2d/run_pp_diagram.py). The
# paper's runs (2026-12-02, Linux VM; names video5-*, ppa-video-uniform-*, vid02-*, fig02-uniform-*
# in the archive) were launched by hand with the same runPP2D flags (their run.txt). Their times
# depend on the load: the dt = 0.02 runs ran on a more loaded machine (see the table caption).
# Fig. flow-ppa-long-alpha needs the frames at t = 20, which the archive does not have: it comes from
# the runs of "run" (experiments/pp2d/plot_alpha_frames.py; see the end of this script).
source "$(dirname "$0")/common.sh"
P=experiments/pp2d

case ${1:-figures} in
figures)
    need
    A=/tmp/ppa-long-runs
    mkdir -p $A && tar xzf $P/data/ppa-long-runs-energy.tgz -C $A
    run /tmp/ppa-long-table.log "$PY" $P/table_long_runs.py --root $A
    run /tmp/ppa-long-figures.log "$PY" $P/plot_long_column.py --out latex/figures/flow-ppa-long --alpha 8 \
        --run uniform:$A/video5-uniform-a0:$A/video5-uniform-a8 --run band:$A/video5-band2-a0:$A/video5-band2-a8 \
        --run radial:$A/video5-radial-a0:$A/video5-radial-a8
    echo "table rows: /tmp/ppa-long-table.log; figures: latex/figures/flow-ppa-long-{gaps,energy}.pdf"
    ;;
quick|run)
    need runPP2D
    T=20 SMOOTH=50; [ $1 = quick ] && T=0.2 SMOOTH=5
    O=${OUT:-$P/runs/ppa-long-$DATE}
    environment "$O"
    for flow in uniform band radial; do
        a01=(8); a02=(4)
        [ $flow = uniform ] && a01=(1 2 4 8 16 32) && a02=(0.5 1 2 4 8)
        run "$O/$flow-dt0.01.log" "$PY" $P/run_pp_diagram.py --method pp --flow $flow --tol 1e-4 --dt 0.01 \
            --alpha "${a01[@]}" --t-end $T --frame-every 0.05 --cleanup --no-plot --jobs "${JOBS:-3}" --out "$O/$flow"
        run "$O/$flow-dt0.02.log" "$PY" $P/run_pp_diagram.py --method pp --flow $flow --tol 1e-4 --dt 0.02 \
            --alpha "${a02[@]}" --t-end $T --frame-every 0.1 --cleanup --no-plot --jobs "${JOBS:-3}" --out "$O/$flow"
    done
    # The table and the figures from these runs (run_pp_diagram.py names them <flow>/dt<dt>/{F,Ga-alpha<a>}).
    rows=()
    for flow in uniform band radial; do
        rows+=(--run 0.01:0:$flow:$O/$flow/dt0.01/F --run 0.01:8:$flow:$O/$flow/dt0.01/Ga-alpha8
               --run 0.02:0:$flow:$O/$flow/dt0.02/F --run 0.02:4:$flow:$O/$flow/dt0.02/Ga-alpha4)
    done
    run "$O/table.log" "$PY" $P/table_long_runs.py --t-max $T "${rows[@]}"
    run "$O/figures.log" "$PY" $P/plot_long_column.py --out "$O/flow-ppa-long" --alpha 8 --t-max $T --smooth $SMOOTH \
        --run uniform:$O/uniform/dt0.01/F:$O/uniform/dt0.01/Ga-alpha8 --run band:$O/band/dt0.01/F:$O/band/dt0.01/Ga-alpha8 \
        --run radial:$O/radial/dt0.01/F:$O/radial/dt0.01/Ga-alpha8
    echo "Fig. flow-ppa-long-alpha: $PY $P/plot_alpha_frames.py --t $T --out latex/figures/flow-ppa-long-alpha.pdf \\"
    echo "    --row 'uniform, dt = 0.01' --run $O/uniform/dt0.01/F:PP_0 --run $O/uniform/dt0.01/Ga-alpha1:PP_1 ... (see its --help)"
    ;;
*) sed -n '2,23p' "$0"; exit 2 ;;
esac
