#!/bin/bash
# Sec. 6.1, synthetic realizable benchmark: our H and Bourne et al.'s methods on the uniform, Voronoi
# and OVT families (benchmarks/synthetic, benchmarks/ovt), 2D and 3D.
#
#   reproduce/synthetic.sh figures        figures and numbers from the runs archived in git (minutes)
#   reproduce/synthetic.sh quick          smoke test of every step on small n (a few minutes)
#   reproduce/synthetic.sh ours2d         our H, 600 2D cases          (Linux: ~5 min of solves; ~30 min wall)
#   reproduce/synthetic.sh theirs2d       FW, subgradient, SLSQP (n <= 500), seed 1, 60 s caps (~2.5-5 h)
#   reproduce/synthetic.sh ours3d         our H, 600 3D cases          (~50 min)
#   reproduce/synthetic.sh lognormal3d    our H, 48 3D lognormal cases (~10 min)
#   reproduce/synthetic.sh ovt2d          OVT cases + our H, 300 2D cases (~1 h)
#   reproduce/synthetic.sh theirs-ovt     their methods on the 2D OVT cases, seed 1 (~2-4 h)
#   reproduce/synthetic.sh ovt3d          OVT cases + our H, 300 3D cases (~2 h)
#
# Each run writes benchmarks/synthetic/<name>-<date>/ (OUT=... overrides it) with environment.txt and
# the logs; the cases are generated there first (deterministic, seeded), outside the timed run. The
# timings are the point of the runs: use an idle machine. The paper's runs are on the Linux VM
# (results.tex, "Implementation"): 2D ours 2026-11-20 (benchmarks/overnight/2026-11-20), theirs
# 2026-11-24 (results/theirs.csv), 3D 2026-11-24 and 2026-11-25 (results3d*-linux-*), OVT
# benchmarks/LINUX_OVT_PROMPT.md.
source "$(dirname "$0")/common.sh"
S=benchmarks/synthetic
step=${1:-figures}

generate() {  # generate <out> <dim> <volumes...>: the cases of every n, noise and seed
    local out=$1 dim=$2; shift 2
    "$PY" -c "
import sys; sys.path.insert(0, '$S')
import generate as G, run_synthetic as RS
for n in RS.NS:
    for noise in G.NOISE:
        for vol in sys.argv[1:]:
            for seed in (1, 2, 3, 4, 5):
                G.make_case('$out', n, noise, vol, seed, dim=$dim)
    print('n =', n, 'done', flush=True)
" "$@" > "$out/generate.log" 2>&1
}

timed() {  # timed <out> <command...>: the load before and after a timed run
    local out=$1; shift
    uptime > "$out/load-start.txt"
    run "$out/run.log" "$@"
    uptime > "$out/load-end.txt"
}

case $step in
figures)
    need
    # Fig. scaling (2D): the 2026-11-20 log, plus the OVT run when it exists.
    OVT=$(ls -d $S/results-ovt-linux-*/ours.csv 2>/dev/null | tail -1 || true)
    run /tmp/synthetic-figures.log "$PY" $S/plot_scaling.py --log benchmarks/overnight/2026-11-20/log-synthetic.csv $OVT \
        --md /tmp/synthetic-2d.md
    OVT3=$(ls -d $S/results3d-ovt-linux-*/ours.csv 2>/dev/null | tail -1 || true)
    run /tmp/synthetic-figures3d.log "$PY" $S/plot_scaling.py --log $S/results3d-linux-2026-11-24/ours.csv $OVT3 \
        --name scaling3d.pdf --md /tmp/synthetic-3d.md
    need makeSynthetic solveCells
    run /tmp/synthetic-gallery.log "$PY" $S/gallery.py ${OVT:+--volumes uniform voronoi ovt}
    echo "numbers for the text: /tmp/synthetic-2d.md, /tmp/synthetic-3d.md; their methods: $S/results/theirs.csv"
    ;;
quick)
    need benchBourne makeSynthetic solveCells
    Q=${OUT:-/tmp/synthetic-quick}
    run $Q/ours.log "$PY" $S/run_synthetic.py --n 10 30 100 --seeds 1 --volumes uniform voronoi ovt --out $Q
    run $Q/ours3d.log "$PY" $S/run_synthetic.py --dim 3 --n 10 30 --seeds 1 --volumes uniform voronoi ovt --out $Q/3d
    run $Q/theirs.log "$PY" $S/run_theirs.py --n 10 30 --noise 1 --seeds 1 --volumes uniform ovt \
        --method fw subgrad slsqp --max-seconds 10 --out $Q --ours $Q/ours.csv
    ;;
ours2d|ours3d|ovt2d|ovt3d|lognormal3d)
    need benchBourne makeSynthetic solveCells
    dim=2; vols="uniform voronoi"; extra=()
    case $step in
        ours3d) dim=3 ;;
        ovt2d) vols=ovt ;;
        ovt3d) dim=3; vols=ovt ;;
        lognormal3d) dim=3; vols="lognormal50 lognormal100"
                     extra=(--n 10 30 89 264 785 2336 6952 10000 --noise 1 --seeds 1 2 3) ;;
    esac
    O=${OUT:-$S/results-$step-$DATE}
    environment "$O"
    [ $step = lognormal3d ] || generate "$O" $dim $vols
    timed "$O" "$PY" $S/run_synthetic.py --dim $dim --volumes $vols --force --out "$O" ${extra[@]+"${extra[@]}"}
    "$PY" $S/plot_scaling.py --log "$O/ours.csv" --out "$O" --name scaling.pdf --md "$O/ours-summary.md" > /dev/null
    echo "results: $O/ours.csv, summary $O/ours-summary.md"
    ;;
theirs2d|theirs-ovt)
    need benchBourne makeSynthetic solveCells
    vols="uniform voronoi"; [ $step = theirs-ovt ] && vols=ovt
    O=${OUT:?set OUT to the directory of the matching ours run (its cases and ours.csv set the time caps)}
    environment "$O"
    cmd=("$PY" $S/run_theirs.py --volumes $vols --seeds 1 --method fw subgrad slsqp --out "$O" --ours "$O/ours.csv")
    echo "${cmd[*]}" > "$O/theirs-command.txt"
    uptime > "$O/theirs-load-start.txt"
    run "$O/theirs.log" "${cmd[@]}"
    uptime > "$O/theirs-load-end.txt"
    ;;
*) sed -n '2,24p' "$0"; exit 2 ;;
esac
