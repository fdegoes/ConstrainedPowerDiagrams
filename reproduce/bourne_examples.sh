#!/bin/bash
# Sec. 6.1, the realizable examples of Bourne et al.: Table tab:realizable and Fig. convergence
# (benchmarks/bourne/run_table1.py with their own stopping rules, benchmarks/figures/plot_convergence.py).
#
#   reproduce/bourne_examples.sh figures   table.tex and convergence.pdf from the archived run (seconds)
#   reproduce/bourne_examples.sh quick     smoke test (3 s caps, /tmp/table1-quick)
#   reproduce/bourne_examples.sh run       the full run (~35 min; their methods capped at 1800 s each)
#
# The paper's run: Linux VM, 2026-11-24, benchmarks/bourne/results/table1-own-2026-11-24
# (benchmarks/LINUX_TABLE1_OWN_PROMPT.md). OUT=... sets the directory of a new run.
source "$(dirname "$0")/common.sh"
ARCHIVE=benchmarks/bourne/results/table1-own-2026-11-24

case ${1:-figures} in
figures)
    need
    D=${OUT:-$ARCHIVE}
    run /tmp/bourne-report.log "$PY" benchmarks/bourne/run_table1.py --report --out "$D"
    run /tmp/bourne-convergence.log "$PY" benchmarks/figures/plot_convergence.py --from "$D" --png
    echo "table: $D/table.tex (results.tex, tab:realizable); figure: latex/figures/convergence.pdf"
    ;;
quick)
    need benchBourne
    run /tmp/table1-quick/run.log "$PY" benchmarks/bourne/run_table1.py --own-rules --quick
    ;;
run)
    need benchBourne
    D=${OUT:-benchmarks/bourne/results/table1-own-$DATE}
    environment "$D"
    uptime > "$D/load-start.txt"
    run "$D/run.log" "$PY" benchmarks/bourne/run_table1.py --own-rules --out "$D"
    uptime > "$D/load-end.txt"
    "$PY" benchmarks/bourne/run_table1.py --report --out "$D"
    echo "then: OUT=$D reproduce/bourne_examples.sh figures"
    ;;
*) sed -n '2,11p' "$0"; exit 2 ;;
esac
