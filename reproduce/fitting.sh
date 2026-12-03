#!/bin/bash
# Sec. 6.2, fitting power diagrams: the alpha ablation (fig:alpha-ablation), the EBSD map (fig:ebsd)
# and the foam (fig:foam). All three run build/introFigure (the softened solve, H_alpha).
#
#   reproduce/fitting.sh ablation     alpha-ablation-*.pdf and latex/figures/alpha-ablation.json (~1 min)
#   reproduce/fitting.sh ebsd         ebsd.pdf, and its iterations and gaps printed for the text (~1 min)
#   reproduce/fitting.sh ebsd-compare our H_alpha against Bourne et al.'s FW and SLSQP on EBSD and the
#                                     perturbed cases (benchmarks/bourne/run_comparison.py; ~40 min,
#                                     SLSQP capped at 1800 s; the paper's: Linux VM, 2026-11-20,
#                                     benchmarks/overnight/2026-11-20/bourne-approximate/summary.txt)
#   reproduce/fitting.sh foam         foam-photo.pdf and foam-fit.pdf (~1 min); needs the foam data:
#                                     reproduce/setup.sh --foam
#
# The ablation and foam timings in the paper are from the Mac (Apple M-series laptop). The EBSD data is
# in the Laguerre-fitting submodule.
source "$(dirname "$0")/common.sh"

case ${1:-} in
ablation)
    need introFigure
    run /tmp/fitting-ablation.log "$PY" benchmarks/figures/plot_alpha_ablation.py
    ;;
ebsd)
    need introFigure
    run /tmp/fitting-ebsd.log "$PY" benchmarks/figures/plot_ebsd.py
    run /tmp/fitting-ebsd-stall.log "$PY" benchmarks/figures/plot_convergence.py --ebsd
    ;;
ebsd-compare)
    need benchBourne
    D=${OUT:-benchmarks/bourne/results/comparison-$DATE}
    environment "$D"
    run "$D/run.log" "$PY" benchmarks/bourne/run_comparison.py --max-seconds 1800 --out "$D"
    ;;
foam)
    need introFigure
    [ -d external/VoronoiCellSim ] || { echo "no foam data: run reproduce/setup.sh --foam" >&2; exit 1; }
    run /tmp/fitting-foam.log "$PY" -I benchmarks/figures/plot_foam.py
    ;;
*) sed -n '2,18p' "$0"; exit 2 ;;
esac
