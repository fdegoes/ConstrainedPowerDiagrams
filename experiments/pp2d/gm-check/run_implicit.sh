#!/bin/bash
# One run of the implicit-GMa study (notes/implicit-gma-proposals.md): four-vortex, uniform layout, n = 5000,
# t = 20, frames every 0.2, volume tolerance 1e-8, no substeps, one thread, build-det (detblas).
#   run_implicit.sh NAME DT METHOD [ALPHA]   METHOD: pp0 | pp8 | gm0 | be | bdf2 (eps = h / U0)
cd "$(dirname "$0")/../../.."
name=$1; dt=$2; method=$3; alpha=${4:-0}
O=experiments/pp2d/gm-check/runs/implicit/$name; rm -rf $O; mkdir -p $O
printf "dt: %s\ncap_tol: 1e-6\ncap_max_iters: 5\ncfl: 1e9\n" $dt > $O/param.txt
steps=$(python3 -c "print(round(20/$dt))"); every=$(python3 -c "print(round(0.2/$dt))")
k=$(python3 -c "h=1/5000**0.5; U=0.09995799990448112; print(repr(1/(h/U)**2))")
case $method in
  pp0) integ="--integrator powerparticles --sigma 1 --fdiagram" ;;
  pp8) integ="--integrator powerparticles --sigma 1 --fdiagram --gadiagram --alpha 8" ;;
  gm0) integ="--integrator gm --stiffness $k" ;;
  be|bdf2) integ="--integrator gm --stiffness $k --gadiagram --alpha $alpha --scheme $method" ;;
esac
build-det/runPP2D experiments/pp2d/yesweights/square.line experiments/pp2d/yesweights/uniform_5k_4vort_centroidal.pp \
  $O/param.txt $O --frames $steps --csv-every $every --volumetol 1e-8 --lloydtol 1e-6 --threads 1 $integ > $O.log 2>&1
echo "$name exit $? $(tail -1 $O.log | cut -c1-100)"
