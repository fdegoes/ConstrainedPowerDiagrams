#!/bin/bash
# Build everything the paper's results need, and the Python environment of the benchmarks.
#
#   reproduce/setup.sh [--detblas SUITESPARSE_5.4_SRC EIGEN_3.4_SRC] [--foam]
#
#   --detblas  first build CHOLMOD against a deterministic BLAS (external/detblas/build.sh) and
#              configure with it: needed for bitwise-reproducible runPP2D runs (the splash, whose
#              chaotic flow amplifies the run-to-run round-off of Accelerate/MKL); the
#              factorization is about 25% slower. Without it, config.sh's SuiteSparse is used.
#   --foam     also fetch the foam data (VoronoiCellSim, the commit of the paper's fit).
#
# Environment: as config.sh (SUITESPARSE_PATH, EIGEN3_PATH, PP_SPARSE_SOLVER, BUILD_DIR, CMAKE),
# and PYTHON / BOOST_INCLUDE / UNPINNED for benchmarks/setup_bourne.sh.
source "$(dirname "$0")/common.sh"

DETBLAS=() FOAM=0
while [ $# -gt 0 ]; do
    case $1 in
        --detblas) DETBLAS=("$2" "$3"); shift 3 ;;
        --foam) FOAM=1; shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
done

git submodule update --init --recursive

if [ ${#DETBLAS[@]} -gt 0 ]; then
    bash external/detblas/build.sh "${DETBLAS[0]}" "${DETBLAS[1]}"
    export SUITESPARSE_PATH="$ROOT/external/detblas/install"
fi
PP_BUILD_HOUDINI=OFF sh config.sh
TARGETS="benchBourne makeSynthetic solveCells introFigure runPP2D"
cmake --build build -j8 --target $TARGETS
# The tests of the solvers.
cmake --build build -j8
for t in build/test*; do [ -x "$t" ] && "$t" > /dev/null && echo "ok $t"; done

if [ "$(uname -s)" = Darwin ]; then
    otool -L build/runPP2D | grep -E -i 'cholmod|accelerate' || true
else
    ldd build/runPP2D | grep -E 'cholmod|not found' || true
fi

bash benchmarks/setup_bourne.sh

if [ $FOAM = 1 ] && [ ! -d external/VoronoiCellSim ]; then
    git clone https://github.com/lnumerow-ethz/VoronoiCellSim external/VoronoiCellSim
    git -C external/VoronoiCellSim checkout 4e54890
fi
echo "setup done; PY=$PY"
