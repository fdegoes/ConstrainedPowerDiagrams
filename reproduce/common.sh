# Sourced by the scripts of reproduce/: the project root, the Python of the benchmarks, and helpers.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
: "${PY:=$ROOT/external/bourne/.venv/bin/python}"
export MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/mplcfg}
DATE=$(date +%Y-%m-%d)

# need <binary>...: stop unless build/<binary> exists (see reproduce/setup.sh).
need() {
    for b in "$@"; do
        [ -x "build/$b" ] || { echo "build/$b is missing: run reproduce/setup.sh first" >&2; exit 1; }
    done
    [ -x "$PY" ] || { echo "$PY is missing: run reproduce/setup.sh first" >&2; exit 1; }
}

# environment <dir>: write <dir>/environment.txt (commit, machine, build, load), as the paper's runs do.
environment() {
    mkdir -p "$1"
    {
        git log -1 --format='commit %H %cd'
        git status --short | sed 's/^/  /'
        uname -a
        if command -v lscpu >/dev/null; then lscpu | grep -E 'Model name|^CPU\(s\)'; else sysctl -n machdep.cpu.brand_string hw.ncpu 2>/dev/null; fi
        # The paper's runs fix no thread count: record any variable that would.
        env | grep -E '^(OMP_|MKL_|OPENBLAS_|GOTO_|BLIS_|VECLIB_|NUMEXPR_)' || echo "thread variables: none"
        if [ "$(uname -s)" = Darwin ]; then otool -L build/benchBourne | grep -E -i 'cholmod|blas|accelerate' || true
        else ldd build/benchBourne | grep -E 'cholmod|blas|lapack|mkl|gomp|iomp' || true; fi
        grep -E '^(CMAKE_BUILD_TYPE|PP_SPARSE_SOLVER|SUITESPARSE_DIR|CMAKE_CXX_COMPILER):' build/CMakeCache.txt || true
        "$PY" -c 'import numpy, scipy; print("numpy", numpy.__version__, "scipy", scipy.__version__)'
        uptime
    } > "$1/environment.txt"
}

# run <log> <command...>: run a command, echoing it and teeing its output to <log>.
run() {
    local log=$1; shift
    mkdir -p "$(dirname "$log")"
    echo "+ $*" | tee "$log"
    "$@" 2>&1 | tee -a "$log"
}
