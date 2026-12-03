#!/bin/bash
# CHOLMOD (SuiteSparse 5.4) linked against a deterministic, single-threaded BLAS: Eigen's BLAS and an
# Eigen dpotrf (blas/ppblas_lapack.cpp), instead of Accelerate (macOS), MKL or OpenBLAS, whose results
# vary from run to run. With it, runPP2D runs are bitwise reproducible with CHOLMOD's supernodal
# factorization (tested on the splash: identical frames and energy.csv; the factorization is about 25%
# slower than with Accelerate). Then configure the project with
#   cmake -S . -B build -DSUITESPARSE_DIR=$PWD/external/detblas/install
#
# Usage: external/detblas/build.sh SUITESPARSE_SRC EIGEN_DIR
#   SUITESPARSE_SRC  a SuiteSparse 5.4 source tree (SuiteSparse_config, AMD, CAMD, COLAMD, CCOLAMD, CHOLMOD)
#   EIGEN_DIR        an Eigen 3.4 source tree (with blas/)
set -e
SRC=${1:?SuiteSparse 5.4 source tree}
EIGEN=${2:?Eigen 3.4 source tree}
D=$(cd "$(dirname "$0")" && pwd)
CXX=${CXX:-c++}
mkdir -p "$D/SuiteSparse" "$D/install/lib" "$D/install/include" "$D/blas"
for p in SuiteSparse_config AMD CAMD COLAMD CCOLAMD CHOLMOD; do
    rm -rf "$D/SuiteSparse/$p"
    cp -R "$SRC/$p" "$D/SuiteSparse/"
done
cd "$D/blas"
for f in double complex_double xerbla; do
    $CXX -std=c++14 -O3 -DNDEBUG -fPIC -I"$EIGEN" -I"$EIGEN/blas" -c "$EIGEN/blas/$f.cpp" -o $f.o
done
$CXX -std=c++14 -O3 -DNDEBUG -fPIC -I"$EIGEN" -c ppblas_lapack.cpp -o ppblas_lapack.o
ar rcs "$D/install/lib/libppblas.a" double.o complex_double.o xerbla.o ppblas_lapack.o
CXXLIB=-lstdc++
[ "$(uname)" = Darwin ] && CXXLIB=-lc++
# Without METIS (CHOLMOD's nested dissection), as the CHOLMOD used before; the BLAS and LAPACK given on the
# command line override SuiteSparse_config.mk (-framework Accelerate on macOS).
for p in SuiteSparse_config AMD CAMD COLAMD CCOLAMD CHOLMOD; do
    make -C "$D/SuiteSparse/$p" -j8 library install INSTALL="$D/install" \
        BLAS="-L$D/install/lib -lppblas $CXXLIB" LAPACK="" CHOLMOD_CONFIG="-DNPARTITION" > "$D/build-$p.log" 2>&1
    echo "$p done"
done
