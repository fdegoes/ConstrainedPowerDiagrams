// The LAPACK routines that CHOLMOD's supernodal factorization calls, on Eigen (with Eigen's BLAS in
// double.cpp and complex_double.cpp): a deterministic, single-threaded replacement for Accelerate,
// whose results vary from run to run. Only the real factorization is used; zpotrf aborts.
#include <Eigen/Cholesky>
#include <Eigen/Core>

#include <cstdio>
#include <cstdlib>

extern "C" void
dpotrf_(const char* uplo, const int* n, double* a, const int* lda, int* info)
{
    using Map = Eigen::Map<Eigen::MatrixXd, 0, Eigen::OuterStride<>>;
    Map A(a, *n, *n, Eigen::OuterStride<>(*lda));
    // Eigen's blocked in-place Cholesky: -1 on success, else the 0-based column that failed.
    const Eigen::Index r = (*uplo == 'L' or *uplo == 'l')
                               ? Eigen::internal::llt_inplace<double, Eigen::Lower>::blocked(A)
                               : Eigen::internal::llt_inplace<double, Eigen::Upper>::blocked(A);
    *info = r < 0 ? 0 : int(r + 1);
}

extern "C" void
zpotrf_(const char*, const int*, void*, const int*, int*)
{
    std::fprintf(stderr, "ppblas: zpotrf is not implemented\n");
    std::abort();
}
