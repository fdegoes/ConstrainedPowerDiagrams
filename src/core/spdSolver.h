#ifndef PP_CORE_SPDSOLVER_H
#define PP_CORE_SPDSOLVER_H

#include "core/sparseCholesky.h"

#include <Eigen/Core>
#include <Eigen/SparseCore>

#include <memory>

namespace PP
{

// Solver of symmetric positive definite systems with the interface of
// SparseCholesky (one symbolic analysis per pattern, numeric factorizations,
// solves; only the lower triangle is read), by one of:
//  - Cholesky: SparseCholesky (exact solves);
//  - Pcg: conjugate gradients preconditioned by an incomplete Cholesky
//    factorization (Eigen's IncompleteCholesky, which shifts the diagonal on
//    breakdown), as the 2015 Power Particles code. factorize() builds the
//    preconditioner and solve() iterates from 0 until the relative residual
//    |A x - b| / |b| is at most the tolerance, or the iteration cap. At the
//    cap, a residual of at most 0.5 is accepted (an inexact Newton step,
//    still an ascent direction of the quadratic model); a larger one sets
//    info() to NoConvergence. Single-threaded, hence deterministic.
//  - Pardiso: MKL PARDISO's sparse Cholesky (exact solves), with the threads
//    of SetMaxThreads() (all cores if 0), reproducible at a fixed thread
//    count (its CNR mode). Only in builds with MKL (IsAvailable()); otherwise
//    analyzePattern() sets info() to InvalidInput.
class SpdSolver
{
public:
    using SparseMatrix = Eigen::SparseMatrix<double>;
    using Vector = Eigen::VectorXd;

    enum class Kind
    {
        Cholesky,
        Pcg,
        Pardiso,
    };

    // Whether this build has the method (Pardiso needs MKL).
    static bool IsAvailable(Kind kind);

    explicit SpdSolver(int blockSize = 1);
    ~SpdSolver();

    SpdSolver(const SpdSolver&) = delete;
    SpdSolver& operator=(const SpdSolver&) = delete;

    // The method of the next analyzePattern(), with the tolerance and the
    // iteration cap of Pcg.
    void SetKind(Kind kind, double tolerance = 1e-3, int maxIterations = 1000);
    Kind GetKind() const { return _kind; }
    void SetBlockSize(int blockSize);

    void analyzePattern(const SparseMatrix& A);
    void factorize(const SparseMatrix& A);
    void compute(const SparseMatrix& A)
    {
        analyzePattern(A);
        factorize(A);
    }

    // Success after a successful factorize() (and solve() with Pcg),
    // NumericalIssue when the factorization fails, NoConvergence when a Pcg
    // solve stops with a relative residual above 0.5.
    Eigen::ComputationInfo info() const { return _info; }

    // A^-1 b (exact with Cholesky and Pardiso; to the tolerance with Pcg).
    Vector solve(const Vector& b) const;

    // Pcg: the conjugate-gradient iterations of the solves since the last
    // ResetIterations() (0 with Cholesky and Pardiso).
    int GetIterations() const { return _iterations; }
    void ResetIterations() { _iterations = 0; }

private:
    struct Pcg;
    struct Pardiso;
    Kind                           _kind = Kind::Cholesky;
    double                         _tolerance = 1e-3;
    int                            _maxIterations = 1000;
    int                            _blockSize = 1;
    std::unique_ptr<SparseCholesky> _cholesky;
    std::unique_ptr<Pcg>           _pcg;
    std::unique_ptr<Pardiso>       _pardiso;
    mutable Eigen::ComputationInfo _info = Eigen::InvalidInput;
    mutable int                    _iterations = 0;
};

// Solves A X = B column by column (lower triangle of A read) with sparse
// Cholesky, or with conjugate gradients to the relative residual 1e-10 (kind
// Pcg; Cholesky for all the columns if one does not get there), or with MKL
// PARDISO (kind Pardiso; Cholesky if it fails); false if A is not positive
// definite.
bool SolveSpd(const Eigen::SparseMatrix<double>& A, const Eigen::MatrixXd& B, Eigen::MatrixXd& X,
              SpdSolver::Kind kind = SpdSolver::Kind::Cholesky);

} // namespace PP

#endif // PP_CORE_SPDSOLVER_H
