#include "core/spdSolver.h"

#include <Eigen/IterativeLinearSolvers>
#include <Eigen/OrderingMethods>

namespace PP
{

struct SpdSolver::Pcg
{
    using Preconditioner = Eigen::IncompleteCholesky<double, Eigen::Lower, Eigen::AMDOrdering<int>>;
    Eigen::ConjugateGradient<SparseMatrix, Eigen::Lower, Preconditioner> _cg;
};

SpdSolver::SpdSolver(int blockSize) : _blockSize(blockSize)
{ }

SpdSolver::~SpdSolver() = default;

void
SpdSolver::SetKind(Kind kind, double tolerance, int maxIterations)
{
    _kind = kind;
    _tolerance = tolerance;
    _maxIterations = maxIterations;
}

void
SpdSolver::SetBlockSize(int blockSize)
{
    _blockSize = blockSize;
    if (_cholesky) {
        _cholesky->SetBlockSize(blockSize);
    }
}

void
SpdSolver::analyzePattern(const SparseMatrix& A)
{
    if (_kind == Kind::Cholesky) {
        if (not _cholesky) {
            _cholesky = std::make_unique<SparseCholesky>(_blockSize);
        }
        _cholesky->SetBlockSize(_blockSize);
        _cholesky->analyzePattern(A);
        _info = _cholesky->info();
        return;
    }
    if (not _pcg) {
        _pcg = std::make_unique<Pcg>();
    }
    _pcg->_cg.setTolerance(_tolerance);
    _pcg->_cg.setMaxIterations(_maxIterations);
    _pcg->_cg.analyzePattern(A);
    _info = Eigen::Success;
}

void
SpdSolver::factorize(const SparseMatrix& A)
{
    if (_kind == Kind::Cholesky) {
        _cholesky->factorize(A);
        _info = _cholesky->info();
        return;
    }
    _pcg->_cg.factorize(A);
    _info = _pcg->_cg.preconditioner().info();
}

SpdSolver::Vector
SpdSolver::solve(const Vector& b) const
{
    if (_kind == Kind::Cholesky) {
        return _cholesky->solve(b);
    }
    Vector x = _pcg->_cg.solve(b);
    _iterations += int(_pcg->_cg.iterations());
    _info = _pcg->_cg.info() == Eigen::Success or _pcg->_cg.error() <= 0.5 ? Eigen::Success : Eigen::NoConvergence;
    return x;
}

} // namespace PP
