#include "core/spdSolver.h"

#include "core/cellClip.h"

#include <Eigen/IterativeLinearSolvers>
#include <Eigen/OrderingMethods>

#if PP_USE_MKL_PARDISO
#include <mkl_pardiso.h>
#include <mkl_service.h>
#endif

#include <algorithm>
#include <thread>
#include <vector>

namespace PP
{

struct SpdSolver::Pcg
{
    using Preconditioner = Eigen::IncompleteCholesky<double, Eigen::Lower, Eigen::AMDOrdering<int>>;
    Eigen::ConjugateGradient<SparseMatrix, Eigen::Lower, Preconditioner> _cg;
};

#if PP_USE_MKL_PARDISO

// The lower triangle of A (A may store both) as the upper-triangle CSR arrays
// PARDISO reads (the transpose of Eigen's CSC), zero-based, with the
// positions of the entries in A's values for the numeric phases.
struct SpdSolver::Pardiso
{
    void*                _pt[64] = {};
    MKL_INT              _iparm[64] = {};
    MKL_INT              _n = 0;
    std::vector<MKL_INT> _rowStarts, _columns;
    std::vector<size_t>  _positions;
    std::vector<double>  _values;
    bool                 _analyzed = false;

    ~Pardiso() { _Release(); }

    // A, or its compressed copy in copy (the analysis and the factorizations index the same layout).
    static const SparseMatrix& _Compressed(const SparseMatrix& A, SparseMatrix& copy)
    {
        if (A.isCompressed()) {
            return A;
        }
        copy = A;
        copy.makeCompressed();
        return copy;
    }

    bool _Call(MKL_INT phase, double* b = nullptr, double* x = nullptr)
    {
        const MKL_INT maxfct = 1, mnum = 1, mtype = 2, nrhs = 1, msglvl = 0;
        MKL_INT perm = 0, error = 0;
        pardiso(_pt, &maxfct, &mnum, &mtype, &phase, &_n, _values.data(), _rowStarts.data(), _columns.data(), &perm,
                &nrhs, _iparm, &msglvl, b, x, &error);
        return error == 0;
    }

    void _Release()
    {
        if (_analyzed) {
            _Call(-1);
            _analyzed = false;
        }
    }

    bool Analyze(const SparseMatrix& A)
    {
        _Release();
        SparseMatrix copy;
        const SparseMatrix& C = _Compressed(A, copy);
        _n = MKL_INT(C.rows());
        _rowStarts.assign(1, 0);
        _columns.clear();
        _positions.clear();
        for (Eigen::Index k = 0; k < C.outerSize(); ++k) {
            for (Eigen::Index p = C.outerIndexPtr()[k]; p < C.outerIndexPtr()[k + 1]; ++p) {
                if (C.innerIndexPtr()[p] >= k) {
                    _columns.push_back(MKL_INT(C.innerIndexPtr()[p]));
                    _positions.push_back(size_t(p));
                }
            }
            _rowStarts.push_back(MKL_INT(_columns.size()));
        }
        _values.assign(_columns.size(), 0.0);
        const int setting = MaxThreadsSetting();
        const int threads = setting > 0 ? setting : int(std::max(1u, std::thread::hardware_concurrency()));
        mkl_domain_set_num_threads(threads, MKL_DOMAIN_PARDISO);
        std::fill(std::begin(_iparm), std::end(_iparm), MKL_INT(0));
        _iparm[0] = 1;         // the settings below, the others at their defaults (0)
        _iparm[1] = 2;         // nested-dissection ordering (METIS)
        _iparm[33] = threads;  // conditional numerical reproducibility at this thread count
        _iparm[34] = 1;        // zero-based indices
        _analyzed = true;
        return _Call(11);
    }

    bool Factorize(const SparseMatrix& A)
    {
        SparseMatrix copy;
        const SparseMatrix& C = _Compressed(A, copy);
        if (C.rows() != _n or size_t(C.nonZeros()) < _positions.size()) {
            return false;
        }
        for (size_t k = 0; k < _positions.size(); ++k) {
            _values[k] = C.valuePtr()[_positions[k]];
        }
        return _Call(22);
    }

    bool Solve(const Vector& b, Vector& x)
    {
        if (not _analyzed) {
            return false;
        }
        Vector rhs = b;
        x.resize(b.size());
        return _Call(33, rhs.data(), x.data());
    }
};

#else

struct SpdSolver::Pardiso
{ };

#endif

bool
SpdSolver::IsAvailable(Kind kind)
{
#if PP_USE_MKL_PARDISO
    (void)kind;
    return true;
#else
    return kind != Kind::Pardiso;
#endif
}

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
    if (_kind == Kind::Pardiso) {
#if PP_USE_MKL_PARDISO
        if (not _pardiso) {
            _pardiso = std::make_unique<Pardiso>();
        }
        _info = _pardiso->Analyze(A) ? Eigen::Success : Eigen::InvalidInput;
#else
        _info = Eigen::InvalidInput;
#endif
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
    if (_kind == Kind::Pardiso) {
#if PP_USE_MKL_PARDISO
        _info = _pardiso and _pardiso->Factorize(A) ? Eigen::Success : Eigen::NumericalIssue;
#else
        _info = Eigen::InvalidInput;
#endif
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
    if (_kind == Kind::Pardiso) {
        Vector x = Vector::Zero(b.size());
#if PP_USE_MKL_PARDISO
        _info = _pardiso and _pardiso->Solve(b, x) ? Eigen::Success : Eigen::NumericalIssue;
#else
        _info = Eigen::InvalidInput;
#endif
        return x;
    }
    Vector x = _pcg->_cg.solve(b);
    _iterations += int(_pcg->_cg.iterations());
    _info = _pcg->_cg.info() == Eigen::Success or _pcg->_cg.error() <= 0.5 ? Eigen::Success : Eigen::NoConvergence;
    return x;
}

bool
SolveSpd(const Eigen::SparseMatrix<double>& A, const Eigen::MatrixXd& B, Eigen::MatrixXd& X, SpdSolver::Kind kind)
{
    X.resize(B.rows(), B.cols());
    if (kind == SpdSolver::Kind::Pcg) {
        SpdSolver pcg;
        pcg.SetKind(SpdSolver::Kind::Pcg, 1e-10, 10000);
        pcg.compute(A);
        bool ok = pcg.info() == Eigen::Success;
        for (Eigen::Index c = 0; ok and c < B.cols(); ++c) {
            const SpdSolver::Vector b = B.col(c);
            const SpdSolver::Vector x = pcg.solve(b);
            const double r = (A.selfadjointView<Eigen::Lower>() * x - b).norm();
            ok = pcg.info() == Eigen::Success and x.allFinite() and r <= 1e-10 * b.norm();
            X.col(c) = x;
        }
        if (ok) {
            return true;
        }
    }
    if (kind == SpdSolver::Kind::Pardiso) {
        SpdSolver pardiso;
        pardiso.SetKind(SpdSolver::Kind::Pardiso);
        pardiso.compute(A);
        bool ok = pardiso.info() == Eigen::Success;
        for (Eigen::Index c = 0; ok and c < B.cols(); ++c) {
            X.col(c) = pardiso.solve(B.col(c));
            ok = pardiso.info() == Eigen::Success and X.col(c).allFinite();
        }
        if (ok) {
            return true;
        }
    }
    SparseCholesky llt;
    llt.compute(A);
    if (llt.info() != Eigen::Success) {
        return false;
    }
    for (Eigen::Index c = 0; c < B.cols(); ++c) {
        X.col(c) = llt.solve(B.col(c));
    }
    return X.allFinite();
}

} // namespace PP
