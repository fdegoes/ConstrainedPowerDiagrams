// Standalone checks of the conjugate-gradient option of the linear solves
// (SpdSolver::Kind::Pcg, DualSolver::Parameters::_linearSolver): its solves of
// the negated Hessians of the free-surface duals in 2D and 3D against sparse
// Cholesky, and the volume and joint solves with it against those with
// Cholesky (same diagram to the solve tolerance).

#include "core/domain.h"
#include "core/dualSolver.h"
#include "core/jointDual.h"
#include "core/shiftedDiagram.h"
#include "core/spdSolver.h"
#include "testUtils.h"

#include <cmath>
#include <string>
#include <vector>

namespace
{

using PP::Domain;
using PP::JointDual;
using PP::SpdSolver;
using PPTest::Check;

// A drop in the lower-left part of the square (cube), as testFreeSurface.cpp.
struct _Drop
{
    std::vector<double> _sites, _targets, _volumes, _shifts, _weights;
};

_Drop
_MakeDrop(int dim, int n)
{
    _Drop d;
    d._sites = PPTest::RandomSites(n, dim, 0.1, 0.5, 21);
    d._targets = PPTest::RandomSites(n, dim, 0.12, 0.48, 22);
    d._volumes.assign(size_t(n), (dim == 2 ? 0.25 : 0.06) / n);
    d._shifts = PPTest::RandomValues(size_t(dim * n), -0.003, 0.003, 23);
    const std::vector<double> noise = PPTest::RandomValues(n, -0.1, 0.1, 24);
    for (int i = 0; i < n; ++i) {
        const double V = d._volumes[size_t(i)];
        const double R2 = dim == 2 ? V / M_PI : std::pow(3.0 * V / (4.0 * M_PI), 2.0 / 3.0);
        d._weights.push_back(R2 * (1.3 + noise[size_t(i)]));
    }
    return d;
}

void
_TestLinearSolves(Domain& D)
{
    D.SetFreeSurface(true);
    const int dim = D.GetDimension();
    const _Drop d = _MakeDrop(dim, dim == 2 ? 60 : 80);
    for (double alpha : {HUGE_VAL, 8.0}) {
        const JointDual H(D, d._sites, d._targets, d._volumes, alpha, JointDual::Unknowns::ShiftsAndWeights);
        const JointDual::Vector z = H.Pack(d._shifts, d._weights);
        PP::ShiftedDiagram diagram;
        std::string err;
        if (not H.Build(z, diagram, err)) {
            Check(false, "build: " + err);
            continue;
        }
        JointDual::Vector g;
        H.GetGradient(z, diagram, g);
        JointDual::SparseMatrix N;
        H.GetNegatedHessian(diagram, 1e-3, N);
        SpdSolver chol(H.GetStride()), pcg(H.GetStride());
        pcg.SetKind(SpdSolver::Kind::Pcg, 1e-10, 2000);
        chol.compute(N);
        pcg.compute(N);
        const JointDual::Vector x = chol.solve(g), y = pcg.solve(g);
        const double e = (x - y).norm() / x.norm();
        Check(chol.info() == Eigen::Success and pcg.info() == Eigen::Success and e < 1e-7,
              std::to_string(dim) + "D " + (std::isfinite(alpha) ? "H_alpha" : "H") +
                  ": PCG solve of N matches Cholesky (relative error " + PPTest::FormatValue(e) + ", " +
                  std::to_string(pcg.GetIterations()) + " CG iterations)");
    }
    D.SetFreeSurface(false);
}

double
_MaxRelativeDifference(const std::vector<double>& a, const std::vector<double>& b)
{
    double e = 0.0;
    for (size_t k = 0; k < a.size(); ++k) {
        e = std::max(e, std::fabs(a[k] - b[k]) / std::max(std::fabs(b[k]), 1e-300));
    }
    return e;
}

void
_TestSolves(Domain& D)
{
    D.SetFreeSurface(true);
    const int dim = D.GetDimension();
    const _Drop d = _MakeDrop(dim, dim == 2 ? 60 : 40);
    PP::DualSolver::Parameters chol, pcg;
    pcg._linearSolver = SpdSolver::Kind::Pcg;
    for (auto* p : {&chol, &pcg}) {
        p->_volumeTolerance = p->_shiftTolerance = 1e-10;
    }
    // Volume solve (F).
    std::vector<double> w1, w2;
    const PP::DualSolver::Result a = PP::VolumeSolver(chol).Solve(D, d._sites, d._volumes, w1);
    const PP::DualSolver::Result b = PP::VolumeSolver(pcg).Solve(D, d._sites, d._volumes, w2);
    Check(a.HasConverged() and b.HasConverged() and
              _MaxRelativeDifference(b._diagram.GetCells()._volumes, a._diagram.GetCells()._volumes) < 1e-9,
          std::to_string(dim) + "D volume solve: PCG converges in " + std::to_string(b._iterations) + " iterations (" +
              std::to_string(b._pcgIterations) + " CG), Cholesky in " + std::to_string(a._iterations));
    // Softened joint solve (G_alpha, alpha = 8), from the volume solution, with targets its centroids
    // moved by a small rigid translation (as the 3D drop of testFreeSurface.cpp).
    std::vector<double> targets = a._diagram.GetCells()._centroids;
    for (size_t k = 0; k < targets.size(); ++k) {
        targets[k] += (int(k) % dim == dim - 1 ? -0.01 : 0.003);
    }
    for (auto* p : {&chol, &pcg}) {
        p->_volumeTolerance = p->_shiftTolerance = 1e-8;
    }
    std::vector<double> u1, u2, v1 = w1, v2 = w1;
    const PP::DualSolver::Result c = PP::SoftenedSolver(chol).Solve(D, d._sites, targets, d._volumes, 8.0, u1, v1);
    const PP::DualSolver::Result e = PP::SoftenedSolver(pcg).Solve(D, d._sites, targets, d._volumes, 8.0, u2, v2);
    double gap = 0.0;
    if (c.HasConverged() and e.HasConverged()) {
        const std::vector<double>& c1 = c._diagram.GetCells()._centroids;
        const std::vector<double>& c2 = e._diagram.GetCells()._centroids;
        for (size_t k = 0; k < c1.size(); ++k) {
            gap = std::max(gap, std::fabs(c1[k] - c2[k]));
        }
    }
    Check(c.HasConverged() and e.HasConverged() and gap < 1e-6,
          std::to_string(dim) + "D softened solve (alpha 8): PCG converges in " + std::to_string(e._iterations) +
              " iterations (" + std::to_string(e._pcgIterations) + " CG), Cholesky in " + std::to_string(c._iterations) +
              " (centroid difference " + PPTest::FormatValue(gap) + ")");
    D.SetFreeSurface(false);
}

} // namespace

int
main()
{
    Domain square, cube;
    PPTest::MakeUnitSquare(square);
    PPTest::MakeUnitCube(cube);
    for (Domain* D : {&square, &cube}) {
        _TestLinearSolves(*D);
        _TestSolves(*D);
    }
    return PPTest::Report();
}
