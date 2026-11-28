// Standalone checks of the free surface (Domain::SetFreeSurface()): the exact
// clipping of a convex polygon by a disk (diskClip.h) against quadrature, an
// isolated cell, the gradient and Hessian of the joint dual objectives with
// the free-surface terms against finite differences, and the absence of a
// Hessian null space.

#include "core/diskClip.h"
#include "core/dualSolver.h"
#include "core/domain.h"
#include "core/jointDual.h"
#include "core/shiftedDiagram.h"
#include "testUtils.h"

#include <Eigen/Dense>

#include <cmath>
#include <string>
#include <vector>

namespace
{

using PP::Domain;
using PP::JointDual;
using PP::Moments;
using PP::ShiftedDiagram;
using PPTest::Check;
using Vector = JointDual::Vector;

// Moments of (convex polygon ∩ disk) about the disk center by midpoint
// quadrature on a k x k grid over the bounding box of the disk.
void
_Quadrature(const std::vector<double>& P, double R, int k, double& mass, double first[2], double second[4])
{
    mass = 0.0;
    first[0] = first[1] = 0.0;
    second[0] = second[1] = second[2] = second[3] = 0.0;
    const int m = int(P.size() / 2);
    const double h = 2.0 * R / k, dA = h * h;
    for (int a = 0; a < k; ++a) {
        for (int b = 0; b < k; ++b) {
            const double x = -R + (a + 0.5) * h, y = -R + (b + 0.5) * h;
            if (x * x + y * y > R * R) {
                continue;
            }
            bool inside = true;
            for (int e = 0; e < m and inside; ++e) {
                const double* A = &P[2 * size_t(e)];
                const double* B = &P[2 * size_t((e + 1) % m)];
                inside = (B[0] - A[0]) * (y - A[1]) - (B[1] - A[1]) * (x - A[0]) >= 0.0;
            }
            if (inside) {
                mass += dA;
                first[0] += x * dA;
                first[1] += y * dA;
                second[0] += x * x * dA;
                second[1] += x * y * dA;
                second[2] += x * y * dA;
                second[3] += y * y * dA;
            }
        }
    }
}

void
_TestDiskClip()
{
    struct Case
    {
        std::string         _name;
        std::vector<double> _polygon;  // relative to the disk center, counter-clockwise
        double              _R;
    };
    const std::vector<Case> cases = {
        {"square inside the disk", {-0.3, -0.3, 0.3, -0.3, 0.3, 0.3, -0.3, 0.3}, 1.0},
        {"disk inside the square", {-2, -2, 2, -2, 2, 2, -2, 2}, 1.0},
        {"square cutting the disk", {-0.5, -2, 2, -2, 2, 0.4, -0.5, 0.4}, 1.0},
        {"triangle through the center", {-1.5, -0.2, 1.2, -0.6, 0.1, 1.4}, 1.0},
        {"chord only", {0.6, -3, 3, -3, 3, 3, 0.6, 3}, 1.0},
        {"disjoint", {2, 2, 3, 2, 3, 3}, 1.0},
        {"center outside, corner in", {0.2, 0.3, 2, 0.3, 2, 2, 0.2, 2}, 1.0},
    };
    for (const Case& c : cases) {
        const int m = int(c._polygon.size() / 2);
        const std::vector<int> labels(size_t(m), -1);
        Moments cell(2), arc(2);
        std::vector<PP::DiskClipSegment> segments;
        PP::ClipConvexPolygonByDisk(c._polygon, labels, c._R, cell, arc, segments);
        double mass, first[2], second[4];
        _Quadrature(c._polygon, c._R, 2000, mass, first, second);
        const double err = std::max({std::fabs(cell._mass - mass), std::fabs(cell._first[0] - first[0]),
                                     std::fabs(cell._first[1] - first[1]), std::fabs(cell._second[0] - second[0]),
                                     std::fabs(cell._second[1] - second[1]), std::fabs(cell._second[3] - second[3])});
        Check(err < 5e-3 * c._R * c._R, "disk clip, " + c._name + ": moments match quadrature (err " +
                                            PPTest::FormatValue(err) + ")");
        // The arc length: the boundary of the intersection minus its straight pieces.
        double straight = 0.0;
        for (const PP::DiskClipSegment& S : segments) {
            straight += std::hypot(S._b[0] - S._a[0], S._b[1] - S._a[1]);
        }
        Check(arc._mass >= 0.0 and arc._mass <= 2.0 * M_PI * c._R + 1e-12,
              "disk clip, " + c._name + ": arc length " + PPTest::FormatValue(arc._mass) + ", straight " +
                  PPTest::FormatValue(straight));
    }
    // Full disk: area pi R^2, arc 2 pi R, second moment pi R^4 / 4 I.
    Moments cell(2), arc(2);
    std::vector<PP::DiskClipSegment> segments;
    PP::ClipConvexPolygonByDisk({-5, -5, 5, -5, 5, 5, -5, 5}, {-1, -1, -1, -1}, 0.7, cell, arc, segments);
    Check(std::fabs(cell._mass - M_PI * 0.49) < 1e-14 and std::fabs(arc._mass - 2.0 * M_PI * 0.7) < 1e-14 and
              std::fabs(cell._second[0] - M_PI * std::pow(0.7, 4) / 4.0) < 1e-14 and segments.empty(),
          "disk clip, full disk: exact area, arc length and second moment");
}

void
_TestIsolatedCell(Domain& D)
{
    D.SetFreeSurface(true);
    const std::vector<double> q = {0.4, 0.55}, cbar = q, u = {0.0, 0.0}, w = {0.01};
    ShiftedDiagram d;
    std::string err;
    const bool ok = d.Build(D, q, cbar, u, w, err);
    Check(ok and std::fabs(d.GetVolume(0) - M_PI * 0.01) < 1e-14 and d.GetNumSurfaces() == 1 and
              std::fabs(d.GetSurface(0)._area - 2.0 * M_PI * 0.1) < 1e-14,
          "isolated cell: area pi R^2 and free surface 2 pi R");
    D.SetFreeSurface(false);
}

double
_Evaluate(const JointDual& dual, const Vector& z)
{
    ShiftedDiagram d;
    std::string err;
    dual.Build(z, d, err);
    return dual.GetValue(z, d);
}

Vector
_EvaluateGradient(const JointDual& dual, const Vector& z)
{
    ShiftedDiagram d;
    std::string err;
    dual.Build(z, d, err);
    Vector g;
    dual.GetGradient(z, d, g);
    return g;
}

void
_TestDerivatives(const JointDual& dual, const Vector& z, const std::string& what)
{
    ShiftedDiagram d;
    std::string err;
    const bool ok = dual.Build(z, d, err);
    Check(ok and d.GetNumEmptyCells() == 0 and d.GetNumSurfaces() > 0,
          what + ": diagram with a free surface and no empty cell (" + std::to_string(d.GetNumSurfaces()) +
              " cells with a free surface)");
    if (not ok) {
        return;
    }
    Vector g;
    dual.GetGradient(z, d, g);
    JointDual::SparseMatrix Ns;
    dual.GetNegatedHessian(d, 0.0, Ns);
    const Eigen::MatrixXd N(Ns);
    const double h = 1e-7;
    double gradErr = 0.0, hessErr = 0.0;
    for (int k = 0; k < dual.GetNumVariables(); ++k) {
        Vector zp = z, zm = z;
        zp[k] += h;
        zm[k] -= h;
        gradErr = std::max(gradErr, std::fabs((_Evaluate(dual, zp) - _Evaluate(dual, zm)) / (2 * h) - g[k]));
        const Vector col = (_EvaluateGradient(dual, zp) - _EvaluateGradient(dual, zm)) / (2 * h);
        hessErr = std::max(hessErr, (col + N.col(k)).lpNorm<Eigen::Infinity>());
    }
    const double gradScale = std::max(1e-3, g.lpNorm<Eigen::Infinity>());
    const double hessScale = N.cwiseAbs().maxCoeff();
    Check(gradErr < 1e-5 * gradScale, what + ": gradient matches finite differences of the value (rel err " +
                                          PPTest::FormatValue(gradErr / gradScale) + ")");
    Check(hessErr < 1e-4 * hessScale, what + ": Hessian matches finite differences of the gradient (rel err " +
                                          PPTest::FormatValue(hessErr / hessScale) + ")");
    // No null space: the homotheties and the constant weight no longer leave the cells unchanged.
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> eig(0.5 * (N + N.transpose()));
    const double lo = eig.eigenvalues().minCoeff(), hi = eig.eigenvalues().maxCoeff();
    Check(lo > 1e-9 * hi, what + ": negated Hessian positive definite (eigenvalues " + PPTest::FormatValue(lo) +
                              " to " + PPTest::FormatValue(hi) + ")");
}

void
_TestDuals(Domain& D)
{
    D.SetFreeSurface(true);
    const int n = 12;
    // A drop in the lower-left part of the square, a quarter of its area, with
    // balls of the isolated-cell radius sqrt(V / pi), so that the cells share
    // facets and have free surfaces.
    const std::vector<double> sites = PPTest::RandomSites(n, 2, 0.1, 0.5, 21);
    const std::vector<double> targets = PPTest::RandomSites(n, 2, 0.12, 0.48, 22);
    const std::vector<double> volumes(size_t(n), 0.25 / n);
    std::vector<double> u = PPTest::RandomValues(2 * n, -0.003, 0.003, 23);
    std::vector<double> w(static_cast<size_t>(n));
    const std::vector<double> noise = PPTest::RandomValues(n, -0.1, 0.1, 24);
    for (int i = 0; i < n; ++i) {
        w[size_t(i)] = volumes[size_t(i)] / M_PI * (1.3 + noise[size_t(i)]);
    }
    for (double alpha : {HUGE_VAL, 0.3}) {
        const JointDual H(D, sites, targets, volumes, alpha, JointDual::Unknowns::ShiftsAndWeights);
        _TestDerivatives(H, H.Pack(u, w), std::string("free surface ") + (std::isfinite(alpha) ? "H_alpha" : "H"));
    }
    const JointDual F(D, sites, sites, volumes, HUGE_VAL, JointDual::Unknowns::Weights);
    _TestDerivatives(F, F.Pack(std::vector<double>(2 * n, 0.0), w), "free surface F");
    D.SetFreeSurface(false);
}

// 3D: the polyhedral ball of an isolated cell has the volume of the ball, and the volume and
// joint solves of a drop converge (the polyhedral free surface makes the derivatives approximate).
void
_Test3D(Domain& D)
{
    D.SetFreeSurface(true);
    {
        const std::vector<double> q = {0.4, 0.5, 0.45}, u(3, 0.0), w = {0.01};
        ShiftedDiagram d;
        std::string err;
        const bool ok = d.Build(D, q, q, u, w, err);
        const double V = 4.0 / 3.0 * M_PI * std::pow(0.1, 3);
        Check(ok and std::fabs(d.GetVolume(0) - V) < 1e-12 * V and d.GetNumSurfaces() == 1 and
                  std::fabs(d.GetSurface(0)._area / (4.0 * M_PI * 0.01) - 1.0) < 0.02,
              "3D isolated cell: polyhedral ball with the volume of the ball (surface ratio " +
                  PPTest::FormatValue(d.GetSurface(0)._area / (4.0 * M_PI * 0.01)) + ")");
    }
    const int n = 20;
    const std::vector<double> sites = PPTest::RandomSites(n, 3, 0.2, 0.6, 31);
    const std::vector<double> volumes(size_t(n), 0.06 / n);
    std::vector<double> weights;
    PP::DualSolver::Parameters params;
    const PP::DualSolver::Result vr = PP::VolumeSolver(params).Solve(D, sites, volumes, weights);
    double err = 0.0;
    for (int i = 0; i < n and vr.HasConverged(); ++i) {
        err = std::max(err, std::fabs(vr._diagram.GetVolume(i) - volumes[size_t(i)]) / volumes[size_t(i)]);
    }
    Check(vr.HasConverged() and vr._diagram.GetNumSurfaces() > 0,
          "3D drop: volume solve converges in " + std::to_string(vr._iterations) + " iterations (max volume error " +
              PPTest::FormatValue(err) + ")");
    // Targets: the centroids of the drop moved by a small rigid translation.
    std::vector<double> targets = vr._diagram.GetCells()._centroids;
    for (size_t k = 0; k < targets.size(); ++k) {
        targets[k] += (k % 3 == 2 ? -0.01 : 0.003);
    }
    std::vector<double> shifts, w = weights;
    const PP::DualSolver::Result jr = PP::JointSolver(params).Solve(D, sites, targets, volumes, shifts, w);
    double gap = 0.0;
    for (int i = 0; i < n and jr.HasConverged(); ++i) {
        for (int c = 0; c < 3; ++c) {
            gap = std::max(gap, std::fabs(jr._diagram.GetCentroid(i)[c] - targets[size_t(3 * i + c)]));
        }
    }
    Check(jr.HasConverged(), "3D drop: joint solve converges in " + std::to_string(jr._iterations) +
                                 " iterations (max centroid error " + PPTest::FormatValue(gap) + ")");
    D.SetFreeSurface(false);
}

} // namespace

int
main()
{
    Domain square, cube;
    PPTest::MakeUnitSquare(square);
    PPTest::MakeUnitCube(cube);
    _TestDiskClip();
    _TestIsolatedCell(square);
    _TestDuals(square);
    _Test3D(cube);
    return PPTest::Report();
}
