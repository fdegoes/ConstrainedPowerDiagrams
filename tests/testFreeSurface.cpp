// Standalone checks of the free surface (Domain::SetFreeSurface()): the exact
// clipping of a convex polygon by a disk (diskClip.h) against quadrature, of
// a convex polyhedron by a ball (sphereClip.h) against closed forms and
// additivity, an isolated cell, the gradient and Hessian of the joint dual objectives with
// the free-surface terms against finite differences, and the absence of a
// Hessian null space.

#include "core/diskClip.h"
#include "core/dualSolver.h"
#include "core/domain.h"
#include "core/jointDual.h"
#include "core/shiftedDiagram.h"
#include "core/sphereClip.h"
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
    const int dim = D.GetDimension();
    const int n = dim == 2 ? 12 : 16;
    // A drop in the lower-left part of the square (cube), with a quarter of its
    // area (0.06 of its volume), with balls of 1.3 times the isolated-cell
    // weight R^2 (Vbar = pi R^2, 4/3 pi R^3), so that the cells share facets and
    // have free surfaces.
    const std::vector<double> sites = PPTest::RandomSites(n, dim, 0.1, 0.5, 21);
    const std::vector<double> targets = PPTest::RandomSites(n, dim, 0.12, 0.48, 22);
    const std::vector<double> volumes(size_t(n), (dim == 2 ? 0.25 : 0.06) / n);
    std::vector<double> u = PPTest::RandomValues(size_t(dim * n), -0.003, 0.003, 23);
    std::vector<double> w(static_cast<size_t>(n));
    const std::vector<double> noise = PPTest::RandomValues(n, -0.1, 0.1, 24);
    for (int i = 0; i < n; ++i) {
        const double V = volumes[size_t(i)];
        const double R2 = dim == 2 ? V / M_PI : std::pow(3.0 * V / (4.0 * M_PI), 2.0 / 3.0);
        w[size_t(i)] = R2 * (1.3 + noise[size_t(i)]);
    }
    const std::string what = dim == 2 ? "free surface " : "3D free surface ";
    for (double alpha : {HUGE_VAL, 0.3}) {
        const JointDual H(D, sites, targets, volumes, alpha, JointDual::Unknowns::ShiftsAndWeights);
        _TestDerivatives(H, H.Pack(u, w), what + (std::isfinite(alpha) ? "H_alpha" : "H"));
    }
    const JointDual F(D, sites, sites, volumes, HUGE_VAL, JointDual::Unknowns::Weights);
    _TestDerivatives(F, F.Pack(std::vector<double>(size_t(dim * n), 0.0), w), what + "F");
    D.SetFreeSurface(false);
}

// 3D: an isolated cell is the ball, and the volume and joint solves of a drop converge.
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
                  std::fabs(d.GetSurface(0)._area / (4.0 * M_PI * 0.01) - 1.0) < 1e-12,
              "3D isolated cell: the ball (surface ratio " +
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

// A convex polyhedron as its faces (outward, counter-clockwise), 3 doubles per vertex.
using _Faces = std::vector<std::vector<double>>;

// The faces of the box [lo, hi].
_Faces
_BoxFaces(const double lo[3], const double hi[3])
{
    _Faces faces;
    for (int axis = 0; axis < 3; ++axis) {
        const int u = (axis + 1) % 3, v = (axis + 2) % 3;
        for (int side = 0; side < 2; ++side) {
            // (u, v, axis) is right-handed: (0,0), (1,0), (1,1), (0,1) in (u, v) is CCW about +axis.
            const int order[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
            std::vector<double> f;
            for (int k = 0; k < 4; ++k) {
                const int kk = side == 1 ? k : 3 - k;
                double x[3];
                x[axis] = side ? hi[axis] : lo[axis];
                x[u] = order[kk][0] ? hi[u] : lo[u];
                x[v] = order[kk][1] ? hi[v] : lo[v];
                f.insert(f.end(), x, x + 3);
            }
            faces.push_back(f);
        }
    }
    return faces;
}

// The faces of the tet (a, b, c, d), outward.
_Faces
_TetFaces(const double* a, const double* b, const double* c, const double* d)
{
    const double* v[4] = {a, b, c, d};
    const int f[4][3] = {{1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1}};
    const double sign = PP::ComputeSixSignedVolume(a, b, c, d) > 0.0 ? 1.0 : -1.0;
    _Faces faces;
    for (const auto& t : f) {
        std::vector<double> face;
        for (int k = 0; k < 3; ++k) {
            const int j = sign > 0.0 ? t[k] : t[2 - k];
            face.insert(face.end(), v[j], v[j] + 3);
        }
        faces.push_back(face);
    }
    return faces;
}

struct _BallClip
{
    Moments              _cell{3}, _surface{3};
    std::vector<Moments> _facets;  // one per face
};

// The polyhedron ∩ the ball of radius R about center (moments about center).
_BallClip
_ClipByBall(const _Faces& faces, const double* center, double R)
{
    _BallClip out;
    PP::SolidAngleMoments cone;
    for (const std::vector<double>& f : faces) {
        const int nv = int(f.size() / 3);
        std::vector<double> rel(f.size());
        std::vector<const double*> v(static_cast<size_t>(nv));
        for (int k = 0; k < nv; ++k) {
            for (int c = 0; c < 3; ++c) {
                rel[3 * size_t(k) + size_t(c)] = f[3 * size_t(k) + size_t(c)] - center[c];
            }
            v[size_t(k)] = &rel[3 * size_t(k)];
        }
        Moments facet(3);
        PP::ClipFaceByBall(v.data(), nv, R, out._cell, facet, cone);
        out._facets.push_back(facet);
    }
    PP::AddBallPatch(cone, R, out._cell, out._surface);
    return out;
}

double
_MomentsError(const Moments& a, const Moments& b)
{
    double e = std::fabs(a._mass - b._mass);
    for (int c = 0; c < 3; ++c) {
        e = std::max(e, std::fabs(a._first[c] - b._first[c]));
    }
    for (int k = 0; k < 9; ++k) {
        e = std::max(e, std::fabs(a._second[k] - b._second[k]));
    }
    return e;
}

// Moments of the ball of radius R about its center, scaled by fraction (the
// part of the ball in an octant, quadrant or half-space through the center
// has the same diagonal second moments per unit volume, and first moments
// checked separately).
void
_TestSphereClip()
{
    const double lo[3] = {0.0, 0.0, 0.0}, hi[3] = {1.0, 1.0, 1.0};
    const _Faces box = _BoxFaces(lo, hi);
    const double R = 0.2, V = 4.0 / 3.0 * M_PI * R * R * R, A = 4.0 * M_PI * R * R;
    {
        // The ball inside the box.
        const double c[3] = {0.45, 0.5, 0.55};
        const _BallClip b = _ClipByBall(box, c, R);
        double off = 0.0;
        for (int r = 0; r < 3; ++r) {
            off = std::max({off, std::fabs(b._cell._first[r]), std::fabs(b._surface._first[r])});
            for (int t = 0; t < 3; ++t) {
                const double ec = r == t ? V * R * R / 5.0 : 0.0, es = r == t ? A * R * R / 3.0 : 0.0;
                off = std::max({off, std::fabs(b._cell._second[3 * r + t] - ec), std::fabs(b._surface._second[3 * r + t] - es)});
            }
        }
        Check(std::fabs(b._cell._mass - V) < 1e-15 and std::fabs(b._surface._mass - A) < 1e-14 and off < 1e-15,
              "sphere clip: ball inside a box (volume error " + PPTest::FormatValue(b._cell._mass - V) +
                  ", moments error " + PPTest::FormatValue(off) + ")");
    }
    {
        // A cap cut by the face z = 0: height h = R - d.
        const double d = 0.07, h = R - d, c[3] = {0.5, 0.5, d};
        const _BallClip b = _ClipByBall(box, c, R);
        const double cap = M_PI * h * h * (3.0 * R - h) / 3.0;
        // First moment of the cap about the center: -π/4 (R^2 - d^2)^2 along z.
        const double capFirst = M_PI / 4.0 * (R * R - d * d) * (R * R - d * d);
        Check(std::fabs(b._cell._mass - (V - cap)) < 1e-15 and std::fabs(b._surface._mass - (A - 2.0 * M_PI * R * h)) < 1e-14 and
                  std::fabs(b._facets[4]._mass - M_PI * (R * R - d * d)) < 1e-14 and
                  std::fabs(b._cell._first[2] - capFirst) < 1e-15 and std::fabs(b._cell._first[0]) < 1e-16,
              "sphere clip: cap (volume error " + PPTest::FormatValue(b._cell._mass - (V - cap)) + ", first moment error " +
                  PPTest::FormatValue(b._cell._first[2] - capFirst) + ")");
    }
    // The center on a face, an edge and a corner of the box: 1/2, 1/4 and 1/8 of the ball.
    const double centers[3][3] = {{0.5, 0.5, 0.0}, {0.5, 0.0, 0.0}, {0.0, 0.0, 0.0}};
    const char* names[3] = {"face", "edge", "corner"};
    for (int k = 0; k < 3; ++k) {
        const double f = 1.0 / double(2 << k);
        const _BallClip b = _ClipByBall(box, centers[k], R);
        double diag = 0.0;
        for (int r = 0; r < 3; ++r) {
            diag = std::max(diag, std::fabs(b._cell._second[4 * r] - f * V * R * R / 5.0));
        }
        Check(std::fabs(b._cell._mass - f * V) < 1e-15 and std::fabs(b._surface._mass - f * A) < 1e-14 and diag < 1e-16,
              std::string("sphere clip: center on a box ") + names[k] + " (volume ratio " +
                  PPTest::FormatValue(b._cell._mass / V) + ")");
    }
    {
        // Away from the box: empty.
        const double c[3] = {1.5, 0.5, 0.5};
        const _BallClip b = _ClipByBall(box, c, R);
        Check(std::fabs(b._cell._mass) < 1e-16 and std::fabs(b._surface._mass) < 1e-15,
              "sphere clip: ball away from the box is empty");
    }
    // Additivity: the six Kuhn tets of the box sum to the box, for centers inside one tet,
    // outside the others, and balls cutting many faces; the shared faces match from both sides.
    double worst = 0.0, worstFacet = 0.0;
    const std::vector<double> centers2 = PPTest::RandomValues(3 * 20, -0.1, 1.1, 41);
    const std::vector<double> radii = PPTest::RandomValues(20, 0.05, 0.9, 42);
    double corner[8][3];
    for (int k = 0; k < 8; ++k) {
        for (int c = 0; c < 3; ++c) {
            corner[k][c] = (k >> c) & 1 ? hi[c] : lo[c];
        }
    }
    const int axes[6][3] = {{0, 1, 2}, {0, 2, 1}, {1, 0, 2}, {1, 2, 0}, {2, 0, 1}, {2, 1, 0}};
    for (size_t s = 0; s < radii.size(); ++s) {
        const double* c = &centers2[3 * s];
        const _BallClip whole = _ClipByBall(box, c, radii[s]);
        Moments cell(3), surface(3);
        for (const auto& a : axes) {
            const int v1 = 1 << a[0], v2 = v1 | (1 << a[1]);
            const _BallClip t = _ClipByBall(_TetFaces(corner[0], corner[v1], corner[v2], corner[7]), c, radii[s]);
            cell.Add(t._cell, 1.0);
            surface.Add(t._surface, 1.0);
        }
        worst = std::max({worst, _MomentsError(cell, whole._cell) / std::pow(radii[s], 3),
                          _MomentsError(surface, whole._surface) / std::pow(radii[s], 2)});
        // Two tets sharing the face (0, v1, 7) of the paths {0,1,2} and {0,2,1}... use (0, 1, 7):
        const _BallClip t1 = _ClipByBall(_TetFaces(corner[0], corner[1], corner[3], corner[7]), c, radii[s]);
        const _BallClip t2 = _ClipByBall(_TetFaces(corner[0], corner[1], corner[5], corner[7]), c, radii[s]);
        // The face (0, 1, 7) is face 3 - the one opposite the third vertex: index 2 in _TetFaces order.
        worstFacet = std::max(worstFacet, _MomentsError(t1._facets[2], t2._facets[2]) / std::pow(radii[s], 2));
    }
    Check(worst < 1e-13, "sphere clip: the Kuhn tets of the box sum to the box (relative error " +
                             PPTest::FormatValue(worst) + ")");
    Check(worstFacet < 1e-13, "sphere clip: a face shared by two tets has the same piece from both sides (error " +
                                  PPTest::FormatValue(worstFacet) + ")");
}

} // namespace

int
main()
{
    Domain square, cube;
    PPTest::MakeUnitSquare(square);
    PPTest::MakeUnitCube(cube);
    _TestDiskClip();
    _TestSphereClip();
    _TestIsolatedCell(square);
    _TestDuals(square);
    _TestDuals(cube);
    _Test3D(cube);
    return PPTest::Report();
}
