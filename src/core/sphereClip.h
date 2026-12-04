#ifndef PP_CORE_SPHERECLIP_H
#define PP_CORE_SPHERECLIP_H

// Exact intersection of a convex polyhedron with a ball (internal to the core
// library): the 3D cells of a free surface (Domain::HasFreeSurface()) are the
// power cells clipped by the balls B(p_i, sqrt(lambda_i)) of their generators,
// as diskClip.h in 2D.
//
// With the ball B of radius R about the origin and the polyhedron P given by
// its faces (outward, counter-clockwise), the divergence theorem gives, for g
// homogeneous of degree k, ∫_{P∩B} g = 1 / (3 + k) ∫_{∂(P∩B)} (x . n) g. On
// the piece F ∩ B of a face, x . n is its plane distance d; on the patch
// S = ∂B ∩ P it is R. The face pieces are polygons ∩ disks in the face planes
// (diskClip.h), and S = R Omega, where the directions Omega that reach the
// sphere are the signed sum over the faces of cone(F) - cone(F ∩ B) (cones
// from the origin; this holds for an origin outside P too).

#include "core/cellMoments.h"
#include "core/diskClip.h"
#include "core/geometry.h"

#include <cmath>
#include <vector>

namespace PP
{

// Signed moments of a set of directions on the unit sphere: ∫ dω, ∫ ω dω and
// ∫ ω ω^T dω.
struct SolidAngleMoments
{
    double _mass = 0.0;
    double _first[3] = {0.0, 0.0, 0.0};
    double _second[9] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

    void Add(const SolidAngleMoments& m, double sign)
    {
        _mass += sign * m._mass;
        for (int c = 0; c < 3; ++c) {
            _first[c] += sign * m._first[c];
        }
        for (int k = 0; k < 9; ++k) {
            _second[k] += sign * m._second[k];
        }
    }
};

// Adds to m the signed moments of the cone from the origin over the triangle
// (a, b, c) (positive if a . (b x c) > 0): the solid angle of van Oosterom and
// Strackee, ∫ ω = 1/2 sum_e theta_e m_e and, from Δ(ω_i ω_j) = -6 ω_i ω_j +
// 2 δ_ij on the unit sphere, ∫ ω ω^T = (2 Ω I + sum_e (m_e w_e^T + w_e m_e^T)) / 6,
// with, for the edge e from p to q (unit vectors) of angle theta_e, m_e the unit
// normal of its great circle and w_e = ∫_e ω ds = sin theta p + (1 - cos theta) m_e x p.
inline void
AddConeOverTriangle(const double* a, const double* b, const double* c, SolidAngleMoments& m)
{
    const double la = std::sqrt(ComputeDot(a, a, 3)), lb = std::sqrt(ComputeDot(b, b, 3)),
                 lc = std::sqrt(ComputeDot(c, c, 3));
    if (not (la > 0.0 and lb > 0.0 and lc > 0.0)) {
        return;  // a vertex at the origin: a flat cone
    }
    const double det = ComputeDeterminant3(a, b, c);
    const double denom = la * lb * lc + ComputeDot(a, b, 3) * lc + ComputeDot(a, c, 3) * lb + ComputeDot(b, c, 3) * la;
    const double omega = 2.0 * std::atan2(det, denom);
    const double u[3][3] = {{a[0] / la, a[1] / la, a[2] / la}, {b[0] / lb, b[1] / lb, b[2] / lb},
                            {c[0] / lc, c[1] / lc, c[2] / lc}};
    m._mass += omega;
    for (int r = 0; r < 3; ++r) {
        m._second[4 * r] += omega / 3.0;
    }
    for (int k = 0; k < 3; ++k) {
        const double* p = u[k];
        const double* q = u[(k + 1) % 3];
        double x[3];
        ComputeCross(p, q, x);
        const double s = std::sqrt(ComputeDot(x, x, 3)), co = ComputeDot(p, q, 3);
        if (not (s > 0.0)) {
            continue;  // p = q: no edge
        }
        const double theta = std::atan2(s, co);
        const double n[3] = {x[0] / s, x[1] / s, x[2] / s};
        double e[3];
        ComputeCross(n, p, e);
        const double oneMinusCos = co > 0.0 ? s * s / (1.0 + co) : 1.0 - co;
        double w[3];
        for (int r = 0; r < 3; ++r) {
            w[r] = s * p[r] + oneMinusCos * e[r];
            m._first[r] += 0.5 * theta * n[r];
        }
        for (int r = 0; r < 3; ++r) {
            for (int t = 0; t < 3; ++t) {
                m._second[3 * r + t] += (n[r] * w[t] + w[r] * n[t]) / 6.0;
            }
        }
    }
}

// theta - sin theta cos theta, accurate for small theta.
inline double
_ThetaMinusSinCos(double theta)
{
    const double x = 2.0 * theta;
    if (x < 1e-2) {
        const double x2 = x * x;
        return 0.5 * x * x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 - x2 / 5040.0));
    }
    return 0.5 * (x - std::sin(x));
}

// Adds to m sign times the moments of the directions ω = cos t z + sin t
// (cos φ E1 + sin φ E2) with t <= theta0 and φ in [a, b] (z, E1, E2
// orthonormal), given oneMinusCos = 1 - cos theta0.
inline void
AddConeOverSector(const double* z, const double* E1, const double* E2, double theta0, double oneMinusCos,
                  double a, double b, double sign, SolidAngleMoments& m)
{
    const double D = b - a;
    const double sa = std::sin(a), ca = std::cos(a), sb = std::sin(b), cb = std::cos(b);
    // ∫ (cos, sin) dφ and ∫ (cos^2, cos sin, sin^2) dφ over [a, b].
    const double Ic = sb - sa, Is = ca - cb;
    const double Icc = 0.5 * D + 0.25 * (std::sin(2.0 * b) - std::sin(2.0 * a));
    const double Iss = 0.5 * D - 0.25 * (std::sin(2.0 * b) - std::sin(2.0 * a));
    const double Ics = 0.5 * (sb * sb - sa * sa);
    // ∫ sin^i cos^j sin t dt over [0, theta0] (the area element sin t dt dφ).
    const double u = oneMinusCos, c0 = 1.0 - u, s0 = std::sin(theta0);
    const double Jsc = 0.5 * s0 * s0;                   // ∫ cos t sin t
    const double Jss = 0.5 * _ThetaMinusSinCos(theta0);  // ∫ sin^2 t
    const double Jsss = u * u * (1.0 - u / 3.0);        // ∫ sin^3 t
    const double Jssc = s0 * s0 * s0 / 3.0;             // ∫ sin^2 t cos t
    const double Jscc = u * (1.0 + c0 + c0 * c0) / 3.0;  // ∫ sin t cos^2 t
    double V[3];
    for (int r = 0; r < 3; ++r) {
        V[r] = Ic * E1[r] + Is * E2[r];
    }
    m._mass += sign * D * u;
    for (int r = 0; r < 3; ++r) {
        m._first[r] += sign * (Jss * V[r] + D * Jsc * z[r]);
    }
    for (int r = 0; r < 3; ++r) {
        for (int t = 0; t < 3; ++t) {
            const double plane = Icc * E1[r] * E1[t] + Ics * (E1[r] * E2[t] + E2[r] * E1[t]) + Iss * E2[r] * E2[t];
            m._second[3 * r + t] +=
                sign * (Jsss * plane + Jssc * (V[r] * z[t] + z[r] * V[t]) + D * Jscc * z[r] * z[t]);
        }
    }
}

// Clips the face F (nv vertices relative to the ball center, counter-clockwise
// seen from outside the polyhedron) by the ball of radius R about the origin:
// returns the moments of F ∩ B about the center in facet, adds its term of the
// divergence theorem to cell, and adds to cone the signed moments of
// cone(F) - cone(F ∩ B).
inline void
ClipFaceByBall(const double* const* v, int nv, double R, Moments& cell, Moments& facet, SolidAngleMoments& cone)
{
    facet = Moments(3);
    if (nv < 3 or not (R > 0.0)) {
        return;
    }
    // Area-weighted normal (Newell) and plane distance.
    double N[3] = {0.0, 0.0, 0.0}, maxR2 = 0.0;
    for (int k = 0; k < nv; ++k) {
        const double* p = v[k];
        const double* q = v[(k + 1) % nv];
        N[0] += (p[1] - q[1]) * (p[2] + q[2]);
        N[1] += (p[2] - q[2]) * (p[0] + q[0]);
        N[2] += (p[0] - q[0]) * (p[1] + q[1]);
        maxR2 = std::max(maxR2, ComputeDot(p, p, 3));
    }
    const double lN = std::sqrt(ComputeDot(N, N, 3));
    if (not (lN > 0.0)) {
        return;
    }
    const double n[3] = {N[0] / lN, N[1] / lN, N[2] / lN};
    double d = 0.0;
    for (int k = 0; k < nv; ++k) {
        d += ComputeDot(n, v[k], 3);
    }
    d /= nv;
    auto addPlanarTerm = [&]() {
        cell._mass += d * facet._mass / 3.0;
        for (int r = 0; r < 3; ++r) {
            cell._first[r] += d * facet._first[r] / 4.0;
        }
        for (int k = 0; k < 9; ++k) {
            cell._second[k] += d * facet._second[k] / 5.0;
        }
    };
    if (maxR2 <= R * R) {
        // Inside the ball: the whole face, and no direction through it reaches the sphere.
        for (int k = 1; k + 1 < nv; ++k) {
            const double* tri[3] = {v[0], v[k], v[k + 1]};
            const double u[3] = {v[k][0] - v[0][0], v[k][1] - v[0][1], v[k][2] - v[0][2]};
            const double w[3] = {v[k + 1][0] - v[0][0], v[k + 1][1] - v[0][1], v[k + 1][2] - v[0][2]};
            double x[3];
            ComputeCross(u, w, x);
            facet.AddSimplex(tri, 3, 0.5 * ComputeDot(x, n, 3));
        }
        addPlanarTerm();
        return;
    }
    // The cone over the whole face (flat if the plane passes through the center).
    const bool flat = std::fabs(d) <= 1e-12 * R;
    if (not flat) {
        for (int k = 1; k + 1 < nv; ++k) {
            AddConeOverTriangle(v[0], v[k], v[k + 1], cone);
        }
    }
    if (std::fabs(d) >= R) {
        return;  // the plane misses the open ball
    }
    // In the face plane: the foot f0 = d n of the center, (E1, E2, n) right-handed.
    const double rho2 = (R - std::fabs(d)) * (R + std::fabs(d));
    const double rho = std::sqrt(rho2);
    const double f0[3] = {d * n[0], d * n[1], d * n[2]};
    double E1[3] = {v[1][0] - v[0][0], v[1][1] - v[0][1], v[1][2] - v[0][2]};
    const double t = ComputeDot(E1, n, 3);
    for (int r = 0; r < 3; ++r) {
        E1[r] -= t * n[r];
    }
    const double lE = std::sqrt(ComputeDot(E1, E1, 3));
    if (not (lE > 0.0)) {
        return;
    }
    for (double& x : E1) {
        x /= lE;
    }
    double E2[3];
    ComputeCross(n, E1, E2);
    std::vector<double> P(2 * size_t(nv));
    std::vector<int> labels(size_t(nv), 0);
    for (int k = 0; k < nv; ++k) {
        const double y[3] = {v[k][0] - f0[0], v[k][1] - f0[1], v[k][2] - f0[2]};
        P[2 * size_t(k)] = ComputeDot(y, E1, 3);
        P[2 * size_t(k) + 1] = ComputeDot(y, E2, 3);
    }
    auto lift = [&](const double* y, double* x) {
        for (int r = 0; r < 3; ++r) {
            x[r] = f0[r] + y[0] * E1[r] + y[1] * E2[r];
        }
    };
    const double sign = flat ? 0.0 : (d > 0.0 ? 1.0 : -1.0);
    const double z[3] = {sign * n[0], sign * n[1], sign * n[2]};
    const double theta0 = std::atan2(rho, std::fabs(d));
    const double oneMinusCos = rho2 / (R * (R + std::fabs(d)));
    Moments plane(2), arc(2);
    SolidAngleMoments inside;
    std::vector<DiskClipSegment> segments;
    DecomposeConvexPolygonByDisk(
        P, labels, rho,
        [&](const double* x, const double* y) {
            const double o[2] = {0.0, 0.0};
            const double* tri[3] = {o, x, y};
            plane.AddSimplex(tri, 3, 0.5 * (x[0] * y[1] - x[1] * y[0]));
            if (not flat) {
                double X[3], Y[3];
                lift(x, X);
                lift(y, Y);
                AddConeOverTriangle(f0, X, Y, inside);
            }
        },
        [&](double a, double b) {
            AddDiskSector(rho, a, b, plane, arc);
            if (not flat) {
                AddConeOverSector(z, E1, E2, theta0, oneMinusCos, a, b, sign, inside);
            }
        },
        segments);
    cone.Add(inside, -1.0);
    // The moments of F ∩ B about the center: x = f0 + E y.
    const double* E[2] = {E1, E2};
    facet._mass = plane._mass;
    double g[3];
    for (int r = 0; r < 3; ++r) {
        g[r] = E1[r] * plane._first[0] + E2[r] * plane._first[1];
        facet._first[r] = plane._mass * f0[r] + g[r];
    }
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            double s = plane._mass * f0[r] * f0[c] + f0[r] * g[c] + g[r] * f0[c];
            for (int p = 0; p < 2; ++p) {
                for (int q = 0; q < 2; ++q) {
                    s += E[p][r] * E[q][c] * plane._second[2 * p + q];
                }
            }
            facet._second[3 * r + c] = s;
        }
    }
    addPlanarTerm();
}

// Adds the patch of the sphere of radius R whose directions are cone (the sum of
// ClipFaceByBall() over the faces): its moments about the center to surface,
// and its term of the divergence theorem to cell.
inline void
AddBallPatch(const SolidAngleMoments& cone, double R, Moments& cell, Moments& surface)
{
    const double R2 = R * R, R3 = R2 * R, R4 = R2 * R2;
    surface = Moments(3);
    surface._mass = R2 * cone._mass;
    for (int r = 0; r < 3; ++r) {
        surface._first[r] = R3 * cone._first[r];
    }
    for (int k = 0; k < 9; ++k) {
        surface._second[k] = R4 * cone._second[k];
    }
    cell._mass += R * surface._mass / 3.0;
    for (int r = 0; r < 3; ++r) {
        cell._first[r] += R * surface._first[r] / 4.0;
    }
    for (int k = 0; k < 9; ++k) {
        cell._second[k] += R * surface._second[k] / 5.0;
    }
}

} // namespace PP

#endif // PP_CORE_SPHERECLIP_H
