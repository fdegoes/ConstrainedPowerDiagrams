#ifndef PP_CORE_DISKCLIP_H
#define PP_CORE_DISKCLIP_H

// Exact intersection of a convex polygon with a disk (internal to the core
// library): the cells of a free surface (Domain::HasFreeSurface()) are the
// power cells clipped by the balls B(p_i, sqrt(lambda_i)) of their generators
// (Levy et al. 2022, partial optimal transport).

#include "core/cellMoments.h"

#include <cmath>
#include <vector>

namespace PP
{

// A straight piece of the boundary of polygon ∩ disk, relative to the disk
// center, with the label of the polygon edge it lies on.
struct DiskClipSegment
{
    double _a[2];
    double _b[2];
    int    _label;
};

// Moments of a circular sector of radius R from angle a to angle b > a
// (counter-clockwise), about the disk center, added to cell, and of its arc
// (length measure) added to arc.
inline void
AddDiskSector(double R, double a, double b, Moments& cell, Moments& arc)
{
    const double d = b - a;
    const double sa = std::sin(a), ca = std::cos(a), sb = std::sin(b), cb = std::cos(b);
    // ∫ (cos^2, cos sin, sin^2) dtheta over [a, b].
    const double cc = 0.5 * d + 0.25 * (std::sin(2.0 * b) - std::sin(2.0 * a));
    const double ss = 0.5 * d - 0.25 * (std::sin(2.0 * b) - std::sin(2.0 * a));
    const double cs = 0.5 * (sb * sb - sa * sa);
    const double R2 = R * R, R3 = R2 * R, R4 = R2 * R2;
    cell._mass += 0.5 * R2 * d;
    cell._first[0] += R3 / 3.0 * (sb - sa);
    cell._first[1] += R3 / 3.0 * (ca - cb);
    cell._second[0] += 0.25 * R4 * cc;
    cell._second[1] += 0.25 * R4 * cs;
    cell._second[2] += 0.25 * R4 * cs;
    cell._second[3] += 0.25 * R4 * ss;
    arc._mass += R * d;
    arc._first[0] += R2 * (sb - sa);
    arc._first[1] += R2 * (ca - cb);
    arc._second[0] += R3 * cc;
    arc._second[1] += R3 * cs;
    arc._second[2] += R3 * cs;
    arc._second[3] += R3 * ss;
}

// Intersects the convex polygon P (counter-clockwise, vertices relative to
// the disk center, 2 doubles each; edge k from vertex k to k + 1 with label
// labels[k]) with the disk of radius R about the origin, as a fan from the
// center: onTriangle(x, y) for each triangle (center, x, y) (signed) and
// onSector(a, b) for each circular sector from angle a to b > a. Returns the
// straight boundary pieces in segments. R <= 0 gives an empty intersection.
template <class OnTriangle, class OnSector>
inline void
DecomposeConvexPolygonByDisk(
    const std::vector<double>& P,
    const std::vector<int>& labels,
    double R,
    const OnTriangle& onTriangle,
    const OnSector& onSector,
    std::vector<DiskClipSegment>& segments)
{
    segments.clear();
    const int m = int(labels.size());
    if (not (R > 0.0) or m < 3) {
        return;
    }
    const double R2 = R * R;
    // The inside part [s, e] of each edge, with the circle crossings.
    struct Piece
    {
        double _a[2], _b[2];
        int    _label;
        bool   _enters, _exits;  // a, b on the circle (entering, leaving the disk)
    };
    std::vector<Piece> pieces;
    const double eps = 1e-14;
    for (int k = 0; k < m; ++k) {
        const double* A = &P[2 * size_t(k)];
        const double* B = &P[2 * size_t((k + 1) % m)];
        const double D[2] = {B[0] - A[0], B[1] - A[1]};
        const double a = D[0] * D[0] + D[1] * D[1];
        if (not (a > 0.0)) {
            continue;
        }
        const double b = 2.0 * (A[0] * D[0] + A[1] * D[1]);
        const double c = A[0] * A[0] + A[1] * A[1] - R2;
        const double disc = b * b - 4.0 * a * c;
        if (not (disc > 0.0)) {
            continue;
        }
        const double r = std::sqrt(disc);
        const double t1 = (-b - r) / (2.0 * a), t2 = (-b + r) / (2.0 * a);
        const double s = std::max(0.0, t1), e = std::min(1.0, t2);
        if (not (e - s > eps)) {
            continue;
        }
        Piece p;
        p._a[0] = A[0] + s * D[0];
        p._a[1] = A[1] + s * D[1];
        p._b[0] = A[0] + e * D[0];
        p._b[1] = A[1] + e * D[1];
        p._label = labels[size_t(k)];
        p._enters = s > 0.0;
        p._exits = e < 1.0;
        pieces.push_back(p);
    }
    if (pieces.empty()) {
        // No edge enters the disk: the disk is inside the polygon if the
        // center is, and the intersection is empty otherwise.
        for (int k = 0; k < m; ++k) {
            const double* A = &P[2 * size_t(k)];
            const double* B = &P[2 * size_t((k + 1) % m)];
            if ((B[0] - A[0]) * (-A[1]) - (B[1] - A[1]) * (-A[0]) < 0.0) {
                return;
            }
        }
        onSector(0.0, 2.0 * M_PI);
        return;
    }
    for (const Piece& p : pieces) {
        onTriangle(p._a, p._b);
        segments.push_back({{p._a[0], p._a[1]}, {p._b[0], p._b[1]}, p._label});
    }
    // Arcs from each exit to the next entry along the boundary.
    const size_t np = pieces.size();
    for (size_t k = 0; k < np; ++k) {
        if (not pieces[k]._exits) {
            continue;
        }
        size_t l = (k + 1) % np;
        while (not pieces[l]._enters and l != k) {
            l = (l + 1) % np;
        }
        if (not pieces[l]._enters) {
            continue;  // not expected: every exit is followed by an entry
        }
        const double a = std::atan2(pieces[k]._b[1], pieces[k]._b[0]);
        double b = std::atan2(pieces[l]._a[1], pieces[l]._a[0]);
        while (b <= a) {
            b += 2.0 * M_PI;
        }
        if (b - a >= 2.0 * M_PI - 1e-12) {
            continue;  // exit and entry at the same point (tangency)
        }
        onSector(a, b);
    }
}

// DecomposeConvexPolygonByDisk(), adding the moments of the intersection
// about the center to cell (fan of triangles and sectors from the center)
// and those of its arcs to arc.
inline void
ClipConvexPolygonByDisk(
    const std::vector<double>& P,
    const std::vector<int>& labels,
    double R,
    Moments& cell,
    Moments& arc,
    std::vector<DiskClipSegment>& segments)
{
    DecomposeConvexPolygonByDisk(
        P, labels, R,
        [&](const double* x, const double* y) {
            const double o[2] = {0.0, 0.0};
            const double* tri[3] = {o, x, y};
            cell.AddSimplex(tri, 3, 0.5 * (x[0] * y[1] - x[1] * y[0]));
        },
        [&](double a, double b) { AddDiskSector(R, a, b, cell, arc); }, segments);
}

} // namespace PP

#endif // PP_CORE_DISKCLIP_H
