// One power diagram with prescribed volumes and (possibly) centroids, for the
// application experiments (experiments/textures, experiments/fracture): a
// single solve by one of the methods below, optionally warm-started from the
// generators and shifted weights of a previous diagram, writing the
// multipliers, the realized cells and their polygons.
//
//   solveCells <in.txt> <out.txt>
//
// in.txt  one record per line, "key values...":
//   dim d          2 (default) or 3
//   box            2 d values (lower, upper corner); the unit square/cube by default
//   domain         a 2D polygon instead of the box: 2 values per vertex of one
//                  loop, possibly non-convex
//   domainSizes    the number of vertices of each loop of "domain" (several loops:
//                  an outer boundary and holes, even-odd rule; one loop by default)
//   n              number of cells
//   method m       voronoi | F | H | Halpha
//                    voronoi  the power diagram of the sites with zero weights
//                    diagram  the power diagram of the sites with the weights of
//                             the "shiftedWeights" record (no solve)
//                    F        prescribed volumes at the sites (VolumeSolver)
//                    centroidal  prescribed volumes, sites moved to the centroids
//                             by Lloyd iterations (as CentroidalDiagram; at most
//                             "lloydIterations", until converged by default);
//                             the generators are the moved sites
//                    H        prescribed volumes and centroids (JointSolver)
//                    Halpha   softened centroids (SoftenedSolver)
//   sites          d n values, q
//   targets        d n values, cbar (H, Halpha)
//   volumes        n values, scaled to sum to the domain volume (F, H, Halpha;
//                  uniform by default)
//   alpha a        Halpha stiffness; a < 0 is -a times the practical bound
//                  (eq:regularized-practical) at the centroids of F at q
//   generators     d n values, warm start: the generators p of a previous diagram
//   shiftedWeights n values, warm start: its shifted weights lambda
//   volumeTolerance, shiftTolerance, maxIterations
//   polygons 1     also write the cell polygons
//
// The warm start (p, lambda) is written as multipliers of the sites q and
// targets cbar of this solve (eq:shifted-site):
//   u = p - q,   w = lambda - |u|^2 - 2 u^T (q - cbar),
// which reproduce the previous diagram exactly. Without one, or when the warm
// solve does not converge, H starts from MakeJointStart(s = 0.5) and Halpha
// from MakeJointStart(s = 0).
//
// out.txt records: "status" (word), "warm" (1 if the result is warm-started),
// "iterations", "seconds", "alpha", "volumeError" (max relative), "centroidError"
// (max |c_i - cbar_i| / cell size, H and Halpha), "generators", "shiftedWeights",
// "volumes" and "centroids" (realized), "edges" (pairs i j of the interior
// facets), and with "polygons 1" one "poly i x y x y ..." line per polygon of
// cell i (2D: boundary loops; 3D: boundary faces).

#include "core/domain.h"
#include "core/dualSolver.h"
#include "core/jointDual.h"
#include "core/powerDiagram.h"
#include "core/shiftedDiagram.h"
#include "core/triangulate2D.h"

#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../common/boxDomain.h"

namespace
{

// The diagram of the generators p with the shifted weights lambda (as a
// diagram of H with zero shifts).
bool
_BuildDiagram(
    const PP::Domain& domain,
    const std::vector<double>& p,
    const std::vector<double>& lambda,
    PP::ShiftedDiagram& diagram,
    std::string& err)
{
    const size_t n = lambda.size();
    const std::vector<double> ones(n, domain.GetVolume() / double(n));
    PP::JointDual dual(domain, p, p, ones, HUGE_VAL, PP::JointDual::Unknowns::Weights);
    PP::JointDual::Vector z(static_cast<Eigen::Index>(n));
    for (size_t i = 0; i < n; ++i) {
        z[Eigen::Index(i)] = lambda[i];
    }
    return dual.Build(z, diagram, err);
}

double
_Distance(const double* a, const double* b, int dim)
{
    double s = 0.0;
    for (int c = 0; c < dim; ++c) {
        s += (a[c] - b[c]) * (a[c] - b[c]);
    }
    return std::sqrt(s);
}

// The practical bound of alpha (eq:regularized-practical):
// min_{i != j} |q_i - q_j| / (e_i + e_j), e_i = |c0_i - cbar_i| for the
// centroids c0 of F at the sites.
bool
_PracticalAlpha(
    const PP::Domain& domain,
    const std::vector<double>& q,
    const std::vector<double>& targets,
    const std::vector<double>& volumes,
    double& bound,
    std::string& err)
{
    const int dim = domain.GetDimension();
    const int n = int(volumes.size());
    PP::DualSolver::Parameters fParams;
    fParams._volumeTolerance = 1e-12;
    fParams._maxIterations = 200;
    std::vector<double> w0;
    const PP::DualSolver::Result r0 = PP::VolumeSolver(fParams).Solve(domain, q, volumes, w0);
    if (not r0.HasConverged() and not (r0._volumeResidual <= 1e-10)) {
        err = std::string("volume solve at q: ") + PP::DualSolver::GetStatusString(r0._status);
        return false;
    }
    std::vector<double> e(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        e[size_t(i)] = _Distance(r0._diagram.GetCentroid(i), &targets[size_t(dim * i)], dim);
    }
    bound = HUGE_VAL;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (e[size_t(i)] + e[size_t(j)] > 0.0) {
                const double d = _Distance(&q[size_t(dim * i)], &q[size_t(dim * j)], dim);
                bound = std::min(bound, d / (e[size_t(i)] + e[size_t(j)]));
            }
        }
    }
    return true;
}

void
_WriteRecord(std::ostream& out, const char* key, const std::vector<double>& v)
{
    out << key;
    for (double x : v) {
        out << " " << x;
    }
    out << "\n";
}

} // namespace

int
main(int argc, char** argv)
{
    if (argc != 3) {
        std::cerr << "usage: solveCells <in.txt> <out.txt>" << std::endl;
        return 2;
    }
    std::ifstream in(argv[1]);
    if (not in) {
        std::cerr << "cannot open " << argv[1] << std::endl;
        return 2;
    }
    std::map<std::string, std::vector<double>> records;
    std::string method = "H";
    for (std::string line; std::getline(in, line);) {
        std::istringstream ls(line);
        std::string key;
        ls >> key;
        if (key == "method") {
            ls >> method;
            continue;
        }
        std::vector<double>& r = records[key];
        for (double x; ls >> x;) {
            r.push_back(x);
        }
    }
    auto scalar = [&](const char* key, double fallback) {
        const auto it = records.find(key);
        return it == records.end() or it->second.empty() ? fallback : it->second[0];
    };
    const int dim = int(scalar("dim", 2));
    const int n = int(scalar("n", 0));
    const size_t dn = size_t(dim) * size_t(n);
    const std::vector<double> q = records["sites"];
    if ((dim != 2 and dim != 3) or n <= 0 or q.size() != dn) {
        std::cerr << "cannot read dim, n and " << dn << " sites from " << argv[1] << std::endl;
        return 2;
    }
    if (method != "voronoi" and method != "diagram" and method != "F" and method != "centroidal" and method != "H" and method != "Halpha") {
        std::cerr << "unknown method " << method << std::endl;
        return 2;
    }
    const bool centroids = method == "H" or method == "Halpha";
    const std::vector<double> targets = centroids ? records["targets"] : q;
    if (targets.size() != dn) {
        std::cerr << "cannot read " << dn << " targets from " << argv[1] << std::endl;
        return 2;
    }

    // The box, or the polygon of the "domain" record.
    std::string err;
    PP::Domain domain;
    const std::vector<double>& loop = records["domain"];
    if (loop.empty()) {
        std::vector<double> box = records["box"];
        if (box.empty()) {
            box.assign(size_t(dim), 0.0);
            box.resize(size_t(2 * dim), 1.0);
        }
        if (not PPBench::MakeBoxDomain(dim, box, domain, err)) {
            std::cerr << "box: " << err << std::endl;
            return 2;
        }
    } else {
        std::vector<double> pts;
        std::vector<int> tris;
        std::vector<int> sizes;
        for (double v : records["domainSizes"]) {
            sizes.push_back(int(v));
        }
        if (sizes.empty()) {
            sizes.push_back(int(loop.size() / 2));
        }
        if (dim != 2 or loop.size() < 6 or loop.size() % 2 != 0 or
            not PP::Triangulate2D(loop, sizes, pts, tris, err) or
            not PP::Domain::Make(2, pts, tris, domain, err)) {
            std::cerr << "domain: " << err << std::endl;
            return 2;
        }
    }
    const double total = domain.GetVolume();

    std::vector<double> volumes(size_t(n), total / double(n));
    if (not records["volumes"].empty()) {
        volumes = records["volumes"];
        double sum = 0.0;
        for (double v : volumes) {
            sum += v;
        }
        if (volumes.size() != size_t(n) or not (sum > 0.0)) {
            std::cerr << "cannot read " << n << " volumes from " << argv[1] << std::endl;
            return 2;
        }
        for (double& v : volumes) {
            v *= total / sum;
        }
    }

    double alpha = scalar("alpha", 0.0);
    if (method == "Halpha" and alpha < 0.0) {
        double bound = 0.0;
        if (not _PracticalAlpha(domain, q, targets, volumes, bound, err)) {
            std::cerr << err << std::endl;
            return 1;
        }
        alpha *= -bound;
    }
    if (method == "Halpha" and not (alpha > 0.0 and std::isfinite(alpha))) {
        std::cerr << "Halpha needs a positive alpha, got " << alpha << std::endl;
        return 2;
    }

    PP::DualSolver::Parameters params;
    params._volumeTolerance = scalar("volumeTolerance", 1e-10);
    params._shiftTolerance = scalar("shiftTolerance", 1e-10);
    params._maxIterations = int(scalar("maxIterations", params._maxIterations));

    // The warm start as multipliers of (q, cbar).
    const std::vector<double>& prevP = records["generators"];
    const std::vector<double>& prevLambda = records["shiftedWeights"];
    const bool haveWarm = prevP.size() == dn and prevLambda.size() == size_t(n);
    std::vector<double> warmShifts, warmWeights;
    if (haveWarm) {
        warmShifts.resize(dn);
        warmWeights.resize(size_t(n));
        for (int i = 0; i < n; ++i) {
            double w = prevLambda[size_t(i)];
            for (int c = 0; c < dim; ++c) {
                const size_t k = size_t(dim * i + c);
                const double u = prevP[k] - q[k];
                warmShifts[k] = u;
                w -= u * u + 2.0 * u * (q[k] - targets[k]);
            }
            warmWeights[size_t(i)] = w;
        }
    }

    std::vector<double> shifts, weights, moved;
    PP::DualSolver::Result res;
    bool warm = false;
    int iterations = 0;
    const auto start = std::chrono::steady_clock::now();
    if (method == "voronoi" or method == "diagram") {
        shifts.assign(dn, 0.0);
        weights.assign(size_t(n), 0.0);
        if (method == "diagram") {
            if (prevLambda.size() != size_t(n)) {
                std::cerr << "diagram needs " << n << " shiftedWeights" << std::endl;
                return 2;
            }
            weights = prevLambda;
        }
        res._status = PP::DualSolver::Status::Converged;
    } else if (method == "F") {
        // the shifted weights of a diagram with generators q are its weights
        weights = haveWarm ? prevLambda : std::vector<double>();
        warm = haveWarm;
        res = PP::VolumeSolver(params).Solve(domain, q, volumes, weights);
        iterations = res._iterations;
        if (not res.HasConverged() and haveWarm) {
            weights.clear();
            warm = false;
            res = PP::VolumeSolver(params).Solve(domain, q, volumes, weights);
            iterations += res._iterations;
        }
        shifts.assign(dn, 0.0);
    } else if (method == "centroidal") {
        // Lloyd iterations as CentroidalDiagram, except that a volume solve
        // that fails from the previous weights is retried from zero weights
        // (moving the sites can empty cells of the previous weights).
        const int maxLloyd = int(scalar("lloydIterations", 1000));
        moved = q;
        weights = haveWarm ? prevLambda : std::vector<double>();
        warm = haveWarm;
        for (int it = 0;; ++it) {
            res = PP::VolumeSolver(params).Solve(domain, moved, volumes, weights);
            iterations += res._iterations;
            if (not res.HasConverged()) {
                weights.clear();
                res = PP::VolumeSolver(params).Solve(domain, moved, volumes, weights);
                iterations += res._iterations;
            }
            if (not res.HasConverged() or it >= maxLloyd) {
                break;
            }
            double step = 0.0;
            for (int i = 0; i < n; ++i) {
                step = std::max(step, _Distance(res._diagram.GetCentroid(i), &moved[size_t(dim * i)], dim));
            }
            if (step <= 1e-10 * std::pow(total, 1.0 / double(dim))) {
                break;
            }
            moved = res._diagram.GetCells()._centroids;
        }
        shifts.assign(dn, 0.0);
    } else {
        auto solve = [&](std::vector<double>& u, std::vector<double>& w) {
            return method == "H" ? PP::JointSolver(params).Solve(domain, q, targets, volumes, u, w)
                                 : PP::SoftenedSolver(params).Solve(domain, q, targets, volumes, alpha, u, w);
        };
        if (haveWarm) {
            shifts = warmShifts;
            weights = warmWeights;
            res = solve(shifts, weights);
            iterations = res._iterations;
            warm = res.HasConverged();
        }
        if (not warm) {
            const double s = method == "H" ? 0.5 : 0.0;
            const PP::DualSolver::Result r0 = PP::MakeJointStart(domain, q, targets, volumes, s, shifts, weights);
            if (r0.HasConverged()) {
                res = solve(shifts, weights);
                iterations += res._iterations;
            } else {
                res = r0;
            }
        }
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    std::ofstream out(argv[2]);
    out.precision(17);
    out << "status " << PP::DualSolver::GetStatusString(res._status) << "\n";
    out << "warm " << (warm ? 1 : 0) << "\n";
    out << "iterations " << iterations << "\n";
    out << "seconds " << seconds << "\n";
    out << "alpha " << alpha << "\n";
    if (not res.HasConverged()) {
        std::cerr << method << ": " << PP::DualSolver::GetStatusString(res._status) << " (" << iterations
                  << " iterations) " << res._error << std::endl;
        return 1;
    }

    // Generators and shifted weights (eq:shifted-site), and the cells they give.
    std::vector<double> p(dn), lambda(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        double l = weights[size_t(i)];
        for (int c = 0; c < dim; ++c) {
            const size_t k = size_t(dim * i + c);
            p[k] = (moved.empty() ? q[k] : moved[k]) + shifts[k];
            l += shifts[k] * shifts[k] + 2.0 * shifts[k] * (q[k] - targets[k]);
        }
        lambda[size_t(i)] = l;
    }
    PP::ShiftedDiagram diagram;
    if (not _BuildDiagram(domain, p, lambda, diagram, err)) {
        std::cerr << "diagram of p: " << err << std::endl;
        return 1;
    }
    std::vector<double> V(static_cast<size_t>(n)), C(dn);
    double volumeError = 0.0, centroidError = 0.0;
    const double size = std::pow(total / double(n), 1.0 / double(dim));
    for (int i = 0; i < n; ++i) {
        V[size_t(i)] = diagram.GetVolume(i);
        for (int c = 0; c < dim; ++c) {
            C[size_t(dim * i + c)] = diagram.GetCentroid(i)[c];
        }
        volumeError = std::max(volumeError, std::abs(V[size_t(i)] - volumes[size_t(i)]) / volumes[size_t(i)]);
        if (centroids) {
            centroidError = std::max(centroidError, _Distance(diagram.GetCentroid(i), &targets[size_t(dim * i)], dim) / size);
        }
    }
    out << "volumeError " << volumeError << "\n";
    out << "centroidError " << centroidError << "\n";
    out << "empty " << diagram.GetNumEmptyCells() << "\n";
    _WriteRecord(out, "generators", p);
    _WriteRecord(out, "shiftedWeights", lambda);
    _WriteRecord(out, "volumes", V);
    _WriteRecord(out, "centroids", C);
    out << "edges";
    for (size_t f = 0; f < diagram.GetNumFacets(); ++f) {
        out << " " << diagram.GetFacet(f)._i << " " << diagram.GetFacet(f)._j;
    }
    out << "\n";
    if (scalar("polygons", 0.0) != 0.0) {
        PP::PolyMesh mesh;
        if (not PP::ComputePowerDiagram(domain, p, lambda, 30.0, mesh, err)) {
            std::cerr << "polygons: " << err << std::endl;
            return 1;
        }
        size_t offset = 0;
        for (size_t k = 0; k < mesh.GetNumPolygons(); ++k) {
            out << "poly " << mesh._polyCell[k];
            for (int v = 0; v < mesh._polySizes[k]; ++v) {
                const int a = mesh._polyVerts[offset + size_t(v)];
                for (int c = 0; c < dim; ++c) {
                    out << " " << mesh._points[size_t(dim * a + c)];
                }
            }
            out << "\n";
            offset += size_t(mesh._polySizes[k]);
        }
    }
    std::cout << method << ": " << iterations << " iterations" << (warm ? " (warm)" : "") << ", max relative volume error "
              << volumeError << ", max centroid error / cell size " << centroidError << ", " << seconds << " s"
              << std::endl;
    return 0;
}
