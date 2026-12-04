#include "core/powerParticlesIntegrator.h"
#include "core/domain.h"
#include "core/powerCells.h"
#include "core/shiftedDiagram.h"
#include "core/softenedIntegrator.h"
#include "core/sparseCholesky.h"
#include "core/spdSolver.h"

#include <Eigen/Dense>
#include <Eigen/SparseCore>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace PP
{

namespace
{

using Triplets = std::vector<Eigen::Triplet<double>>;

// Facets of the 2015 code's operators: shared by two cells of positive
// measure, with distinct generators.
bool
_IsOperatorFacet(const PowerCells::Facet& F, double length)
{
    return F._area > 0.0 and length > 0.0;
}

// (x - b) . v
double
_Dot(const double* x, const double* b, const double* v, int dim)
{
    double s = 0.0;
    for (int c = 0; c < dim; ++c) {
        s += (x[c] - b[c]) * v[c];
    }
    return s;
}

// Radius of the ball of volume V.
double
_BallRadius(double V, int dim)
{
    return dim == 2 ? std::sqrt(V / M_PI) : std::cbrt(3.0 * V / (4.0 * M_PI));
}

// Solves the SPD system A x = b (lower triangle read) with sparse Cholesky, or
// with conjugate gradients to the relative residual 1e-10 (kind Pcg; Cholesky
// if they do not get there); false if A is not positive definite.
bool
_SolveSPD(int n, const Triplets& entries, const Eigen::VectorXd& b, Eigen::VectorXd& x,
          SpdSolver::Kind kind = SpdSolver::Kind::Cholesky)
{
    Eigen::SparseMatrix<double> A(n, n);
    A.setFromTriplets(entries.begin(), entries.end());
    if (kind == SpdSolver::Kind::Pcg) {
        SpdSolver pcg;
        pcg.SetKind(SpdSolver::Kind::Pcg, 1e-10, 10000);
        pcg.compute(A);
        if (pcg.info() == Eigen::Success) {
            x = pcg.solve(b);
            const double r = (A.selfadjointView<Eigen::Lower>() * x - b).norm();
            if (pcg.info() == Eigen::Success and x.allFinite() and r <= 1e-10 * b.norm()) {
                return true;
            }
        }
    }
    SparseCholesky llt;
    llt.compute(A);
    if (llt.info() != Eigen::Success) {
        return false;
    }
    x = llt.solve(b);
    return x.allFinite();
}

} // namespace

PowerParticlesIntegrator::PowerParticlesIntegrator(
    const Domain& domain,
    std::vector<double> volumes,
    const Parameters& params,
    const IntegratorOptions& options)
    : Integrator(domain, std::move(volumes), params, options), _boundary(domain)
{ }

double
PowerParticlesIntegrator::_GetRegularization() const
{
    if (_options._regularization >= 0.0) {
        return _options._regularization;
    }
    return _GetDimension() == 2 ? 1e-8 : 1e-6;
}

bool
PowerParticlesIntegrator::_Build(
    const std::vector<double>& q,
    const std::vector<double>& w,
    ShiftedDiagram& diagram,
    std::string& err) const
{
    const std::vector<double> zeros(q.size(), 0.0);
    return diagram.Build(_domain, q, q, zeros, w, err);
}

void
PowerParticlesIntegrator::ComputeDivergence(
    const ShiftedDiagram& diagram,
    const std::vector<double>& velocities,
    std::vector<double>& divergence) const
{
    const int dim = _GetDimension();
    const std::vector<double>& g = diagram.GetGenerators();
    divergence.assign(_volumes.size(), 0.0);
    for (size_t f = 0; f < diagram.GetNumFacets(); ++f) {
        const PowerCells::Facet& F = diagram.GetFacet(f);
        const double l = diagram.GetGeneratorDistance(f);
        if (not _IsOperatorFacet(F, l)) {
            continue;
        }
        const double star = F._area / l;
        const double* b = F._centroid.data();
        const double* gi = &g[size_t(dim) * F._i];
        const double* gj = &g[size_t(dim) * F._j];
        const double* vi = &velocities[size_t(dim) * F._i];
        const double* vj = &velocities[size_t(dim) * F._j];
        // dV_i/dg_j . v_j - dV_j/dg_i . v_i for cell i, and the converse for j.
        const double t = star * (_Dot(gj, b, vj, dim) - _Dot(gi, b, vi, dim));
        divergence[F._i] += t;
        divergence[F._j] -= t;
    }
    // Free surface: the ball of radius R_i about g_i moves with the generator, so its
    // arcs add dV_i/dg_i . v_i = |S_i| / R_i (b_S - g_i) . v_i.
    for (size_t k = 0; k < diagram.GetNumSurfaces(); ++k) {
        const PowerCells::Surface& S = diagram.GetSurface(k);
        const double R = diagram.GetSurfaceRadius(k);
        if (not (R > 0.0)) {
            continue;
        }
        const double* gi = &g[size_t(dim) * S._i];
        divergence[S._i] -= S._area / R * _Dot(gi, S._centroid.data(), &velocities[size_t(dim) * S._i], dim);
    }
}

void
PowerParticlesIntegrator::ComputeGradient(
    const ShiftedDiagram& diagram,
    const std::vector<double>& pressures,
    std::vector<double>& gradient) const
{
    const int dim = _GetDimension();
    const std::vector<double>& g = diagram.GetGenerators();
    gradient.assign(g.size(), 0.0);
    for (size_t f = 0; f < diagram.GetNumFacets(); ++f) {
        const PowerCells::Facet& F = diagram.GetFacet(f);
        const double l = diagram.GetGeneratorDistance(f);
        if (not _IsOperatorFacet(F, l)) {
            continue;
        }
        const double star = F._area / l;
        const double* b = F._centroid.data();
        const double dp = pressures[F._i] - pressures[F._j];
        for (int c = 0; c < dim; ++c) {
            gradient[size_t(dim) * F._i + c] += star * (g[size_t(dim) * F._i + c] - b[c]) * dp;
            gradient[size_t(dim) * F._j + c] += star * (g[size_t(dim) * F._j + c] - b[c]) * (-dp);
        }
    }
    // Free surface: the adjoint of the arc terms of ComputeDivergence(), with the
    // air pressure 0.
    for (size_t k = 0; k < diagram.GetNumSurfaces(); ++k) {
        const PowerCells::Surface& S = diagram.GetSurface(k);
        const double R = diagram.GetSurfaceRadius(k);
        if (not (R > 0.0)) {
            continue;
        }
        for (int c = 0; c < dim; ++c) {
            gradient[size_t(dim) * S._i + c] +=
                S._area / R * (g[size_t(dim) * S._i + c] - S._centroid[c]) * pressures[S._i];
        }
    }
}

bool
PowerParticlesIntegrator::_ApplyPressure(const ShiftedDiagram& diagram, ParticleState& state, double dt,
                                         Result& res) const
{
    const int dim = _GetDimension();
    const int n = int(_volumes.size());
    const std::vector<double>& lambda = diagram.GetShiftedWeights();
    const double eps = _GetRegularization();

    std::vector<double> divergence;
    ComputeDivergence(diagram, state._velocities, divergence);

    // rho_i = mass / volume, mass = Vbar (unit rest density).
    std::vector<double> rho(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        const double V = diagram.GetVolume(i);
        rho[i] = V > 0.0 ? _volumes[i] / V : 1.0;
    }
    std::vector<double> diag(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        diag[i] = eps * diagram.GetVolume(i);
    }
    Triplets L;
    for (size_t f = 0; f < diagram.GetNumFacets(); ++f) {
        const PowerCells::Facet& F = diagram.GetFacet(f);
        const double l = diagram.GetGeneratorDistance(f);
        if (not _IsOperatorFacet(F, l)) {
            continue;
        }
        const double dij = 0.5 * (l + (lambda[F._i] - lambda[F._j]) / l);
        const double dji = 0.5 * (l + (lambda[F._j] - lambda[F._i]) / l);
        double ratio = (dij + dji) / (rho[F._i] * dij + rho[F._j] * dji);
        if (ratio < 0.0) {
            ratio = 2.0 / (rho[F._i] + rho[F._j]);
        }
        const double val = dt * (F._area / l) * ratio;
        diag[F._i] += val;
        diag[F._j] += val;
        L.emplace_back(std::max(F._i, F._j), std::min(F._i, F._j), -val);
    }
    // Free surface: Dirichlet p = 0 on the arcs, as the fluid-air facets of the
    // 2015 code, with the air as the mirror site at 2 R_i and density 0.
    for (size_t k = 0; k < diagram.GetNumSurfaces(); ++k) {
        const PowerCells::Surface& S = diagram.GetSurface(k);
        const double R = diagram.GetSurfaceRadius(k);
        if (R > 0.0) {
            diag[S._i] += dt * S._area / (R * rho[S._i]);
        }
    }
    Eigen::VectorXd b(n);
    for (int i = 0; i < n; ++i) {
        L.emplace_back(i, i, diag[i]);
        b[i] = -divergence[i];
    }
    Eigen::VectorXd p;
    if (not _SolveSPD(n, L, b, p, _params._solver._linearSolver)) {
        res._error = "The pressure Laplacian is not positive definite.";
        return false;
    }
    state._pressures.assign(p.data(), p.data() + n);

    std::vector<double> gradient;
    ComputeGradient(diagram, state._pressures, gradient);
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < dim; ++c) {
            state._velocities[size_t(dim) * i + c] -= dt * gradient[size_t(dim) * i + c] / _volumes[i];
        }
    }
    return true;
}

void
PowerParticlesIntegrator::_RemapVelocities(const ShiftedDiagram& diagram, ParticleState& state, double beta) const
{
    // J_i minimizes sum_j (A_ij / l_ij) |v_j - v_i - J (q_j - q_i)|^2 over the neighbours j of cell i,
    // i.e. J_i = B_i M_i^{-1} with M_i = sum w dq dq^T and B_i = sum w dv dq^T, exact for linear fields.
    const int dim = _GetDimension();
    const int n = int(_volumes.size());
    const std::vector<double>& q = state._positions;
    const std::vector<double>& g = diagram.GetGenerators();
    const std::vector<double>& v = state._velocities;
    std::vector<Eigen::MatrixXd> M(size_t(n), Eigen::MatrixXd::Zero(dim, dim));
    std::vector<Eigen::MatrixXd> B(size_t(n), Eigen::MatrixXd::Zero(dim, dim));
    for (size_t f = 0; f < diagram.GetNumFacets(); ++f) {
        const PowerCells::Facet& F = diagram.GetFacet(f);
        const double l = diagram.GetGeneratorDistance(f);
        if (not _IsOperatorFacet(F, l)) {
            continue;
        }
        Eigen::VectorXd dq(dim), dv(dim);
        for (int c = 0; c < dim; ++c) {
            dq[c] = g[size_t(dim) * F._j + c] - g[size_t(dim) * F._i + c];
            dv[c] = v[size_t(dim) * F._j + c] - v[size_t(dim) * F._i + c];
        }
        const double w = F._area / l;
        // The pair contributes (dq, dv) to i and (-dq, -dv) to j, with the same outer products.
        M[F._i] += w * dq * dq.transpose();
        M[F._j] += w * dq * dq.transpose();
        B[F._i] += w * dv * dq.transpose();
        B[F._j] += w * dv * dq.transpose();
    }
    std::vector<double> remapped = v;
    for (int i = 0; i < n; ++i) {
        Eigen::LDLT<Eigen::MatrixXd> ldlt(M[i]);
        if (ldlt.info() != Eigen::Success or not (ldlt.vectorD().minCoeff() > 0.0)) {
            continue;  // fewer than dim independent neighbours: no remap
        }
        const Eigen::MatrixXd J = ldlt.solve(B[i].transpose()).transpose();
        const double* c = diagram.GetCentroid(i);
        Eigen::VectorXd d(dim);
        for (int k = 0; k < dim; ++k) {
            d[k] = beta * (c[k] - q[size_t(dim) * i + k]);
        }
        const Eigen::VectorXd dv = J * d;
        for (int k = 0; k < dim; ++k) {
            remapped[size_t(dim) * i + k] += dv[k];
        }
    }
    state._velocities = std::move(remapped);
}

void
PowerParticlesIntegrator::_Advect(const ShiftedDiagram& diagram, ParticleState& state, double dt, Result& res) const
{
    const int dim = _GetDimension();
    const double beta = _options._centroidBlend;
    if (_options._remapVelocities) {
        _RemapVelocities(diagram, state, beta);
    }
    for (size_t i = 0; i < _volumes.size(); ++i) {
        double* q = &state._positions[size_t(dim) * i];
        const double* c = diagram.GetCentroid(int(i));
        const double* v = &state._velocities[size_t(dim) * i];
        double prev[3], next[3];
        for (int k = 0; k < dim; ++k) {
            prev[k] = q[k] + beta * (c[k] - q[k]);
            next[k] = prev[k] + dt * v[k];
        }
        if (_boundary.Evaluate(next) >= 0.0) {
            double proj[3], dir[3];
            _boundary.Project(next, proj);
            double len = 0.0;
            for (int k = 0; k < dim; ++k) {
                dir[k] = proj[k] - next[k];
                len += dir[k] * dir[k];
            }
            len = std::sqrt(len);
            const double r = _BallRadius(_volumes[i], dim);
            for (int k = 0; k < dim; ++k) {
                next[k] = proj[k] + (len > 0.0 ? r * dir[k] / len : 0.0);
            }
            ++res._numProjected;
        }
        const double* target = _boundary.Evaluate(next) < 0.0 ? next : prev;
        std::copy(target, target + dim, q);
    }
}

bool
PowerParticlesIntegrator::_SolveWeights(ParticleState& state, ShiftedDiagram& diagram, Result& res) const
{
    const int dim = _GetDimension();
    const int n = int(_volumes.size());
    const double eps = _GetRegularization();
    const std::vector<double>& q = state._positions;
    std::vector<double>& w = state._weights;
    // The 2015 code restarts from zero weights (the Voronoi diagram). With a free surface, zero
    // weights are empty balls: the solve is warm-started from the weights of the step, and
    // restarted from the isolated ball of each volume, w_i = R_i^2, if they leave an empty cell.
    auto isolated = [&]() { w = GetDefaultWeights(_domain, _volumes); };
    if (not _domain.HasFreeSurface()) {
        w.assign(size_t(n), 0.0);
    } else if (w.size() != size_t(n)) {
        isolated();
    }
    if (not _Build(q, w, diagram, res._error)) {
        return false;
    }
    if (_domain.HasFreeSurface() and diagram.GetNumEmptyCells() > 0) {
        isolated();
        if (not _Build(q, w, diagram, res._error)) {
            return false;
        }
    }
    auto valid = [&](const ShiftedDiagram& d) { return d.GetNumEmptyCells() == 0; };
    if (not valid(diagram)) {
        res._error = "The power diagram of the advected particles has empty cells.";
        return false;
    }
    // Tolerance of the 2015 code: cap_tolerance N (volume of the largest
    // ball)^2, the ball of the largest particle radius.
    const double vmax = *std::max_element(_volumes.begin(), _volumes.end());
    const double tol = _options._weightTolerance * n * vmax * vmax;
    for (int iter = 0; iter < _options._weightIterations; ++iter) {
        Eigen::VectorXd rhs(n);
        for (int i = 0; i < n; ++i) {
            rhs[i] = _volumes[i] - diagram.GetVolume(i);
        }
        if (rhs.squaredNorm() < tol) {
            break;
        }
        std::vector<double> diag(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) {
            diag[i] = eps * diagram.GetVolume(i);
        }
        Triplets H;
        for (size_t f = 0; f < diagram.GetNumFacets(); ++f) {
            const PowerCells::Facet& F = diagram.GetFacet(f);
            const double l = diagram.GetGeneratorDistance(f);
            if (not _IsOperatorFacet(F, l)) {
                continue;
            }
            const double val = 0.5 * F._area / l;
            diag[F._i] += val;
            diag[F._j] += val;
            H.emplace_back(std::max(F._i, F._j), std::min(F._i, F._j), -val);
        }
        for (size_t k = 0; k < diagram.GetNumSurfaces(); ++k) {
            const double R = diagram.GetSurfaceRadius(k);
            if (R > 0.0) {
                diag[diagram.GetSurface(k)._i] += 0.5 * diagram.GetSurface(k)._area / R;  // free surface
            }
        }
        for (int i = 0; i < n; ++i) {
            H.emplace_back(i, i, diag[i]);
        }
        Eigen::VectorXd x;
        if (not _SolveSPD(n, H, rhs, x, _params._solver._linearSolver)) {
            res._error = "The weight Hessian is not positive definite.";
            return false;
        }
        ++res._iterations;
        // w += x, halving (w -= x / 2) up to 3 times while a cell is empty.
        for (int i = 0; i < n; ++i) {
            w[i] += x[i];
        }
        ShiftedDiagram trial;
        bool ok = _Build(q, w, trial, res._error) and valid(trial);
        for (int attempt = 0; attempt < 3 and not ok; ++attempt) {
            x *= 0.5;
            for (int i = 0; i < n; ++i) {
                w[i] -= x[i];
            }
            ok = _Build(q, w, trial, res._error) and valid(trial);
        }
        if (not ok) {
            res._error = "A Newton step of the weights empties a cell.";
            return false;
        }
        diagram = std::move(trial);
    }
    return true;
}

Integrator::Result
PowerParticlesIntegrator::Initialize(ParticleState& state) const
{
    Result res;
    ParticleState next;
    if (not _Prepare(state, next, res) or not _MakeCentroidal(next, res)) {
        return res;
    }
    ShiftedDiagram diagram;
    if (not _Build(next._positions, next._weights, diagram, res._error)) {
        return res;
    }
    _Finish(diagram, next, res);
    res._converged = true;
    state = std::move(next);
    return res;
}

bool
PowerParticlesIntegrator::_SolveGaDiagram(ParticleState& state, ShiftedDiagram& diagram, Result& res) const
{
    std::vector<double> p, lambda, shifts, weights;
    _GetDiagram(state, p, lambda);
    bool solved = false;
    if (_options._fDiagram) {
        // From the previous diagram at the sites (its shifts and weights), without an F solve; with
        // _acceptCapped, the last iterate when the iteration cap stops it.
        shifts = state._shifts;
        weights = state._weights;
        SoftenedSolver solver(_params._solver);
        res._solve = solver.Solve(_domain, state._positions, state._positions, _volumes, _options._alpha, shifts,
                                  weights);
        res._iterations = res._solve._iterations;
        res._status = DualSolver::GetStatusString(res._solve._status);
        solved = res._solve.HasConverged() or
                 (_options._acceptCapped and res._solve._status == DualSolver::Status::MaxIterations);
        if (not solved and _options._acceptCapped) {
            res._error = res._solve._error;
            return false;
        }
    }
    // Otherwise (or if the previous diagram is not a good start), from u = 0 and an F solve.
    if (not solved) {
        const int before = res._iterations;
        if (not SolveSoftenedDiagram(_domain, state._positions, _volumes, _options._alpha, _params._solver, lambda,
                                     shifts, weights, res)) {
            return false;
        }
        res._iterations += before;
    }
    diagram = res._solve._diagram;
    if (diagram.GetNumEmptyCells() > 0) {
        res._error = "The G_alpha diagram of the particles has empty cells.";
        return false;
    }
    state._shifts = std::move(shifts);
    state._weights = std::move(weights);
    return true;
}

bool
PowerParticlesIntegrator::_SolveFDiagram(ParticleState& next, ShiftedDiagram& diagram, Result& res) const
{
    // The maximizer of F at the sites, no shifts, warm-started from the power weights lambda = w + |u|^2
    // of the state; from zero weights if that fails.
    std::vector<double> p, lambda;
    _GetDiagram(next, p, lambda);
    VolumeSolver solver(_params._solver);
    for (int attempt = 0; attempt < 2; ++attempt) {
        next._weights = attempt == 0 ? lambda : std::vector<double>();
        res._solve = solver.Solve(_domain, next._positions, _volumes, next._weights);
        res._iterations += res._solve._iterations;
        if (res._solve.HasConverged() or
            (_options._acceptCapped and res._solve._status == DualSolver::Status::MaxIterations)) {
            break;
        }
    }
    res._status = DualSolver::GetStatusString(res._solve._status);
    const bool capped = _options._acceptCapped and res._solve._status == DualSolver::Status::MaxIterations;
    if (not res._solve.HasConverged() and not capped) {
        res._error = res._solve._error;
        return false;
    }
    next._shifts.assign(next._positions.size(), 0.0);
    diagram = res._solve._diagram;
    return true;
}

bool
PowerParticlesIntegrator::_ResetDiagram(ParticleState& next, ShiftedDiagram& diagram, Result& res) const
{
    next._shifts.assign(next._positions.size(), 0.0);
    next._weights = GetDefaultWeights(_domain, _volumes);
    if (not _Build(next._positions, next._weights, diagram, res._error)) {
        return false;
    }
    if (diagram.GetNumEmptyCells() > 0) {
        res._error = "The reset diagram of the particles has empty cells.";
        return false;
    }
    return true;
}

Integrator::Result
PowerParticlesIntegrator::Step(ParticleState& state, double dt) const
{
    Result res;
    ParticleState next;
    if (not _Prepare(state, next, res)) {
        return res;
    }
    ShiftedDiagram diagram;
    std::string fallbackStatus;  // with _fallback: why the step's diagram is not the intended one
    const auto solveStart = std::chrono::steady_clock::now();
    if (_options._gaDiagram or _options._fDiagram) {
        // The diagram of the step: the maximizer of G_alpha at the sites, with its shifts, or of F (no
        // shifts). With _fallback, a failed G_alpha solve falls back to F, and a failed F solve to the
        // reset diagram (no solve).
        res._iterations = 0;
        bool ok = _options._gaDiagram ? _SolveGaDiagram(next, diagram, res) : _SolveFDiagram(next, diagram, res);
        std::string failed;
        if (not ok and _options._fallback and _options._gaDiagram) {
            failed = "G_alpha: " + res._status + " (" + res._error + ")";
            res._fallback = 1;
            res._error.clear();
            ok = _SolveFDiagram(next, diagram, res);
        }
        if (not ok and _options._fallback) {
            failed += (failed.empty() ? "" : "; ") + std::string("F: ") + res._status + " (" + res._error + ")";
            res._fallback = 2;
            res._error.clear();
            ok = _ResetDiagram(next, diagram, res);
        }
        if (not ok) {
            return res;
        }
        if (res._fallback > 0) {
            fallbackStatus = failed + (res._fallback == 1 ? "; F used" : "; reset diagram used");
        }
    } else {
        // The diagram of the step: the sites with their weights, no shifts (the
        // power weights w + |u|^2 of the state).
        std::vector<double> p, lambda;
        _GetDiagram(next, p, lambda);
        next._shifts.assign(next._positions.size(), 0.0);
        next._weights = lambda;
        if (not _Build(next._positions, next._weights, diagram, res._error)) {
            return res;
        }
        if (diagram.GetNumEmptyCells() > 0) {
            res._error = "The power diagram of the particles has empty cells.";
            return res;
        }
    }
    res._diagramSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - solveStart).count();
    // The residual of the step's diagram at its sites q^k, before the pressure and the advection.
    double residual = 0.0, gap = 0.0, meanGap = 0.0;
    _CentroidResidual(diagram, next._positions, residual, gap, meanGap);
    _ApplyGravity(next._velocities, dt);
    if (not _ApplyPressure(diagram, next, dt, res)) {
        return res;
    }
    _Advect(diagram, next, dt, res);
    if (_options._gaDiagram or _options._fDiagram) {
        // No weight solve: the next step solves G_alpha (or F) at the advected sites, and the state holds
        // the diagram of this step at them (u = p - q, w = lambda - |u|^2), as the softened integrator.
        _SetDiagram(next, diagram.GetGenerators(), diagram.GetShiftedWeights());
    } else if (not _SolveWeights(next, diagram, res)) {
        return res;
    }
    _Finish(diagram, next, res);
    _SetCentroidResidual(residual, gap, meanGap, res);
    // Converged when the volumes are within the 2015 tolerance (or, with
    // tolerance 0, when the fixed number of Newton steps was done).
    res._converged = true;
    res._status = res._fallback > 0 ? fallbackStatus : std::string("Converged");
    state = std::move(next);
    return res;
}

} // namespace PP
