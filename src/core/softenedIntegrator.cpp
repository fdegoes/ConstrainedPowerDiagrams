#include "core/softenedIntegrator.h"
#include "core/domain.h"
#include "core/geometry.h"

#include <algorithm>
#include <cmath>

namespace PP
{

bool
PracticalAlpha(
    const Domain& domain,
    const std::vector<double>& q,
    const std::vector<double>& targets,
    const std::vector<double>& volumes,
    double& bound,
    std::string& err)
{
    const int dim = domain.GetDimension();
    const int n = int(volumes.size());
    DualSolver::Parameters fParams;
    fParams._volumeTolerance = 1e-12;
    fParams._maxIterations = 200;
    std::vector<double> w0;
    const DualSolver::Result r0 = VolumeSolver(fParams).Solve(domain, q, volumes, w0);
    if (not r0.HasConverged() and not (r0._volumeResidual <= 1e-10)) {
        err = std::string("volume solve at q: ") + DualSolver::GetStatusString(r0._status);
        return false;
    }
    std::vector<double> e(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        e[size_t(i)] = std::sqrt(ComputeDistance2(r0._diagram.GetCentroid(i), &targets[size_t(dim * i)], dim));
    }
    bound = HUGE_VAL;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            if (e[size_t(i)] + e[size_t(j)] > 0.0) {
                const double d = std::sqrt(ComputeDistance2(&q[size_t(dim * i)], &q[size_t(dim * j)], dim));
                bound = std::min(bound, d / (e[size_t(i)] + e[size_t(j)]));
            }
        }
    }
    return true;
}

bool
SolveSoftenedDiagram(
    const Domain& domain,
    const std::vector<double>& q,
    const std::vector<double>& volumes,
    double alpha,
    const DualSolver::Parameters& params,
    const std::vector<double>& lambda,
    std::vector<double>& shifts,
    std::vector<double>& weights,
    Integrator::Result& res,
    const std::vector<double>* startShifts,
    const std::vector<double>* startWeights,
    int* fallbacks)
{
    res._iterations = 0;
    if (startShifts and startWeights) {
        // From the given multipliers, without the F solve.
        shifts = *startShifts;
        weights = *startWeights;
        SoftenedSolver solver(params);
        res._solve = solver.Solve(domain, q, q, volumes, alpha, shifts, weights);
        res._iterations += res._solve._iterations;
        res._status = DualSolver::GetStatusString(res._solve._status);
        if (res._solve.HasConverged()) {
            return true;
        }
        if (fallbacks) {
            ++*fallbacks;
        }
    }
    // From u = 0 and the weights of F at q^k (lambda), warm-started from lambda^k; if the warm start
    // fails (e.g. after a large motion), from zero weights.
    for (int attempt = 0; attempt < 2; ++attempt) {
        shifts.clear();
        weights = attempt == 0 ? lambda : std::vector<double>();
        res._solve = MakeJointStart(domain, q, q, volumes, 0.0, shifts, weights);
        res._iterations += res._solve._iterations;
        if (res._solve.HasConverged()) {
            break;
        }
    }
    res._status = DualSolver::GetStatusString(res._solve._status);
    if (not res._solve.HasConverged()) {
        res._error = res._solve._error;
        return false;
    }
    SoftenedSolver solver(params);
    res._solve = solver.Solve(domain, q, q, volumes, alpha, shifts, weights);
    res._status = DualSolver::GetStatusString(res._solve._status);
    res._iterations += res._solve._iterations;
    if (not res._solve.HasConverged()) {
        res._error = res._solve._error;
        return false;
    }
    return true;
}

bool
SoftenedIntegrator::_Solve(
    const ParticleState& cur,
    std::vector<double>& shifts,
    std::vector<double>& weights,
    Result& res) const
{
    std::vector<double> p, lambda;
    _GetDiagram(cur, p, lambda);
    return SolveSoftenedDiagram(_domain, cur._positions, _volumes, _options._alpha, _params._solver, lambda, shifts,
                                weights, res);
}

Integrator::Result
SoftenedIntegrator::Initialize(ParticleState& state) const
{
    Result res;
    if (not std::isfinite(_options._alpha) or not (_options._alpha > 0.0)) {
        res._error = "The softened integrator needs a finite stiffness alpha > 0.";
        return res;
    }
    ParticleState next;
    std::vector<double> shifts, weights;
    // Start from a centroidal diagram, at which the shifts and thus the force vanish.
    if (not _Prepare(state, next, res) or not _MakeCentroidal(next, res)) {
        return res;
    }
    if (not _Solve(next, shifts, weights, res)) {
        return res;
    }
    next._shifts = shifts;
    next._weights = weights;
    _Finish(res._solve._diagram, next, res);
    res._converged = true;
    state = std::move(next);
    return res;
}

bool
SoftenedIntegrator::Measure(const ParticleState& state, FlowMeasures& measures, std::string& err) const
{
    Result res;
    ParticleState s;
    std::vector<double> shifts, weights;
    if (not _Prepare(state, s, res) or not _Solve(s, shifts, weights, res)) {
        err = res._error;
        return false;
    }
    measures = _Measure(res._solve._diagram, s);
    return true;
}

Integrator::Result
SoftenedIntegrator::Step(ParticleState& state, double dt) const
{
    Result res;
    ParticleState cur;
    if (not _Prepare(state, cur, res)) {
        return res;
    }
    const std::vector<double> startVelocities = cur._velocities;
    _ApplyGravity(cur._velocities, dt);
    std::vector<double> shifts, weights;
    if (not _Solve(cur, shifts, weights, res)) {
        return res;
    }
    const int dim = _GetDimension();
    const std::vector<double>& q = cur._positions;
    const size_t m = q.size();
    const double force = _options._stiffness * (1.0 + 1.0 / _options._alpha) * dt;
    ParticleState next;
    next._positions.resize(m);
    next._velocities.resize(m);
    next._pressures = cur._pressures;
    std::vector<double> generators(m), lambda(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        double l = weights[i];
        for (int c = 0; c < dim; ++c) {
            const size_t k = size_t(dim) * i + size_t(c);
            next._velocities[k] = cur._velocities[k] - force * shifts[k];
            generators[k] = q[k] + shifts[k];
            l += shifts[k] * shifts[k];
        }
        lambda[i] = l;
    }
    if (not ApplyViscosity(res._solve._diagram, next._velocities, dt, res._error)) {
        return res;
    }
    for (size_t k = 0; k < m; ++k) {
        next._positions[k] = q[k] + dt * next._velocities[k];
    }
    // The centroid residual of the diagram solved at the sites q^k, before the motion.
    double residual = 0.0, gap = 0.0, meanGap = 0.0;
    _CentroidResidual(res._solve._diagram, cur._positions, residual, gap, meanGap);
    // The state at the start of the step, on the diagram solved for it.
    res._startMeasures = _MeasureStart(res._solve._diagram, cur, startVelocities, next._velocities);
    res._hasStartMeasures = true;
    _SetDiagram(next, generators, lambda);
    _Finish(res._solve._diagram, next, res);
    _SetCentroidResidual(residual, gap, meanGap, res);
    res._converged = true;
    state = std::move(next);
    return res;
}

} // namespace PP
