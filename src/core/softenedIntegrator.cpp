#include "core/softenedIntegrator.h"
#include "core/domain.h"

#include <cmath>

namespace PP
{

bool
SoftenedIntegrator::_Solve(
    const ParticleState& cur,
    std::vector<double>& shifts,
    std::vector<double>& weights,
    Result& res) const
{
    const std::vector<double>& q = cur._positions;
    std::vector<double> p;
    _GetDiagram(cur, p, weights);
    res._solve = MakeJointStart(_domain, q, q, _volumes, 0.0, shifts, weights);
    res._status = DualSolver::GetStatusString(res._solve._status);
    if (not res._solve.HasConverged()) {
        res._error = res._solve._error;
        return false;
    }
    SoftenedSolver solver(_params._solver);
    res._solve = solver.Solve(_domain, q, q, _volumes, _options._alpha, shifts, weights);
    res._status = DualSolver::GetStatusString(res._solve._status);
    res._iterations = res._solve._iterations;
    if (not res._solve.HasConverged()) {
        res._error = res._solve._error;
        return false;
    }
    return true;
}

Integrator::Result
SoftenedIntegrator::Initialize(ParticleState& state) const
{
    Result res;
    ParticleState next;
    std::vector<double> shifts, weights;
    // As the constrained integrator, start from a centroidal diagram, at which
    // the shifts and thus the force vanish.
    if (not _Prepare(state, next, res) or not _MakeCentroidal(next, res)) {
        return res;
    }
    if (std::isinf(_options._alpha)) {
        // The constrained potential: the centroidal diagram itself (generators = particles), or,
        // with a free surface, the particles at the centroids of the diagram of the input.
        if (_domain.HasFreeSurface() and not _MoveToCentroids(next, res._error)) {
            return res;
        }
        ShiftedDiagram diagram;
        if (not _BuildDiagram(next, diagram, res._error)) {
            return res;
        }
        _Finish(diagram, next, res);
        res._converged = true;
        state = std::move(next);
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
    if (not _Prepare(state, s, res)) {
        err = res._error;
        return false;
    }
    if (std::isinf(_options._alpha)) {
        ShiftedDiagram diagram;
        if (not _BuildDiagram(s, diagram, err)) {
            return false;
        }
        measures = _Measure(diagram, s);
        return true;
    }
    if (not _Solve(s, shifts, weights, res)) {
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
    if (std::isinf(_options._alpha)) {
        if (not _options._softenedImplicitEuler) {
            res._error = "alpha = infinity needs the backward Euler step.";
            return res;
        }
        // The constrained potential: the state's own diagram, whose centroids are the particles.
        ShiftedDiagram diagram;
        if (not _BuildDiagram(cur, diagram, res._error)) {
            return res;
        }
        ParticleState start = cur;
        start._velocities = startVelocities;
        res._startMeasures = _Measure(diagram, start);
        return _ImplicitEulerStep(state, cur, res, dt);
    }
    // The midpoint and backward Euler steps solve their own projection; the solve at q^k below only
    // measures the energy of the state for them (IntegratorOptions::_measureStartEnergy).
    const bool implicitStep = _options._softenedMidpoint or _options._softenedImplicitEuler;
    auto implicit = [&](Result r) {
        r._iterations = 0;
        r._error.clear();
        return _options._softenedMidpoint ? _MidpointStep(state, cur, r, dt) : _ImplicitEulerStep(state, cur, r, dt);
    };
    if (implicitStep and not _options._measureStartEnergy) {
        return implicit(res);
    }
    if (not _Solve(cur, shifts, weights, res)) {
        if (implicitStep) {
            return implicit(Result());
        }
        return res;
    }
    {
        // The state at the start of the step on the diagram solved for it.
        ParticleState start = cur;
        start._velocities = startVelocities;
        res._startMeasures = _Measure(res._solve._diagram, start);
    }
    if (implicitStep) {
        return implicit(res);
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
            next._positions[k] = q[k] + dt * next._velocities[k];
            generators[k] = q[k] + shifts[k];
            l += shifts[k] * shifts[k];
        }
        lambda[i] = l;
    }
    _SetDiagram(next, generators, lambda);
    _Finish(res._solve._diagram, next, res);
    res._converged = true;
    state = std::move(next);
    return res;
}

Integrator::Result
SoftenedIntegrator::_MidpointStep(ParticleState& state, const ParticleState& cur, Result res, double dt) const
{
    const int dim = _GetDimension();
    const std::vector<double>& q = cur._positions;
    const std::vector<double>& v = cur._velocities;
    const size_t m = q.size();
    const double alpha = _options._alpha, kappa = _options._stiffness;
    const double b = 1.0 + 1.0 / alpha;
    const double h = b * kappa * dt * dt / 4.0;
    if (not (h < 1.0)) {
        res._converged = false;
        res._error = "The midpoint step needs (1 + 1/alpha) kappa dt^2 < 4.";
        return res;
    }
    // b' and zeta of eq:flow-midpoint-projection.
    const double g = b / (1.0 - h), r = (1.0 + alpha) * kappa * dt * dt / 4.0;
    // G_alpha' with sites and targets at a and 1 + 1/alpha' = b': its centroids are Proj_C(b' a)
    // (eq:regularized-projection), i.e. the softened solve of the explicit step at the predicted
    // midpoint with the softer alpha' = 1 / (g - 1) (alpha' -> 3 as alpha -> infinity at kappa dt^2 = 1).
    // The physical alpha would put the targets (g - 1/alpha) a far outside C.
    const double alphaSolve = 1.0 / (g - 1.0);
    std::vector<double> sites(m);
    for (size_t k = 0; k < m; ++k) {
        sites[k] = q[k] + 0.5 * dt * v[k];
    }
    const std::vector<double>& targets = sites;
    std::vector<double> generators, shifts, weights;
    _GetDiagram(cur, generators, weights);
    res._solve = MakeJointStart(_domain, sites, targets, _volumes, 0.0, shifts, weights);
    if (not res._solve.HasConverged()) {
        weights.clear();
        shifts.clear();
        res._solve = MakeJointStart(_domain, sites, targets, _volumes, 0.0, shifts, weights);
    }
    if (res._solve.HasConverged()) {
        res._solve = SoftenedSolver(_params._solver).Solve(_domain, sites, targets, _volumes, alphaSolve, shifts, weights);
    }
    res._status = DualSolver::GetStatusString(res._solve._status);
    res._iterations += res._solve._iterations;
    res._converged = false;
    if (not res._solve.HasConverged()) {
        res._error = res._solve._error;
        return res;
    }
    ParticleState next;
    next._positions.resize(m);
    next._velocities.resize(m);
    next._pressures = cur._pressures;
    std::vector<double> nextGenerators(m), lambda(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        double l = weights[i];
        for (int a = 0; a < dim; ++a) {
            const size_t k = size_t(dim) * i + size_t(a);
            const double c = targets[k] - shifts[k] / alphaSolve;  // u = alpha' (targets - c)
            const double mid = (sites[k] + r * c) / (1.0 + r);
            next._positions[k] = 2.0 * mid - q[k];
            next._velocities[k] = v[k] + (1.0 + alpha) * kappa * dt * (c - mid);
            nextGenerators[k] = sites[k] + shifts[k];
            l += shifts[k] * shifts[k] + 2.0 * shifts[k] * (sites[k] - targets[k]);
        }
        lambda[i] = l;
    }
    // The diagram of the midpoint solve, re-expressed at the new particles; Step() measures the
    // energy of each state with its own H_alpha solve.
    _SetDiagram(next, nextGenerators, lambda);
    ShiftedDiagram diagram;
    if (not _BuildDiagram(next, diagram, res._error)) {
        return res;
    }
    _Finish(diagram, next, res);
    res._converged = true;
    state = std::move(next);
    return res;
}

Integrator::Result
SoftenedIntegrator::_ImplicitEulerStep(ParticleState& state, const ParticleState& cur, Result res, double dt) const
{
    const int dim = _GetDimension();
    const std::vector<double>& q = cur._positions;
    const std::vector<double>& v = cur._velocities;
    const size_t m = q.size();
    const double alpha = _options._alpha, kappa = _options._stiffness;
    const bool constrained = std::isinf(alpha);
    const double b = constrained ? 1.0 : 1.0 + 1.0 / alpha;
    const double x = kappa * dt * dt;
    // kappa dt^2 = 1 with the constrained potential: the linear objective (a volume solve).
    const bool linear = constrained and std::abs(1.0 - x) < 1e-12;
    res._converged = false;
    if (not linear and not (b * x < 1.0)) {
        res._error = "The backward Euler step needs (1 + 1/alpha) kappa dt^2 < 1 (or <= 1 for alpha = infinity).";
        return res;
    }
    std::vector<double> predicted(m);
    for (size_t k = 0; k < m; ++k) {
        predicted[k] = q[k] + dt * v[k];
    }
    std::vector<double> generators, shifts, weights;
    _GetDiagram(cur, generators, weights);
    std::vector<double> c(m);
    if (linear) {
        // argmax over C of sum V qp . c: the centroids of the diagram of qp with the volumes.
        res._solve = VolumeSolver(_params._solver).Solve(_domain, predicted, _volumes, weights);
        if (not res._solve.HasConverged()) {
            weights.clear();
            res._solve = VolumeSolver(_params._solver).Solve(_domain, predicted, _volumes, weights);
        }
        shifts.assign(m, 0.0);
    } else {
        // Proj_C(g qp) as H_alpha' with sites = targets = qp, 1 + 1/alpha' = g.
        const double g = b / (1.0 - b * x);
        const double alphaSolve = 1.0 / (g - 1.0);
        res._solve = MakeJointStart(_domain, predicted, predicted, _volumes, 0.0, shifts, weights);
        if (not res._solve.HasConverged()) {
            weights.clear();
            shifts.clear();
            res._solve = MakeJointStart(_domain, predicted, predicted, _volumes, 0.0, shifts, weights);
        }
        if (res._solve.HasConverged()) {
            res._solve =
                SoftenedSolver(_params._solver).Solve(_domain, predicted, predicted, _volumes, alphaSolve, shifts, weights);
        }
        if (res._solve.HasConverged()) {
            for (size_t k = 0; k < m; ++k) {
                c[k] = predicted[k] - shifts[k] / alphaSolve;  // u = alpha' (qp - c)
            }
        }
    }
    res._status = DualSolver::GetStatusString(res._solve._status);
    res._iterations += res._solve._iterations;
    if (not res._solve.HasConverged()) {
        res._error = res._solve._error;
        return res;
    }
    if (linear) {
        c = res._solve._diagram.GetCells()._centroids;
    }
    const double r = constrained ? 0.0 : (1.0 + alpha) * x;
    ParticleState next;
    next._positions.resize(m);
    next._velocities.resize(m);
    next._pressures = cur._pressures;
    std::vector<double> nextGenerators(m), lambda(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        double l = weights[i];
        for (int a = 0; a < dim; ++a) {
            const size_t k = size_t(dim) * i + size_t(a);
            next._positions[k] = constrained ? c[k] : (predicted[k] + r * c[k]) / (1.0 + r);
            next._velocities[k] = (next._positions[k] - q[k]) / dt;
            nextGenerators[k] = predicted[k] + shifts[k];
            l += shifts[k] * shifts[k];  // sites = targets
        }
        lambda[i] = l;
    }
    _SetDiagram(next, nextGenerators, lambda);
    ShiftedDiagram diagram;
    if (not _BuildDiagram(next, diagram, res._error)) {
        return res;
    }
    _Finish(diagram, next, res);
    res._converged = true;
    state = std::move(next);
    return res;
}

} // namespace PP
