#include "core/gmIntegrator.h"
#include "core/softenedIntegrator.h"

#include <chrono>
#include <cmath>

namespace PP
{

bool
GMIntegrator::_Solve(
    const ParticleState& cur,
    std::vector<double>& shifts,
    std::vector<double>& weights,
    double dt,
    Result& res,
    bool forceF,
    double alpha) const
{
    const double a = alpha > 0.0 ? alpha : _options._alpha;
    std::vector<double> p, warm;
    _GetDiagram(cur, p, warm);
    if (_options._gaDiagram and not forceF) {
        // GMa: the maximizer of G_alpha at the sites, from the F solve warm-started from lambda^k, or
        // from the previous step (IntegratorOptions::_gaStart). The state holds the previous diagram at
        // the moved sites, u = p^{k-1} - q^k, and q^k - q^{k-1} = dt v^k.
        using S = IntegratorOptions::GaStart;
        const S start = dt > 0.0 ? _options._gaStart : S::FStart;
        if (start == S::FStart) {
            return SolveSoftenedDiagram(_domain, cur._positions, _volumes, a, _params._solver, warm,
                                        shifts, weights, res);
        }
        const int dim = _GetDimension();
        std::vector<double> u0(cur._positions.size(), 0.0), w0(warm.size());
        for (size_t i = 0; i < warm.size(); ++i) {
            double uu = 0.0;
            for (int c = 0; c < dim; ++c) {
                const size_t k = size_t(dim) * i + size_t(c);
                u0[k] = start == S::PrevDiagram ? cur._shifts[k]
                        : start == S::PrevShift ? cur._shifts[k] + dt * cur._velocities[k]
                                                : 0.0;
                uu += u0[k] * u0[k];
            }
            // The shifted weights lambda = w + |u|^2 of the previous diagram are kept.
            w0[i] = warm[i] - uu;
        }
        return SolveSoftenedDiagram(_domain, cur._positions, _volumes, a, _params._solver, warm,
                                    shifts, weights, res, &u0, &w0, &_fallbacks);
    }
    // Warm-started from lambda^k; if that fails (e.g. after a large motion), from zero weights.
    VolumeSolver solver(_params._solver);
    res._iterations = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        weights = attempt == 0 ? warm : std::vector<double>();
        res._solve = solver.Solve(_domain, cur._positions, _volumes, weights);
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
    shifts.assign(cur._positions.size(), 0.0);
    return true;
}

Integrator::Result
GMIntegrator::Initialize(ParticleState& state) const
{
    Result res;
    ParticleState next;
    std::vector<double> shifts, weights;
    if (not _Prepare(state, next, res) or not _Solve(next, shifts, weights, 0.0, res)) {
        return res;
    }
    next._shifts = shifts;
    next._weights = weights;
    _Finish(res._solve._diagram, next, res);
    res._converged = true;
    state = std::move(next);
    return res;
}

int
GMIntegrator::_ReflectWalls(ParticleState& state, const std::vector<double>& previous) const
{
    const int dim = _GetDimension();
    int count = 0;
    for (size_t i = 0; i < _volumes.size(); ++i) {
        double* q = &state._positions[size_t(dim) * i];
        double* v = &state._velocities[size_t(dim) * i];
        if (_boundary.Evaluate(q) < 0.0) {
            continue;
        }
        ++count;
        double proj[3], n[3], mirror[3], len = 0.0;
        _boundary.Project(q, proj);
        for (int k = 0; k < dim; ++k) {
            n[k] = q[k] - proj[k];  // outward
            len += n[k] * n[k];
        }
        len = std::sqrt(len);
        double vn = 0.0;
        for (int k = 0; k < dim; ++k) {
            n[k] = len > 0.0 ? n[k] / len : 0.0;
            mirror[k] = 2.0 * proj[k] - q[k];
            vn += v[k] * n[k];
        }
        if (len > 0.0 and _boundary.Evaluate(mirror) < 0.0) {
            for (int k = 0; k < dim; ++k) {
                q[k] = mirror[k];
                v[k] -= 2.0 * vn * n[k];
            }
        } else {
            // A corner (or a point on the boundary): back to the position before the step, reversed.
            for (int k = 0; k < dim; ++k) {
                v[k] = -v[k];
                q[k] = previous[size_t(dim) * i + size_t(k)];
            }
        }
    }
    return count;
}

bool
GMIntegrator::Measure(const ParticleState& state, FlowMeasures& measures, std::string& err) const
{
    Result res;
    ParticleState s;
    std::vector<double> shifts, weights;
    if (not _Prepare(state, s, res)) {
        err = res._error;
        return false;
    }
    // With _fallback, a failed G_alpha solve is measured on the diagram of F, as Step does.
    if (not _Solve(s, shifts, weights, 0.0, res) and
        not (_options._fallback and _options._gaDiagram and _Solve(s, shifts, weights, 0.0, res, true))) {
        err = res._error;
        return false;
    }
    measures = _Measure(res._solve._diagram, s);
    return true;
}

Integrator::Result
GMIntegrator::Step(ParticleState& state, double dt) const
{
    if (_options._scheme != IntegratorOptions::Scheme::Explicit) {
        return _ImplicitStep(state, dt);
    }
    Result res;
    ParticleState cur;
    if (not _Prepare(state, cur, res)) {
        return res;
    }
    const std::vector<double> startVelocities = cur._velocities;
    std::vector<double> shifts, weights;
    // Before the gravity update: the start of PrevShift uses the velocities v^k that moved the sites.
    const auto solveStart = std::chrono::steady_clock::now();
    // With _fallback (GMa only), a failed G_alpha solve falls back to the diagram of F at q^k, and the step
    // is a step of GM (gain 1): the potential of that step is the one of GM, not of GMa.
    bool fellBack = false;
    std::string failed;
    if (not _Solve(cur, shifts, weights, dt, res)) {
        if (not (_options._fallback and _options._gaDiagram)) {
            return res;
        }
        failed = res._status;
        const int iterations = res._iterations;
        if (not _Solve(cur, shifts, weights, dt, res, true)) {
            return res;
        }
        res._iterations += iterations;
        res._fallback = 1;
        fellBack = true;
    }
    res._diagramSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - solveStart).count();
    _ApplyGravity(cur._velocities, dt);
    const ShiftedDiagram& diagram = res._solve._diagram;
    const std::vector<double>& q = cur._positions;
    const std::vector<double>& c = diagram.GetCells()._centroids;
    // The centroid residual of the diagram solved at the sites q^k, before the motion.
    double residual = 0.0, gap = 0.0, meanGap = 0.0;
    _CentroidResidual(diagram, q, residual, gap, meanGap);
    const size_t m = q.size();
    // The negated gradient of the potential: kappa (Q + R) for GM, kappa (Q + (1 + alpha) R) for GMa.
    const double gain = _options._gaDiagram and not fellBack ? 1.0 + _options._alpha : 1.0;
    const double force = _options._stiffness * gain * dt;
    ParticleState next;
    next._positions.resize(m);
    next._velocities.resize(m);
    next._pressures = cur._pressures;
    for (size_t k = 0; k < m; ++k) {
        next._velocities[k] = cur._velocities[k] + force * (c[k] - q[k]);
    }
    if (not ApplyViscosity(diagram, next._velocities, dt, res._error)) {
        return res;
    }
    for (size_t k = 0; k < m; ++k) {
        next._positions[k] = q[k] + dt * next._velocities[k];
    }
    if (_options._reflectWalls) {
        res._numProjected = _ReflectWalls(next, q);
    }
    // The state at the start of the step, on the diagram solved for it.
    res._startMeasures = _MeasureStart(diagram, cur, startVelocities, next._velocities);
    res._hasStartMeasures = true;
    _SetDiagram(next, diagram.GetGenerators(), diagram.GetShiftedWeights());
    _Finish(diagram, next, res);
    _SetCentroidResidual(residual, gap, meanGap, res);
    res._converged = true;
    if (fellBack) {
        res._status = failed + "; F used";
    }
    state = std::move(next);
    return res;
}

Integrator::Result
GMIntegrator::_ImplicitStep(ParticleState& state, double dt) const
{
    Result res;
    ParticleState cur;
    if (not _Prepare(state, cur, res)) {
        return res;
    }
    if (not _options._gaDiagram or not (_options._alpha > 0.0)) {
        res._error = "the implicit schemes need the diagram of G_alpha (--gadiagram) and alpha > 0";
        return res;
    }
    const size_t m = cur._positions.size();
    const std::vector<double> startVelocities = cur._velocities;
    _ApplyGravity(cur._velocities, dt);
    const std::vector<double>& q = cur._positions;
    const std::vector<double>& v = cur._velocities;
    const bool bdf2 = _options._scheme == IntegratorOptions::Scheme::Bdf2 and cur._prevPositions.size() == m and
                      cur._prevVelocities.size() == m and std::abs(cur._prevDt - dt) <= 1e-12 * dt;
    // The predictor qhat and the effective step H of the implicit equation q = qhat + H^2 f(q).
    std::vector<double> qhat(m);
    for (size_t k = 0; k < m; ++k) {
        qhat[k] = bdf2 ? (4.0 * q[k] - cur._prevPositions[k]) / 3.0 +
                             (2.0 * dt / 9.0) * (4.0 * v[k] - cur._prevVelocities[k])
                       : q[k] + dt * v[k];
    }
    const double H = bdf2 ? 2.0 * dt / 3.0 : dt;
    const double alpha = _options._alpha;
    const double r = (1.0 + 1.0 / alpha) * _options._stiffness * H * H;
    if (not (r < 1.0)) {
        res._error = "the time step is above the bound of the implicit step (r = " + std::to_string(r) +
                     " >= 1, i.e. dt >= " + std::to_string((bdf2 ? 1.5 : 1.0) / std::sqrt((1.0 + 1.0 / alpha) *
                                                                                            _options._stiffness)) +
                     ")";
        return res;
    }
    const double alphaStep = (1.0 - r) / (1.0 / alpha + r);
    const double gamma = alpha * r / (1.0 + alpha * r);
    // The G_alpha' solve at qhat, started from the previous diagram re-expressed at qhat.
    ParticleState pred = cur;
    pred._positions = qhat;
    std::vector<double> p, lambda;
    _GetDiagram(cur, p, lambda);
    _SetDiagram(pred, p, lambda);
    std::vector<double> shifts, weights;
    const auto solveStart = std::chrono::steady_clock::now();
    if (not _Solve(pred, shifts, weights, dt, res, false, alphaStep)) {
        return res;
    }
    res._diagramSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - solveStart).count();
    const ShiftedDiagram& diagram = res._solve._diagram;
    const std::vector<double>& c = diagram.GetCells()._centroids;
    double residual = 0.0, gap = 0.0, meanGap = 0.0;
    _CentroidResidual(diagram, qhat, residual, gap, meanGap);
    ParticleState next;
    next._positions.resize(m);
    next._velocities.resize(m);
    next._pressures = cur._pressures;
    for (size_t k = 0; k < m; ++k) {
        next._positions[k] = qhat[k] + gamma * (c[k] - qhat[k]);
        next._velocities[k] = bdf2 ? (3.0 * next._positions[k] - 4.0 * q[k] + cur._prevPositions[k]) / (2.0 * dt)
                                   : (next._positions[k] - q[k]) / dt;
    }
    if (_options._reflectWalls) {
        res._numProjected = _ReflectWalls(next, q);
    }
    next._prevPositions = q;
    next._prevVelocities = startVelocities;
    next._prevDt = dt;
    _SetDiagram(next, diagram.GetGenerators(), diagram.GetShiftedWeights());
    _Finish(diagram, next, res);
    _SetCentroidResidual(residual, gap, meanGap, res);
    // The energy of the returned time level, K(v^{k+1}) + kappa Phi_alpha(q^{k+1}), with one more solve (the
    // diagram of the step is solved at qhat, with alpha'). The gaps of the result stay those of the step.
    std::string err;
    if (not Measure(next, res._measures, err)) {
        res._error = "the energy measure failed: " + err;
        return res;
    }
    res._hasStartMeasures = false;
    res._converged = true;
    res._status = std::string("Converged") + (bdf2 ? " (BDF2" : " (backward Euler") + ", alpha' " +
                  std::to_string(alphaStep) + ", gamma " + std::to_string(gamma) + ")";
    state = std::move(next);
    return res;
}

} // namespace PP
