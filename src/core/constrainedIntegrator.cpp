#include "core/constrainedIntegrator.h"
#include "core/domain.h"

#include <Eigen/Dense>

namespace PP
{

std::vector<CutCellSide>
ConstrainedIntegrator::_FindCutCellSides(const ShiftedDiagram& diagram)
{
    // Facets of round-off measure (e.g. the zero-length facets that split a
    // vertex shared by four cells) are not dual edges.
    double total = 0.0;
    for (size_t f = 0; f < diagram.GetNumFacets(); ++f) {
        total += diagram.GetFacet(f)._area;
    }
    const double minArea = 1e-9 * total / double(std::max<size_t>(1, diagram.GetNumFacets()));
    std::vector<std::pair<int, int>> edges;
    edges.reserve(diagram.GetNumFacets());
    for (size_t f = 0; f < diagram.GetNumFacets(); ++f) {
        const auto& F = diagram.GetFacet(f);
        if (F._area > minArea and diagram.GetGeneratorDistance(f) > 0.0) {
            edges.emplace_back(F._i, F._j);
        }
    }
    return FindCutCellSides(int(diagram.GetNumSites()), edges);
}

bool
ConstrainedIntegrator::_ProjectVelocities(const ShiftedDiagram& diagram, ParticleState& state) const
{
    const int dim = _GetDimension();
    const int n = int(_volumes.size());
    const std::vector<CutCellSide> sides = _FindCutCellSides(diagram);
    // The normals: rows of dim n values, the dilation, the translations, then
    // one localized homothety per side.
    const int m = 1 + dim + int(sides.size());
    std::vector<std::vector<double>> rows(size_t(m), std::vector<double>(size_t(dim * n), 0.0));
    for (int i = 0; i < n; ++i) {
        const double* p = diagram.GetGenerator(i);
        for (int c = 0; c < dim; ++c) {
            rows[0][size_t(dim * i + c)] = p[c];
            rows[size_t(1 + c)][size_t(dim * i + c)] = 1.0;
        }
    }
    for (size_t l = 0; l < sides.size(); ++l) {
        const double* pc = diagram.GetGenerator(sides[l]._cut);
        for (int i : sides[l]._side) {
            const double* p = diagram.GetGenerator(i);
            for (int c = 0; c < dim; ++c) {
                rows[size_t(1 + dim) + l][size_t(dim * i + c)] = p[c] - pc[c];
            }
        }
    }
    // Vbar-weighted normal equations G gamma = r.
    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(m, m);
    Eigen::VectorXd r = Eigen::VectorXd::Zero(m);
    const std::vector<double>& v = state._velocities;
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < dim; ++c) {
            const size_t k = size_t(dim * i + c);
            for (int a = 0; a < m; ++a) {
                r[a] += _volumes[size_t(i)] * rows[size_t(a)][k] * v[k];
                for (int b = 0; b < m; ++b) {
                    G(a, b) += _volumes[size_t(i)] * rows[size_t(a)][k] * rows[size_t(b)][k];
                }
            }
        }
    }
    const Eigen::LDLT<Eigen::MatrixXd> ldlt(G);
    if (ldlt.info() != Eigen::Success) {
        return false;
    }
    const Eigen::VectorXd gamma = ldlt.solve(r);
    for (size_t k = 0; k < state._velocities.size(); ++k) {
        for (int a = 0; a < m; ++a) {
            state._velocities[k] -= gamma[a] * rows[size_t(a)][k];
        }
    }
    return true;
}

Integrator::Result
ConstrainedIntegrator::Initialize(ParticleState& state) const
{
    Result res;
    ParticleState next;
    if (not _Prepare(state, next, res) or not _MakeCentroidal(next, res)) {
        return res;
    }
    ShiftedDiagram diagram;
    if (not _BuildDiagram(next, diagram, res._error)) {
        return res;
    }
    if (_options._velocityProjection != IntegratorOptions::VelocityProjection::None and
        not _ProjectVelocities(diagram, next)) {
        res._error = "The projection of the initial velocities is singular.";
        return res;
    }
    _Finish(diagram, next, res);
    res._converged = true;
    state = std::move(next);
    return res;
}

Integrator::Result
ConstrainedIntegrator::Step(ParticleState& state, double dt) const
{
    return StepWithGauge(state, dt);
}

ConstrainedIntegrator::StepResult
ConstrainedIntegrator::StepWithGauge(ParticleState& state, double dt) const
{
    StepResult res;
    ParticleState cur;
    if (not _Prepare(state, cur, res)) {
        return res;
    }
    const std::vector<double> startVelocities = cur._velocities;
    _ApplyGravity(cur._velocities, dt);
    const int dim = _GetDimension();
    const std::vector<double>& q = cur._positions;
    const size_t m = q.size();
    std::vector<double> generators, lambda;
    _GetDiagram(cur, generators, lambda);
    // The cut cells of the dual graph of the generators and their sides, one
    // branch gauge each (latex/flow.tex, eq:flow-line-constraint-arm).
    ShiftedDiagram current;
    if (not _BuildDiagram(cur, current, res._error)) {
        return res;
    }
    const std::vector<CutCellSide> sides = _FindCutCellSides(current);
    {
        // The state at the start of the step on its own diagram.
        ParticleState start = cur;
        start._velocities = startVelocities;
        res._startMeasures = _Measure(current, start);
    }

    // Prediction of eq:flow-shake-step-pred with the potential scaled by kappa = _stiffness, and the
    // force f of IntegratorOptions::_constrainedPotential:
    //   quantization  f = q - p at the current generators p, so that the gauge only corrects the
    //                 remainder (s - kappa dt^2 along p): the same discrete equation, with a
    //                 prediction close to its solution instead of one dilated by kappa dt^2;
    //   volume        f = c0 - q, with c0 the centroids of the particles' own diagram;
    //   softened      f = -(1 + 1/alpha) u_alpha, the shifts of G_alpha with sites and targets at q.
    // With theta = _newmarkTheta > 0 (quantization only), the prediction holds the explicit part
    // (1 - 2 theta) f + theta f_prev of the force, and the implicit part theta kappa dt^2 (q+ - p+),
    // with p+ = q + u, folds into G_alpha: the new particles are a - u / alpha - gauge, with
    // targets a = (pred - beta q) / (1 - beta) and 1 / alpha = beta / (1 - beta), beta = theta kappa dt^2.
    using Potential = IntegratorOptions::ConstrainedPotential;
    const double kappa = _options._stiffness;
    const double theta = _options._newmarkTheta;
    std::vector<double> weights = lambda;
    std::vector<double> force(m);
    auto fail = [&](const DualSolver::Result& r) {
        res._solve = r;
        res._status = DualSolver::GetStatusString(r._status);
        res._error = r._error;
        return res;
    };
    if (theta > 0.0 and _options._constrainedPotential != Potential::Quantization) {
        res._error = "The Newmark weight needs the quantization potential.";
        return res;
    }
    if (_options._correction != IntegratorOptions::ConstrainedCorrection::Shake) {
        if (theta > 0.0 or _options._constrainedPotential != Potential::Quantization or _options._predictionForm or
            _options._sitesAtPrediction) {
            res._error = "The projections need the quantization potential, theta = 0 and the default form.";
            return res;
        }
        return _ProjectionStep(state, cur, generators, lambda, dt, res);
    }
    if (_options._constrainedPotential == Potential::Volume) {
        VolumeSolver volumeSolver(_params._solver);
        const DualSolver::Result vr = volumeSolver.Solve(_domain, q, _volumes, weights);
        if (not vr.HasConverged()) {
            return fail(vr);
        }
        const std::vector<double>& c0 = vr._diagram.GetCells()._centroids;
        for (size_t k = 0; k < m; ++k) {
            force[k] = c0[k] - q[k];
        }
    } else if (_options._constrainedPotential == Potential::Softened) {
        std::vector<double> us, ws = lambda;
        DualSolver::Result sr = MakeJointStart(_domain, q, q, _volumes, 0.0, us, ws);
        if (sr.HasConverged()) {
            sr = SoftenedSolver(_params._solver).Solve(_domain, q, q, _volumes, _options._alpha, us, ws);
        }
        if (not sr.HasConverged()) {
            return fail(sr);
        }
        for (size_t k = 0; k < m; ++k) {
            force[k] = -(1.0 + 1.0 / _options._alpha) * us[k];
        }
    } else {
        for (size_t k = 0; k < m; ++k) {
            force[k] = q[k] - generators[k];
        }
    }
    const std::vector<double>& previous = cur._forces;
    std::vector<double> predicted(m);
    for (size_t k = 0; k < m; ++k) {
        predicted[k] = q[k] + dt * cur._velocities[k] +
                       kappa * dt * dt * ((1.0 - 2.0 * theta) * force[k] + theta * previous[k]);
    }
    const double beta = theta * kappa * dt * dt;
    if (beta >= 1.0) {
        res._error = "The Newmark step needs theta kappa dt^2 < 1.";
        return res;
    }
    const double invAlpha = beta / (1.0 - beta);
    std::vector<double> targets = predicted;
    if (theta > 0.0) {
        for (size_t k = 0; k < m; ++k) {
            targets[k] = (predicted[k] - beta * q[k]) / (1.0 - beta);
        }
    }

    // The form with sites and targets at q' = q^k + dt v^k and the known term kappa dt^2 q^k as a
    // linear term of the objective (the force kappa q^k of eq:flow-continuous, whose gauge part is
    // in the correction along p^k).
    std::vector<double> linear;
    if (_options._predictionForm) {
        if (theta > 0.0 or _options._constrainedPotential != Potential::Quantization) {
            res._error = "The prediction form needs the quantization potential and theta = 0.";
            return res;
        }
        linear.resize(m);
        for (size_t k = 0; k < m; ++k) {
            targets[k] = q[k] + dt * cur._velocities[k];
            linear[k] = kappa * dt * dt * q[k];
        }
    }
    std::vector<double> shifts;
    const std::vector<double>& sites = (_options._sitesAtPrediction or _options._predictionForm) ? targets : q;
    res._solve = MakeJointStart(_domain, sites, targets, _volumes, 0.0, shifts, weights);
    if (not res._solve.HasConverged()) {
        // The warm start, the shifted weights of the generators p, may leave empty cells at the
        // sites q when p and q differ; start the volume solve again from zero weights (the
        // Voronoi cells of q, none empty).
        weights.clear();
        shifts.clear();
        res._solve = MakeJointStart(_domain, sites, targets, _volumes, 0.0, shifts, weights);
    }
    res._status = DualSolver::GetStatusString(res._solve._status);
    if (not res._solve.HasConverged()) {
        res._error = res._solve._error;
        return res;
    }
    ConstrainedJointSolver solver(_params._solver);
    if (theta > 0.0) {
        solver.SetSoftening(1.0 / invAlpha);
    }
    solver.SetLinearTerm(linear);
    res._solve = solver.Solve(_domain, sites, targets, _volumes, generators, sides, shifts, weights, res._gauge);
    res._status = DualSolver::GetStatusString(res._solve._status);
    res._iterations = res._solve._iterations;
    if (not res._solve.HasConverged()) {
        res._error = res._solve._error;
        return res;
    }

    const double s = res._gauge._dilation;
    const std::vector<double>& t = res._gauge._translation;
    if (_params._solver._log != nullptr) {
        *_params._solver._log << "  gauge: dilation " << s << "  translation";
        for (double x : t) {
            *_params._solver._log << " " << x;
        }
        *_params._solver._log << "  sides " << sides.size();
        for (size_t l = 0; l < sides.size(); ++l) {
            *_params._solver._log << "  (cut " << sides[l]._cut << ", " << sides[l]._side.size() << " cells, s_B "
                                  << res._gauge._arms[l] << ")";
        }
        *_params._solver._log << std::endl;
    }
    // Arm term of the correction: s_B (p_i - p_{c_B}) for i in B_B.
    std::vector<double> arms(m, 0.0);
    for (size_t l = 0; l < sides.size(); ++l) {
        const double sB = res._gauge._arms[l];
        const int cut = sides[l]._cut;
        for (int i : sides[l]._side) {
            for (int c = 0; c < dim; ++c) {
                arms[size_t(dim) * i + c] += sB * (generators[size_t(dim) * i + c] - generators[size_t(dim) * cut + c]);
            }
        }
    }
    ParticleState next;
    next._positions.resize(m);
    next._velocities.resize(m);
    next._pressures = cur._pressures;
    next._forces = force;
    std::vector<double> nextGenerators(m), nextLambda(weights.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        double l = weights[i];
        for (int c = 0; c < dim; ++c) {
            const size_t k = size_t(dim) * i + size_t(c);
            next._positions[k] = targets[k] + (linear.empty() ? 0.0 : linear[k]) - invAlpha * shifts[k] -
                                 s * generators[k] - t[c] - arms[k];
            next._velocities[k] = (next._positions[k] - q[k]) / dt;
            nextGenerators[k] = sites[k] + shifts[k];
            l += shifts[k] * shifts[k] + 2.0 * shifts[k] * (sites[k] - targets[k]);
        }
        nextLambda[i] = l;
    }
    _SetDiagram(next, nextGenerators, nextLambda);
    ShiftedDiagram diagram;
    if (not _BuildDiagram(next, diagram, res._error)) {
        return res;
    }
    if (_options._velocityProjection == IntegratorOptions::VelocityProjection::EveryStep and
        not _ProjectVelocities(diagram, next)) {
        res._error = "The projection of the velocities is singular.";
        return res;
    }
    _Finish(diagram, next, res);
    res._converged = true;
    state = std::move(next);
    return res;
}

ConstrainedIntegrator::StepResult
ConstrainedIntegrator::_ProjectionStep(
    ParticleState& state,
    const ParticleState& cur,
    const std::vector<double>& generators,
    const std::vector<double>& lambda,
    double dt,
    StepResult res) const
{
    using Correction = IntegratorOptions::ConstrainedCorrection;
    const int dim = _GetDimension();
    const std::vector<double>& q = cur._positions;
    const size_t m = q.size();
    const size_t n = _volumes.size();
    const double kappa = _options._stiffness;
    using Force = IntegratorOptions::ProjectionForce;
    const bool quantization = _options._projectionForce == Force::Quantization;
    double alpha = _options._projectionAlpha > 0.0 ? _options._projectionAlpha
                                                   : 1.0 / ((kappa > 0.0 ? kappa : 1.0) * dt * dt);
    // The interior point o of C: every centroid at the domain centroid.
    std::vector<double> center(size_t(dim), 0.0);
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) {
        total += _volumes[i];
        for (int c = 0; c < dim; ++c) {
            center[size_t(c)] += _volumes[i] * q[dim * i + c];
        }
    }
    for (double& x : center) {
        x /= total;
    }
    // S2 = sum_i Vbar_i |q_i - o|^2: the generators alpha (z - c) = alpha lambda n have the spread of
    // the particles for alpha = S2 / lambda (n ~ (c - o) / S2 for a nearly centroidal diagram).
    double S2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        for (int a = 0; a < dim; ++a) {
            const double d = q[dim * i + a] - center[size_t(a)];
            S2 += _volumes[i] * d * d;
        }
    }
    const bool adaptiveAlpha = quantization and not (_options._projectionAlpha > 0.0);
    if (adaptiveAlpha and _lastLambda > 0.0) {
        alpha = S2 / _lastLambda;
    }
    // The generators p brought to the frame of the particles c by the Vbar-weighted least-squares
    // homothety p ~ a c + b: phat = (p - b) / a. False if a <= 0.
    auto toParticleFrame = [&](const std::vector<double>& gen, const std::vector<double>& c0, std::vector<double>& phat,
                               double& scale, std::vector<double>& shift) {
        std::vector<double> cm(size_t(dim), 0.0), pm(size_t(dim), 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (int a = 0; a < dim; ++a) {
                cm[size_t(a)] += _volumes[i] * c0[dim * i + a] / total;
                pm[size_t(a)] += _volumes[i] * gen[dim * i + a] / total;
            }
        }
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < n; ++i) {
            for (int a = 0; a < dim; ++a) {
                const size_t k = dim * i + a;
                num += _volumes[i] * (c0[k] - cm[size_t(a)]) * (gen[k] - pm[size_t(a)]);
                den += _volumes[i] * (c0[k] - cm[size_t(a)]) * (c0[k] - cm[size_t(a)]);
            }
        }
        scale = num / den;
        if (not (scale > 0.0)) {
            return false;
        }
        shift.resize(size_t(dim));
        for (int a = 0; a < dim; ++a) {
            shift[size_t(a)] = pm[size_t(a)] - scale * cm[size_t(a)];
        }
        phat.resize(m);
        for (size_t i = 0; i < n; ++i) {
            for (int a = 0; a < dim; ++a) {
                phat[dim * i + a] = (gen[dim * i + a] - shift[size_t(a)]) / scale;
            }
        }
        return true;
    };
    // Normal of C at the centroids c of the diagram of generators p, scaled as the gradient of the
    // gauge function of C about o.
    auto normal = [&](const std::vector<double>& p, const std::vector<double>& c, std::vector<double>& nrm) {
        std::vector<double> mean(size_t(dim), 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (int a = 0; a < dim; ++a) {
                mean[size_t(a)] += _volumes[i] * p[dim * i + a] / total;
            }
        }
        double D = 0.0;
        nrm.assign(m, 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (int a = 0; a < dim; ++a) {
                const size_t k = dim * i + a;
                nrm[k] = p[k] - mean[size_t(a)];
                D += _volumes[i] * nrm[k] * (c[k] - center[size_t(a)]);
            }
        }
        if (not (D > 0.0)) {
            return false;
        }
        for (double& x : nrm) {
            x /= D;
        }
        return true;
    };

    // The projection Proj_C(z): G_alpha with sites q and targets z - q / alpha, warm-started from the
    // generators p and shifted weights l of the last solve (the current diagram at first).
    std::vector<double> p = generators, l = lambda;
    std::vector<double> c(m);
    auto fail = [&](const DualSolver::Result& r) {
        res._solve = r;
        res._status = DualSolver::GetStatusString(r._status);
        res._error = r._error;
        return res;
    };
    // The first guess of the projection: the particles advected along their velocities, so that
    // z - cLast is close to the normal offset z - Proj_C(z) (the tangential motion dt v does not
    // enter the generators).
    std::vector<double> cLast(m);
    for (size_t k = 0; k < m; ++k) {
        cLast[k] = q[k] + dt * cur._velocities[k];
    }
    const std::vector<double> cAdvected = cLast;
    auto project = [&](const std::vector<double>& z, double& lam) {
        std::vector<double> targets(m), u(m), w(n);
        for (size_t k = 0; k < m; ++k) {
            targets[k] = z[k] - q[k] / alpha;
        }
        {
            // The generators alpha (z - c) of the solution, with c the last projection, at the
            // prescribed volumes: the start of the G_alpha solve.
            std::vector<double> guess(m), weights = l;
            for (size_t k = 0; k < m; ++k) {
                guess[k] = alpha * (z[k] - cLast[k]);
            }
            DualSolver::Result vr = VolumeSolver(_params._solver).Solve(_domain, guess, _volumes, weights);
            if (not vr.HasConverged()) {
                weights.clear();
                vr = VolumeSolver(_params._solver).Solve(_domain, guess, _volumes, weights);
            }
            if (vr.HasConverged()) {
                p = guess;
                l = weights;
            }
        }
        for (size_t i = 0; i < n; ++i) {
            double x = l[i];
            for (int a = 0; a < dim; ++a) {
                const size_t k = dim * i + a;
                u[k] = p[k] - q[k];
                x -= u[k] * u[k] + 2.0 * u[k] * (q[k] - targets[k]);
            }
            w[i] = x;
        }
        DualSolver::Result r = SoftenedSolver(_params._solver).Solve(_domain, q, targets, _volumes, alpha, u, w);
        if (not r.HasConverged()) {
            // Start again from the volume solve at the sites.
            u.clear();
            w.clear();
            r = MakeJointStart(_domain, q, targets, _volumes, 0.0, u, w);
            if (r.HasConverged()) {
                r = SoftenedSolver(_params._solver).Solve(_domain, q, targets, _volumes, alpha, u, w);
            }
        }
        res._iterations += r._iterations;
        if (not r.HasConverged()) {
            return r;
        }
        lam = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double x = w[i];
            for (int a = 0; a < dim; ++a) {
                const size_t k = dim * i + a;
                c[k] = targets[k] - u[k] / alpha;
                p[k] = q[k] + u[k];
                x += u[k] * u[k] + 2.0 * u[k] * (q[k] - targets[k]);
                lam += _volumes[i] * (z[k] - c[k]) * (c[k] - center[size_t(a)]);
            }
            l[i] = x;
        }
        cLast = c;
        return r;
    };

    // The prediction: with the dilation force kappa q (eq:flow-shake-step-pred; its normal part
    // -kappa p^k is absorbed by the correction), or with the quantization force kappa (q - phat),
    // phat the generators in the frame of the particles, which pushes the prediction outside C by
    // kappa dt^2 times the generator offset only.
    std::vector<double> predicted(m);
    std::vector<double> phat;
    if (quantization) {
        double scale = 0.0;
        std::vector<double> shift;
        if (not toParticleFrame(generators, q, phat, scale, shift)) {
            res._error = "The generators are not a positive homothety of the particles.";
            return res;
        }
        // f = q - phat without its Vbar-weighted components along the normal at q^k (the centred
        // generators) and the translations, which SHAKE absorbs into its gauge: with them, the
        // normal part -|q - phat|^2 / |phat| of the force pulls the prediction inside C.
        const int nb = 1 + dim;
        std::vector<std::vector<double>> basis(size_t(nb), std::vector<double>(m, 0.0));
        std::vector<double> pmean(size_t(dim), 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (int a = 0; a < dim; ++a) {
                pmean[size_t(a)] += _volumes[i] * phat[dim * i + a] / total;
            }
        }
        for (size_t i = 0; i < n; ++i) {
            for (int a = 0; a < dim; ++a) {
                basis[0][dim * i + a] = phat[dim * i + a] - pmean[size_t(a)];
                basis[size_t(1 + a)][dim * i + a] = 1.0;
            }
        }
        Eigen::MatrixXd Gm = Eigen::MatrixXd::Zero(nb, nb);
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(nb);
        for (size_t k = 0; k < m; ++k) {
            const double V = _volumes[k / size_t(dim)];
            for (int a = 0; a < nb; ++a) {
                rhs[a] += V * basis[size_t(a)][k] * (q[k] - phat[k]);
                for (int b = 0; b < nb; ++b) {
                    Gm(a, b) += V * basis[size_t(a)][k] * basis[size_t(b)][k];
                }
            }
        }
        const Eigen::VectorXd coef = Gm.ldlt().solve(rhs);
        for (size_t k = 0; k < m; ++k) {
            double f = q[k] - phat[k];
            for (int a = 0; a < nb; ++a) {
                f -= coef[a] * basis[size_t(a)][k];
            }
            phat[k] = q[k] - f;  // so that q - phat is the tangential force
        }
    }
    double push = 0.0, offset = 0.0;
    for (size_t k = 0; k < m; ++k) {
        predicted[k] = q[k] + dt * cur._velocities[k] + kappa * dt * dt * (quantization ? q[k] - phat[k] : q[k]);
        const size_t i = k / size_t(dim);
        push += _volumes[i] * kappa * dt * dt * (quantization ? q[k] - phat[k] : q[k]) * (q[k] - center[k % size_t(dim)]);
        if (quantization) {
            offset = std::max(offset, std::abs(q[k] - phat[k]));
        }
    }
    if (_params._solver._log != nullptr) {
        *_params._solver._log << "  force push " << push << "  max generator offset " << offset << "  last lambda "
                              << _lastLambda << "  alpha " << alpha << std::endl;
    }
    std::vector<double> normalNow;
    if (not normal(generators, q, normalNow)) {
        res._error = "The generators give no outward normal of C.";
        return res;
    }
    double lam0 = 0.0, mu = 0.0;
    DualSolver::Result r = project(predicted, lam0);
    // Without a previous multiplier (the first step), the scale of the generators alpha (z - c) is
    // unknown, and too small an alpha collapses them: increase alpha until the solve converges.
    // With a previous multiplier, the new one can still differ by orders of magnitude (the
    // quantization force acts along the soft generator modes, along which the boundary of C is
    // strongly curved): try smaller and larger alpha.
    const double alpha0 = alpha;
    const double factors[] = {0.1, 0.01, 0.001, 10.0, 100.0};
    for (int tries = 0; adaptiveAlpha and not r.HasConverged() and tries < 5; ++tries) {
        alpha = (_lastLambda > 0.0 ? alpha0 * factors[tries] : alpha * 10.0);
        cLast = cAdvected;
        r = project(predicted, lam0);
    }
    if (not r.HasConverged()) {
        return fail(r);
    }
    if (adaptiveAlpha and lam0 > 0.0 and (alpha * lam0 / S2 < 0.2 or alpha * lam0 / S2 > 5.0)) {
        // The generators are far from the scale of the particles: solve again with alpha = S2 / lambda
        // (the same projection, better conditioned).
        alpha = S2 / lam0;
        r = project(predicted, lam0);
        if (not r.HasConverged()) {
            return fail(r);
        }
    }
    if (not (lam0 > 0.0)) {
        res._error = "The prediction is not outside C.";
        return res;
    }
    int secant = 0;
    if (_options._correction == Correction::Symmetric) {
        // F(mu) = mu + lambda(qtilde + mu n^{k-1}) = 0: the projection of z(mu) = qtilde + mu n^{k-1}
        // must have the multiplier -mu, so that q^{k+1} = z(mu) + mu n^{k+1} + t.
        const std::vector<double>& before = cur._forces.size() == m ? cur._forces : normalNow;
        bool haveBefore = false;
        for (double x : before) {
            haveBefore = haveBefore or x != 0.0;
        }
        const std::vector<double>& prev = haveBefore ? before : normalNow;
        std::vector<double> z(m);
        auto evaluate = [&](double x, double& F) {
            for (size_t k = 0; k < m; ++k) {
                z[k] = predicted[k] + x * prev[k];
            }
            double lam = 0.0;
            const DualSolver::Result rr = project(z, lam);
            F = x + lam;
            return rr;
        };
        // F(0) = lambda0 > 0 and F decreases with slope about 2 (both normals pull inward), so the
        // root is near -lambda0 / 2: bracket it in [-lambda0, 0] and refine by regula falsi with the
        // Illinois modification, which keeps every trial point, hence every projection, inside the
        // bracket.
        const double tol = 1e-7 * std::max(std::abs(lam0), 1e-300);  // mu to 1e-7: positions to ~1e-10
        double hi = 0.0, Fhi = lam0, lo = 0.0, Flo = 0.0, x1 = -0.5 * lam0, F1 = 0.0;
        r = evaluate(x1, F1);
        if (not r.HasConverged()) {
            return fail(r);
        }
        secant = 1;
        if (F1 > 0.0) {
            hi = x1;
            Fhi = F1;
            for (double f : {0.75, 0.9}) {
                lo = -f * lam0;
                ++secant;
                r = evaluate(lo, Flo);
                if (not r.HasConverged()) {
                    return fail(r);
                }
                if (Flo <= 0.0) {
                    break;
                }
            }
            if (Flo > 0.0) {
                res._error = "The symmetric projection has no root in its bracket.";
                res._status = "SymmetricProjection";
                return res;
            }
            x1 = lo;
            F1 = Flo;
        } else {
            lo = x1;
            Flo = F1;
        }
        int side = 0;
        while (std::abs(F1) > tol and secant < 40) {
            x1 = (lo * Fhi - hi * Flo) / (Fhi - Flo);
            ++secant;
            r = evaluate(x1, F1);
            if (not r.HasConverged()) {
                return fail(r);
            }
            if (F1 > 0.0) {
                hi = x1;
                Fhi = F1;
                if (side == 1) {
                    Flo *= 0.5;
                }
                side = 1;
            } else {
                lo = x1;
                Flo = F1;
                if (side == -1) {
                    Fhi *= 0.5;
                }
                side = -1;
            }
        }
        if (std::abs(F1) > tol) {
            res._error = "The symmetric projection did not converge.";
            res._status = "SymmetricProjection";
            return res;
        }
        mu = x1;
    }
    res._solve = r;
    res._status = DualSolver::GetStatusString(r._status);
    _lastLambda = _options._correction == Correction::Symmetric ? -mu : lam0;
    if (_params._solver._log != nullptr) {
        *_params._solver._log << "  projection: lambda " << lam0 << "  mu " << mu << "  secant " << secant << "  alpha "
                              << alpha << std::endl;
    }

    ParticleState next;
    next._positions = c;
    next._velocities.resize(m);
    next._pressures = cur._pressures;
    next._forces = normalNow;  // n^k, the n^{k-1} of the next symmetric step
    for (size_t k = 0; k < m; ++k) {
        next._velocities[k] = (c[k] - q[k]) / dt;
    }
    const double beta = _options._projectionLloyd;
    if (beta > 0.0) {
        // The homothety p ~ a c + b of the generators to the particles (Vbar-weighted least squares).
        std::vector<double> cm(size_t(dim), 0.0), pm(size_t(dim), 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (int a = 0; a < dim; ++a) {
                cm[size_t(a)] += _volumes[i] * c[dim * i + a] / total;
                pm[size_t(a)] += _volumes[i] * p[dim * i + a] / total;
            }
        }
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < n; ++i) {
            for (int a = 0; a < dim; ++a) {
                const size_t k = dim * i + a;
                num += _volumes[i] * (c[k] - cm[size_t(a)]) * (p[k] - pm[size_t(a)]);
                den += _volumes[i] * (c[k] - cm[size_t(a)]) * (c[k] - cm[size_t(a)]);
            }
        }
        const double scale = num / den;
        if (not (scale > 0.0)) {
            res._error = "The generators are not a positive homothety of the particles.";
            return res;
        }
        // phat = (p - b) / a with b = pm - a cm, and the weights of the same diagram for phat:
        // lhat_i = (1 - a) |phat_i|^2 - 2 b . phat_i + l_i / a. Then the Lloyd step.
        std::vector<double> moved(m), weights(n);
        for (size_t i = 0; i < n; ++i) {
            double sq = 0.0, bp = 0.0;
            for (int a = 0; a < dim; ++a) {
                const size_t k = dim * i + a;
                const double b = pm[size_t(a)] - scale * cm[size_t(a)];
                const double ph = (p[k] - b) / scale;
                sq += ph * ph;
                bp += b * ph;
                moved[k] = ph + beta * (c[k] - ph);
            }
            weights[i] = (1.0 - scale) * sq - 2.0 * bp + l[i] / scale;
        }
        DualSolver::Result vr = VolumeSolver(_params._solver).Solve(_domain, moved, _volumes, weights);
        if (not vr.HasConverged()) {
            weights.clear();
            vr = VolumeSolver(_params._solver).Solve(_domain, moved, _volumes, weights);
        }
        if (not vr.HasConverged()) {
            return fail(vr);
        }
        const std::vector<double>& moment = vr._diagram.GetCells()._centroids;
        double shift = 0.0;
        for (size_t i = 0; i < n; ++i) {
            double d2 = 0.0;
            for (int a = 0; a < dim; ++a) {
                const size_t k = dim * i + a;
                d2 += (moment[k] - c[k]) * (moment[k] - c[k]);
            }
            shift = std::max(shift, std::sqrt(d2));
        }
        if (_params._solver._log != nullptr) {
            *_params._solver._log << "  lloyd: scale " << scale << "  max particle move " << shift << std::endl;
        }
        next._positions = moment;
        p = moved;
        l = weights;
    }
    _SetDiagram(next, p, l);
    ShiftedDiagram diagram;
    if (not _BuildDiagram(next, diagram, res._error)) {
        return res;
    }
    if (_options._velocityProjection == IntegratorOptions::VelocityProjection::EveryStep and
        not _ProjectVelocities(diagram, next)) {
        res._error = "The projection of the velocities is singular.";
        return res;
    }
    _Finish(diagram, next, res);
    res._converged = true;
    state = std::move(next);
    return res;
}

} // namespace PP
