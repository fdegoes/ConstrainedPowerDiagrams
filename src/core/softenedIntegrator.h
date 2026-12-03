#ifndef PP_CORE_SOFTENEDINTEGRATOR_H
#define PP_CORE_SOFTENEDINTEGRATOR_H

#include "core/integrator.h"

namespace PP
{

// The practical estimate of the stiffness (latex/appendix-softened-bound.tex, eq:regularized-practical):
// bound = min_{i != j} |q_i - q_j| / (e_i + e_j) with e_i = |c0_i - targets_i| and c0 the centroids of the F
// diagram at the sites q. Not guaranteed; false if the F solve at q fails.
bool PracticalAlpha(
    const Domain& domain,
    const std::vector<double>& q,
    const std::vector<double>& targets,
    const std::vector<double>& volumes,
    double& bound,
    std::string& err);

// The G_alpha solve of the softened integrator at the sites q (targets q), from the F solve
// warm-started from the weights lambda: shifts and weights on return, the diagram in res._solve.
// With startShifts and startWeights, it starts from them instead, without the F solve, and falls back
// to the F start if that solve fails (counted in *fallbacks).
// Also used by Power Particles with IntegratorOptions::_gaDiagram.
bool SolveSoftenedDiagram(
    const Domain& domain,
    const std::vector<double>& q,
    const std::vector<double>& volumes,
    double alpha,
    const DualSolver::Parameters& params,
    const std::vector<double>& lambda,
    std::vector<double>& shifts,
    std::vector<double>& weights,
    Integrator::Result& res,
    const std::vector<double>* startShifts = nullptr,
    const std::vector<double>* startWeights = nullptr,
    int* fallbacks = nullptr);

// Time step of the softened (penalty-based) integrator (latex/flow.tex,
// sec:flow-penalty; latex/appendix-algorithms.tex, Algorithm "flow-penalty"):
// the particles are the sites of the power diagram, and the centroid
// constraints are softened with stiffness alpha (IntegratorOptions::_alpha).
//   (u, w)  = SoftenedSolver with sites and targets q^k, from u = 0 and the
//             weights of F at q^k, warm-started from lambda^k
//   v^{k+1} = v^k - kappa (1 + 1/alpha) dt u
//             (= v^k + kappa (1 + alpha) dt (c - q^k) at convergence)
//   q^{k+1} = q^k + dt v^{k+1}
//   p^{k+1} = q^k + u,  lambda^{k+1} = w + |u|^2
// with kappa = IntegratorOptions::_stiffness = 1 / eps^2. Stable for
// dt < 2 / sqrt(kappa (1 + alpha)) (eq:softened-time-step). Initialize()
// moves the particles to a centroidal diagram and solves G_alpha there, whose
// shifts vanish.
class SoftenedIntegrator : public Integrator
{
public:
    using Integrator::Integrator;

    const char* GetName() const override { return "Softened"; }
    Result Initialize(ParticleState& state) const override;
    Result Step(ParticleState& state, double dt) const override;
    bool Measure(const ParticleState& state, FlowMeasures& measures, std::string& err) const override;
    double GetPotential(double quantization, double centroidResidual) const override
    {
        return _options._stiffness * (quantization + (1.0 + _options._alpha) * centroidResidual);
    }
    bool GetDiagramPotential(double secondMoments, double shifts2, double& potential) const override
    {
        if (not (_options._alpha > 0.0)) {
            return false;
        }
        potential = _options._stiffness * (secondMoments - (1.0 + 1.0 / _options._alpha) * shifts2);
        return true;
    }

private:
    // The G_alpha solve at the positions of cur, warm-started from its
    // diagram: shifts and weights on return.
    bool _Solve(const ParticleState& cur, std::vector<double>& shifts, std::vector<double>& weights,
                Result& res) const;
};

} // namespace PP

#endif // PP_CORE_SOFTENEDINTEGRATOR_H
