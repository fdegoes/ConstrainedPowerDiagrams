#ifndef PP_CORE_GMINTEGRATOR_H
#define PP_CORE_GMINTEGRATOR_H

#include "core/domainBoundary.h"
#include "core/integrator.h"

namespace PP
{

// Time step of the scheme of Gallouet & Merigot (2018), the limit alpha -> 0
// of the softened integrator (latex/flow.tex, sec:flow-discussion): the
// particles are the sites of a power diagram with the prescribed volumes and
// no shifts, pulled towards the centroids of their cells.
//   w       = argmax F at q^k (VolumeSolver), warm-started from lambda^k
//   v^{k+1} = v^k + kappa dt (c - q^k)
//   q^{k+1} = q^k + dt v^{k+1}
//   p^{k+1} = q^k,  lambda^{k+1} = w
// with kappa = IntegratorOptions::_stiffness: 1 is the limit alpha -> 0 of the
// softened integrator, 1 + alpha the strength of its centroid residual
// (latex/flow.tex, Link to Gallouet & Merigot), 1 / eps^2 the stiffness of
// Gallouet & Merigot.
// With IntegratorOptions::_gaDiagram (GMa), the diagram is the maximizer of G_alpha at q^k
// (u, w) instead of F, the force is the negated gradient of the potential of G_alpha,
// kappa (Q + (1 + alpha) R), so v^{k+1} = v^k + kappa (1 + alpha) dt (c - q^k), and the state holds
// the diagram re-expressed at the moved sites, as the softened integrator: p^{k+1} = p,
// lambda^{k+1} = lambda of that diagram.
// Initialize() solves the weights for the volumes at the positions.
class GMIntegrator : public Integrator
{
public:
    GMIntegrator(const Domain& domain, std::vector<double> volumes, const Parameters& params,
                 const IntegratorOptions& options)
        : Integrator(domain, std::move(volumes), params, options), _boundary(domain)
    {}

    const char* GetName() const override { return "GM"; }
    Result Initialize(ParticleState& state) const override;
    Result Step(ParticleState& state, double dt) const override;
    bool Measure(const ParticleState& state, FlowMeasures& measures, std::string& err) const override;
    double GetPotential(double quantization, double centroidResidual) const override
    {
        // GMa: kappa (Q + (1 + alpha) R), the potential of G_alpha at its maximizer.
        const double gain = _options._gaDiagram ? 1.0 + _options._alpha : 1.0;
        return _options._stiffness * (quantization + gain * centroidResidual);
    }
    bool GetDiagramPotential(double secondMoments, double shifts2, double& potential) const override
    {
        if (not _options._gaDiagram or not (_options._alpha > 0.0)) {
            return false;
        }
        potential = _options._stiffness * (secondMoments - (1.0 + 1.0 / _options._alpha) * shifts2);
        return true;
    }

private:
    // The volume solve (or the G_alpha solve with _gaDiagram) at the positions of cur, warm-started
    // from its diagram: shifts and weights on return, the diagram in res._solve.
    // dt > 0: the step from the previous state (for IntegratorOptions::_gaStart); 0: no previous step.
    // forceF: the volume solve (the diagram of F) even with _gaDiagram, for IntegratorOptions::_fallback.
    // alpha > 0: the stiffness of the G_alpha solve instead of IntegratorOptions::_alpha (implicit schemes).
    bool _Solve(const ParticleState& cur, std::vector<double>& shifts, std::vector<double>& weights, double dt,
                Result& res, bool forceF = false, double alpha = -1.0) const;
    // The step of IntegratorOptions::_scheme BackwardEuler or Bdf2.
    Result _ImplicitStep(ParticleState& state, double dt) const;

public:
    // GMa: the steps whose start from the previous step (IntegratorOptions::_gaStart) failed, and
    // that fell back to the F start.
    int GetFallbacks() const { return _fallbacks; }

private:
    // IntegratorOptions::_reflectWalls: reflects the particles that left the domain; returns their number.
    // previous: the positions at the start of the step (inside the domain).
    int _ReflectWalls(ParticleState& state, const std::vector<double>& previous) const;

    mutable int _fallbacks = 0;
    DomainBoundary _boundary;
};

} // namespace PP

#endif // PP_CORE_GMINTEGRATOR_H
