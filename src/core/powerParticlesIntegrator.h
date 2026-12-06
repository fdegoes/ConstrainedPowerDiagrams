#ifndef PP_CORE_POWERPARTICLESINTEGRATOR_H
#define PP_CORE_POWERPARTICLESINTEGRATOR_H

#include "core/domainBoundary.h"
#include "core/integrator.h"

namespace PP
{

// Time step of Power Particles (de Goes et al. 2015), as in its 2015 code
// (Before2015/pp, pp2/SimDyn.cpp, Sim::step, fluid particles only, in the
// order of the 2D code): the particles are the sites of a power diagram with
// the prescribed volumes and no shifts.
//   1. v += dt g
//   2. pressure: L p = -div(v), then v -= dt grad(p) / Vbar
//   3. viscosity (Parameters::_viscosity > 0): Integrator::ApplyViscosity()
//   4. advection: q += beta (c - q) + dt v, pushed back into the domain
//   5. weights: w = 0 (with a free surface, the weights of the step, or the
//      isolated balls if they leave a cell empty), then
//      IntegratorOptions::_weightIterations Newton steps
//      of the volumes (stopping early once sum (Vbar - V)^2 < tol), halving
//      a step up to 3 times when it empties a cell
// with, over the interior facets A_ij of the cells (lengths in 2D), the generators
// g_i of the diagram (g = q in the 2015 code), l_ij = |g_i - g_j|, b_ij the facet
// centroid, star_ij = A_ij / l_ij, and the shifted weights lambda of the diagram:
//   div_i  = sum_j star_ij [(g_j - b_ij) . v_j - (g_i - b_ij) . v_i]
//   grad_i = sum_j star_ij (g_i - b_ij) (p_i - p_j)
//   L_ii = eps V_i + sum_j dt star_ij r_ij,  L_ij = -dt star_ij r_ij,
//   r_ij = (d_ij + d_ji) / (rho_i d_ij + rho_j d_ji)   (2 / (rho_i + rho_j) if < 0)
//   d_ij = (l_ij + (lambda_i - lambda_j) / l_ij) / 2,  rho_i = Vbar_i / V_i
// and the Newton Hessian of the weights H_ii = eps V_i + sum_j star_ij / 2,
// H_ij = -star_ij / 2. Boundary facets are skipped (free slip). A particle
// that leaves the domain is moved to its closest boundary point plus r_i (the
// radius of the ball of volume Vbar_i) along the push-back direction, and
// stays at q + beta (c - q) if that is still outside.
//
// Differences with the 2015 code: no air particles (a free surface is the
// boundary of the balls of Domain::SetFreeSurface() instead), and no solids, temperature or
// compressible state equation; sparse Cholesky instead of its PCG for the
// pressures and Newton steps (same systems); the pressures are kept in
// ParticleState::_pressures; the caller chooses dt (ComputeCFLStep gives the
// code's CFL step). Initialize() moves the particles to a centroidal diagram.
class PowerParticlesIntegrator : public Integrator
{
public:
    PowerParticlesIntegrator(
        const Domain& domain,
        std::vector<double> volumes,
        const Parameters& params,
        const IntegratorOptions& options);

    const char* GetName() const override { return "PowerParticles"; }
    Result Initialize(ParticleState& state) const override;
    Result Step(ParticleState& state, double dt) const override;
    double GetPotential(double quantization, double centroidResidual) const override
    {
        (void)quantization;
        (void)centroidResidual;
        return 0.0;
    }

    // The discrete operators of the step on a diagram (for the tests), from its generators.
    // divergence  n values; gradient dim n values.
    void ComputeDivergence(const ShiftedDiagram& diagram, const std::vector<double>& velocities,
                           std::vector<double>& divergence) const;
    void ComputeGradient(const ShiftedDiagram& diagram, const std::vector<double>& pressures,
                         std::vector<double>& gradient) const;

    const DomainBoundary& GetBoundary() const { return _boundary; }

private:
    double _GetRegularization() const;
    // The power diagram of the sites q with weights w (no shifts).
    bool _Build(const std::vector<double>& q, const std::vector<double>& w, ShiftedDiagram& diagram,
                std::string& err) const;
    // The diagram of the step from the G_alpha solve at the sites (IntegratorOptions::_gaDiagram); the
    // shifts and weights of the state are set to the solve's.
    bool _SolveGaDiagram(ParticleState& state, ShiftedDiagram& diagram, Result& res) const;
    // The diagram of the step from the F solve at the sites (IntegratorOptions::_fDiagram), warm-started
    // from the power weights of the state, then from zero weights; no shifts. Adds to res._iterations.
    bool _SolveFDiagram(ParticleState& state, ShiftedDiagram& diagram, Result& res) const;
    // The last fallback (IntegratorOptions::_fallback): shifts 0, the default weights, no solve.
    bool _ResetDiagram(ParticleState& state, ShiftedDiagram& diagram, Result& res) const;
    // Pressure solve and velocity update (step 2).
    bool _ApplyPressure(const ShiftedDiagram& diagram, ParticleState& state, double dt, Result& res) const;
    // Advection (step 4).
    // IntegratorOptions::_remapVelocities: v_i += J_i sigma (c_i - q_i) on the diagram of the step.
    void _RemapVelocities(const ShiftedDiagram& diagram, ParticleState& state, double beta) const;
    void _Advect(const ShiftedDiagram& diagram, ParticleState& state, double dt, Result& res) const;
    // Weights for the volumes (step 5); diagram is the final one.
    bool _SolveWeights(ParticleState& state, ShiftedDiagram& diagram, Result& res) const;

    DomainBoundary _boundary;
};

} // namespace PP

#endif // PP_CORE_POWERPARTICLESINTEGRATOR_H
