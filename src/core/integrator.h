#ifndef PP_CORE_INTEGRATOR_H
#define PP_CORE_INTEGRATOR_H

#include "core/dualSolver.h"

#include <memory>
#include <string>
#include <vector>

namespace PP
{

class Domain;

// State of a particle fluid: positions q and velocities v of the particles,
// and the power diagram of the step as shifts u and weights w, i.e. the
// generators p = q + u and power weights lambda = w + |u|^2 (the convention
// of the SOPs, which read P + u and w + |u|^2). dim doubles per particle for
// the vectors, one per particle for the scalars. Empty velocities, shifts or
// weights are taken as zeros.
struct ParticleState
{
    std::vector<double> _positions;   // q
    std::vector<double> _velocities;  // v
    std::vector<double> _shifts;      // u
    std::vector<double> _weights;     // w
    // Power Particles only: the pressures of the previous step (unused by
    // the other integrators).
    std::vector<double> _pressures;
    // GM with IntegratorOptions::_scheme Bdf2: the positions and velocities of the previous time
    // level and the step that led from it (empty / 0: none, the next step is a backward Euler step).
    std::vector<double> _prevPositions;
    std::vector<double> _prevVelocities;
    double              _prevDt = 0.0;
};

// Energy and momentum of a particle fluid, to monitor a simulation over
// time. Energies follow the Lagrangian of latex/flow.tex
// (eq:flow-lagrangian), L = sum_i Vbar_i |v_i|^2 - U(q), i.e. masses 2 Vbar_i
// (halve them for the usual 1/2 m |v|^2 with m = Vbar):
//   kinetic           K = sum_i Vbar_i |v_i|^2
//   quantization      Q = sum_i ∫_{V_i} |x - c_i|^2 dx    (cells about their centroids)
//   centroid residual R = sum_i Vbar_i |c_i - q_i|^2
//   gravity           G = -2 sum_i Vbar_i g . q_i        (so that q'' = g)
//   potential         U, the integrator's potential (Integrator::GetPotential)
//   total             E = K + U + G, conserved by the variational schemes up to
//                     their time discretization
// of the power diagram of the state, and the momenta (masses Vbar_i):
//   momentum          P = sum_i Vbar_i v_i                 (dim values)
//   angular momentum  sum_i Vbar_i (q_i - o) x v_i about the domain centroid
//                     o (1 value in 2D, 3 in 3D)
//   free surface      the measure of the free surface (Domain::HasFreeSurface())
struct FlowMeasures
{
    double              _kinetic = 0.0;
    double              _quantization = 0.0;
    double              _centroidResidual = 0.0;
    double              _gravity = 0.0;
    double              _potential = 0.0;
    double              _total = 0.0;
    std::vector<double> _momentum;
    std::vector<double> _angularMomentum;
    double              _freeSurface = 0.0;  // measure of the free surface (0 without one)

    // One CSV line per time step, for plotting: the header, then the values
    // at time t.
    static std::string GetCSVHeader(int dim);
    std::string GetCSVRow(double t, int dim) const;
};

// Options of the specific integrators (MakeIntegrator); each uses its own.
struct IntegratorOptions
{
    // Softened: stiffness alpha > 0 of the centroid penalty.
    double _alpha = 1.0;
    // Softened: the potential max G_alpha of latex/flow.tex (eq:flow-softened-potential), with
    // alpha = _alpha and sites and targets at the particles, whose force -(1 + 1/alpha) u_alpha
    // has a Hessian bounded by 2 kappa (1 + alpha) Vbar (eq:softened-time-step).
    // GM and softened: the stiffness kappa = 1 / eps^2 of the potential in the Lagrangian
    // sum V |dq/dt|^2 - kappa Phi (latex/flow.tex, eq:flow-lagrangian), with eps the time scale of
    // the model; GM is the limit alpha -> 0 of the softened integrator.
    double _stiffness = 1.0;
    // Power Particles: fraction sigma of the move to the centroid in the
    // advection (0.5 in the 2015 code; latex/flow.tex, eq:flow-pp-step), Newton steps of the weights
    // (cap_max_iters) and their tolerance (cap_tolerance), and the diagonal
    // regularization eps of the Laplacian and Hessian (< 0: the 2015 values,
    // 1e-8 in 2D and 1e-6 in 3D).
    double _centroidBlend = 0.5;
    // Power Particles: remap the velocities to the moved sites, v_i += J_i (q'_i - q_i) with
    // q'_i = q_i + sigma (c_i - q_i) and J_i the velocity gradient fitted by least squares over the
    // neighbours of cell i, the advection term that the rezoning of an ALE scheme neglects
    // (latex/flow.tex, Link to Power Particles). Off in the 2015 code.
    bool   _remapVelocities = false;
    // Power Particles (PPa) and GM (GMa): the diagram of each step is the maximizer of G_alpha (alpha = _alpha,
    // as the softened integrator, with its shifts) instead of F; the state then holds the diagram of the step
    // re-expressed at the moved sites, as the softened integrator. Off in the 2015 code and in GM.
    bool   _gaDiagram = false;
    // Power Particles: the diagram of each step is the maximizer of F at the sites q^k, solved to the
    // volume tolerance of the solver parameters (warm-started from the previous weights), instead of
    // the 2015 weight iterations after the advection. With _gaDiagram, G_alpha replaces F.
    bool   _fDiagram = false;
    // Power Particles with _fDiagram: accept the diagram of a solve that stopped on the iteration cap
    // (Parameters::_maxIterations) instead of failing the step. (With _fDiagram, the G_alpha solve
    // always starts from the diagram of the previous step at the sites, its shifts and weights,
    // without an F solve; without _acceptCapped, it falls back to the F start if that fails.)
    bool   _acceptCapped = false;
    // Power Particles with _fDiagram: a gradual fallback instead of failing the step when its diagram
    // solve fails. If the G_alpha solve fails (_gaDiagram), the step uses the diagram of F; if the F
    // solve fails, it resets the shifts to 0 and the weights to GetDefaultWeights (0, or the
    // isolated-ball value with a free surface) and uses that diagram without a solve, with whatever
    // volume error it has (Result::_fallback records the level).
    // GMa (GMIntegrator with _gaDiagram): a failed G_alpha solve falls back to the diagram of F, and the
    // step is a step of GM (force kappa (c - q)); level 1.
    bool   _fallback = false;
    // GM and GMa: reflecting walls. A particle whose new position lies outside the domain is mirrored
    // across its closest boundary point, and the normal component of its velocity is flipped (kinetic
    // energy conserved); if the mirror is still outside (a corner), it keeps its position and its
    // velocity is reversed. Off by default.
    bool   _reflectWalls = false;
    // GMa (GMIntegrator with _gaDiagram, alpha > 0): the time discretization of the Lagrangian
    // (notes/implicit-gma-proposals.md).
    //   Explicit       symplectic Euler, the scheme of Gallouet & Merigot (eq:flow-softened-step)
    //   BackwardEuler  q^{k+1} = qhat + dt^2 f(q^{k+1}), qhat = q^k + dt v^k, v^{k+1} = (q^{k+1} - q^k) / dt
    //   Bdf2           BDF2 on (q, v): qhat = (4 q^k - q^{k-1}) / 3 + (2 dt / 9)(4 v^k - v^{k-1}),
    //                  q^{k+1} = qhat + (4 dt^2 / 9) f(q^{k+1}), v^{k+1} = (3 q^{k+1} - 4 q^k + q^{k-1}) / (2 dt);
    //                  its first step (no previous level, or another dt) is a backward Euler step.
    // With f = -kappa grad Phi_alpha / (2 Vbar) and the effective step H (dt, or 2 dt / 3), the implicit
    // equation is the minimization of |q - qhat|^2 / H^2 + kappa Phi_alpha(q), convex for
    // r = (1 + 1/alpha) kappa H^2 < 1, and equal to one maximization of G_alpha' at qhat (sites and targets
    // at qhat) with alpha' = (1 - r) / (1/alpha + r), followed by q^{k+1} = qhat + gamma (c - qhat),
    // gamma = alpha r / (1 + alpha r), c the centroids of that diagram. The step fails if r >= 1.
    enum class Scheme { Explicit, BackwardEuler, Bdf2 };
    Scheme _scheme = Scheme::Explicit;
    // GMa: start of the G_alpha solve of each step (latex/results.tex, sec:results-flows, solver study).
    //   FStart        u = 0 and the weights of an F solve at q^k, warm-started from lambda^k
    //   PrevDiagram   the diagram of the previous step at the moved sites, u = p^{k-1} - q^k (no F solve;
    //                 the default: same results, about 2x fewer Newton iterations)
    //   PrevShift     the shifts of the previous step, u = u^{k-1}, with its shifted weights (no F solve)
    //   ZeroShift     u = 0 and the shifted weights lambda^k of the previous step (no F solve)
    // A start without the F solve that fails falls back to FStart.
    enum class GaStart { FStart, PrevDiagram, PrevShift, ZeroShift };
    GaStart _gaStart = GaStart::PrevDiagram;
    int    _weightIterations = 2;
    double _weightTolerance = 0.0;
    double _regularization = -1.0;
};

// One time step of a particle fluid whose particles carry the prescribed
// volumes Vbar (their masses, at unit density). The integrators work in 2D
// and 3D (the dimension of the domain). The fluid fills the whole domain, with
// the volumes summing to the domain volume, unless the domain has a free
// surface (Domain::HasFreeSurface()): then the cells are clipped by the balls
// of radius sqrt(lambda_i) about their generators, the volumes sum to the
// fluid volume. Step() advances the state by dt and
// leaves it unchanged if the step fails; at the end of a step the state
// holds the power diagram of the step re-expressed at the new particles
// (same p and lambda, u = p - q, w = lambda - |u|^2), and the result its
// cells.
class Integrator
{
public:
    struct Parameters
    {
        // The integrators solve to a looser tolerance than the static
        // solves (DualSolver::Parameters, 1e-8), the same for the volumes
        // and the shifts (their updates use the shifts directly).
        Parameters() { _solver._volumeTolerance = _solver._shiftTolerance = 1e-4; }

        // Thresholds, iterations and regularization of the dual solves.
        DualSolver::Parameters _solver;
        // Gravity: the acceleration of the external force (dim values, e.g.
        // {0, -9.8} in 2D; empty: none), applied as a velocity kick
        // v += dt g at the start of each step, before the solve.
        std::vector<double>    _gravity;
        // Viscosity nu (0: none): after the pressure (or the force of the
        // potential), the implicit diffusion of the 2015 Power Particles code
        // (Sim::apply_viscosisty), ApplyViscosity().
        double                 _viscosity = 0.0;
        // Initialize(): convergence of the Lloyd iterations of the
        // centroidal diagrams (CentroidalDiagram::Parameters).
        double _lloydTolerance = 1e-9;
        int    _lloydMaxIterations = 1000;
    };

    struct Result
    {
        bool               _converged = false;
        std::string        _status;  // of the last solve
        std::string        _error;
        DualSolver::Result _solve;  // the last dual solve (empty for Power Particles)
        int                _iterations = 0;  // Newton iterations of the step
        // Of the power diagram of the state on return: centroids (dim per
        // particle) and volumes of the cells.
        std::vector<double> _centroids;
        std::vector<double> _cellVolumes;
        // Power Particles: the sites q^k at which the step's diagram was solved (its centroids are
        // _centroids, so that |c_i - q_i| is the gap of _maxCentroidGap); empty for the others.
        std::vector<double> _sites;
        double _maxVolumeError = 0.0;  // max_i |V_i - Vbar_i| / Vbar_i
        double _maxCentroidGap = 0.0;  // max_i |q_i - c_i|
        double _meanCentroidGap = 0.0; // mean_i |q_i - c_i|
        int    _fallback = 0;          // IntegratorOptions::_fallback: 0 the intended diagram, 1 F instead of
                                       // G_alpha, 2 the reset diagram (no solve)
        int    _numProjected = 0;      // Power Particles: particles pushed back into the domain
        double _diagramSeconds = 0.0;  // Power Particles and GM: wall time of the diagram solve of the step
        // Energy and momentum of the state on return. For the softened and GM
        // integrators, its potential is measured on the diagram solved at the
        // start of the step, i.e. at the previous positions: use
        // _startMeasures, or Measure(), to pair the kinetic and potential
        // energies of one time level.
        FlowMeasures _measures;
        // Softened and GM: energy and momentum of the state at the start of
        // the step, on the diagram the step solves for it, with the velocity
        // synchronized with the positions, (v^k + v^{k+1}) / 2 (the velocities
        // of the state are those of the half steps), at no extra solve.
        // _hasStartMeasures is false for Power Particles.
        FlowMeasures _startMeasures;
        bool         _hasStartMeasures = false;

        bool HasConverged() const { return _converged; }
    };

    // domain must outlive the integrator; volumes (one per particle, summing
    // to the domain volume) are copied.
    Integrator(
        const Domain& domain,
        std::vector<double> volumes,
        const Parameters& params,
        const IntegratorOptions& options);
    virtual ~Integrator() = default;

    Integrator(const Integrator&) = delete;
    Integrator& operator=(const Integrator&) = delete;

    const std::vector<double>& GetVolumes() const { return _volumes; }
    Parameters& GetParameters() { return _params; }
    const Parameters& GetParameters() const { return _params; }

    virtual const char* GetName() const = 0;

    // Makes the power diagram of state consistent with this integrator at
    // the start of a simulation (the positions may move, the velocities are
    // kept); state is unchanged if it fails.
    virtual Result Initialize(ParticleState& state) const = 0;

    // Advances state by dt; state is unchanged if the step fails.
    virtual Result Step(ParticleState& state, double dt) const = 0;

    // The potential U of this integrator from the quantization error Q and
    // the centroid residual R of a diagram (FlowMeasures):
    //   Softened:        kappa (Q + (1 + alpha) R)   (eq:flow-softened-potential)
    //   GM:              kappa (Q + R)
    //   Power Particles: 0 (the pressure is not a potential force)
    virtual double GetPotential(double quantization, double centroidResidual) const = 0;

    // The potential U of a diagram from its definition, for the integrators whose diagram is the
    // maximizer of G_alpha at the positions q (GMa, softened; latex/flow.tex, eq:flow-sup-convolution):
    //   U = kappa (sum_i int_{C_i} |x - p_i|^2 - (1 + 1/alpha) sum_i Vbar_i |p_i - q_i|^2),
    // from S = sum_i int_{C_i} |x - p_i|^2 (second moments about the generators p) and
    // D = sum_i Vbar_i |p_i - q_i|^2. It equals GetPotential(Q, R) = kappa (Q + (1 + alpha) R) only at the
    // exact maximizer. False for the other integrators, which use GetPotential().
    virtual bool GetDiagramPotential(double secondMoments, double shifts2, double& potential) const
    {
        (void)secondMoments;
        (void)shifts2;
        (void)potential;
        return false;
    }

    // Energy and momentum of state, on its power diagram: built from the
    // state for Power Particles, and solved
    // at its positions for the softened and GM integrators (one dual solve),
    // as at the start of their steps.
    virtual bool Measure(const ParticleState& state, FlowMeasures& measures, std::string& err) const;

    // With Parameters::_viscosity nu > 0, the viscosity step of the 2015 Power
    // Particles code on the cells of diagram, per velocity component:
    //   (V_i + dt nu sum_j s_ij) v_i - dt nu sum_j s_ij v_j = V_i v_i^old,
    // s_ij = A_ij / l_ij over the interior facets (l_ij the distance of the
    // generators), V_i the cell volumes; none on the walls and the free surface
    // (zero normal derivative). It conserves sum_i V_i v_i. False (and err) if
    // the system cannot be solved; nothing done if nu = 0.
    bool ApplyViscosity(const ShiftedDiagram& diagram, std::vector<double>& velocities, double dt,
                        std::string& err) const;

protected:
    int _GetDimension() const;

    // Copies in to out with the empty fields filled with zeros; false (and
    // res._error) if the sizes do not match the volumes.
    bool _Prepare(const ParticleState& in, ParticleState& out, Result& res) const;

    // v += dt g.
    void _ApplyGravity(std::vector<double>& velocities, double dt) const;

    // Generators p = q + u and power weights lambda = w + |u|^2 of state.
    void _GetDiagram(const ParticleState& state, std::vector<double>& p, std::vector<double>& lambda) const;
    // Sets the shifts and weights of state so that its diagram is (p, lambda)
    // at its positions.
    void _SetDiagram(ParticleState& state, const std::vector<double>& p, const std::vector<double>& lambda) const;

    // Power diagram of state (targets at the positions, so that its power
    // weights are w + |u|^2).
    bool _BuildDiagram(const ParticleState& state, ShiftedDiagram& diagram, std::string& err) const;

    // Fills the cells and diagnostics of res from the diagram of state.
    void _Finish(const ShiftedDiagram& diagram, const ParticleState& state, Result& res) const;

    // The centroid residual of a diagram at its sites: sum Vbar_i |c_i - q_i|^2, the largest and the mean
    // |c_i - q_i|. Measured right after the diagram of a step is generated, at the sites q^k of the step.
    void _CentroidResidual(const ShiftedDiagram& diagram, const std::vector<double>& sites, double& residual,
                           double& gap, double& meanGap) const;
    // Sets the residual of the measures of res (and the potential and total energy that depend on it) and the gaps.
    void _SetCentroidResidual(double residual, double gap, double meanGap, Result& res) const;

    // Energy and momentum of state, whose power diagram is diagram.
    FlowMeasures _Measure(const ShiftedDiagram& diagram, const ParticleState& state) const;
    // The same at the positions of state with the synchronized velocities (v^k + v^{k+1}) / 2, from
    // the half-step velocities before (startVelocities, before the gravity kick) and after the step
    // (newVelocities): the energy of the time level of the positions (Result::_startMeasures).
    FlowMeasures _MeasureStart(
        const ShiftedDiagram& diagram,
        const ParticleState& state,
        const std::vector<double>& startVelocities,
        const std::vector<double>& newVelocities) const;

    // Initial state from the centroidal diagram of the positions: q = p =
    // the centroidal sites, u = 0, w its weights.
    bool _MakeCentroidal(ParticleState& state, Result& res) const;

    const Domain&       _domain;
    std::vector<double> _volumes;
    Parameters          _params;
    IntegratorOptions   _options;
};

enum class IntegratorKind
{
    Softened,        // SoftenedIntegrator
    GM,              // GMIntegrator
    PowerParticles,  // PowerParticlesIntegrator
};

// The integrator of the given kind (nullptr for an unknown kind).
std::unique_ptr<Integrator> MakeIntegrator(
    IntegratorKind kind,
    const Domain& domain,
    std::vector<double> volumes,
    const Integrator::Parameters& params = Integrator::Parameters(),
    const IntegratorOptions& options = IntegratorOptions());

// Time step of the CFL condition of the 2015 Power Particles code:
// cfl * r_min / max_i max_k |v_ik|, with r_min the radius of the ball of the
// smallest volume; 0 if all velocities are zero, NaN if one is not finite.
double ComputeCFLStep(const std::vector<double>& velocities, const std::vector<double>& volumes, int dim, double cfl);

} // namespace PP

#endif // PP_CORE_INTEGRATOR_H
