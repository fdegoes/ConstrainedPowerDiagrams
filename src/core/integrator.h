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
    // Constrained with IntegratorOptions::_newmarkTheta > 0: the force f = q - p of the
    // potential at the previous step (dim per particle), unscaled by kappa.
    std::vector<double> _forces;
    // Constrained with IntegratorOptions::_generalizedAlphaRho >= 0: the accelerations of the
    // previous step, gauge included (dim per particle; zeros at the centroidal start).
    std::vector<double> _accelerations;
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
    std::string GetCSVRow(double t) const;
};

// Options of the specific integrators (MakeIntegrator); each uses its own.
struct IntegratorOptions
{
    // Softened: stiffness alpha > 0 of the centroid penalty.
    double _alpha = 1.0;
    // Softened: the implicit midpoint rule instead of Stormer-Verlet (latex/flow.tex, sec:flow-penalty,
    // with the potential kappa Phi_alpha, kappa = _stiffness = 1 / eps^2). The discrete Lagrangian
    // dt [sum V |(q1 - q0) / dt|^2 - kappa Phi_alpha((q0 + q1) / 2)] is variational (symplectic,
    // symmetric, second order). Since Phi_alpha(q) = int |x|^2 + alpha dist^2(b q, C) - b |q|^2
    // (Vbar-weighted, b = 1 + 1/alpha), the step is the minimization over the midpoint m of
    // 2 |m - a|^2 / dt^2 + kappa Phi_alpha(m) / 2 with a = q^k + dt v^k / 2, jointly convex in m and
    // c = Proj_C(b m) for b kappa dt^2 < 4, and m eliminates in closed form: one projection
    // (eq:flow-midpoint-projection, Algorithm alg:flow-midpoint),
    //   c = Proj_C(b' a),  b' = b / (1 - b kappa dt^2 / 4),  m = (a + zeta c) / (1 + zeta),
    //   zeta = (1 + alpha) kappa dt^2 / 4,  q^{k+1} = 2 m - q^k,  v^{k+1} = v^k + (1 + alpha) kappa dt (c - m),
    // solved as G_alpha' with sites and targets at a, 1 + 1/alpha' = b'. Unconditionally stable on the
    // stiff modes of the penalty (the explicit bound is dt < 2 / sqrt((1 + alpha) kappa)).
    bool _softenedMidpoint = false;
    // Softened: the backward Euler step as an incremental potential, v^{k+1} minimizing
    // sum V |v - v^k|^2 + kappa Phi_alpha(q^k + dt v), i.e. q^{k+1} minimizing
    // |q - qp|^2 / dt^2 + kappa Phi_alpha(q) with qp = q^k + dt v^k. Jointly convex in q and
    // c = Proj_C(b q) for b kappa dt^2 < 1, and q eliminates: one projection,
    //   c = Proj_C(g qp),  g = b / (1 - b kappa dt^2),  q^{k+1} = (qp + r c) / (1 + r),
    //   r = (1 + alpha) kappa dt^2,  v^{k+1} = (q^{k+1} - q^k) / dt,
    // solved as G_alpha' at sites = targets = qp with 1 + 1/alpha' = g. alpha = infinity is the
    // implicit projection of sec:flow-backward-euler (Algorithm alg:flow-projection): the constrained
    // potential Phi (q^{k+1} = c, g = 1 / (1 - kappa dt^2), alpha' = eps^2 / dt^2 - 1); at kappa dt^2 = 1 its
    // objective is linear and c is the centroids of the diagram of qp with the prescribed volumes
    // (one volume solve: advection, then a Lloyd step). First order and dissipative (not symplectic).
    bool _softenedImplicitEuler = false;
    // Softened, midpoint and backward Euler: measure the energy of the state at the start of each
    // step (Result::_startMeasures), which for alpha < infinity needs a G_alpha solve at q^k besides
    // the solve of the step. It is a diagnostic only: its iterations are not counted in the step, and
    // the step proceeds without it if it fails.
    bool _measureStartEnergy = true;
    // GM: scale kappa of the restoring force. 1 is the limit alpha -> 0 of
    // the softened integrator, 1 + alpha the strength of its centroid
    // residual (latex/flow.tex, Link to Gallouet & Merigot), 1 / eps^2 the
    // stiffness of Gallouet & Merigot (2018).
    // Constrained: scale kappa of the potential (the Lagrangian sum V |dq/dt|^2 - kappa Phi), whose
    // force kappa (q - p) pulls the particles towards their generators; 1 is latex/flow.tex.
    double _stiffness = 1.0;
    // Power Particles: fraction sigma of the move to the centroid in the
    // advection (0.5 in the 2015 code; latex/flow.tex, eq:flow-pp-step), Newton steps of the weights
    // (cap_max_iters) and their tolerance (cap_tolerance), and the diagonal
    // regularization eps of the Laplacian and Hessian (< 0: the 2015 values,
    // 1e-8 in 2D and 1e-6 in 3D).
    double _centroidBlend = 0.5;
    int    _weightIterations = 2;
    double _weightTolerance = 0.0;
    double _regularization = -1.0;
    // Constrained: projection of the velocities onto the tangent space of
    // the holonomic constraint (latex/flow.tex, the RATTLE paragraph of
    // sec:flow-discussion), i.e. Vbar-orthogonal to the generators, the
    // translations and the localized homotheties of the diagram: never
    // (SHAKE), on the initial velocities only, or after every step (RATTLE).
    enum class VelocityProjection
    {
        None,
        Initial,
        EveryStep
    };
    VelocityProjection _velocityProjection = VelocityProjection::None;
    // Constrained: the potential of the Lagrangian sum V |dq/dt|^2 - kappa Phi, scaled by kappa =
    // _stiffness. Quantization: Phi of latex/flow.tex (eq:flow-centroid-potential), whose force
    // kappa (q - p) acts through the generators p of the constrained diagram and is stiff along its
    // soft generator modes. Volume: the potential max_w F of the volume dual at the particles (the
    // potential of Gallouet & Merigot, the limit alpha -> 0 of the softened potential), whose force
    // kappa (c0 - q), with c0 the centroids of the particles' own diagram with the prescribed volumes,
    // has a Hessian bounded by 2 kappa Vbar; kappa = 1 / dt^2 makes the prediction c0 + dt v, the site
    // update of Power Particles.
    // Softened: the potential max G_alpha of latex/flow.tex (eq:flow-softened-potential), with
    // alpha = _alpha and sites and targets at the particles, whose force -(1 + 1/alpha) u_alpha
    // has a Hessian bounded by 2 kappa (1 + alpha) Vbar.
    enum class ConstrainedPotential
    {
        Quantization,
        Volume,
        Softened
    };
    ConstrainedPotential _constrainedPotential = ConstrainedPotential::Quantization;
    // Constrained, quantization potential: weight theta of the force at the new step in
    //   q+ - 2 q + q- = dt^2 kappa (theta f+ + (1 - 2 theta) f + theta f-) - gauge,
    // with f = q - p: 0 is Stormer-Verlet (eq:flow-discrete), 1/4 the average-acceleration
    // Newmark scheme (unconditionally stable on linear modes, variational: Kane et al. 2000), 1 the
    // force at the new step only (dissipative). For theta > 0 the implicit term folds into the
    // maximization of G_alpha with 1/alpha = beta / (1 - beta), beta = theta kappa dt^2 < 1.
    double _newmarkTheta = 0.0;
    // Constrained, quantization potential: the generalized-alpha scheme of Chung & Hulbert (1993)
    // with high-frequency spectral radius rho in [0, 1] (< 0: off), instead of the Newmark weight.
    // It treats the force implicitly as Newmark, folding into G_alpha with targets
    // (qtilde - beta q) / (1 - beta) and 1/alpha = beta / (1 - beta), beta = kappa dt^2 / ((2 - rho)(1 + rho)^2),
    // and keeps the velocities and accelerations (gauge included) of the Newmark relations. rho = 1 is
    // the average-acceleration scheme (theta = 1/4); rho < 1 damps the high frequencies (not variational).
    double _generalizedAlphaRho = -1.0;
    // Constrained: the sites of the joint dual of the correction, the particles q^k (latex/flow.tex,
    // eq:flow-line-constraint) or the prediction (its targets). The constraints act on the shifts
    // u = p - sites, so the sites only choose the homothety of the generators and the Newton path;
    // the new particles are the same.
    bool _sitesAtPrediction = false;
    // Constrained (quantization potential, theta = 0): the correction in the form
    //   q^{k+1} = q' - kappa dt^2 [s p^k + t + sum_B s_B (p^k - p^k_{c_B}) - q^k],  q' = q^k + dt v^k,
    // solved as the joint dual with sites and targets at q', the linear term kappa dt^2 q^k in the
    // shifts (JointDual::SetLinearTerm) and the gauge constraints of eq:flow-line-constraint.
    bool _predictionForm = false;
    // Constrained (quantization potential, theta = 0, shake correction): the prediction in the force
    // form q^k + dt v^k + kappa dt^2 (q^k - p^k) (true, the default, Algorithm alg:flow-constrained),
    // or the dilation qtilde = (1 + kappa dt^2) q^k + dt v^k of eq:flow-shake-step-pred (false). They
    // differ along the dilation gauge: the same new particles, with the dilation s of the gauge shifted
    // by kappa dt^2. The force form starts Newton closer to the solution (on the four-vortex flow, the
    // dilation form stalls at the first step for eps <= 10 dt, the force form at the second;
    // notes/sweep-2026-11-26.md).
    bool _shakeForcePrediction = true;
    // Constrained (shake correction): the start of the bordered Newton solve, which must satisfy the
    // gauge constraints of eq:flow-line-constraint.
    //   Zero      u = 0 and the weights of F at the sites q^k (MakeJointStart with s = 0).
    //   Current   the current diagram (generators p^k, shifted weights lambda^k, centroids q^k),
    //             moved by the homothety and branch dilations that satisfy the constraints.
    //   Advected  the generators p^k + (qtilde - q^k) with the weights of F (warm-started from
    //             lambda^k), moved likewise.
    // The homothety and branch dilations keep the cells (eq:lifted-homothety), so the start has the
    // prescribed volumes; any start gives the same maximizer. On the vortex flows the three starts fail
    // at the same steps, where the generators merge (notes/sweep-2026-11-26.md), so Zero is the default.
    enum class ConstrainedStart
    {
        Zero,
        Current,
        Advected
    };
    ConstrainedStart _constrainedStart = ConstrainedStart::Zero;
    // Constrained (quantization potential, theta = 0): the correction of the prediction
    // qtilde = (1 + kappa dt^2) q^k + dt v^k (eq:flow-shake-step-pred) back onto the realizable
    // centroids, the boundary of the convex set C.
    //   Shake       along the generators p^k with the gauge constraints (eq:flow-shake-step-corr).
    //   Projection  q^{k+1} = Proj_C(qtilde), the Vbar-weighted projection: the normal is that of
    //               the new diagram. By eq:regularized-projection, the maximizer of G_alpha with
    //               sites q and targets z - q / alpha has the centroids Proj_C(z) for any alpha, so
    //               each projection is one G_alpha solve, without gauge constraints.
    //   Symmetric   q^{k+1} = qtilde + mu (n^{k-1} + n^{k+1}) + t with q^{k+1} on the boundary of C:
    //               symmetric in k - 1 <-> k + 1, hence time-reversible. The normals are scaled as
    //               the gradient of the gauge function of C about its interior point (every centroid
    //               at the domain centroid o), n_i = p^c_i / sum_j Vbar_j p^c_j . (c_j - o), with
    //               p^c the generators minus their Vbar-weighted mean; mu by a secant search, one
    //               projection per evaluation.
    //   Nearest     q^{k+1} = Proj_C(qtilde - tau n^k), with tau the smallest minimizer of the convex
    //               distance h(tau) = |qtilde - tau n^k - Proj_C(qtilde - tau n^k)|_Vbar: the weighted
    //               projection onto C that leaves the correction along the normal at q^k free and
    //               charges the rest. When the line qtilde - tau n^k meets C, h vanishes at its first
    //               crossing, the root of SHAKE (the translations are normal to the affine hull of C,
    //               so the projection removes them; no cut cells are handled); otherwise the step is
    //               the point of C closest to the line. Newton on h from tau = 0 stays below the
    //               crossing (h convex and decreasing up to it); passing the minimum of h shows that
    //               the line misses C, which is then found by regula falsi on h'.
    enum class ConstrainedCorrection
    {
        Shake,
        Projection,
        Symmetric,
        Nearest
    };
    ConstrainedCorrection _correction = ConstrainedCorrection::Shake;
    // Constrained, Projection and Symmetric: alpha of the G_alpha solves (0: 1 / (kappa dt^2), or
    // 1 / dt^2 for kappa = 0). It only scales the generators, alpha (z - Proj_C(z)), and the
    // conditioning of the solve, not the projection.
    double _projectionAlpha = 0.0;
    // Constrained, Projection and Symmetric: fraction beta of a Lloyd step after each step (0: none).
    // The generators p, defined up to a homothety, are first brought to the scale of the particles
    // c by the Vbar-weighted least-squares fit p ~ a c + b, phat = (p - b) / a; then
    // p <- phat + beta (c - phat), the weights realize the volumes again, the new particles are the
    // new centroids, and the velocities are kept (as Power Particles keeps its velocities). Not
    // variational: the step is no longer time-reversible.
    double _projectionLloyd = 0.0;
    // Constrained, Projection and Symmetric: the force of the prediction. Dilation: kappa q^k
    // (eq:flow-shake-step-pred), whose difference with the force kappa (q - p) of the potential is a
    // normal at q^k, which SHAKE absorbs exactly but the projections, whose normals are at other
    // steps, do not; it pushes the prediction outside C by about kappa dt^2 |q|. Quantization:
    // kappa (q^k - phat^k), phat the generators in the frame of the particles (the homothety fit of
    // _projectionLloyd), without its components along the normal at q^k and the translations (which
    // SHAKE absorbs; the normal part would pull the prediction inside C): the prediction then leaves
    // C only by the curvature of the tangent step. alpha is adapted to keep the generators at the
    // scale of the particles (unless _projectionAlpha > 0).
    enum class ProjectionForce
    {
        Dilation,
        Quantization
    };
    ProjectionForce _projectionForce = ProjectionForce::Dilation;
};

// One time step of a particle fluid whose particles carry the prescribed
// volumes Vbar (their masses, at unit density). The integrators work in 2D
// and 3D (the dimension of the domain). The fluid fills the whole domain, with
// the volumes summing to the domain volume, unless the domain has a free
// surface (Domain::HasFreeSurface()): then the cells are clipped by the balls
// of radius sqrt(lambda_i) about their generators, the volumes sum to the
// fluid volume, and the constrained integrator needs no gauge (every fluid
// component must reach the free surface). Step() advances the state by dt and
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
        double _maxVolumeError = 0.0;  // max_i |V_i - Vbar_i| / Vbar_i
        double _maxCentroidGap = 0.0;  // max_i |q_i - c_i|
        int    _numProjected = 0;      // Power Particles: particles pushed back into the domain
        // Energy and momentum of the state on return. For the softened and GM
        // integrators, its potential is measured on the diagram solved at the
        // start of the step, i.e. at the previous positions: use
        // _startMeasures, or Measure(), to pair the kinetic and potential
        // energies of one time level.
        FlowMeasures _measures;
        // Energy and momentum of the state at the start of the step (before
        // the gravity kick), on the diagram the step solves for it, so that
        // the kinetic and potential energies are those of the same time
        // level, at no extra solve. Empty for Power Particles.
        FlowMeasures _startMeasures;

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
    //   Constrained:     Q + R            (R = 0 at the solution)
    //   Softened:        Q + (1 + alpha) R   (eq:flow-softened-potential)
    //   GM:              kappa (Q + R)
    //   Power Particles: 0 (the pressure is not a potential force)
    virtual double GetPotential(double quantization, double centroidResidual) const = 0;

    // Energy and momentum of state, on its power diagram: built from the
    // state for the constrained integrator and Power Particles, and solved
    // at its positions for the softened and GM integrators (one dual solve),
    // as at the start of their steps.
    virtual bool Measure(const ParticleState& state, FlowMeasures& measures, std::string& err) const;

protected:
    int _GetDimension() const;

    // Copies in to out with the empty fields filled with zeros; false (and
    // res._error) if the sizes do not match the volumes.
    bool _Prepare(const ParticleState& in, ParticleState& out, Result& res) const;

    // v += dt g.
    void _ApplyGravity(std::vector<double>& velocities, double dt) const;

    // Generators p = q + u and power weights lambda = w + |u|^2 of state.
    void _GetDiagram(const ParticleState& state, std::vector<double>& p, std::vector<double>& lambda) const;
    // Moves the particles to the centroids of the diagram of the state, which is kept (the
    // generators p and shifted weights lambda): with a free surface, the start of the integrators
    // whose particles are centroids.
    bool _MoveToCentroids(ParticleState& state, std::string& err) const;
    // Sets the shifts and weights of state so that its diagram is (p, lambda)
    // at its positions.
    void _SetDiagram(ParticleState& state, const std::vector<double>& p, const std::vector<double>& lambda) const;

    // Power diagram of state (targets at the positions, so that its power
    // weights are w + |u|^2).
    bool _BuildDiagram(const ParticleState& state, ShiftedDiagram& diagram, std::string& err) const;

    // Fills the cells and diagnostics of res from the diagram of state.
    void _Finish(const ShiftedDiagram& diagram, const ParticleState& state, Result& res) const;

    // Energy and momentum of state, whose power diagram is diagram.
    FlowMeasures _Measure(const ShiftedDiagram& diagram, const ParticleState& state) const;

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
    Constrained,     // ConstrainedIntegrator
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
// smallest volume; 0 if all velocities are zero.
double ComputeCFLStep(const std::vector<double>& velocities, const std::vector<double>& volumes, int dim, double cfl);

} // namespace PP

#endif // PP_CORE_INTEGRATOR_H
