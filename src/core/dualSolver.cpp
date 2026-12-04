#include "core/dualSolver.h"
#include "core/domain.h"
#include "core/geometry.h"

#include <Eigen/Dense>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <ostream>

namespace PP
{

namespace
{

// Appends a sentence to a (possibly empty) message.
void
_AppendMessage(std::string& message, const std::string& sentence)
{
    if (not message.empty()) {
        message += " ";
    }
    message += sentence;
}

// True if two generators of the diagram are equal: their cells cannot both
// be non-empty (e.g. duplicate sites with equal shifts and weights).
bool
_HasCoincidentGenerators(const ShiftedDiagram& diagram)
{
    const int dim = diagram.GetDimension();
    std::vector<int> order(diagram.GetNumSites());
    std::iota(order.begin(), order.end(), 0);
    const auto less = [&](int a, int b) {
        const double* pa = diagram.GetGenerator(a);
        const double* pb = diagram.GetGenerator(b);
        return std::lexicographical_compare(pa, pa + dim, pb, pb + dim);
    };
    std::sort(order.begin(), order.end(), less);
    for (size_t k = 1; k < order.size(); ++k) {
        if (not less(order[k - 1], order[k])) {
            return true;
        }
    }
    return false;
}

bool
_CheckDualInputs(
    const Domain& domain,
    const std::vector<double>& sites,
    const std::vector<double>& targets,
    const std::vector<double>& volumes,
    std::string& err)
{
    if (not domain.IsValid()) {
        err = "Invalid clipping domain.";
        return false;
    }
    const size_t n = volumes.size();
    const size_t dim = size_t(domain.GetDimension());
    if (n == 0 or sites.size() != dim * n or targets.size() != dim * n) {
        err = "Number of sites, targets and target volumes do not match.";
        return false;
    }
    if (not std::all_of(volumes.begin(), volumes.end(), [](double v) { return v > 0.0 and std::isfinite(v); })) {
        err = "Target volumes must be positive.";
        return false;
    }
    if (not AreAllFinite(sites) or not AreAllFinite(targets)) {
        err = "Sites or targets are not finite.";
        return false;
    }
    return true;
}

// Multipliers z from shifts and weights, zeros where the sizes do not
// match the dual.
JointDual::Vector
_PackInitial(const JointDual& dual, std::vector<double>& shifts, std::vector<double>& weights)
{
    const size_t n = size_t(dual.GetNumSites());
    if (shifts.size() != size_t(dual.GetDimension()) * n) {
        shifts.assign(dual.GetDimension() * n, 0.0);
    }
    if (weights.size() != n) {
        weights = GetDefaultWeights(dual.GetDomain(), dual.GetVolumes());
    }
    return dual.Pack(shifts, weights);
}

double
_Seconds(std::chrono::steady_clock::time_point start)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

// Objective changes below this are indistinguishable from round-off.
double
_ComputeRoundoff(double value)
{
    return 16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::fabs(value));
}

DualSolver::Result
_MakeInputError(const std::string& err)
{
    DualSolver::Result res;
    res._error = err;
    return res;
}

} // namespace

const char*
DualSolver::GetStatusString(Status s)
{
    switch (s) {
    case Status::Converged:           return "converged";
    case Status::MaxIterations:       return "max iterations";
    case Status::LineSearchFailed:    return "line search failed";
    case Status::DampingFailed:       return "damping failed";
    case Status::FactorizationFailed: return "factorization failed";
    case Status::InvalidInput:        return "invalid input";
    }
    return "unknown";
}

bool
DualSolver::_Start(const JointDual& dual, const Vector& z, Result& res)
{
    const auto t0 = std::chrono::steady_clock::now();
    const bool built = dual.Build(z, res._diagram, res._error);
    res._buildSeconds += _Seconds(t0);
    if (not built) {
        res._status = Status::InvalidInput;
        return false;
    }
    if (_HasCoincidentGenerators(res._diagram)) {
        res._status = Status::InvalidInput;
        res._error = "Some generators coincide at the start (e.g. duplicate sites), so their cells cannot both be non-empty.";
        return false;
    }
    const int empty = res._diagram.GetNumEmptyCells();
    if (empty > 0) {
        _AppendMessage(res._warning, std::to_string(empty) + " cell(s) are empty at the start.");
    }
    res._value = dual.GetValue(z, res._diagram);
    if (not std::isfinite(res._value)) {
        res._status = Status::InvalidInput;
        res._error = "The objective is not finite at the start.";
        return false;
    }
    return true;
}

bool
DualSolver::_Factorize(const JointDual& dual, const ShiftedDiagram& diagram, Result& res)
{
    const auto t0 = std::chrono::steady_clock::now();
    dual.GetNegatedHessian(diagram, _params._regularization, _N);
    res._hessianSeconds += _Seconds(t0);
    const auto t1 = std::chrono::steady_clock::now();
    // The damped matrices N + mu D^2 share the pattern of N (its diagonal
    // is stored): one symbolic analysis per iteration.
    // N is made of (d + 1) x (d + 1) blocks, one per pair of neighbor sites.
    _llt.SetKind(_params._linearSolver, _params._pcgTolerance, _params._pcgMaxIterations);
    _llt.SetBlockSize(dual.GetStride());
    _llt.analyzePattern(_N);
    _damped = _N;
    _dampedDiagonal.resize(size_t(_N.rows()));
    for (Eigen::Index k = 0; k < _N.outerSize(); ++k) {
        SparseMatrix::InnerIterator it(_damped, k);
        while (it and it.row() < k) {
            ++it;
        }
        if (not it or it.row() != k) {
            return false;  // not reached: GetNegatedHessian() stores the diagonal
        }
        _dampedDiagonal[size_t(k)] = &it.valueRef();
    }
    bool ok = true;
    if (_UsesUndampedStep()) {
        _llt.factorize(_N);
        ok = _llt.info() == Eigen::Success;
    }
    res._factorSeconds += _Seconds(t1);
    return ok;
}

bool
DualSolver::_ComputeStep(
    const JointDual& dual,
    const Vector&,
    const ShiftedDiagram&,
    const Vector& g,
    Vector& dz,
    Vector& stationarity)
{
    dz = _SolveFactorized(g);
    stationarity = g;
    return _llt.info() == Eigen::Success;
}

void
DualSolver::_Log(const Result& res, double stepLength, const JointDual& dual) const
{
    if (_params._log == nullptr) {
        return;
    }
    *_params._log << "  iter " << res._iterations << "  value " << res._value << "  volume residual "
                  << res._volumeResidual << "  shift residual " << res._shiftResidual << "  step " << stepLength
                  << std::endl;
    for (const auto& pair : _params._watchFacets) {
        double length = 0.0;
        if (res._diagram.GetNumFacets() > 0) {
            for (size_t f = 0; f < res._diagram.GetNumFacets(); ++f) {
                const auto& F = res._diagram.GetFacet(f);
                if (F._i == pair.first and F._j == pair.second) {
                    length = F._area;
                }
            }
        }
        *_params._log << "    facet " << pair.first << "-" << pair.second << " length " << length << std::endl;
    }
    // The three cells with the largest relative volume error: site, generator, volume against target, and the
    // arc of its free surface (0 if none).
    const ShiftedDiagram& d = res._diagram;
    const std::vector<double>& target = dual.GetVolumes();
    std::vector<std::pair<double, int>> err;
    for (int i = 0; i < dual.GetNumSites(); ++i) {
        err.push_back({std::fabs(d.GetVolume(i) - target[size_t(i)]) / target[size_t(i)], i});
    }
    std::partial_sort(err.begin(), err.begin() + std::min<size_t>(3, err.size()), err.end(), std::greater<>());
    for (size_t k = 0; k < std::min<size_t>(3, err.size()); ++k) {
        const int i = err[k].second;
        double arc = 0.0;
        for (size_t s = 0; s < d.GetNumSurfaces(); ++s) {
            if (d.GetSurface(s)._i == i) {
                arc = d.GetSurface(s)._area;
            }
        }
        *_params._log << "    cell " << i << " generator (" << d.GetGenerator(i)[0] << ", " << d.GetGenerator(i)[1]
                      << ") volume " << d.GetVolume(i) << " target " << target[size_t(i)] << " arc " << arc << std::endl;
    }
}

bool
DualSolver::_TakeLineSearchStep(const JointDual& dual, const Vector& g, const Vector& dz, Vector& z, Result& res)
{
    const auto t0 = std::chrono::steady_clock::now();
    const LineSearch::Result ls =
        LineSearch(_params._lineSearch).Search(dual, res._value, g, res._residual, dz, z, res._diagram);
    res._buildSeconds += _Seconds(t0);
    res._numBuilds += ls._halvings + 1;
    if (not ls._accepted) {
        // ls._error: why the last trial diagram could not be built, if so.
        res._status = Status::LineSearchFailed;
        res._error = ls._error;
        return false;
    }
    res._value = ls._value;
    ++res._iterations;
    _Log(res, ls._stepLength, dual);
    return true;
}

double
DualSolver::_ComputeTrialResidual(const JointDual& dual, const Vector& g) const
{
    return dual.GetResidual(g);
}

bool
DualSolver::_ComputeStationarity(const JointDual&, const Vector& g, Vector& stationarity)
{
    stationarity = g;
    return true;
}

double
DualSolver::_ComputeModelIncrease(const Vector& g, const Vector& p) const
{
    return g.dot(p) - 0.5 * p.dot(_N * p);
}

bool
DualSolver::_ComputeDampedStep(const JointDual& dual, const Vector& g, double mu, Vector& p)
{
    std::copy(_N.valuePtr(), _N.valuePtr() + _N.nonZeros(), _damped.valuePtr());
    for (size_t k = 0; k < _dampedDiagonal.size(); ++k) {
        *_dampedDiagonal[k] += mu * _scale2[Eigen::Index(k)];
    }
    _llt.factorize(_damped);
    if (_llt.info() != Eigen::Success) {
        return false;
    }
    p = _SolveFactorized(g);
    return _llt.info() == Eigen::Success;  // a Pcg solve can fail
}

bool
DualSolver::_TakeDampedStep(const JointDual& dual, const Vector& g, Vector& z, Result& res)
{
    const Damping& lm = _params._damping;
    _scale2 = _N.diagonal().cwiseMax(1e-300);
    if (_resetDamping) {
        _mu = lm._initialDamping;
        _muGrowth = 2.0;
        _resetDamping = false;
    }
    ShiftedDiagram trial;
    Vector p;
    std::string trialError;
    for (int k = 0; k <= lm._maxRejections; ++k) {
        if (_mu > lm._maxDamping) {
            break;
        }
        const auto t0 = std::chrono::steady_clock::now();
        const bool stepped = _ComputeDampedStep(dual, g, _mu, p);
        res._factorSeconds += _Seconds(t0);
        if (not stepped) {
            res._status = Status::FactorizationFailed;
            return false;
        }
        if (_params._stretchLimit > 0.0 and dual.HasFrozenEdges()) {
            // Fraction to the boundary: shorten the step so that no frozen
            // edge shrinks below the limit, rather than rejecting it (which
            // would also raise the damping of the next steps).
            p *= dual.GetMaxStep(z, p, _params._stretchLimit);
        }
        const double predicted = _ComputeModelIncrease(g, p);
        const Vector zTrial = z + p;
        ++res._numBuilds;
        const auto t1 = std::chrono::steady_clock::now();
        // A trial whose diagram cannot be built (e.g. an undefined power
        // vertex of nearly collinear generators) is rejected like any other.
        const bool built = dual.Build(zTrial, trial, trialError);
        res._buildSeconds += _Seconds(t1);
        double value = res._value;
        double rho = -1.0;
        if (built and _AcceptTrial(dual, zTrial, trial, predicted, lm._acceptRatio, res, value, rho)) {
            // Nielsen: mu *= max(1/3, 1 - (2 rho - 1)^3).
            const double t = 2.0 * rho - 1.0;
            _mu = std::max(lm._minDamping, _mu * std::max(1.0 / 3.0, 1.0 - t * t * t));
            _muGrowth = 2.0;
            z = zTrial;
            res._diagram = std::move(trial);
            res._value = value;
            ++res._iterations;
            _Log(res, _mu, dual);
            return true;
        }
        _mu = std::max(_mu, 1e-300) * _muGrowth;
        _muGrowth *= 2.0;
    }
    res._status = Status::DampingFailed;
    if (not trialError.empty()) {
        res._error = trialError;
    }
    return false;
}

void
DualSolver::_BuildCoarseSpace(const JointDual& dual)
{
    // Hat functions of a grid of G cells per axis over the bounding box of
    // the targets, at the targets: coefficient d m + c (node m, component c)
    // moves the shift component c of the sites around node m.
    const int dim = dual.GetDimension();
    const int n = dual.GetNumSites();
    const int G = _params._coarseGridSize;
    const std::vector<double>& t = dual.GetTargets();
    double lo[3], hi[3];
    for (int c = 0; c < dim; ++c) {
        lo[c] = HUGE_VAL;
        hi[c] = -HUGE_VAL;
        for (int i = 0; i < n; ++i) {
            lo[c] = std::min(lo[c], t[size_t(dim * i + c)]);
            hi[c] = std::max(hi[c], t[size_t(dim * i + c)]);
        }
    }
    int numNodes = 1;
    for (int c = 0; c < dim; ++c) {
        numNodes *= G + 1;
    }
    std::vector<Eigen::Triplet<double>> entries;
    for (int i = 0; i < n; ++i) {
        int cell[3];
        double frac[3];
        for (int c = 0; c < dim; ++c) {
            const double x = hi[c] > lo[c] ? (t[size_t(dim * i + c)] - lo[c]) / (hi[c] - lo[c]) * G : 0.0;
            cell[c] = std::min(G - 1, std::max(0, int(std::floor(x))));
            frac[c] = std::min(1.0, std::max(0.0, x - cell[c]));
        }
        for (int corner = 0; corner < (1 << dim); ++corner) {
            int node = 0;
            double phi = 1.0;
            for (int c = dim - 1; c >= 0; --c) {
                const int bit = (corner >> c) & 1;
                node = node * (G + 1) + cell[c] + bit;
                phi *= bit ? frac[c] : 1.0 - frac[c];
            }
            if (phi > 0.0) {
                for (int c = 0; c < dim; ++c) {
                    entries.emplace_back(dim * i + c, dim * node + c, phi);
                }
            }
        }
    }
    _coarseP.resize(dim * n, dim * numNodes);
    _coarseP.setFromTriplets(entries.begin(), entries.end());
}

bool
DualSolver::_TakeCoarseStep(JointDual& dual, const Vector& g, double fineIncrease, Vector& z, Result& res)
{
    using Dense = Eigen::MatrixXd;
    const int dim = dual.GetDimension();
    const int n = dual.GetNumSites();
    const int stride = dual.GetStride();
    // N without the pair regularization, split into the shift and weight
    // blocks.
    const auto t0 = std::chrono::steady_clock::now();
    SparseMatrix Nc;
    dual.SetPairActivity(0.0);  // _Solve() sets it again at the next iteration
    dual.GetNegatedHessian(res._diagram, _params._regularization, Nc);
    res._hessianSeconds += _Seconds(t0);
    const auto t1 = std::chrono::steady_clock::now();
    std::vector<int> block(size_t(Nc.rows())), local(size_t(Nc.rows()));  // block 0: shift, 1: weight
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < dim; ++c) {
            block[size_t(stride * i + c)] = 0;
            local[size_t(stride * i + c)] = dim * i + c;
        }
        block[size_t(stride * i + dim)] = 1;
        local[size_t(stride * i + dim)] = i;
    }
    std::vector<Eigen::Triplet<double>> uu, uw, ww;
    for (Eigen::Index k = 0; k < Nc.outerSize(); ++k) {
        for (SparseMatrix::InnerIterator it(Nc, k); it; ++it) {
            const int r = int(it.row()), c = int(it.col());
            const int br = block[size_t(r)], bc = block[size_t(c)];
            const int lr = local[size_t(r)], lc = local[size_t(c)];
            if (br == 0 and bc == 0) {
                uu.emplace_back(lr, lc, it.value());
            } else if (br == 0 and bc == 1) {
                uw.emplace_back(lr, lc, it.value());
            } else if (br == 1 and bc == 1) {
                ww.emplace_back(lr, lc, it.value());
            }
        }
    }
    SparseMatrix Nuu(dim * n, dim * n), Nuw(dim * n, n), Nww(n, n);
    Nuu.setFromTriplets(uu.begin(), uu.end());
    Nuw.setFromTriplets(uw.begin(), uw.end());
    Nww.setFromTriplets(ww.begin(), ww.end());
    Vector gu(dim * n), gw(n);
    for (int i = 0; i < n; ++i) {
        for (int c = 0; c < dim; ++c) {
            gu[dim * i + c] = g[stride * i + c];
        }
        gw[i] = g[stride * i + dim];
    }
    // Weights eliminated: for coarse coefficients a, the weights maximizing
    // the model are y - X a, with X = Nww^-1 Nwu P and y = Nww^-1 gw.
    _weightLlt.SetBlockSize(1);
    _weightLlt.compute(Nww);
    if (_weightLlt.info() != Eigen::Success) {
        res._factorSeconds += _Seconds(t1);
        return false;
    }
    const SparseMatrix& P = _coarseP;
    const Eigen::Index k = P.cols();
    const Dense B = Dense(SparseMatrix(Nuw.transpose() * P));  // Nwu P, n x k
    Dense X(n, k);
    for (Eigen::Index j = 0; j < k; ++j) {
        X.col(j) = _weightLlt.solve(B.col(j));
    }
    const Vector y = _weightLlt.solve(gw);
    Dense S = Dense(SparseMatrix(P.transpose() * (Nuu * P))) - B.transpose() * X;
    S = 0.5 * (S + S.transpose());
    const Vector r = P.transpose() * gu - B.transpose() * y;
    const Vector D2 = S.diagonal().cwiseMax(1e-300);
    res._factorSeconds += _Seconds(t1);

    const Damping& lm = _params._damping;
    ShiftedDiagram trial;
    std::string trialError;
    Vector dz(Nc.rows());
    for (int rejections = 0; rejections <= lm._maxRejections; ++rejections) {
        if (_coarseMu > lm._maxDamping) {
            break;
        }
        Dense Sd = S;
        Sd.diagonal() += _coarseMu * D2;
        const Eigen::LDLT<Dense> ldlt(Sd);
        if (ldlt.info() != Eigen::Success) {
            return false;
        }
        const Vector a = ldlt.solve(r);
        const Vector du = P * a;
        const Vector dw = y - X * a;
        for (int i = 0; i < n; ++i) {
            for (int c = 0; c < dim; ++c) {
                dz[stride * i + c] = du[dim * i + c];
            }
            dz[stride * i + dim] = dw[i];
        }
        if (_params._stretchLimit > 0.0 and dual.HasFrozenEdges()) {
            dz *= dual.GetMaxStep(z, dz, _params._stretchLimit);
        }
        const double predicted = g.dot(dz) - 0.5 * dz.dot(Nc * dz);
        if (rejections == 0 and not (predicted > _params._coarseGainRatio * fineIncrease)) {
            return false;  // the fine step is expected to do as well
        }
        const Vector zTrial = z + dz;
        ++res._numBuilds;
        const auto t2 = std::chrono::steady_clock::now();
        const bool built = dual.Build(zTrial, trial, trialError);
        res._buildSeconds += _Seconds(t2);
        double value = res._value;
        double rho = -1.0;
        if (built and _AcceptTrial(dual, zTrial, trial, predicted, lm._acceptRatio, res, value, rho)) {
            const double t = 2.0 * rho - 1.0;
            _coarseMu = std::max(lm._minDamping, _coarseMu * std::max(1.0 / 3.0, 1.0 - t * t * t));
            _coarseMuGrowth = 2.0;
            z = zTrial;
            res._diagram = std::move(trial);
            res._value = value;
            ++res._iterations;
            ++res._coarseSteps;
            _Log(res, _coarseMu, dual);
            if (_params._log != nullptr) {
                *_params._log << "    coarse step: predicted increase " << predicted << " rho " << rho << " rejections "
                              << rejections << std::endl;
            }
            return true;
        }
        _coarseMu = std::max(_coarseMu, 1e-300) * _coarseMuGrowth;
        _coarseMuGrowth *= 2.0;
    }
    return false;
}

bool
DualSolver::_AcceptTrial(
    const JointDual& dual,
    const Vector& zTrial,
    const ShiftedDiagram& trial,
    double predicted,
    double acceptRatio,
    const Result& res,
    double& value,
    double& rho) const
{
    rho = -1.0;
    if (not (trial.GetMinVolume() > _params._lineSearch._minVolume)) {
        return false;
    }
    if (_params._stretchLimit > 0.0 and dual.HasFrozenEdges() and
        not (dual.GetMinStretch(zTrial) >= _params._stretchLimit * (1.0 - 1e-12))) {
        return false;
    }
    value = dual.GetValue(zTrial, trial);
    const double roundoff = _ComputeRoundoff(res._value);
    if (predicted <= roundoff) {
        Vector gTrial;
        dual.GetGradient(zTrial, trial, gTrial);
        // The increase is not measurable: accept if the residual decreases
        // (the same residual as res._residual: of the stationarity condition
        // with the border rows, when there are any) and the objective does
        // not decrease beyond round-off.
        rho = (value >= res._value - roundoff and _ComputeTrialResidual(dual, gTrial) < res._residual) ? 1.0 : -1.0;
        return rho > 0.0;
    }
    rho = (value - res._value) / predicted;
    return rho > acceptRatio;
}

DualSolver::Result
DualSolver::_Solve(JointDual& dual, Vector& z, bool useLineSearch)
{
    _useLineSearch = useLineSearch;
    _llt.ResetIterations();
    Result res;
    res._previousBuilds = _buildOffset;
    if (not _Start(dual, z, res)) {
        return res;
    }
    res._numBuilds = 1;

    dual.SetTolerances(_params._volumeTolerance, _params._shiftTolerance);
    dual.SetHessianMinDistanceRatio(_params._hessianClamp ? _params._regularization : 0.0);
    dual.SetPairRegularization(_params._pairRegularizationRadius, _params._pairRegularizationScale);
    dual.ClearFrozenEdges();
    const bool freeze = dual.HasShifts() and not _useLineSearch and _params._stretchLimit > 0.0;
    double startShiftResidual = -1.0;
    _resetDamping = true;
    const bool coarse = _coarseAllowed and _params._coarseGridSize > 0 and dual.HasShifts() and dual.HasWeights() and
                        not _useLineSearch;
    if (coarse) {
        _BuildCoarseSpace(dual);
        _coarseMu = _params._damping._initialDamping;
        _coarseMuGrowth = 2.0;
    }
    std::vector<double> residuals;      // of the iterates, for the stall test of the coarse steps
    double fineIncrease = HUGE_VAL;     // actual increase of the last fine step
    Vector g, dz, stationarity;
    for (;;) {
        dual.GetGradient(z, res._diagram, g);
        if (_params._pairRegularizationRadius > 0.0 and dual.HasShifts()) {
            // Activity of the pair regularization from the shift residual of
            // the gradient: 1 at the start, 0 at convergence.
            double volume, shift;
            dual.GetResiduals(g, volume, shift);
            if (startShiftResidual < 0.0) {
                startShiftResidual = shift;
            }
            dual.SetPairActivity(startShiftResidual > 0.0 ? std::min(1.0, shift / startShiftResidual) : 0.0);
        }
        if (freeze) {
            // Edges of this diagram, whose shrinking the steps limit.
            dual.FreezeEdges(res._diagram);
        }
        if (not _Factorize(dual, res._diagram, res)) {
            res._status = Status::FactorizationFailed;
            return res;
        }
        const auto t0 = std::chrono::steady_clock::now();
        bool stepped = true;
        if (_UsesUndampedStep()) {
            stepped = _ComputeStep(dual, z, res._diagram, g, dz, stationarity);
        } else {
            stepped = _ComputeStationarity(dual, g, stationarity);  // the damped steps alone use N
        }
        res._factorSeconds += _Seconds(t0);
        res._pcgIterations = _llt.GetIterations();
        if (not stepped) {
            res._status = Status::FactorizationFailed;
            return res;
        }
        dual.GetResiduals(stationarity, res._volumeResidual, res._shiftResidual);
        res._residual = dual.GetResidual(stationarity);
        if (_params._onIterate) {
            _params._onIterate(dual, z, res);
        }
        if (res._residual <= 1.0) {
            res._status = Status::Converged;
            return res;
        }
        if (res._iterations >= _params._maxIterations) {
            res._status = Status::MaxIterations;
            return res;
        }
        residuals.push_back(res._residual);
        if (coarse) {
            const size_t W = size_t(std::max(1, _params._coarseStallWindow));
            if (residuals.size() > W and
                res._residual > _params._coarseStallFactor * residuals[residuals.size() - 1 - W] and
                _TakeCoarseStep(dual, g, fineIncrease, z, res)) {
                continue;
            }
        }
        const double before = res._value;
        const bool ok = useLineSearch ? _TakeLineSearchStep(dual, g, dz, z, res)
                                      : _TakeDampedStep(dual, g, z, res);
        fineIncrease = res._value - before;
        res._pcgIterations = _llt.GetIterations();
        if (not ok) {
            return res;
        }
    }
}

DualSolver::Result
SoftenedSolver::Solve(
    const Domain& domain,
    const std::vector<double>& sites,
    const std::vector<double>& targets,
    const std::vector<double>& volumes,
    double alpha,
    std::vector<double>& shifts,
    std::vector<double>& weights)
{
    std::string err;
    if (not _CheckDualInputs(domain, sites, targets, volumes, err)) {
        return _MakeInputError(err);
    }
    if (not (alpha > 0.0) or not std::isfinite(alpha)) {
        return _MakeInputError("The stiffness alpha must be positive and finite.");
    }
    JointDual dual(domain, sites, targets, volumes, alpha, JointDual::Unknowns::ShiftsAndWeights);
    Vector z = _PackInitial(dual, shifts, weights);
    Result res = _Solve(dual, z);
    dual.Unpack(z, shifts, weights);
    return res;
}

DualSolver::Result
CentroidSolver::Solve(
    const Domain& domain,
    const std::vector<double>& sites,
    const std::vector<double>& targets,
    const std::vector<double>& weights,
    const std::vector<double>& volumes,
    std::vector<double>& shifts,
    double alpha)
{
    std::string err;
    if (not _CheckDualInputs(domain, sites, targets, volumes, err)) {
        return _MakeInputError(err);
    }
    if (weights.size() != volumes.size() or not AreAllFinite(weights)) {
        return _MakeInputError("The fixed weights must be one finite value per site.");
    }
    if (not (alpha > 0.0)) {
        return _MakeInputError("The stiffness alpha must be positive.");
    }
    JointDual dual(domain, sites, targets, volumes, alpha, JointDual::Unknowns::Shifts);
    dual.SetFixedWeights(weights);
    std::vector<double> w = weights;
    Vector z = _PackInitial(dual, shifts, w);
    Result res = _Solve(dual, z);
    dual.Unpack(z, shifts, w);
    return res;
}

DualSolver::Result
JointSolver::Solve(
    const Domain& domain,
    const std::vector<double>& sites,
    const std::vector<double>& targets,
    const std::vector<double>& volumes,
    std::vector<double>& shifts,
    std::vector<double>& weights)
{
    std::string err;
    if (not _CheckDualInputs(domain, sites, targets, volumes, err)) {
        return _MakeInputError(err);
    }
    JointDual dual(domain, sites, targets, volumes, HUGE_VAL, JointDual::Unknowns::ShiftsAndWeights);
    const Vector z0 = _PackInitial(dual, shifts, weights);
    Vector z = z0;
    _buildOffset = 0;
    _coarseAllowed = true;
    Result res = _Solve(dual, z);
    // Restarts from the start z0 with a wider pair regularization (see Parameters::_pairRestarts): it changes the early
    // iterations, which decide whether close generator pairs collapse. The
    // result is the converged attempt, or the one with the smallest
    // residual; counts and timers add up over the attempts.
    const Parameters saved = GetParameters();
    Result best = res;
    Vector zBest = z;
    int iterations = res._iterations, builds = res._numBuilds, coarseSteps = res._coarseSteps;
    int pcgIterations = res._pcgIterations;
    double buildSeconds = res._buildSeconds, hessianSeconds = res._hessianSeconds;
    double factorSeconds = res._factorSeconds;
    std::string warning = res._warning;
    int attempts = 1;
    best._attemptIterations = res._iterations;
    for (int k = 0; k < saved._pairRestarts and saved._pairRegularizationRadius > 0.0; ++k) {
        if (res._status != Status::MaxIterations and res._status != Status::DampingFailed) {
            break;
        }
        GetParameters()._pairRegularizationRadius *= saved._pairRestartGrowth;
        _buildOffset = builds;
        z = z0;
        res = _Solve(dual, z);
        ++attempts;
        iterations += res._iterations;
        builds += res._numBuilds;
        coarseSteps += res._coarseSteps;
        pcgIterations += res._pcgIterations;
        buildSeconds += res._buildSeconds;
        hessianSeconds += res._hessianSeconds;
        factorSeconds += res._factorSeconds;
        if (not res._warning.empty()) {
            warning += (warning.empty() ? "" : " ") + res._warning;
        }
        // Only attempts that ran their iterations have a residual (a failed
        // factorization or start keeps the default 0).
        const bool ran = res._status == Status::MaxIterations or res._status == Status::DampingFailed;
        if (res.HasConverged() or (ran and res._residual < best._residual)) {
            best = res;
            best._attemptIterations = res._iterations;
            zBest = z;
        }
    }
    GetParameters() = saved;
    _buildOffset = 0;
    _coarseAllowed = false;
    best._iterations = iterations;
    best._coarseSteps = coarseSteps;
    best._numBuilds = builds;
    best._pcgIterations = pcgIterations;
    best._buildSeconds = buildSeconds;
    best._hessianSeconds = hessianSeconds;
    best._factorSeconds = factorSeconds;
    best._warning = warning;
    best._attempts = attempts;
    dual.Unpack(zBest, shifts, weights);
    return best;
}

DualSolver::Result
MakeJointStart(
    const Domain& domain,
    const std::vector<double>& sites,
    const std::vector<double>& targets,
    const std::vector<double>& volumes,
    double s,
    std::vector<double>& shifts,
    std::vector<double>& weights)
{
    if (sites.size() != targets.size()) {
        return _MakeInputError("Number of sites and targets do not match.");
    }
    const int dim = domain.GetDimension();
    std::vector<double> generators(sites.size());
    for (size_t k = 0; k < sites.size(); ++k) {
        generators[k] = (1.0 - s) * sites[k] + s * targets[k];
    }
    DualSolver::Result res = VolumeSolver().Solve(domain, generators, volumes, weights);
    if (not res.HasConverged()) {
        return res;
    }
    // weights holds lambda_F; convert to the weights of H.
    shifts.resize(sites.size());
    for (size_t i = 0; i < weights.size(); ++i) {
        double w = weights[i];
        for (int c = 0; c < dim; ++c) {
            const size_t k = dim * i + c;
            shifts[k] = generators[k] - sites[k];
            w -= shifts[k] * shifts[k] + 2.0 * shifts[k] * (sites[k] - targets[k]);
        }
        weights[i] = w;
    }
    return res;
}

DualSolver::Result
VolumeSolver::Solve(
    const Domain& domain,
    const std::vector<double>& sites,
    const std::vector<double>& volumes,
    std::vector<double>& weights)
{
    std::string err;
    if (not _CheckDualInputs(domain, sites, sites, volumes, err)) {
        return _MakeInputError(err);
    }
    JointDual dual(domain, sites, sites, volumes, HUGE_VAL, JointDual::Unknowns::Weights);
    std::vector<double> shifts;
    Vector z = _PackInitial(dual, shifts, weights);
    Result res = _Solve(dual, z, true);
    dual.Unpack(z, shifts, weights);

    const double D = domain.GetVolume();
    const double sum = std::accumulate(volumes.begin(), volumes.end(), 0.0);
    if (not domain.HasFreeSurface() and std::fabs(sum - D) > 1e-6 * D) {
        _AppendMessage(res._warning, "Target volumes do not sum to the domain volume; no exact solution exists.");
    }
    return res;
}

} // namespace PP
