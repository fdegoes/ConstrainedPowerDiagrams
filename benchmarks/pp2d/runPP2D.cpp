// Runs a 2D or 3D example of the original Power Particles code (Before2015/pp,
// data/2D and data/3D) with one of the integrators of core/integrator.h, fluid
// only (no solid particles; air particles are replaced by the free surface),
// and writes the state and its energy and momentum per frame.
//
//   runPP2D <domain.line|.vol> <particles.pp|.dat> <param.txt> <out_dir> [options]
//
// The dimension is that of the domain file: .line is 2D, .vol is 3D (runPP3D
// is the same program).
//
// The options are listed by _Usage(). The integrators of latex/flow.tex, sec:flow:
//   softened (sec:flow-penalty)  --integrator softened --alpha A --epsdt C
//   Gallouet & Merigot           --integrator gm --epsdt C
//   Power Particles              --integrator powerparticles [--sigma S]
// --epsdt C sets the time scale eps = C dt (the stiffness kappa = 1 / eps^2) from the dt of param;
// --stiffness k sets kappa directly (not both).
//
// Inputs (the formats of the 2015 code, pp2/SimIO.cpp, ParticlesIO.cpp,
// Polygon.cpp):
//   .line   "v x y" vertices and "e i j" edges (1-based) of one closed polygon
//   .vol    the 2015 pp3 domain (pp3/Domain.cpp): the corners "x y z" of the
//           bounding box on the first two lines, then optional <component>
//           blocks of one <bbox x0 y0 z0 x1 y1 z1 />: the domain is the union
//           of their boxes (the 2015 corridor). Their <wall> lines (the open
//           faces between components) are ignored; <tet> components and
//           <obstacle> blocks are rejected (not supported yet)
//   .pp     <Fluid> ... </End> blocks of <Particle> records with <pos x y [z] />,
//           <vel vx vy [vz] />, <mass m />, <pres p />, <weight w />,
//           <targetVol V />; <Air> blocks are dropped and imply --free-surface,
//           <Solid> blocks are rejected
//   .dat    2D only: a header value, then "x y vx vy w p density" per particle;
//           the target volumes are the cell volumes of the loaded weights
//   param   "key: value" lines; used: dt, cfl, gravity (pointing down -y),
//           viscosity (Integrator::ApplyViscosity(); 0 with --no-viscosity),
//           cap_tol, cap_max_iters. buoyancy, stiffness, reseed and solids
//           are not supported (warning if nonzero).
//
// The frames follow the 2015 code's Sim::run: frame f is the state after f
// advances of dt, each split into CFL substeps (cfl * r_min / max |v_k|,
// ComputeCFLStep). Outputs in out_dir:
//   frame_NNNN.csv  one row per particle: x,y,vx,vy,ux,uy,w,p,volume,cx,cy,
//                   cellVolume in 2D, x,y,z,vx,vy,vz,ux,uy,uz,w,p,volume,
//                   cx,cy,cz,cellVolume in 3D (u and w of our state: generators q + u,
//                   power weights w + |u|^2), then qx,qy[,qz]: Power Particles, the
//                   sites of the step's diagram, whose centroids are cx,cy[,cz] (the
//                   x,y[,z] are the advected positions; NaN for the other
//                   integrators); skipped with --no-csv
//   energy.csv      one FlowMeasures row per frame (time, energies, momenta)
//                   plus the substeps, Newton iterations and errors, the mean
//                   centroid gap, and the largest fallback level of the frame's
//                   substeps (--fallback: 0 none, 1 F for G_alpha, 2 the reset
//                   diagram); skipped with --no-energy
//   frame_NNNN.f32  with --points-every K, every K-th frame: per particle the
//                   centroid of its cell and its speed |v| (cx,cy,[cz,]|v|), as
//                   raw little-endian float32, for rendering (4 floats per
//                   particle in 3D, 16 bytes, against about 200 for the CSV)
//   run.txt         the parameters of the run (always written)

#include "core/cellClip.h"
#include "core/domain.h"
#include "core/geogramContext.h"
#include "core/gmIntegrator.h"
#include "core/integrator.h"
#include "core/jointDual.h"
#include "core/shiftedDiagram.h"
#include "core/softenedIntegrator.h"
#include "core/sparseCholesky.h"
#include "core/tetrahedralize.h"
#include "core/triangulate2D.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <numeric>
#include <string>
#include <vector>

namespace
{

using PP::Integrator;
using PP::ParticleState;

struct Params
{
    double _dt = 0.01;
    double _cfl = 1.0;
    double _gravity = 0.0;
    double _viscosity = 0.0;
    double _capTolerance = 0.0;
    int    _capIterations = 2;
    std::map<std::string, std::string> _ignored;  // unsupported keys with nonzero values
};

// The whole string as a number: false for trailing characters (e.g. "np.float64(1)"), overflow
// and NaN; infinities only if allowInf.
bool
_ParseDouble(const std::string& s, double& x, bool allowInf = false)
{
    if (s.empty()) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(s.c_str(), &end);
    if (end != s.c_str() + s.size() or errno == ERANGE or std::isnan(v) or (std::isinf(v) and not allowInf)) {
        return false;
    }
    x = v;
    return true;
}

// The whole string as an int (no "1e3" or "2.5").
bool
_ParseInt(const std::string& s, int& x)
{
    if (s.empty()) {
        return false;
    }
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (end != s.c_str() + s.size() or errno == ERANGE or v < INT_MIN or v > INT_MAX) {
        return false;
    }
    x = int(v);
    return true;
}

bool
_ReadLine(const std::string& path, std::vector<double>& loop, std::string& err)
{
    std::ifstream in(path);
    if (not in) {
        err = "cannot open " + path;
        return false;
    }
    std::vector<double> pts;
    std::vector<std::pair<int, int>> edges;
    std::string tag;
    while (in >> tag) {
        if (tag == "v") {
            double x, y;
            in >> x >> y;
            pts.push_back(x);
            pts.push_back(y);
        } else if (tag == "e") {
            int a, b;
            in >> a >> b;
            edges.emplace_back(a - 1, b - 1);
        } else {
            std::string rest;
            std::getline(in, rest);
        }
    }
    if (edges.size() < 3) {
        err = path + ": fewer than 3 edges";
        return false;
    }
    // Chain the edges into one loop, from the first edge.
    std::map<int, int> next;
    for (const auto& e : edges) {
        next[e.first] = e.second;
    }
    int v = edges[0].first;
    for (size_t k = 0; k < edges.size(); ++k) {
        loop.push_back(pts[2 * size_t(v)]);
        loop.push_back(pts[2 * size_t(v) + 1]);
        const auto it = next.find(v);
        if (it == next.end()) {
            err = path + ": the edges do not form one closed loop";
            return false;
        }
        v = it->second;
    }
    if (v != edges[0].first) {
        err = path + ": the edges do not form one closed loop";
        return false;
    }
    return true;
}

// A 2015 pp3 .vol domain (pp3/Domain.cpp::load): "x y z" of the two corners of its
// bounding box, then optional <component> blocks of one <bbox x0 y0 z0 x1 y1 z1 />
// each, whose union is the domain (6 doubles per box in boxes; empty: the bounding
// box). The <wall> lines of a component (its open faces) are ignored.
bool
_ReadVol(const std::string& path, double lo[3], double hi[3], std::vector<double>& boxes, std::string& err)
{
    std::ifstream in(path);
    if (not in) {
        err = "cannot open " + path;
        return false;
    }
    if (not (in >> lo[0] >> lo[1] >> lo[2] >> hi[0] >> hi[1] >> hi[2])) {
        err = path + ": expected the corners of the bounding box";
        return false;
    }
    if (not (lo[0] < hi[0] and lo[1] < hi[1] and lo[2] < hi[2])) {
        err = path + ": empty bounding box";
        return false;
    }
    boxes.clear();
    bool inComponent = false;
    int componentBoxes = 0;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string token;
        if (not (s >> token)) {
            continue;
        }
        if (token == "<component>" and not inComponent) {
            inComponent = true;
            componentBoxes = 0;
        } else if (token == "</component>" and inComponent) {
            if (componentBoxes != 1) {
                err = path + ": a <component> needs exactly one <bbox>";
                return false;
            }
            inComponent = false;
        } else if (token == "<bbox" and inComponent) {
            double b[6];
            if (not (s >> b[0] >> b[1] >> b[2] >> b[3] >> b[4] >> b[5])) {
                err = path + ": bad <bbox> line: " + line;
                return false;
            }
            for (int c = 0; c < 3; ++c) {
                if (not (b[c] < b[3 + c] and b[c] >= lo[c] and b[3 + c] <= hi[c])) {
                    err = path + ": <bbox> empty or outside the bounding box: " + line;
                    return false;
                }
            }
            boxes.insert(boxes.end(), b, b + 6);
            ++componentBoxes;
        } else if (token == "<wall" and inComponent) {
            // An open face of the component (its interface with the next one): not needed for the union.
        } else {
            err = path + ": " + token + " is not supported (only the bounding box and <bbox> components)";
            return false;
        }
    }
    if (inComponent) {
        err = path + ": unterminated <component>";
        return false;
    }
    return true;
}

// The box [lo, hi] as 5 tetrahedra: the central one on the corners (hi, lo, lo),
// (lo, hi, lo), (lo, lo, hi), hi, and one at each other corner. Not the 6 of
// Kuhn: their faces x = y, y = z, x = z are mirror planes of symmetric scenes
// (the drop, the 2015 splash), on which facets of mirror pairs of sites then lie
// exactly, a coplanar case the cell clipping does not resolve consistently.
void
_MakeBoxTets(const double lo[3], const double hi[3], std::vector<double>& pts, std::vector<int>& tets)
{
    pts.clear();
    for (int k = 0; k < 8; ++k) {
        for (int c = 0; c < 3; ++c) {
            pts.push_back((k >> c) & 1 ? hi[c] : lo[c]);
        }
    }
    // Corner k has coordinate c at hi if bit c of k is set.
    tets = {1, 2, 4, 7, 0, 1, 2, 4, 3, 1, 2, 7, 5, 1, 4, 7, 6, 2, 4, 7};
}

// The union of boxes (6 doubles each) as a conforming tet mesh: the grid on the
// distinct coordinates of their corners, the grid cells inside a box, each split
// into the 5 tets of _MakeBoxTets, mirrored (x -> lo + hi - x) on the cells of odd
// i + j + k, so that the diagonals of the faces shared by two cells agree. The
// vertices are the grid nodes of the kept cells.
void
_MakeUnionTets(const std::vector<double>& boxes, std::vector<double>& pts, std::vector<int>& tets)
{
    std::vector<double> g[3];
    for (size_t b = 0; b < boxes.size(); b += 6) {
        for (int c = 0; c < 3; ++c) {
            g[c].push_back(boxes[b + c]);
            g[c].push_back(boxes[b + 3 + c]);
        }
    }
    for (int c = 0; c < 3; ++c) {
        std::sort(g[c].begin(), g[c].end());
        g[c].erase(std::unique(g[c].begin(), g[c].end()), g[c].end());
    }
    const int n[3] = {int(g[0].size()), int(g[1].size()), int(g[2].size())};
    std::map<long, int> node;  // grid node (i, j, k) -> vertex
    auto vertex = [&](int i, int j, int k) {
        const long key = (long(k) * n[1] + j) * n[0] + i;
        auto it = node.find(key);
        if (it != node.end()) {
            return it->second;
        }
        const int v = int(pts.size() / 3);
        pts.insert(pts.end(), {g[0][i], g[1][j], g[2][k]});
        node[key] = v;
        return v;
    };
    static const int even[20] = {1, 2, 4, 7, 0, 1, 2, 4, 3, 1, 2, 7, 5, 1, 4, 7, 6, 2, 4, 7};
    static const int odd[20] = {0, 3, 5, 6, 1, 0, 3, 5, 2, 0, 3, 6, 4, 0, 5, 6, 7, 3, 5, 6};
    pts.clear();
    tets.clear();
    for (int k = 0; k + 1 < n[2]; ++k) {
        for (int j = 0; j + 1 < n[1]; ++j) {
            for (int i = 0; i + 1 < n[0]; ++i) {
                const double m[3] = {0.5 * (g[0][i] + g[0][i + 1]), 0.5 * (g[1][j] + g[1][j + 1]),
                                     0.5 * (g[2][k] + g[2][k + 1])};
                bool inside = false;
                for (size_t b = 0; b < boxes.size() and not inside; b += 6) {
                    inside = boxes[b] < m[0] and m[0] < boxes[b + 3] and boxes[b + 1] < m[1] and
                             m[1] < boxes[b + 4] and boxes[b + 2] < m[2] and m[2] < boxes[b + 5];
                }
                if (not inside) {
                    continue;
                }
                // Corner c of the cell has coordinate d at the upper node if bit d of c is set.
                int corner[8];
                for (int c = 0; c < 8; ++c) {
                    corner[c] = vertex(i + (c & 1), j + ((c >> 1) & 1), k + ((c >> 2) & 1));
                }
                const int* split = (i + j + k) % 2 ? odd : even;
                for (int t = 0; t < 20; ++t) {
                    tets.push_back(corner[split[t]]);
                }
            }
        }
    }
}

// Values of "<tag a b />".
bool
_ReadTag(const std::string& line, const char* tag, std::vector<double>& values)
{
    const std::string open = std::string("<") + tag + " ";
    if (line.compare(0, open.size(), open) != 0) {
        return false;
    }
    std::istringstream s(line.substr(open.size()));
    values.clear();
    double x;
    while (s >> x) {
        values.push_back(x);
    }
    return true;
}

bool
_ReadPP(const std::string& path, int dim, ParticleState& state, std::vector<double>& volumes, bool& hasAir,
        std::string& err)
{
    std::ifstream in(path);
    if (not in) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    bool fluid = false;
    std::vector<double> v, masses;
    while (std::getline(in, line)) {
        if (line == "<Fluid>") {
            fluid = true;
        } else if (line == "<Air>") {
            // The air particles of the 2015 code: dropped, the free surface replaces them.
            hasAir = true;
            fluid = false;
        } else if (line == "<Solid>") {
            err = path + ": " + line + " particles are not supported";
            return false;
        } else if (line == "</End>") {
            fluid = false;
        } else if (not fluid) {
            continue;
        } else if (_ReadTag(line, "pos", v)) {
            state._positions.insert(state._positions.end(), v.begin(), v.end());
        } else if (_ReadTag(line, "vel", v)) {
            state._velocities.insert(state._velocities.end(), v.begin(), v.end());
        } else if (_ReadTag(line, "pres", v)) {
            state._pressures.push_back(v.at(0));
        } else if (_ReadTag(line, "weight", v)) {
            state._weights.push_back(v.at(0));
        } else if (_ReadTag(line, "targetVol", v)) {
            volumes.push_back(v.at(0));
        } else if (_ReadTag(line, "mass", v)) {
            masses.push_back(v.at(0));
        }
    }
    const size_t n = volumes.size();
    const size_t d = size_t(dim);
    if (n == 0 or state._positions.size() != d * n or state._velocities.size() != d * n or
        state._weights.size() != n) {
        err = path + ": inconsistent particle records";
        return false;
    }
    // Our integrators have unit density (mass = volume), as all the
    // fluid-only examples.
    for (size_t i = 0; i < n and i < masses.size(); ++i) {
        if (std::fabs(masses[i] - volumes[i]) > 1e-6 * volumes[i]) {
            err = path + ": particle " + std::to_string(i) + " has density " + std::to_string(masses[i] / volumes[i]) +
                  " (only unit density is supported)";
            return false;
        }
    }
    state._shifts.assign(d * n, 0.0);
    return true;
}

bool
_ReadDat(const std::string& path, ParticleState& state, std::string& err)
{
    std::ifstream in(path);
    if (not in) {
        err = "cannot open " + path;
        return false;
    }
    double header;
    in >> header;
    double x, y, vx, vy, w, p, d;
    while (in >> x >> y >> vx >> vy >> w >> p >> d) {
        state._positions.insert(state._positions.end(), {x, y});
        state._velocities.insert(state._velocities.end(), {vx, vy});
        state._weights.push_back(w);
        state._pressures.push_back(p);
    }
    if (state._weights.empty()) {
        err = path + ": no particles";
        return false;
    }
    state._shifts.assign(state._positions.size(), 0.0);
    return true;
}

bool
_ReadParams(const std::string& path, Params& p, std::string& err)
{
    std::ifstream in(path);
    if (not in) {
        err = "cannot open " + path;
        return false;
    }
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream s(line);
        std::string key, value;
        if (not (s >> key >> value)) {
            continue;
        }
        double x = 0.0;
        int n = 0;
        const bool known = key == "dt:" or key == "cfl:" or key == "gravity:" or key == "cap_tol:" or
                           key == "cap_max_iters:" or key == "viscosity:" or key == "buoyancy:" or
                           key == "stiffness:" or key == "diffusion:" or key == "source_rate:" or key == "reseed:";
        if (not known) {
            continue;
        }
        const bool isInt = key == "cap_max_iters:" or key == "reseed:";
        if (isInt ? not _ParseInt(value, n) : not _ParseDouble(value, x)) {
            err = path + ": invalid value for " + key + " " + value;
            return false;
        }
        if (key == "dt:") {
            p._dt = x;
        } else if (key == "cfl:") {
            p._cfl = x;
        } else if (key == "gravity:") {
            p._gravity = x;
        } else if (key == "viscosity:") {
            p._viscosity = x;
        } else if (key == "cap_tol:") {
            p._capTolerance = x;
        } else if (key == "cap_max_iters:") {
            p._capIterations = n;
        } else if (key == "reseed:") {
            if (n >= 0) {
                p._ignored[key] = value;
            }
        } else if (x != 0.0) {
            p._ignored[key] = value;
        }
    }
    if (not (p._dt > 0.0) or not (p._cfl > 0.0)) {
        err = path + ": dt and cfl must be positive";
        return false;
    }
    return true;
}

// The render points of a frame (--points-every): cell centroid (the site if the
// cells are not known) and speed per particle, float32.
void
_WritePoints(const std::string& path, int dim, const ParticleState& s, const Integrator::Result& r)
{
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (not f) {
        std::cerr << "warning: cannot write " << path << std::endl;
        return;
    }
    const size_t n = s._positions.size() / size_t(dim);
    std::vector<float> buf;
    buf.reserve(n * size_t(dim + 1));
    for (size_t i = 0; i < n; ++i) {
        const double* c = r._centroids.size() == s._positions.size() ? &r._centroids[dim * i] : &s._positions[dim * i];
        double v2 = 0.0;
        for (int k = 0; k < dim; ++k) {
            buf.push_back(float(c[k]));
            v2 += s._velocities[dim * i + k] * s._velocities[dim * i + k];
        }
        buf.push_back(float(std::sqrt(v2)));
    }
    if (std::fwrite(buf.data(), sizeof(float), buf.size(), f) != buf.size()) {
        std::cerr << "warning: short write " << path << std::endl;
    }
    std::fclose(f);
}

void
_WriteFrame(const std::string& path, int dim, const ParticleState& s, const std::vector<double>& volumes,
            const Integrator::Result& r)
{
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (not f) {
        std::cerr << "warning: cannot write " << path << std::endl;
        return;
    }
    if (dim == 3) {
        std::fprintf(f, "x,y,z,vx,vy,vz,ux,uy,uz,w,p,volume,cx,cy,cz,cellVolume,qx,qy,qz\n");
        for (size_t i = 0; i < volumes.size(); ++i) {
            const double* x = &s._positions[3 * i];
            const double* v = &s._velocities[3 * i];
            const double* u = &s._shifts[3 * i];
            const double* c = r._centroids.empty() ? nullptr : &r._centroids[3 * i];
            const double cv = r._cellVolumes.empty() ? NAN : r._cellVolumes[i];
            const double* q = r._sites.size() == 3 * volumes.size() ? &r._sites[3 * i] : nullptr;
            std::fprintf(f, "%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                         x[0], x[1], x[2], v[0], v[1], v[2], u[0], u[1], u[2], s._weights[i],
                         s._pressures.empty() ? 0.0 : s._pressures[i], volumes[i], c ? c[0] : NAN, c ? c[1] : NAN,
                         c ? c[2] : NAN, cv, q ? q[0] : NAN, q ? q[1] : NAN, q ? q[2] : NAN);
        }
        std::fclose(f);
        return;
    }
    std::fprintf(f, "x,y,vx,vy,ux,uy,w,p,volume,cx,cy,cellVolume,qx,qy\n");
    for (size_t i = 0; i < volumes.size(); ++i) {
        const double cx = r._centroids.empty() ? NAN : r._centroids[2 * i];
        const double cy = r._centroids.empty() ? NAN : r._centroids[2 * i + 1];
        const double cv = r._cellVolumes.empty() ? NAN : r._cellVolumes[i];
        const bool hasSites = r._sites.size() == 2 * volumes.size();
        std::fprintf(f, "%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                     s._positions[2 * i], s._positions[2 * i + 1], s._velocities[2 * i], s._velocities[2 * i + 1],
                     s._shifts[2 * i], s._shifts[2 * i + 1], s._weights[i],
                     s._pressures.empty() ? 0.0 : s._pressures[i], volumes[i], cx, cy, cv,
                     hasSites ? r._sites[2 * i] : NAN, hasSites ? r._sites[2 * i + 1] : NAN);
    }
    std::fclose(f);
}

int
_Usage()
{
    std::cerr << "usage: runPP2D|runPP3D <domain.line|.vol> <particles.pp|.dat> <param.txt> <out_dir>\n"
                 "  measure:    [--f-residual]  (F-diagram centroid residual of the frames in out_dir, no run)\n"
                 "  run:        [--frames N] [--every K] [--csv-every K] [--points-every K] [--threads N] [--reproducible] [--retry N] [--no-csv] [--no-energy] [--log]\n"
                 "              [--free-surface] [--no-viscosity] [--reverse-at N]\n"
                 "  integrator: [--integrator powerparticles|softened|gm]\n"
                 "              [--epsdt C | --stiffness k] [--alpha A] [--sigma S] [--remap] [--gadiagram] [--fdiagram] [--accept-capped] [--fallback] [--reflect-walls] [--scheme explicit|be|bdf2]\n"
                 "  solver:     [--linear-solver cholesky|pcg] [--pcgtol T] [--pcgmaxiter N]\n"
                 "              [--maxiter N] [--volumetol T] [--shifttol T] [--gastart fstart|prevdiagram|prevshift|zeroshift] [--lloydtol T] [--lloyditers N] [--stretchlimit S] [--pairreg R]\n"
                 "  --retry halves a failed step; it only helps Power Particles, since the solves of the softened\n"
                 "  and GM steps are at the positions q^k and do not depend on dt."
              << std::endl;
    return 2;
}

} // namespace

int
_Main(int argc, char** argv)
{
    if (argc < 5) {
        return _Usage();
    }
    const std::string linePath = argv[1], particlesPath = argv[2], paramPath = argv[3], out = argv[4];
    auto endsWith = [](const std::string& s, const char* e) {
        const std::string x(e);
        return s.size() >= x.size() and s.compare(s.size() - x.size(), x.size(), x) == 0;
    };
    const int dim = endsWith(linePath, ".vol") ? 3 : 2;
    std::string kindName = "powerparticles";
    int frames = 100, every = 1, retries = 0;
    int csvEvery = 1;  // frame CSVs at every csvEvery-th frame (energy.csv keeps every frame)
    int pointsEvery = 0;  // --points-every: render points (frame_NNNN.f32) at every pointsEvery-th frame (0: none)
    int reverseAt = 0;
    double epsdt = 0.0;
    double alphaMultiple = 0.0;  // alpha = alphaMultiple times the practical estimate at frame 0 (0: --alpha)
    bool hasEpsdt = false, hasStiffness = false;
    bool freeSurface = false;
    bool noViscosity = false;  // --no-viscosity: viscosity 0, whatever param says
    bool writeFrames = true, writeEnergy = true;
    bool fResidual = false;
    std::string checkFrame;  // --check-derivatives FRAME: diagnosis of the G_alpha problem of that frame
    bool checkNoFreeSurface = false;
    bool checkDirections = false;  // --check-directions (with --check-derivatives): directional checks at the worst weights
    double checkStep = 1e-6;  // --fd-step (with --check-derivatives): central-difference step
    std::string checkAir;    // --air FILE (with --check-derivatives): fixed air sites (x,y rows), no disc model
    double shiftTolerance = 0.0;  // > 0: --shifttol, applied after --volumetol
    PP::IntegratorOptions options;
    Integrator::Parameters params;
    for (int k = 5; k < argc; ++k) {
        const std::string a = argv[k];
        if (a == "--no-csv") {
            writeFrames = false;
            continue;
        }
        if (a == "--no-energy") {
            writeEnergy = false;
            continue;
        }
        if (a == "--no-viscosity") {
            noViscosity = true;
            continue;
        }
        if (a == "--free-surface") {
            // The fluid fills part of the domain: cells clipped by balls (Domain::SetFreeSurface()).
            freeSurface = true;
            continue;
        }
        if (a == "--remap") {
            // Power Particles: remap the velocities to the moved sites (IntegratorOptions::_remapVelocities).
            options._remapVelocities = true;
            continue;
        }
        if (a == "--scheme" and k + 1 < argc) {
            // GMa: the time discretization (IntegratorOptions::_scheme).
            const std::string s = argv[++k];
            if (s == "explicit") {
                options._scheme = PP::IntegratorOptions::Scheme::Explicit;
            } else if (s == "be") {
                options._scheme = PP::IntegratorOptions::Scheme::BackwardEuler;
            } else if (s == "bdf2") {
                options._scheme = PP::IntegratorOptions::Scheme::Bdf2;
            } else {
                std::cerr << "--scheme must be explicit, be or bdf2 (got " << s << ")" << std::endl;
                return 2;
            }
            continue;
        }
        if (a == "--reflect-walls") {
            options._reflectWalls = true;  // GM and GMa (IntegratorOptions::_reflectWalls)
            continue;
        }
        if (a == "--check-directions") {
            checkDirections = true;  // with --check-derivatives: directional checks (cheap) instead of the full FD
            continue;
        }
        if (a == "--no-free-surface") {
            checkNoFreeSurface = true;  // with --check-derivatives: the cells are not clipped by discs
            continue;
        }
        if (a == "--reproducible") {
            PP::SetSparseCholeskySimplicial(true);
            continue;
        }
        if (a == "--fdiagram") {
            // Power Particles: the diagram of each step is argmax F at the sites, solved to --volumetol
            // (IntegratorOptions::_fDiagram); with --gadiagram, G_alpha replaces F.
            options._fDiagram = true;
            continue;
        }
        if (a == "--fallback") {
            // Power Particles with --fdiagram: a failed G_alpha solve falls back to F, a failed F solve to
            // the reset diagram, instead of failing the step (IntegratorOptions::_fallback).
            options._fallback = true;
            continue;
        }
        if (a == "--accept-capped") {
            // Power Particles with --fdiagram: keep the diagram of a solve stopped by --maxiter
            // (IntegratorOptions::_acceptCapped).
            options._acceptCapped = true;
            continue;
        }
        if (a == "--gadiagram") {
            // Power Particles: the diagram of each step is the maximizer of G_alpha (IntegratorOptions::_gaDiagram).
            options._gaDiagram = true;
            continue;
        }
        if (a == "--f-residual") {
            // Post-processing of the frames in out_dir: the centroid residual of the diagram of F
            // (the volume solve) at the positions of each frame, written to out_dir/f_residual.csv.
            fResidual = true;
            continue;
        }
        if (a == "--log") {
            params._solver._log = &std::cerr;  // Newton iterations of every solve
            continue;
        }
        if (a == "--watch-facet") {
            // With --log: the length of the facet between sites i and j at every Newton iteration (i,j).
            if (k + 1 >= argc) {
                return _Usage();
            }
            int i = -1, j = -1;
            char comma = 0;
            std::istringstream in(argv[++k]);
            if (not (in >> i >> comma >> j) or comma != ',') {
                std::cerr << "invalid value for --watch-facet: " << argv[k] << std::endl;
                return _Usage();
            }
            params._solver._watchFacets.push_back({i, j});
            continue;
        }
        if (k + 1 >= argc) {
            return _Usage();
        }
        const std::string v = argv[++k];
        bool ok = true;
        int n = 0;
        double x = 0.0;
        if (a == "--integrator") {
            kindName = v;
        } else if (a == "--frames") {
            ok = _ParseInt(v, frames) and frames >= 0;
        } else if (a == "--threads") {
            // 1: single-threaded and reproducible: the cell clipping, and the threads of the
            // linear algebra (Accelerate on macOS, the BLAS of CHOLMOD), set before their first use.
            ok = _ParseInt(v, n);
            const int threads = std::max(1, n);
            PP::SetMaxThreads(threads);
            PP::SetGeogramMultithreading(threads > 1);
            // The factorization is CHOLMOD's choice (supernodal for these sizes) at any thread count;
            // --reproducible forces the simplicial one (bitwise reproducible, about 4x slower for G_alpha).
            const std::string t = std::to_string(threads);
            setenv("VECLIB_MAXIMUM_THREADS", t.c_str(), 1);
            setenv("OMP_NUM_THREADS", t.c_str(), 1);
            setenv("OPENBLAS_NUM_THREADS", t.c_str(), 1);
        } else if (a == "--retry") {
            ok = _ParseInt(v, n);
            retries = std::max(0, n);  // halvings of a failed step before giving up
        } else if (a == "--every") {
            ok = _ParseInt(v, n);
            every = std::max(1, n);
        } else if (a == "--csv-every") {
            ok = _ParseInt(v, n);
            csvEvery = std::max(1, n);
        } else if (a == "--points-every") {
            ok = _ParseInt(v, n) and n > 0;
            pointsEvery = n;
        } else if (a == "--alpha") {
            ok = _ParseDouble(v, options._alpha) and options._alpha > 0.0;
        } else if (a == "--alphamult") {
            ok = _ParseDouble(v, alphaMultiple) and alphaMultiple > 0.0;
        } else if (a == "--stiffness") {
            ok = _ParseDouble(v, options._stiffness) and options._stiffness >= 0.0;
            hasStiffness = true;
        } else if (a == "--epsdt") {
            ok = _ParseDouble(v, epsdt) and epsdt > 0.0;  // eps = epsdt * dt, i.e. kappa = 1 / (epsdt dt)^2
            hasEpsdt = true;
        } else if (a == "--sigma") {
            ok = _ParseDouble(v, options._centroidBlend);  // Power Particles: fraction of the move to the centroids
        } else if (a == "--maxiter") {
            ok = _ParseInt(v, params._solver._maxIterations) and params._solver._maxIterations > 0;
        } else if (a == "--lloydtol") {
            ok = _ParseDouble(v, params._lloydTolerance) and params._lloydTolerance > 0.0;
        } else if (a == "--lloyditers") {
            ok = _ParseInt(v, params._lloydMaxIterations) and params._lloydMaxIterations >= 0;
        } else if (a == "--reverse-at") {
            ok = _ParseInt(v, reverseAt);  // reverse the motion after this frame, report the return error
        } else if (a == "--stretchlimit") {
            ok = _ParseDouble(v, params._solver._stretchLimit);  // 0 disables the fraction-to-the-boundary rule
        } else if (a == "--pairreg") {
            ok = _ParseDouble(v, params._solver._pairRegularizationRadius);  // 0 disables the pair regularization
        } else if (a == "--check-derivatives") {
            checkFrame = v;  // a frame CSV of a GMa run; with --alpha
        } else if (a == "--fd-step") {
            ok = _ParseDouble(v, checkStep) and checkStep > 0.0;
        } else if (a == "--air") {
            checkAir = v;  // x,y of air sites: shift 0, weight 0, not unknowns (only the fluid rows are compared)
        } else if (a == "--shifttol") {
            ok = _ParseDouble(v, shiftTolerance) and shiftTolerance > 0.0;  // the centroid tolerance alone
        } else if (a == "--gastart") {
            // GMa: start of the G_alpha solve of each step (IntegratorOptions::GaStart).
            using S = PP::IntegratorOptions::GaStart;
            const std::map<std::string, S> starts = {{"fstart", S::FStart}, {"prevdiagram", S::PrevDiagram},
                                                     {"prevshift", S::PrevShift}, {"zeroshift", S::ZeroShift}};
            ok = starts.count(v) > 0;
            if (ok) {
                options._gaStart = starts.at(v);
            }
        } else if (a == "--linear-solver") {
            // The linear solves of the Newton steps and of the PP pressure (DualSolver::Parameters::_linearSolver).
            ok = v == "cholesky" or v == "pcg";
            params._solver._linearSolver = v == "pcg" ? PP::SpdSolver::Kind::Pcg : PP::SpdSolver::Kind::Cholesky;
        } else if (a == "--pcgtol") {
            ok = _ParseDouble(v, params._solver._pcgTolerance) and params._solver._pcgTolerance > 0.0;
        } else if (a == "--pcgmaxiter") {
            ok = _ParseInt(v, params._solver._pcgMaxIterations) and params._solver._pcgMaxIterations > 0;
        } else if (a == "--volumetol") {
            ok = _ParseDouble(v, x) and x > 0.0;
            params._solver._volumeTolerance = params._solver._shiftTolerance = x;
        } else {
            std::cerr << "unknown option " << a << std::endl;
            return _Usage();
        }
        if (not ok) {
            std::cerr << "invalid value for " << a << ": " << v << std::endl;
            return _Usage();
        }
    }
    if (shiftTolerance > 0.0) {
        params._solver._shiftTolerance = shiftTolerance;
    }
    if (hasEpsdt and hasStiffness) {
        std::cerr << "give either --epsdt or --stiffness, not both" << std::endl;
        return _Usage();
    }
    const std::map<std::string, PP::IntegratorKind> kinds = {
        {"powerparticles", PP::IntegratorKind::PowerParticles},
        {"softened", PP::IntegratorKind::Softened},
        {"gm", PP::IntegratorKind::GM},
    };
    if (not kinds.count(kindName)) {
        return _Usage();
    }

    std::string err;
    Params pp;
    std::vector<double> loop;
    double boxLo[3] = {0, 0, 0}, boxHi[3] = {0, 0, 0};
    std::vector<double> boxes;  // .vol components (empty: the bounding box)
    if (not _ReadParams(paramPath, pp, err) or
        not (dim == 2 ? _ReadLine(linePath, loop, err) : _ReadVol(linePath, boxLo, boxHi, boxes, err))) {
        std::cerr << err << std::endl;
        return 2;
    }
    if (options._fallback and not ((kindName == "powerparticles" and options._fDiagram) or
                                   (kindName == "gm" and options._gaDiagram))) {
        std::cerr << "--fallback needs --integrator powerparticles and --fdiagram, or gm and --gadiagram" << std::endl;
        return 2;
    }
    if (dim == 3 and (not checkFrame.empty() or not params._solver._watchFacets.empty())) {
        std::cerr << "--check-derivatives and --watch-facet are 2D only" << std::endl;
        return 2;
    }
    for (const auto& kv : pp._ignored) {
        std::cerr << "warning: " << kv.first << " " << kv.second << " is not supported and ignored" << std::endl;
    }
    if (hasEpsdt) {
        options._stiffness = 1.0 / (epsdt * pp._dt * epsdt * pp._dt);
    }
    std::vector<double> triPts;
    std::vector<int> tris;
    PP::Domain domain;
    if (dim == 2) {
        if (not PP::Triangulate2D(loop, {int(loop.size() / 2)}, triPts, tris, err) or
            not PP::Domain::Make2D(triPts, tris, domain, err)) {
            std::cerr << err << std::endl;
            return 2;
        }
    } else {
        if (boxes.empty()) {
            _MakeBoxTets(boxLo, boxHi, triPts, tris);
        } else {
            _MakeUnionTets(boxes, triPts, tris);
        }
        if (not PP::Domain::Make3D(triPts, tris, domain, err)) {
            std::cerr << err << std::endl;
            return 2;
        }
    }

    ParticleState state;
    std::vector<double> volumes;
    const bool dat = endsWith(particlesPath, ".dat");
    if (dat and dim != 2) {
        std::cerr << "a .dat input is 2D only" << std::endl;
        return 2;
    }
    bool hasAir = false;
    if (dat ? not _ReadDat(particlesPath, state, err) : not _ReadPP(particlesPath, dim, state, volumes, hasAir, err)) {
        std::cerr << err << std::endl;
        return 2;
    }
    if (dat) {
        // As the 2015 code: target volumes are the cells of the loaded weights.
        PP::ShiftedDiagram d;
        if (not d.Build(domain, state._positions, state._positions, state._shifts, state._weights, err)) {
            std::cerr << err << std::endl;
            return 2;
        }
        volumes = d.GetCells()._volumes;
    }
    freeSurface = freeSurface or hasAir;
    if (freeSurface and dat) {
        std::cerr << "the free surface needs a .pp input with target volumes" << std::endl;
        return 2;
    }
    domain.SetFreeSurface(freeSurface);
    double sum = 0.0;
    for (double V : volumes) {
        sum += V;
    }
    if (freeSurface) {
        // The fluid fills part of the domain: the targets are kept, and the weights start at the
        // isolated-ball value lambda_i = Vbar_i / pi (the loaded weights are those of the air
        // particles of the 2015 code).
        if (not (sum < domain.GetVolume())) {
            std::cerr << "the fluid volume " << sum << " must be smaller than the domain " << (dim == 2 ? "area " : "volume ")
                      << domain.GetVolume()
                      << " for a free surface" << std::endl;
            return 2;
        }
        state._weights = PP::GetDefaultWeights(domain, volumes);
        state._shifts.assign(state._positions.size(), 0.0);
    } else {
        // The targets must sum to the domain area (the fluid fills it): the
        // stored volumes are rounded (e.g. sum 1 + 1.2e-8), which the volume
        // solves cannot reach to 1e-9, so they are rescaled.
        if (std::fabs(sum - domain.GetVolume()) > 1e-3 * domain.GetVolume()) {
            std::cerr << "warning: target volumes sum to " << sum << ", domain " << (dim == 2 ? "area " : "volume ")
                      << domain.GetVolume() << std::endl;
        }
        for (double& V : volumes) {
            V *= domain.GetVolume() / sum;
        }
    }

    if (not checkFrame.empty()) {
        // The G_alpha problem the next step of a GMa run would solve: sites and targets at the
        // positions x of the frame, from the frame's shifts and weights (the previous diagram at the
        // moved sites) and from u = 0 with its power weights. The gradient and the negated Hessian
        // are compared with central differences of the value and of the gradient, variable by
        // variable; the worst variables are listed with their cell (free surface, near a wall).
        std::ifstream in(checkFrame);
        std::string line;
        std::getline(in, line);
        std::vector<double> q, u, w;
        while (std::getline(in, line)) {
            std::stringstream ss(line);
            std::string f;
            std::vector<double> row;
            while (std::getline(ss, f, ',')) {
                row.push_back(std::stod(f));
            }
            q.insert(q.end(), {row[0], row[1]});
            u.insert(u.end(), {row[4], row[5]});
            w.push_back(row[6]);
        }
        if (q.size() != 2 * volumes.size()) {
            std::cerr << checkFrame << ": " << q.size() / 2 << " particles, expected " << volumes.size() << std::endl;
            return 2;
        }
        const size_t n = volumes.size();
        const double h = std::sqrt(domain.GetVolume() / double(n));
        double lo[2] = {1e300, 1e300}, hi[2] = {-1e300, -1e300};
        for (size_t k = 0; k < loop.size() / 2; ++k) {
            for (int c = 0; c < 2; ++c) {
                lo[c] = std::min(lo[c], loop[2 * k + c]);
                hi[c] = std::max(hi[c], loop[2 * k + c]);
            }
        }
        // With --air: the fluid sites are followed by the air sites, whose shifts and weights stay 0 (their
        // variables are not reported). The disc model is off: the air replaces it.
        size_t nAir = 0;
        if (checkNoFreeSurface) {
            domain.SetFreeSurface(false);
        }
        if (not checkAir.empty()) {
            std::ifstream ain(checkAir);
            std::getline(ain, line);
            while (std::getline(ain, line)) {
                const size_t c = line.find(',');
                q.push_back(std::stod(line.substr(0, c)));
                q.push_back(std::stod(line.substr(c + 1)));
                u.insert(u.end(), {0.0, 0.0});
                w.push_back(0.0);
                ++nAir;
            }
            domain.SetFreeSurface(false);
            std::cout << "air sites: " << nAir << ", free surface off" << std::endl;
        }
        const size_t nAll = n + nAir;
        std::vector<double> volAll = volumes;
        volAll.resize(nAll, volumes.empty() ? 0.0 : std::accumulate(volumes.begin(), volumes.end(), 0.0) / double(n));
        PP::JointDual dual(domain, q, q, volAll, options._alpha, PP::JointDual::Unknowns::ShiftsAndWeights);
        std::vector<double> u0(u.size(), 0.0), w0(nAll);
        for (size_t i = 0; i < nAll; ++i) {
            w0[i] = w[i] + u[2 * i] * u[2 * i] + u[2 * i + 1] * u[2 * i + 1];
        }
        for (int start = 0; start < 2; ++start) {
            const PP::JointDual::Vector z = start == 0 ? dual.Pack(u, w) : dual.Pack(u0, w0);
            PP::ShiftedDiagram d;
            std::string berr;
            if (not dual.Build(z, d, berr)) {
                std::cerr << "build failed: " << berr << std::endl;
                return 2;
            }
            std::vector<int> surface(nAll, 0);
            for (size_t k = 0; k < d.GetNumSurfaces(); ++k) {
                surface[size_t(d.GetSurface(k)._i)] = 1;
            }
            PP::JointDual::Vector g;
            dual.GetGradient(z, d, g);
            PP::JointDual::SparseMatrix N;
            dual.GetNegatedHessian(d, 0.0, N);
            if (start == 0 and checkDirections) {
                // Directional checks at the free-surface sites with the largest weight gradient: along v (a unit
                // weight at one site, and the sum over the sites) the central difference of the value must match
                // g.v, and that of the gradient must match -N v. An error that stays when the step shrinks is a
                // derivative error; one that moves with the step is a kink of the piecewise-smooth value.
                const std::vector<double> zeroShifts(u0.size(), 0.0);
                auto direction = [&](const std::vector<size_t>& sites) {
                    std::vector<double> ww(nAll, 0.0);
                    for (size_t i : sites) {
                        ww[i] = 1.0;
                    }
                    return dual.Pack(zeroShifts, ww);
                };
                std::vector<std::pair<double, size_t>> rank;
                for (size_t i = 0; i < nAll; ++i) {
                    if (surface[i]) {
                        rank.push_back({std::fabs(g.dot(direction({i}))), i});
                    }
                }
                std::sort(rank.rbegin(), rank.rend());
                std::vector<std::vector<size_t>> dirs;
                std::vector<size_t> top;
                for (size_t k = 0; k < rank.size() and k < 10; ++k) {
                    dirs.push_back({rank[k].second});
                    top.push_back(rank[k].second);
                }
                dirs.push_back(top);
                std::printf("== directional checks: %zu surface sites, the last direction is their sum\n", top.size());
                for (const auto& sites : dirs) {
                    const PP::JointDual::Vector v = direction(sites);
                    const double exact = g.dot(v);
                    const PP::JointDual::Vector Nv = N * v;
                    const double scale = std::max(Nv.norm(), 1e-300);
                    std::string label;
                    if (sites.size() == 1) {
                        label = "site " + std::to_string(sites[0]) + " at (" + std::to_string(q[2 * sites[0]]) + ", " +
                                std::to_string(q[2 * sites[0] + 1]) + ")";
                    } else {
                        label = "sum of the " + std::to_string(sites.size()) + " sites";
                    }
                    std::printf("%s: g.v %+.6e, |N v| %.3e\n", label.c_str(), exact, Nv.norm());
                    for (double t : {1e-4, 1e-5, 1e-6, 1e-7, 1e-8}) {
                        PP::JointDual::Vector zp = z + t * v, zm = z - t * v, gp, gm;
                        PP::ShiftedDiagram dp, dm;
                        std::string derr;
                        if (not dual.Build(zp, dp, derr) or not dual.Build(zm, dm, derr)) {
                            std::printf("  t %.0e: build failed: %s\n", t, derr.c_str());
                            continue;
                        }
                        const double fdValue = (dual.GetValue(zp, dp) - dual.GetValue(zm, dm)) / (2 * t);
                        dual.GetGradient(zp, dp, gp);
                        dual.GetGradient(zm, dm, gm);
                        const PP::JointDual::Vector fdHess = (gp - gm) / (2 * t);
                        std::printf("  t %.0e: value error %.2e, gradient error %.2e\n", t,
                                    std::fabs(fdValue - exact) / std::max(std::fabs(exact), 1e-300),
                                    (fdHess + Nv).norm() / scale);
                    }
                }
                // Degenerate features: facets and free-surface arcs shorter than 0.02 h (h = the spacing of
                // the sites), with their sites, position and the radius of the surface.
                std::printf("== features shorter than 0.02 h = %.4e\n", 0.02 * h);
                for (size_t f = 0; f < d.GetNumFacets(); ++f) {
                    const auto& F = d.GetFacet(f);
                    if (F._area < 0.02 * h) {
                        std::printf("  facet %zu: sites %d (%.5f, %.5f) and %d (%.5f, %.5f), length %.3e, centre (%.5f, %.5f)\n",
                                    f, F._i, q[2 * F._i], q[2 * F._i + 1], F._j, q[2 * F._j], q[2 * F._j + 1], F._area,
                                    F._centroid[0], F._centroid[1]);
                    }
                }
                for (size_t k = 0; k < d.GetNumSurfaces(); ++k) {
                    const auto& S = d.GetSurface(k);
                    if (S._area < 0.02 * h) {
                        std::printf("  surface %zu: site %d (%.5f, %.5f), arc %.3e, radius %.4e, centre (%.5f, %.5f)\n",
                                    k, S._i, q[2 * S._i], q[2 * S._i + 1], S._area, d.GetSurfaceRadius(k),
                                    S._centroid[0], S._centroid[1]);
                    }
                }
                continue;  // the directional checks replace the full finite differences
            }
            const int stride = dual.GetStride();
            const int m = int(n) * stride;  // the fluid variables only (air: fixed at 0)
            // Central differences of the value: the round-off error of the value (~1e-16 |F| / step) is
            // what limits the step; 1e-6 is accurate to 1e-10 here (1e-8 gave 1e-8 error with the air cells).
            const double step = checkStep;
            std::vector<std::pair<double, int>> gradErr{static_cast<size_t>(m)}, hessErr{static_cast<size_t>(m)};
            double gScale = 0.0, nScale = 0.0;
            for (int k = 0; k < m; ++k) {
                gScale = std::max(gScale, std::fabs(g[k]));
            }
            for (int k = 0; k < N.outerSize(); ++k) {
                for (PP::JointDual::SparseMatrix::InnerIterator it(N, k); it; ++it) {
                    nScale = std::max(nScale, std::fabs(it.value()));
                }
            }
            for (int k = 0; k < m; ++k) {
                PP::JointDual::Vector zp = z, zm = z;
                zp[k] += step;
                zm[k] -= step;
                PP::ShiftedDiagram dp, dm;
                dual.Build(zp, dp, berr);
                dual.Build(zm, dm, berr);
                PP::JointDual::Vector gp, gm;
                dual.GetGradient(zp, dp, gp);
                dual.GetGradient(zm, dm, gm);
                const double fd = (dual.GetValue(zp, dp) - dual.GetValue(zm, dm)) / (2 * step);
                PP::JointDual::Vector col = (gp - gm) / (2 * step);
                for (PP::JointDual::SparseMatrix::InnerIterator it(N, k); it; ++it) {
                    col[it.row()] += it.value();  // FD of the gradient + N column (N is the negated Hessian)
                }
                gradErr[size_t(k)] = {std::fabs(fd - g[k]) / std::max(gScale, 1e-300), k};
                hessErr[size_t(k)] = {col.lpNorm<Eigen::Infinity>() / std::max(nScale, 1e-300), k};
            }
            if (start == 0) {
                // Newton direction of the maximization at the start: d = N^{-1} g (N = negated Hessian, positive
                // definite). Along d the value must increase with slope g.d; the finite differences of the value
                // at the start of the step show whether the Hessian is consistent with the gradient.
                PP::SparseCholesky ldlt(dual.GetStride());
                ldlt.compute(N);
                const PP::JointDual::Vector dir = ldlt.solve(g);
                const double slope = g.dot(dir), base = dual.GetValue(z, d);
                std::printf("== Newton direction: |d| %.3e, predicted slope g.d %.6e (N solve residual %.1e)\n",
                            dir.norm(), slope, (N * dir - g).norm() / std::max(g.norm(), 1e-300));
                for (double t : {1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8}) {
                    PP::JointDual::Vector zt = z + t * dir, zb = z - t * dir;
                    PP::ShiftedDiagram dt, db;
                    dual.Build(zt, dt, berr);
                    dual.Build(zb, db, berr);
                    const double up = dual.GetValue(zt, dt) - base, down = dual.GetValue(zb, db) - base;
                    std::printf("  t %.0e: value change along +d %+.6e (slope %+.6e), along -d %+.6e (slope %+.6e), predicted t g.d %+.6e\n",
                                t, up, up / t, down, -down / t, t * slope);
                }
            }
            auto report = [&](std::vector<std::pair<double, int>>& e, const char* what) {
                std::sort(e.begin(), e.end(), std::greater<>());
                double worst[2][3] = {{0, 0, 0}, {0, 0, 0}};  // [u or w][interior, surface, wall]
                for (const auto& p : e) {
                    const size_t i = size_t(p.second / stride);
                    const int type = p.second % stride == stride - 1 ? 1 : 0;
                    const double* x = &q[2 * i];
                    const bool wall = std::min({x[0] - lo[0], hi[0] - x[0], x[1] - lo[1], hi[1] - x[1]}) < 1.5 * h;
                    const int cls = wall ? 2 : surface[i] ? 1 : 0;
                    worst[type][cls] = std::max(worst[type][cls], p.first);
                }
                std::printf("%s: relative error by unknown and cell (interior / free surface / near a wall):\n"
                            "  shifts  %.1e / %.1e / %.1e\n  weights %.1e / %.1e / %.1e\n  worst variables:\n",
                            what, worst[0][0], worst[0][1], worst[0][2], worst[1][0], worst[1][1], worst[1][2]);
                for (int r = 0; r < 8 and r < int(e.size()); ++r) {
                    const size_t i = size_t(e[size_t(r)].second / stride);
                    const double* c = d.GetCentroid(int(i));
                    std::printf("    %.1e  site %zu %s  at (%.4f, %.4f)  surface %d  gap %.2f h  cell %.3f of its target\n",
                                e[size_t(r)].first, i, e[size_t(r)].second % stride == stride - 1 ? "w" : "u",
                                q[2 * i], q[2 * i + 1], surface[i],
                                std::hypot(c[0] - q[2 * i], c[1] - q[2 * i + 1]) / h, d.GetVolume(int(i)) / volumes[i]);
                }
            };
            std::printf("== start %s: %zu cells with a free surface, %d empty cells\n",
                        start == 0 ? "previous diagram (frame shifts and weights)" : "u = 0", d.GetNumSurfaces(),
                        d.GetNumEmptyCells());
            report(gradErr, "gradient vs FD of the value");
            report(hessErr, "Hessian vs FD of the gradient");
        }
        return 0;
    }
    if (fResidual) {
        // R_F = sum_i Vbar_i |c_i - q_i|^2 with c the centroids of argmax F at the positions q of
        // each frame, as Integrator::_CentroidResidual for GM.
        std::vector<std::string> paths;
        for (const auto& e : std::filesystem::directory_iterator(out)) {
            const std::string n = e.path().filename().string();
            if (n.rfind("frame_", 0) == 0 and n.size() > 4 and n.substr(n.size() - 4) == ".csv") {
                paths.push_back(e.path().string());
            }
        }
        std::sort(paths.begin(), paths.end());
        std::FILE* f = std::fopen((out + "/f_residual.csv").c_str(), "w");
        if (not f) {
            std::cerr << "cannot write " << out << "/f_residual.csv" << std::endl;
            return 2;
        }
        std::fprintf(f, "frame,residualF,maxGapF\n");
        PP::VolumeSolver solver(params._solver);
        std::vector<double> weights;
        for (const std::string& path : paths) {
            std::ifstream in(path);
            std::string line;
            std::getline(in, line);
            std::vector<double> q;
            while (std::getline(in, line)) {
                std::stringstream ss(line);
                std::string x;
                for (int c = 0; c < dim; ++c) {
                    std::getline(ss, x, ',');
                    q.push_back(std::stod(x));
                }
            }
            if (q.size() != size_t(dim) * volumes.size()) {
                std::cerr << path << ": " << q.size() / size_t(dim) << " particles, expected " << volumes.size() << std::endl;
                return 2;
            }
            PP::DualSolver::Result res = solver.Solve(domain, q, volumes, weights);
            if (not res.HasConverged()) {
                weights.clear();
                res = solver.Solve(domain, q, volumes, weights);
            }
            const int frame = std::stoi(path.substr(path.size() - 8, 4));
            if (not res.HasConverged()) {
                std::fprintf(f, "%d,nan,nan\n", frame);
                continue;
            }
            double residual = 0.0, gap = 0.0;
            for (size_t i = 0; i < volumes.size(); ++i) {
                const double* c = res._diagram.GetCentroid(int(i));
                double d2 = 0.0;
                for (int k = 0; k < dim; ++k) {
                    d2 += (c[k] - q[size_t(dim) * i + size_t(k)]) * (c[k] - q[size_t(dim) * i + size_t(k)]);
                }
                residual += volumes[i] * d2;
                gap = std::max(gap, std::sqrt(d2));
            }
            std::fprintf(f, "%d,%.17g,%.6g\n", frame, residual, gap);
        }
        std::fclose(f);
        return 0;
    }
    params._gravity = dim == 2 ? std::vector<double>{0.0, -pp._gravity} : std::vector<double>{0.0, -pp._gravity, 0.0};
    params._viscosity = noViscosity ? 0.0 : pp._viscosity;
    options._weightIterations = pp._capIterations;
    // The practical stiffness of eq:regularized-practical at frame 0 (the loaded positions, with the sites
    // as the targets), times --alphamult.
    double practicalAlpha = 0.0;
    if (alphaMultiple > 0.0) {
        if (not PP::PracticalAlpha(domain, state._positions, state._positions, volumes, practicalAlpha, err)) {
            std::cerr << err << std::endl;
            return 2;
        }
        options._alpha = alphaMultiple * practicalAlpha;
    }
    options._weightTolerance = pp._capTolerance;
    const auto integrator = PP::MakeIntegrator(kinds.at(kindName), domain, volumes, params, options);

    std::error_code ec;
    std::filesystem::create_directories(out, ec);
    if (ec) {
        std::cerr << "cannot create " << out << ": " << ec.message() << std::endl;
        return 2;
    }
    {
        std::ofstream run(out + "/run.txt");
        run << "domain " << linePath << "\nparticles " << particlesPath << "\nparams " << paramPath
            << "\nintegrator " << integrator->GetName() << "\nparticles_count " << volumes.size() << "\ndt " << pp._dt
            << "\ncfl " << pp._cfl << "\ngravity " << pp._gravity << "\nviscosity " << params._viscosity << "\ncap_tol " << pp._capTolerance
            << "\ncap_max_iters " << pp._capIterations << "\nalpha " << options._alpha << "\npractical_alpha " << practicalAlpha << "\nalpha_multiple "
            << alphaMultiple << "\nstiffness "
            << options._stiffness << "\neps " << (options._stiffness > 0.0 ? 1.0 / std::sqrt(options._stiffness) : 0.0)
            << "\neps_over_dt " << (options._stiffness > 0.0 ? 1.0 / (std::sqrt(options._stiffness) * pp._dt) : 0.0)
            << "\nfree_surface " << (domain.HasFreeSurface() ? "yes" : "no") << "\nsigma " << options._centroidBlend << "\nremap " << (options._remapVelocities ? "yes" : "no")
            << "\ngadiagram " << (options._gaDiagram ? "yes" : "no")
            << "\nscheme " << (options._scheme == PP::IntegratorOptions::Scheme::Explicit ? "explicit"
                                : options._scheme == PP::IntegratorOptions::Scheme::BackwardEuler ? "be" : "bdf2")
            << "\nfallback " << (options._fallback ? "yes" : "no")
            << "\nlinear_solver " << (params._solver._linearSolver == PP::SpdSolver::Kind::Pcg ? "pcg" : "cholesky")
            << "\npcg_tolerance " << params._solver._pcgTolerance << "\npcg_max_iterations " << params._solver._pcgMaxIterations
            << "\nmax_iterations " << params._solver._maxIterations << "\nvolume_tolerance " << params._solver._volumeTolerance
            << "\nframes " << frames << "\nevery " << every << "\nframe_csv "
            << (writeFrames ? "yes" : "no") << "\nenergy_csv " << (writeEnergy ? "yes" : "no") << "\npoints_every " << pointsEvery << "\n";
    }

    // Our integrators other than Power Particles start from their own
    // consistent state (the loaded positions are kept as the initial guess).
    Integrator::Result r;
    if (kinds.at(kindName) != PP::IntegratorKind::PowerParticles) {
        r = integrator->Initialize(state);
        if (not r.HasConverged()) {
            std::cerr << "Initialize failed: " << r._error << std::endl;
            return 1;
        }
    } else if (not integrator->Measure(state, r._measures, err)) {
        std::cerr << err << std::endl;
        return 1;
    }
    {
        // The cells of the initial state, for frame 0.
        PP::ShiftedDiagram d;
        if (d.Build(domain, state._positions, state._positions, state._shifts, state._weights, err)) {
            r._centroids = d.GetCells()._centroids;
            r._cellVolumes = d.GetCells()._volumes;
        }
    }

    std::FILE* energy = writeEnergy ? std::fopen((out + "/energy.csv").c_str(), "w") : nullptr;
    if (energy) {
        std::fprintf(energy, "%s,frame,substeps,iterations,maxVolumeError,maxCentroidGap,projected,meanCentroidGap,fallback\n",
                     PP::FlowMeasures::GetCSVHeader(dim).c_str());
    }
    auto log = [&](int frame, double t, int substeps, int iterations, const Integrator::Result& res,
                   const PP::FlowMeasures& measures) {
        if (not energy) {
            return;
        }
        std::fprintf(energy, "%s,%d,%d,%d,%.6g,%.6g,%d,%.6g,%d\n", measures.GetCSVRow(t, dim).c_str(), frame, substeps,
                     iterations, res._maxVolumeError, res._maxCentroidGap, res._numProjected, res._meanCentroidGap,
                     res._fallback);
        std::fflush(energy);
    };
    // Our integrators measure the energy of a state at the start of the
    // step from it (Integrator::Result::_startMeasures), so that its kinetic
    // and potential energies are of the same time level: the row of a frame
    // is written at the first step of the next frame, and the last frame is
    // measured with one more solve (Integrator::Measure()).
    // The implicit GM schemes measure the returned time level in the step (one more solve).
    const bool lagged = kinds.at(kindName) != PP::IntegratorKind::PowerParticles and
                        options._scheme == PP::IntegratorOptions::Scheme::Explicit;
    struct Pending
    {
        bool               _active = false;
        int                _frame = 0, _substeps = 0, _iterations = 0;
        double             _t = 0.0;
        Integrator::Result _res;
    } pending;
    char name[64];
    auto writeFrame = [&](int frame) {
        if (writeFrames and frame % csvEvery == 0) {
            std::snprintf(name, sizeof(name), "/frame_%04d.csv", frame);
            _WriteFrame(out + name, dim, state, volumes, r);
        }
        if (pointsEvery > 0 and frame % pointsEvery == 0) {
            std::snprintf(name, sizeof(name), "/frame_%04d.f32", frame);
            _WritePoints(out + name, dim, state, r);
        }
    };
    // The row of the pending frame, measured with one solve, when no step follows it.
    auto flushPending = [&]() {
        if (not pending._active) {
            return;
        }
        PP::FlowMeasures last;
        std::string merr;
        if (integrator->Measure(state, last, merr)) {
            log(pending._frame, pending._t, pending._substeps, pending._iterations, pending._res, last);
        } else {
            std::cerr << "measure of frame " << pending._frame << " failed: " << merr << std::endl;
        }
        pending._active = false;
    };
    // Substeps of one advance of dt beyond which the run stops (velocities blowing up).
    const int maxSubsteps = 10000;
    writeFrame(0);
    log(0, 0.0, 0, 0, r, r._measures);
    const std::vector<double> startPositions = state._positions;

    // Wall time per frame: the whole steps and, for Power Particles, their diagram solves.
    std::FILE* timing = std::fopen((out + "/timing.csv").c_str(), "w");
    if (timing) {
        std::fprintf(timing, "frame,stepSeconds,diagramSeconds,buildSeconds,hessianSeconds,factorSeconds,builds,pcgIterations\n");
    }
    double t = 0.0;
    for (int frame = 1; frame <= frames; ++frame) {
        int substeps = 0, iterations = 0, projected = 0;
        int fallbacks[3] = {0, 0, 0};  // substeps of the frame at each fallback level (--fallback)
        double stepSeconds = 0.0, diagramSeconds = 0.0, buildSeconds = 0.0, hessianSeconds = 0.0, factorSeconds = 0.0;
        int builds = 0, pcgIterations = 0;
        for (int e = 0; e < every; ++e) {
            // One advance of dt in CFL substeps, as Sim::advance.
            double done = 0.0;
            int count = 0;
            while (done < pp._dt * (1.0 - 1e-12)) {
                double h = PP::ComputeCFLStep(state._velocities, volumes, dim, pp._cfl);
                if (std::isnan(h) or ++count > maxSubsteps) {
                    std::cerr << "frame " << frame << ": "
                              << (std::isnan(h) ? "non-finite velocities" : "too many CFL substeps") << std::endl;
                    flushPending();
                    if (energy) {
                        std::fclose(energy);
                    }
                    return 1;
                }
                if (h == 0.0) {
                    h = pp._dt;
                }
                h = std::min(h, pp._dt - done);
                const auto stepStart = std::chrono::steady_clock::now();
                r = integrator->Step(state, h);
                stepSeconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - stepStart).count();
                diagramSeconds += r._diagramSeconds;
                // The timers of the last dual solve of the step (for G_alpha: not its F start).
                buildSeconds += r._solve._buildSeconds;
                hessianSeconds += r._solve._hessianSeconds;
                factorSeconds += r._solve._factorSeconds;
                builds += r._solve._numBuilds;
                pcgIterations += r._solve._pcgIterations;
                // A failed step leaves the state unchanged; retry it with half the step.
                for (int k = 0; k < retries and not r.HasConverged(); ++k) {
                    h *= 0.5;
                    std::cerr << "frame " << frame << ": step failed (" << r._status << ": " << r._error
                              << "), retrying with dt " << h << std::endl;
                    r = integrator->Step(state, h);
                }
                if (r.HasConverged() and pending._active and r._hasStartMeasures) {
                    log(pending._frame, pending._t, pending._substeps, pending._iterations, pending._res,
                        r._startMeasures);
                    pending._active = false;
                }
                if (not r.HasConverged()) {
                    std::cerr << "frame " << frame << ": step failed (" << r._status << ") " << r._error << std::endl;
                    flushPending();
                    if (energy) {
                        std::fclose(energy);
                    }
                    return 1;
                }
                if (r._fallback > 0) {
                    std::cerr << "frame " << frame << ": fallback " << r._fallback << " (" << r._status << ")"
                              << std::endl;
                }
                ++fallbacks[std::min(std::max(r._fallback, 0), 2)];
                done += h;
                ++substeps;
                iterations += r._iterations;
                projected += r._numProjected;
            }
        }
        t = double(frame) * double(every) * pp._dt;
        if (timing) {
            std::fprintf(timing, "%d,%.6g,%.6g,%.6g,%.6g,%.6g,%d,%d\n", frame, stepSeconds, diagramSeconds, buildSeconds,
                         hessianSeconds, factorSeconds, builds, pcgIterations);
            std::fflush(timing);
        }
        r._numProjected = projected;
        r._fallback = fallbacks[2] > 0 ? 2 : (fallbacks[1] > 0 ? 1 : 0);  // the largest level of the frame
        writeFrame(frame);
        if (lagged) {
            pending = {true, frame, substeps, iterations, t, r};
        } else {
            log(frame, t, substeps, iterations, r, r._measures);
        }
        std::cout << "frame " << frame << "/" << frames << "  t " << t << "  substeps " << substeps
                  << "  max vol err " << r._maxVolumeError;
        if (fallbacks[1] + fallbacks[2] > 0) {
            std::cout << "  fallbacks F " << fallbacks[1] << " reset " << fallbacks[2];
        }
        std::cout << std::endl;
        if (frame == reverseAt) {
            // Time reversal of the two-step scheme: one more step gives q^{N+1} and the half-step
            // velocity v^{N+1} = (q^{N+1} - q^N) / dt; the reversed state is q^N with -v^{N+1}, whose
            // next step is q^{N-1} for a reversible scheme.
            flushPending();
            ParticleState atN = state;
            const Integrator::Result rr = integrator->Step(state, pp._dt);
            if (not rr.HasConverged()) {
                std::cerr << "reversal: the extra step failed" << std::endl;
                return 1;
            }
            ParticleState reversed = atN;
            for (size_t k = 0; k < state._positions.size(); ++k) {
                reversed._velocities[k] = -state._velocities[k];
            }
            state = reversed;
            std::cout << "reversal at frame " << frame << std::endl;
        }
    }
    if (reverseAt > 0) {
        const double h = std::pow(domain.GetVolume() / double(volumes.size()), 1.0 / dim);
        double err = 0.0;
        for (size_t i = 0; i < volumes.size(); ++i) {
            double d2 = 0.0;
            for (int c = 0; c < dim; ++c) {
                const size_t k = size_t(dim) * i + size_t(c);
                d2 += (state._positions[k] - startPositions[k]) * (state._positions[k] - startPositions[k]);
            }
            err = std::max(err, std::sqrt(d2));
        }
        std::cout << "reversal: max |q - q0| = " << err / h << " h after " << frames - reverseAt
                  << " reversed steps" << std::endl;
    }
    if (const auto* gm = dynamic_cast<const PP::GMIntegrator*>(integrator.get())) {
        std::cout << "ga start fallbacks " << gm->GetFallbacks() << std::endl;
    }
    flushPending();
    if (energy) {
        std::fclose(energy);
    }
    return 0;
}

int
main(int argc, char** argv)
{
    try {
        return _Main(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 2;
    }
}
