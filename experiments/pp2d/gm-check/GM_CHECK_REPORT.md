# Why GM does not work well: setup check against Gallouet & Merigot (2018) and Levy (Mac, 2026-12-05)

Sources: `bib/merigot2018.pdf` (GM), `bib/levy-course.pdf` (Plateau-Holleville & Levy, EG 2026 tutorial).
Levy 2022 (partial OT, JCP) could not be read: arXiv is outside the safety cage's allowed domains.
Runs: `runs/` here (git-ignored), `build-det/runPP2D` (detblas), one thread, volume tolerance 1e-8, no substeps.

## What the papers do, and how our setup differs

1. **Scheme.** Our GMIntegrator is their (1.11) exactly: v += (dt / eps^2)(c - q), then q += dt v, with the
   cells of the equal-volume power diagram of the particles, a centroidal start (their 5.1.1) and V0 = v0(M0)
   (their 5.1.2). No missing term.
2. **eps is a time.** Their Beltrami test: U = 1, N = 900 (h = 1/30), eps = 0.1, tau = 1/50, t = 1, i.e.
   eps = 3 h / U. Kelvin-Helmholtz: eps = 1.6 h / U, tau = 0.4 eps; Rayleigh-Taylor: eps = 0.13 h, tau = eps / 2.
   Our sweep (supplemental, eps = C h / U0) stopped at C = 1, the stiff end of their range.
3. **Their test moves ten times more.** U = 1 to t = 1 (a good part of a revolution); our four-vortex runs have
   U = 0.1 to t = 1 (particles move about 7 h). Their setting is T = 10 in our units.
4. **The theorem** (Thm 1.4): |V - v|^2 <= C (eps^2 + h + h^2 / eps^2 + tau / eps^2), with tau <= eps, h <= eps.
   It needs h << eps << 1 and tau << eps^2; none of their experiments has tau << eps^2 (they report the
   Hamiltonian conserved anyway). The paper shows pictures only, no accuracy measurement.
5. **Levy's eps = dt** (eps_p = dt = 0.004, the tutorial's simulator) is GM plus implicit viscosity and surface
   tension, position updated before velocity, 1 % volume tolerance. The viscosity damps the pressure
   oscillations (period about 2 pi eps); plain GM with eps = dt has no damping.
6. **Our one-vortex field is not a steady Euler flow** (sin^2 a sin 2b); their Beltrami field (one Taylor-Green
   cell) is. Added: `make_uniform_vortex.py --field beltrami`.

## Runs

Beltrami, U = 1, t = 1 (`run_beltrami.py`; inputs beltrami_{900,3600,10000}.pp), relative rms velocity error
at t = 1 (K(1)/K(0)); dt = min(0.005, eps^2 / 2) unless stated:

| N | h | PP0 | GM eps = 1.5 h | GM eps = 3 h | GM eps = 0.1 sqrt(h / h_900) | GM eps = 6 h |
|---|---|---|---|---|---|---|
| 900 | 0.033 | 0.042 (0.97) | 0.19 (0.96) | 0.24 (0.91); their dt 0.02: 0.23 | = 3 h | fails t = 0.39 |
| 3600 | 0.017 | 0.025 (0.97) | 0.16 (0.97) | 0.11 (0.98) | 0.18 (0.95), eps = 4.2 h | fails t = 0.89 |
| 10000 | 0.010 | 0.020 (0.98) | 0.13 (0.98) | 0.10 (0.99) | 0.12 (0.99), eps = 5.5 h | fails t = 0.96 |

- GM converges, slowly: 0.24 -> 0.10 with eps = 3 h from N = 900 to 10^4, and stays 5 times less accurate
  than PP0. Positions too: at t = 1, GM is 2 to 3.4 h from the exact trajectories (RK4 on the steady field),
  PP0 1.3 to 1.5 h, both about constant in units of h.
- dt does not matter once dt <= eps / 5 (N = 900, eps = 0.1: dt 0.02 and 0.005 give 0.23 and 0.24).
- Soft springs fail: eps >= 6 h stops with "line search failed" as particles nearly meet; the compression
  ~ eps^2 U^2 / L exceeds a cell size. So eps is boxed in, h << eps << sqrt(h L) / U, narrow at these N.

Four-vortex, n = 5000, U0 = 0.1, to t = 10, dt = 0.02 (eps = C h / U0), velocity error at t = 1 / 5 / 10:

| run | t = 1 | t = 5 | t = 10 | K(end)/K(0) | rms gap (mean) |
|---|---|---|---|---|---|
| PP0 | 0.020 | 0.036 | 0.045 | 0.951 | 0.010 h |
| GM C = 1 | 0.076 | 0.24 | 0.30 | 0.935 | 0.11 h |
| GM C = 1.5 | 0.099 | 0.20 | 0.25 | 0.943 | 0.15 h |
| GM C = 3 (their Beltrami eps/h) | 0.15 | 0.16 | fails t = 9.7 (9.97 with dt 0.005) | 0.965 | 0.44 h |
| GM C = 6 | 0.35 | - | fails t = 2.1 | - | 1.07 h |

## Answer

There is no missing term: the scheme, start and initial velocity match theirs, and their own Beltrami setting
reproduces with a 22 % velocity error at N = 900. GM's accuracy is set by eps and h (h^2 / eps^2 and eps^2),
not by dt; the best eps is about 1.5 to 3 h / U (their choice), the error falls slowly with N (0.10 at
N = 10^4), and softer springs fail on particle collisions. For the four-vortex flow, eps = 1.5 to 3 h / U0 with
dt <= eps / 5 and T = 10 is the setting that matches their test; it stays 4 to 6 times less accurate than PP0.
Levy's eps = dt works in his simulator because of the added viscosity, which plain GM lacks.

## GMa (2026-12-05, later)

Beltrami, N = 900, eps in {0.025, 0.05, 0.1}, alpha from 0.1 to 8, dt in {0.005, 0.02, 0.04} (dt < 0.9 x
2 eps / sqrt(1 + alpha)). At t = 0.2 (same time for all; dt 0.005):

| eps | run | vel. err. | K/K(0) | rms gap | largest gap |
|---|---|---|---|---|---|
| 0.1 | GM | 0.214 | 0.909 | 0.257 h | 0.88 h |
| 0.1 | GMa alpha 1 / 4 | 0.083 / 0.096 | 0.914 / 0.983 | 0.208 / 0.113 h | 0.62 / 0.26 h |
| 0.05 | GM | 0.095 | 0.958 | 0.138 h | 0.34 h |
| 0.05 | GMa alpha 1 / 4 | 0.059 / 0.050 | 0.985 / 0.977 | 0.065 / 0.024 h | 0.17 / 0.069 h |
| - | PP0 | 0.026 | 0.994 | 0.008 h | 0.12 h |

Smaller gaps, better energy (H drift ~1e-5 against 1e-3), the same results at dt 0.005 and 0.02, but every GMa
run stops before t = 1 (t = 0.21 to 0.94, earlier as alpha grows): "max iterations" or "damping failed" with
two generators of neighbouring cells at the same point. Not delayed by N = 3600, dt / 4 or --reflect-walls.
Failures next to the walls of the square (corners and walls).

**Disk** (`make_disk_gresho.py`, Gresho vortex, radius 1/2, 256-gon, N = 900, no corner, fluid at rest at the
wall): every GMa run stops at t = 0.1 to 0.56, with the merging generators in the interior, at r = 0.24 and
0.33, the shear layer (0.2 < r < 0.4). So the cause is not the corners or the wall but particles sliding
past each other (the walls are where the Beltrami speed peaks). GM 1.5 h / 3 h: vel. err. 0.30 / 0.26, PP0 0.087.

**Fallback** (`--fallback` for gm --gadiagram, new: a failed G_alpha solve uses the diagram of F and the GM
force for that step): all runs reach t = 1, but 36 to 89 % of the steps fall back, gaps and velocity errors
are GM's (0.20 to 0.41), H drifts by up to 6 %, and a step costs 400 to 1400 ms (the failed G_alpha solve
runs to its iteration cap) against 12 ms for GM. Not a workaround.

**Why even small alpha fails** (frames of GMa alpha 0.1, eps 0.1, and of the GM / PP0 runs): GM lets particles
crowd. Closest pair of particles (h): GM eps 0.1: 0.90 (t 0) -> 0.43 (0.2) -> 0.30 (0.4) -> 0.16 (0.8); eps 0.05:
-> 0.16 (0.8); eps 0.025: -> 0.24 (0.6); PP0: >= 0.70 at every t. GMa alpha 0.1: particles / generators 0.44 / 0.43
(t 0.2), 0.12 / 0.07 (0.8), 0.054 / 0.013 (0.95, the failure). Two particles closer than the difference of their
shifts alpha (q - c) give coincident generators; the distinctness bound on alpha scales with the closest
particle distance, which GM drives towards zero, so any alpha > 0 fails once two particles are close enough.
The four-vortex runs at U = 0.1 survived because the particles barely moved.
