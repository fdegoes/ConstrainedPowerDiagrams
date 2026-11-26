# New graphics applications of Sec. 4 — 2D investigation (2026-11-25)

Two candidate applications, each compared with existing methods that have **no
centroid constraints**:

- **voronoi**: the Voronoi diagram of the seeds;
- **F**: exact areas at the seeds;
- **centroidal**: exact areas plus Lloyd relaxation, as in capacity-constrained /
  blue-noise methods.

Ours are H and H_α.

All solves go through one tool, `build/solveCells` (`benchmarks/cells/solveCells.cpp`),
with the Python wrapper `experiments/apps/cells.py`. The tool takes a box or polygon
domain (non-convex is fine) and the methods voronoi, F, centroidal, H and Halpha. It can
warm-start from a previous diagram's (p, λ), and it writes the cell polygons.

Warm start check: feeding a solution back as its own warm start takes 0 Newton iterations,
including with different sites q.

## 1. Fracture with prescribed fragment areas and centroids — positive

`experiments/fracture/` (`design.py`, `run_fracture.py`). Outputs are in
`runs/<domain>-<design>/`: `metrics.txt`, `fragments.pdf`, `nested.txt`, `nested.pdf`.

**Setup.** A design is a *target crack partition*, i.e. what an artist would draw:
- **glass**: ring sectors about the impact point, which are not power cells;
- **swirl**: a Voronoi diagram in swirled coordinates, with curved cracks.

The targets are its fragment areas and centroids, measured on a fine grid. The goal is
convex fragments with those exact areas (masses) and centroids (centres of mass).

**Metrics.** "COM" is |c_i − x_i| / √V_i, the centroid error relative to the fragment's
own size. "agree" is the fraction of the domain assigned to the same fragment as in the
design.

| case | method | max area err | COM rms | COM max | agree |
|---|---|---|---|---|---|
| plate-glass (103) | Voronoi | 9.6× | 0.153 | 0.65 | 0.850 |
| | F (areas at seeds) | 1e-11 | 0.123 | 0.78 | 0.921 |
| | areas + Lloyd | 1e-12 | 1.73 | 4.95 | 0.492 |
| | **H_α, α = 10** | 5e-13 | **0.021** | 0.15 | 0.943 |
| | **H_α, α = 100** | 1e-11 | **0.0065** | **0.039** | **0.953** |
| bracket-glass (94, non-convex) | F | 4e-11 | 0.215 | 1.54 | 0.927 |
| | **H_α, α = 10** | 5e-14 | **0.036** | 0.25 | 0.947 |
| plate-swirl (109) | F | 6e-13 | 0.030 | 0.11 | 0.893 |
| | **H_α, α = 10** | 2e-12 | **0.015** | 0.039 | 0.907 |
| bracket-swirl (94) | F | 1e-13 | 0.044 | 0.13 | 0.897 |
| | **H_α, α = 10** | 5e-12 | **0.024** | 0.079 | 0.918 |

**Second impact (nested re-fracture).** The fragments near a second impact are fractured
again, each inside its parent polygon, and the other fragments stay untouched.
- With α = 10, our centroid errors are 0.06–0.32 against F's 0.65–2.4, i.e. 5–10× lower.
- The children tile each parent exactly (area sum / parent − 1 ≈ 1e-11).

**Findings.**
- No existing method gets both quantities right:
  - Voronoi keeps the centroids roughly in place, but its areas are off by up to 29×;
  - F gets the areas exactly, but its centroids are 2–6× worse than ours;
  - Lloyd gets the areas exactly, but it moves the sites off the design (COM error 0.7–2).
- Ours gives exact areas with centroids 2–19× closer than F.
- The gain is largest when the design is far from a power diagram, as with glass sectors.
  For swirl, which is nearly a power diagram, F is already decent and our gain is about 2×.
- Exact H never converges on these designs, since they are not realizable; H_α is the
  method to use.
- α = 100 is best when it converges, but it fails on 3 of 4 designs ("damping failed").
  The practical bound (α ≈ 2–6) is safe but only gives 2–3×. A **continuation in α**
  (warm-started, increasing α until a solve fails) would pick the best α automatically.
  Not implemented yet.
- **Caveat: designs must be consistent.** Areas prescribed independently of the centroids
  (e.g. V ∝ s(r)² at dart-throwing points) are far from any partition. There, H_α
  ≈ F for any α that converges, and larger α fails. The artist has to give a partition, or
  something close to one. This is the same fitting problem as foam/grains, applied to
  graphics.
- Visually, F and ours look similar at full-plate zoom. Voronoi and Lloyd look obviously
  wrong. A paper figure would need zoom-ins and/or an overlay of the design's cracks.

**Hierarchical (b), reducibility: no-go, not run.** The nested results are a union of
per-parent diagrams, which is generically not one power diagram. A single global diagram
in general position has no cut cells, so it is irreducible. The criterion therefore adds
nothing practical over nesting. Mentioning nesting is enough.

## 2. Animated cellular textures — negative so far

`experiments/textures/` (`fields.py`, `run_textures.py`, `analyze.py`). The fields are
vortex, four vortices, and a reversible stir; n = 400 cells; 120 frames.

**What failed and why.**
1. **Exact H fails at frame 1.** Advected centroids are generically not realizable.
2. **Targets on the long-time trajectories a(t) eventually fail for any fixed α.** The
   flows stretch the points into filaments, and equal-area convex cells can't have
   centroids that close together.
3. **Semi-Lagrangian targets with α set each frame are robust.** These are the targets
   c̄(t) = advect(c(t−1)), with α = 0.99 × the practical bound. They run all frames with
   about 5 Newton iterations per frame. But the texture slips, so its long-run drift
   (0.44 h) is worse than F's at the seeds (0.25 h max).
4. **Reference targets a(t) with α set each frame survive, but give only about 10% over
   F:**

   | | stir drift mean / max | vortex drift mean / max |
   |---|---|---|
   | F | 0.150 / 0.246 | 0.222 / 0.414 |
   | H_α | 0.128 / 0.225 | 0.202 / 0.411 |

   The reason: with q = targets, the safe α collapses to 0.03–0.3 when targets crowd
   together, and H_α → F as α → 0. Our cells are also slightly more elongated.
5. **Sites q = advected previous generators track about 100× more tightly**
   (drift 0.002 h on vortex), **but fail after about 20 frames** (damping / max
   iterations). This is the only variant with a clear win. Making it robust is the open
   item.

The pixel flicker metric (pixels whose cell changes in a way the flow doesn't explain) is
about 0.036 for all methods. It is dominated by power cells being unable to deform with
the flow, so it doesn't discriminate between methods.

**Status.** Paused, at the user's choice, in favour of fracture. Next step: diagnose the
prevgen failures (generator homothety/scale drift, α choice, tolerances).

## Reproduce

```sh
cmake --build build --target solveCells
export MPLCONFIGDIR=/tmp/mplcfg; PY=external/bourne/.venv/bin/python
$PY -I experiments/fracture/run_fracture.py --domain plate --design glass --second 1.5 0.6
$PY -I experiments/textures/run_textures.py --field stir && $PY -I experiments/textures/analyze.py stir-uniform-400
```
