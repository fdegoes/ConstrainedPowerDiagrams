# Constructing reducible power diagrams from a coarse one (2026-11-25)

> **Correction (later the same day).** Section 2's claim that an interior cell cannot be
> refined holds only when the *fine* diagram is in general position. Cracks that end at the
> coarse vertices make those vertices 4-valent, and then interior refinement is possible,
> while every other coarse cell stays unchanged. See section 3, the subdivision rule.

The question: starting from a coarse power diagram, can we build finer diagrams that
are **one** power diagram and reduce to the coarse one (their cells group into the coarse
cells)? The use case is nested fracture inside a single diagram.

These are my derivations from `latex/appendix-reducible.tex`, and they need your check.
Notation:
- a_k(x) = 2 p_k·x − |p_k|² + λ_k is the lifted affine function of a weighted site; the
  cell of site k is where a_k is the largest.
- The domain is convex and the cells are convex.

## 1. Overlays: every refinement is one, and any second diagram gives one

- **Construction (any position).** Take the coarse functions ã_I and any power diagram B
  with functions b_m. Then the functions ã_I + t b_m (t > 0) give the cells C̃_I ∩ D_m.
  - The reason: max(ã + t b) = max ã + t max b, and the creases of two convex piecewise-
    linear functions cannot cancel.
  - In generator terms: p_{Im} = p̃_I + t q_m, and λ follows from the constant terms.
- **Converse.** Let A be a refinement of Ã. Then B = A − sÃ is convex for
  0 < s < min over coarse facets of (jump of A / jump of Ã). Its cells are the fine cells,
  so A = sÃ + B. Every reducible refinement is therefore an overlay.
- **Consequence.** B's facets are its own cracks. Wherever they cross a coarse facet, they
  create vertices shared by four cells (a non-general position, the appendix's dual
  polygons). They also cut *every* coarse cell they pass through. A refinement cannot stay
  local to one interior cell, unless B's facets coincide with coarse facets elsewhere.
- **Check.** 24 coarse cells overlaid with 3 straight cracks give 37 cells. Grouped, they
  reproduce the coarse areas to 5e-14, and they match C̃_I ∩ D_m to grid accuracy (2e-3).

## 2. Pockets (general position): the localized homothety in reverse

Refine one coarse cell I by a sub-diagram on the domain C̃_I, with functions a′_k and one
sub-cell c. Embed it as

    a_k = ã_I + s (a′_k − a′_c),   i.e.   p_k = p̃_I + s (p′_k − p′_c),

so that c keeps the coarse function ã_I. With b_k = a′_k − a′_c, the result is one power
diagram that reduces to the coarse one, with c as a **cut cell**, if and only if:
1. b_k ≤ 0 at the vertices of the interior facets of C̃_I, i.e. c contains every interior
   facet;
2. 0 < s < s_max, with s_max = min (ã_J(v) − ã_I(v)) / b_k(v) over the vertices v of the
   other coarse cells where b_k(v) > 0 (s_max = ∞ if there are none).

The scale s is exactly the appendix's localized homothety: every s in that range gives the
same cells.

**Where pockets can go.** c is a power cell, so it is convex. Since it contains all the
interior facets, it contains their **convex hull**. New cells can therefore only appear in
C̃_I minus that hull, i.e. between the chord of the interior facets and the domain
boundary:
- **interior cell**: impossible;
- **cell meeting the boundary along one straight side**: impossible, because the hull is
  the whole cell;
- **cell at a domain corner, or on a curved boundary**: possible (the cut-off corner, or
  the circular segment).

Two more constraints follow:
- c's boundary with the pockets must be a convex chain with **one segment per pocket**,
  bulging towards the boundary. Pockets that share one line with c would need equal lifted
  functions on that line.
- Consistent with the appendix: in general position, reducible means a cut cell, and the
  merged cells sit behind it.

**Check.** A fan of 5 pockets built at the corner (2, 0) and embedded with s ∈ {0.5, 0.99,
1.01, 2} (s_max = ∞ here):
- the coarse areas are unchanged to ≤ 1e-9 and the pockets are as built;
- the dual graph's only cut cell is c, as predicted.

The negative cases also behave as predicted:
- interior cell: s_max = 0;
- straight edge cap: b > 0 on the side facets, s_max = 0.

## 3. Subdivision rule (dual polygons at the coarse vertices)

Refine a coarse cell I by adding ε φ to the lifted function inside I, where

    φ(x) = max( max_e μ_e d_e(x),  max_j ℓ_j(x) ),   μ_e > 0,   ℓ_j < 0 on ∂I,

- d_e is the signed distance to facet e of I (negative inside);
- the ℓ_j are any affine functions that are negative on the boundary of I.

φ is convex and vanishes on ∂I. So A = Ã + εφ (inside I) is convex for small ε, and
**every other coarse cell keeps its cell and its lifted function**. In generator terms:
p = p̃_I + ε g/2 for each piece g·x + c of φ.

The fine cells inside I are:
- **one cell per facet of I**, touching that whole facet. Consecutive ones meet on a crack
  that ends exactly at their shared coarse vertex, which becomes 4-valent;
- **any number of interior cells** (the ℓ_j).

With equal μ_e d_e at a point x₁, the edge cells form the star from x₁ to all the vertices.

Necessity, from a Maxwell–Cremona argument:
- **No T-junctions.** Two fine cells can't share one coarse facet: both would equal the
  neighbour's function on that line, so their own facet would be that line.
- **A crack that ends inside I must end at a coarse vertex**, or continue into the
  neighbour.

**Checks** (`stress.py`). A tiling by convex polygons is a power diagram iff its edges
carry a strictly positive equilibrium stress. That's an LP, and the stress gives the sites
directly. On one interior cell of the 24-cell coarse diagram:

| refinement | power diagram? | stress-space dimension |
|---|---|---|
| star to all vertices | yes, reproduced to 3e-13 | 1 → 2 |
| star to every other vertex | no | 1 |
| one diagonal | no | 1 |
| star to the facet midpoints | no | 1 |
| ray from a vertex to the boundary | no | 1 |
| straight line across the plate | yes | 2 |

The generic-μ skeleton with interior cells, built from φ directly, leaves the neighbours
unchanged to 1e-15.

The stress-space dimension minus 1 is the number of extra Hessian null-space modes of H
(1 = the global scale). So the paper's null-space count is exactly the dimension of the
liftings, i.e. Maxwell–Cremona.

**Recursion.** Apply the rule again to any fine cell, whose facets are the coarse facets
and the new cracks: hierarchical subdivision.

**Degrees of freedom.** The μ_e (m − 1 up to scale) plus 3 per interior cell. Interior
cells can have prescribed areas and centroids. The m edge cells only have prescribed
areas in general (2 constraints short each).

## 4. Fitting the rule to targets: our dual restricted to an affine family

In lifted coordinates the joint dual is

    H(a) = Σ_k V̄_k a_k(c̄_k) − ∫ max_k a_k,

concave, and independent of the sites (q only enters through the change of variables
(u, w) ↔ a, which is affine). The subdivision rule is an **affine family** of lifted
functions: a_e = μ_e d_e for the wedges, and a free affine function for each impact
fragment. So **H restricted to the rule is concave**. Its gradient gives:
- **impact fragment j:** (V̄ − V, V̄c̄ − Vc), i.e. exact area and centroid at the maximum;
- **wedge e:** V̄_e d_e(c̄_e) − V_e d_e(c_e), its **first moment about its facet line**
  (one scalar: the rule leaves wedges two degrees of freedom short of a centroid).

H is positively homogeneous (the global scale is a null mode), so one μ is held fixed. The
Hessian is the facet Laplacian of the lifted functions, −∫_f X Xᵀ / |∇a_i − ∇a_j|
with X = (x, y, 1), mapped through the family's linear map. The solve is damped Newton.

**Start.** The star cone with apex at the impact point, plus the lifted Voronoi diagram
of the impact targets, flattened, inside the cluster. The impact cluster must sit well
inside the parent (radius ≤ 0.4 × the distance to the nearest facet). Otherwise the
start has empty cells, or the impact pieces cross the facets.

**Result** (`impact.py`, `runs/impact.pdf`). 24-fragment plate; an impact at the centroid
of the largest interior fragment (7 facets); targets: a small glass of 9 fragments plus 7
wedges.
- Restricted H, 99 Newton iterations, not converged to tolerance:
  - impact fragments: area within 5%, centroids within 0.11 of a fragment size;
  - wedges: area within 1%, from the moment conditions alone.
- **Embedding:** the other 23 fragments are unchanged to 1e-15, and the children tile the
  parent to 1e-15.
- **Recursion** (the largest impact fragment, refined again): exact embedding, weaker fit.

**Limits:**
- Newton stalls, as exact H does on unrealizable targets. A softened variant is needed.
- The shards of the glass designs are too thin to be parents.

## 5. Global subdivision (every cell at once)

A = Ã + ε Φ, with Φ = φ_I (the convex pit of section 3) in each coarse cell I.
- Φ is continuous and zero on every facet. Across a facet it has a concave crease of size
  μ + μ′ (the two adjacent wedges' slopes); Ã has a convex crease of size 2|p_i − p_j|.
- So A is convex for **ε < min over facets 2|p_i − p_j| / (μ + μ′)**, in closed form.
- The result reduces to the input by construction. Recursively, every level reduces to all
  the coarser ones. The pits of different cells are independent: one localized mode per
  refined cell.

Rules (`subdivide.py`, `runs/subdivide-{offset,star}.pdf`; input: the irreducible
24-cell plate, no cut cells):
- **offset**: φ = max(d_e, −h). Cracks run along the angle bisectors (straight skeleton),
  plus the inner offset polygon. Each cell becomes a shrunk copy of itself in a ring of
  trapezoids. Levels: 24 → 152 → 792 → 3992 → 19992 cells; nested polygons.
- **star**: wedges meet at the centroid, giving a fan of triangles. Levels: 24 → 128 → 384
  → 1148 → 3429. Barycentric-like, so the triangles turn into slivers.

**Precision.** ε shrinks geometrically: each level's creases are weaker, by about 1/40 per
level for offset and 1e-3 for star. One flat set of sites, built with solveCells
"diagram", reproduces the hierarchy for levels 1–2 (children sum to their parent to
≤ 5e-11). Level 3 is beyond double precision. Deeper levels are evaluated hierarchically:
each parent's children are the diagram of its pit inside the parent, which is exact by
reducibility.

## 6. Robust restricted solve, necessity examples, fractal rules

**Softened restricted solve** (`rule.py`).
- Children of cell I sit at p_k = p̃_I + ε b_k/2. With sites at p̃_I + ε b_k^ref/2, the
  softened dual subtracts κ/2 Σ V̄_k |b_k − b_k^ref|².
- Each solve is Levenberg–Marquardt on the facet Laplacian, with μ₀ held fixed as the
  gauge. The gauge is needed: H is homogeneous, so shrinking the pit raises H toward 0
  without changing the cells.
- The reference is moved to each solution, with continuation κ = 0.1 → 1e-6, keeping the
  best fit and stopping on divergence.
- Two robustness fixes: a relative floor on the damping metric (an empty cell's constant
  has no curvature), and rejecting steps that empty a cell.
- **Realizable random members of the family:** 21/24 recovered to ~1e-7 (median 59 Newton
  steps). Three hard starts stall at 3–8%.
- **Unrealizable** (glass impact): the best fit has exact impact areas, centroids within
  0.26–0.45 of a fragment size, and wedge areas within 3–4%.

**Necessity** (`examples.py`, `runs/examples.pdf`). A random irreducible 24-cell diagram,
offset rule, 152 children. The same children's targets given to the alternatives:

| method | one power diagram? | stress dim | parent areas | domain in the wrong parent |
|---|---|---|---|---|
| ours (the rule) | yes | **25 = 1 + 24 parents** | 7e-14 | 0 |
| Voronoi | yes | 1 | 49% off | 10% |
| prescribed areas | yes | 1 | exact | **12%** |
| areas + Lloyd | yes | 1 | exact | 33% |
| our global H | fails (damping): the subdivision sits on a 24-dim flat of maximizers, generators within ε of their parent's | | | |
| nested per parent | **no** (no positive stress) | – | exact | 0 |

With designed children (areas perturbed by 25%): one power diagram, parents exact,
central cells exact. The wedges only follow their moments (median area error 25%).

**Fractal rules** (`subdivide.py --rule offset|random|split [--square]`):
- random: log-normal μ_e and a tilted core;
- split: the core cut in two, which branches.

The tilt must keep the core below 0 on the whole boundary. A uniform twist (spiral) is
not in the family. Levels 1–2 are verified as one flat diagram for all rules (≤ 6e-11),
and deeper levels are evaluated hierarchically. Visually, the trapezoid rings thin out
into slivers by level 3–4.

## 7. Fractal mosaics (`fractal.py`)

**Rule.**
- The wedges are a thin grout ring: offset pit, ring width = ring × the depth of the
  centroid, decaying ×0.8 per level.
- The core is split into tiles: the flattened lifted Voronoi diagram of 2–4 seeds along
  the cell's principal axes. The tilt is capped so the interior pieces stay < 0 on the
  boundary.
- Only the tiles are refined; the grout stays as leaves. No slivers.

**Results.**

| start | cells after 4 levels | levels verified as one flat power diagram |
|---|---|---|
| single square | 114 (906 at level 6) | through level 4 (6e-10); level 5 to 1.6e-7 |
| random 24-cell diagram | 4808 | through level 2 (605 cells, 7e-11); level 3 to 3.5e-8 |

Leaving the grout unrefined keeps the flat sites valid for more levels.

**Paper figures** (`benchmarks/figures/plot_subdivision.py`):
- `latex/figures/subdivision.pdf`: input | ours | prescribed areas (11.7% of the domain in
  the wrong parent) | nested (not a power diagram);
- `latex/figures/fractal.pdf`: the mosaic.

## 8. Certificates (`certify.py`)

- **"Is a power diagram"** is proven constructively: sites that reproduce the cells.
- **"Is not"** is proven by Gordan's alternative: a motion y of the interior vertices with
  Aᵀy ≥ 0 and Aᵀy ≠ 0 (no edge shortens, some edge lengthens). It is found by LP and then
  checked directly.
- The stress LP with w ≥ 1 is unreliable when the stress spans many orders of magnitude.
  On a level-1 treemap it reported a false "no".
- **Results:**
  - nested subdivision: not a power diagram (230 of 409 edges lengthened, margin 0.07);
  - nested treemap: not a power diagram (451 of 540, margin 0.03);
  - the coarse diagram, ours and prescribed areas: no certificate (r_max = 0).

## 9. General subdivision of any power diagram (`trace.py`)

**Statement.** A = Ã + ε Φ is one power diagram that reduces to Ã when:
- Φ is continuous, and convex and piecewise linear in each coarse cell (it may bend
  concavely across facets);
- ε < min over facets of 2|p_I − p_J| / (concave bend of Φ across the facet).

Every reducible refinement has this form.

**Design.** Choose Φ's **trace** on the facets: convex and piecewise linear along each
facet, zero at the coarse vertices. Its kinks are where new cracks cross the facet, and
they continue into both cells. Each cell's φ_I is then the lower convex envelope of its
boundary trace, plus optional interior pieces. Special cases: pits (zero trace) and
overlays (the trace of one global diagram; the cross).

**Checks.** Random 24-cell diagram, 2 crossings per facet, 318 children:
- one flat diagram reproduces the per-cell construction to 4e-13;
- children sum to their parents to 2e-14;
- no T-junctions, and no certificate of non-power.

**But:**
- Boundary-only traces fill each cell with triangle fans.
- Our global H fails to recover the result from its own targets. Prescribed areas put 6%
  of the domain in the wrong parent.
- Overlays with a grid background are recovered *exactly* by H (159 iterations), as on
  the cross. With a random background H fails.
- Hypothesis, not yet tested: random backgrounds clip some children to extreme slivers
  (smallest child 1e-8 of the mean area, against 2e-4 for the grid).

## 10. When does our global H recover a subdivision from its targets? (`diagnose_overlay.py`)

**Overlays with 21 backgrounds** (grid, 10 uniform random, 10 blue noise, m = 60) on the
24-cell diagram: H recovers every one exactly from the children's areas and centroids
(23–613 iterations, 0 pixels in the wrong child), even with children of 1e-7 of the mean
area.

**Extreme slivers.** Perturbing the one failing background: H fails only when some child
is below about 1e-6 of the mean area (1.1e-8, 3.6e-8, 8.9e-7), and succeeds at 1.8e-6 and
above. So extreme slivers can break H, but not reliably: one case at 1e-7 converged.

**The main factor is the dimension of the null-space.** The stress-space dimension is 1 +
the number of extra null modes of H:

| subdivision | stress dim | H from targets |
|---|---|---|
| overlay, random background | 2 | recovers it |
| overlay, grid background | 17 | recovers it |
| pit subdivision | 25 | fails |
| trace subdivision, boundary-only hulls (2 crossings per facet, no slivers) | 175 | fails |

The boundary-only hulls are extremely degenerate: fans of triangles between boundary
points, with many 4-valent crossings. Their maximizers form a ~174-dimensional flat.

**Working hypothesis.** H can find a reducible subdivision from targets alone when the
subdivision has few extra null modes and no extreme slivers. Highly degenerate designs
must be constructed directly. Not yet tested: whether generic interior structure, with
cracks meeting at trivalent interior vertices, lowers the dimension enough.

## 11. Designs with control, and when H recovers them (`designs.py`)

**Density overlay.** The background is a centroidal power diagram with areas ∝ 1/ρ (two
hot spots), and it is overlaid on the 24-cell diagram. With 243 or 420 children:
- stress dim 2;
- H recovers it exactly from the children's targets in 47 and 280 iterations, even with
  a child at 1.8e-7 of the mean area.

**Tiles.** The design: crossing points, then one dipping piece per boundary segment and
interior tiles. (The lower convex envelope is the largest convex function with the given
trace, so interior pieces can never win against it: only fans.)
- It is a valid single power diagram that reduces exactly to the coarse one.
- Its stress dim is 2, yet **H fails**.

**Why.** Sibling generators nearly coincide: about 1e-5 of the closest coarse pair, while
in the overlay siblings sit at 1.6× that pair. A bound explains it: in any representation
of A = Ã + εΦ, the sibling separation is at most about (coarse spacing) × (sibling
gradient differences) / (concave bend of Φ across facets).
- Overlays have no concave bend (Φ = B is globally convex), so their separation is
  unbounded.
- Pit, trace and tile designs must bend across facets, so their siblings are squeezed
  together, and H's pair safeguards fail.
- Steeper tiles make it worse: they break the trace check without separating the
  boundary pieces.

**Conclusion (working).** To prescribe the children by sizes and positions and solve with
H, the design must be overlay-like, i.e. cross-like. Its distribution is controlled
through the background diagram, which is itself any power diagram with prescribed areas
and centroids. Designs with concave bends (cracks stopping at corners, per-cell tiles)
must be constructed directly.

## Open: prescribing the areas and centroids of the pockets

The construction works for any sub-diagram satisfying condition 1. Getting one from target
areas and centroids is the weak point. With sites at the targets, H/H_α on C̃_I is poor:
- one large remainder cell plus tiny pockets;
- the practical α is about 0.4;
- the centroid error is about 0.4 of a cell size.

H fails, and larger α also fail. This is the same sites-at-targets weakness as in the
texture experiment. Options:
- (i) choose better sites, e.g. from the construction above;
- (ii) solve directly in the global joint dual with only the pockets' multipliers free,
  which needs frozen unknowns in `JointDual`;
- (iii) parametrize the pockets by the chain and solve only for it.

## Files

`refine.py` (all checks above; writes `runs/refine.pdf`). It uses the new
`solveCells` method "diagram" (cells of given generators and shifted weights).
