# Crack fits and combinatorial coarsening (2026-11-28)

Plan: /Users/fernando/.claude/plans/peaceful-seeking-meteor.md. Images not downloaded yet.

## Detector (coarsen.py)
Stretch factors kappa_f, one per interior facet, closed around every interior vertex:
sum_k kappa (p_(c_k+1) - p_(c_k)) = 0. Kernel = homothety + extra modes. The classes are the
kernel rows that coincide. A coarsening is an LP on the class-averaged rows: kappa = -1 on the
chosen classes, kappa >= -1 elsewhere. Thresholds:
- tau_len: snap vertices closer than tau_len sqrt(mean area);
- tau_ang: drop per-vertex singular values below it (flat dual triangles = T-junctions);
- rtol: the kernel cutoff, relative to the largest singular value.

A T-junction with a straight-through crack has collinear generators, i.e. a flat dual
triangle. That gives one closure equation instead of two, so T-junctions also free up modes.

## Synthetic overlays (synth.py)
Coarse Voronoi A (40 cells) overlaid with Voronoi B (8 cells), t = 0.7: 75 fine cells, with 64
3-valent and 28 4-valent interior vertices.
- **Exact diagram:** the kernel has dimension 2. The classes are exactly A's facets (124) and
  B's facets (42). Flattening B's class gives A (ARI = 1); flattening A's class gives B. In a
  12 × 5 case, a crack of B that crosses the domain on its own forms a separate class, so A is
  the union of two classes. In general the coarse levels form a lattice of classes, and
  combinatorics alone can't tell A from B.
- **H fit to the exact targets:** the cells are identical, and each 4-valent vertex splits into
  two 3-valent vertices with facets under 1e-6 cell sizes. The extra singular value is 1e-8.
  With tau_len = 0.03 and rtol = 1e-4, A is recovered exactly (ARI = 1).
- **Noisy targets (0.1 % of a cell size and above):** H fails (max iterations).
- **H_alpha:**
  - At 0.99 times the practical alpha, it moves the centroids by 0.2 cell sizes, even on the
    exact targets.
  - Continuation to 3× or 10× gets down to 0.08, then the line search fails.
  - Proximal iterations (q = previous generators) stall after 3–5 steps.
  - Its 4-valent vertices split into facets of median 0.22 cell sizes, against 0.1 at the
    10th percentile of all facets, so no tau_len separates them.
  - ARI is about 0 at every threshold.

**Reading.** Near a reducible diagram, the moment map loses rank, which is where the extra
modes come from. Nearby targets are therefore generally not realizable: H fails, and H_alpha
moves away from the degenerate configuration. Reducible diagrams also have generators far from
the centroids (siblings cluster), which the softening resists, the sites-at-targets weakness.
So the near-reducible structure of a fit from noisy targets is lost. The detector works on
accurate diagrams only.
