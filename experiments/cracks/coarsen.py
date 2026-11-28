"""Coarsenings of a 2D power diagram from its combinatorics (App. nullspace and reducible).

The null-space modes beyond the homotheties are the stretch factors kappa_f, one per
interior facet f = (i, j), with delta a_j - delta a_i = kappa_f (a_j - a_i). Around every
interior vertex v, with the cells c_0, c_1, ... in angular order, they close:

    sum_k kappa_(c_k, c_k+1) (p_(c_k+1) - p_(c_k)) = 0        (2 equations per vertex),

so a dual triangle forces its three factors to be equal, while a dual polygon (a vertex
shared by four or more cells) or a flat dual triangle (collinear generators: a T-junction
with a straight-through crack) leaves some freedom. The kernel of this system is spanned by
kappa = 1 (the homothety) and one vector per extra mode. Moving along a mode with factors
1 + kappa_f flattens the facets where kappa_f = -1 and merges the cells on both sides, which
gives a coarser power diagram (the converse in App. reducible).

For a fitted diagram, which is only nearly reducible, two thresholds decide:
  tau_len  vertices closer than tau_len sqrt(mean cell area) are one vertex (the short
           facets between them vanish), which turns near-dual polygons into dual polygons;
  tau_ang  at each vertex, singular values of the unit-normalized closure block below
           tau_ang are dropped, which turns near-flat dual triangles into flat ones.
"""

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import cKDTree


class _UnionFind:
    def __init__(self, n):
        self.parent = np.arange(n)

    def find(self, i):
        root = i
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[i] != root:
            self.parent[i], i = root, self.parent[i]
        return root

    def union(self, i, j):
        ri, rj = self.find(i), self.find(j)
        if ri != rj:
            self.parent[max(ri, rj)] = min(ri, rj)

    def labels(self):
        roots = np.array([self.find(i) for i in range(len(self.parent))])
        return np.unique(roots, return_inverse=True)[1]


def polygon_centroid(loop):
    x, y = loop[:, 0], loop[:, 1]
    cross = x * np.roll(y, -1) - np.roll(x, -1) * y
    area = 0.5 * np.sum(cross)
    cx = np.sum((x + np.roll(x, -1)) * cross) / (6.0 * area)
    cy = np.sum((y + np.roll(y, -1)) * cross) / (6.0 * area)
    return np.array([cx, cy]), area


class Combinatorics:
    """The snapped facet structure of a 2D power diagram in a box.

    generators (n, 2), polys a list of (cell, loop) as written by solveCells, box
    (xmin, ymin, xmax, ymax). Attributes: vertices (snapped positions), facets (k, 2) cell
    pairs i < j, facet_ends (k, 2) snapped vertex ids, interior (ids of the interior
    vertices), cycles (per interior vertex, the cells in angular order)."""

    def __init__(self, generators, polys, box, tau_len=0.0):
        self.p = np.asarray(generators, float)
        n = len(self.p)
        self.box = np.asarray(box, float)
        loops = [None] * n
        for cell, loop in polys:
            loops[cell] = np.asarray(loop, float)
        self.loops = loops
        cent = np.zeros((n, 2))
        area = np.zeros(n)
        for i, loop in enumerate(loops):
            cent[i], area[i] = polygon_centroid(loop)
        self.centroids, self.areas = cent, area
        scale = np.sqrt(np.mean(area))
        self.scale = scale

        # snap the polygon vertices
        owner, pts = [], []
        for i, loop in enumerate(loops):
            for v in loop:
                owner.append(i)
                pts.append(v)
        pts = np.array(pts)
        uf = _UnionFind(len(pts))
        radius = max(tau_len * scale, 1e-9 * scale)
        for a, b in cKDTree(pts).query_pairs(radius):
            uf.union(a, b)
        vid = uf.labels()
        nv = vid.max() + 1
        self.vertices = np.zeros((nv, 2))
        np.add.at(self.vertices, vid, pts)
        self.vertices /= np.bincount(vid, minlength=nv)[:, None]
        eps = 1e-9 * scale
        lo, hi = self.box[:2], self.box[2:]
        on_side = np.zeros((len(pts), 4), bool)
        on_side[:, 0] = np.abs(pts[:, 0] - lo[0]) < eps
        on_side[:, 1] = np.abs(pts[:, 0] - hi[0]) < eps
        on_side[:, 2] = np.abs(pts[:, 1] - lo[1]) < eps
        on_side[:, 3] = np.abs(pts[:, 1] - hi[1]) < eps
        vside = np.zeros((nv, 4), bool)
        np.logical_or.at(vside, vid, on_side)
        self.boundary = vside.any(axis=1)

        # facets: polygon edges between two snapped vertices, not on a box side
        start = np.cumsum([0] + [len(l) for l in loops])
        edge_cells = {}
        for i, loop in enumerate(loops):
            m = len(loop)
            ids = vid[start[i]:start[i] + m]
            for k in range(m):
                a, b = ids[k], ids[(k + 1) % m]
                if a == b or (vside[a] & vside[b]).any():
                    continue
                edge_cells.setdefault((min(a, b), max(a, b)), set()).add(i)
        facets, ends = {}, {}
        self.unmatched = 0
        for key, cells in edge_cells.items():
            if len(cells) != 2:
                self.unmatched += 1
                continue
            i, j = sorted(cells)
            facets[(i, j)] = key
        self.facets = np.array(sorted(facets), int).reshape(-1, 2)
        self.facet_ends = np.array([facets[tuple(f)] for f in self.facets], int).reshape(-1, 2)
        self.facet_index = {tuple(f): k for k, f in enumerate(self.facets)}

        # cells around each interior vertex, in angular order
        incident = [set() for _ in range(nv)]
        for k, (a, b) in enumerate(self.facet_ends):
            for c in self.facets[k]:
                incident[a].add(c)
                incident[b].add(c)
        self.interior, self.cycles = [], []
        self.broken = 0
        for v in range(nv):
            if self.boundary[v] or len(incident[v]) < 3:
                continue
            cells = np.array(sorted(incident[v]))
            d = cent[cells] - self.vertices[v]
            cells = cells[np.argsort(np.arctan2(d[:, 1], d[:, 0]))]
            ring = list(zip(cells, np.roll(cells, -1)))
            if not all((min(a, b), max(a, b)) in self.facet_index for a, b in ring):
                self.broken += 1
                continue
            self.interior.append(v)
            self.cycles.append(cells)

    def valence(self):
        return np.array([len(c) for c in self.cycles], int)

    def closure_system(self, tau_ang=0.0):
        """Rows of the closure equations (one block per interior vertex, after dropping the
        directions with singular values below tau_ang), and the rank of each block."""
        rows, ranks = [], []
        nf = len(self.facets)
        for cells in self.cycles:
            m = len(cells)
            cols = np.zeros(m, int)
            vec = np.zeros((2, m))
            for k in range(m):
                a, b = cells[k], cells[(k + 1) % m]
                cols[k] = self.facet_index[(min(a, b), max(a, b))]
                vec[:, k] = self.p[b] - self.p[a]
            unit = vec / np.linalg.norm(vec, axis=0)
            u, s, _ = np.linalg.svd(unit, full_matrices=False)
            keep = s > tau_ang
            ranks.append(int(keep.sum()))
            for r in np.nonzero(keep)[0]:
                row = np.zeros(nf)
                np.add.at(row, cols, u[:, r] @ vec)
                rows.append(row / np.linalg.norm(row))
        return np.array(rows).reshape(-1, nf), np.array(ranks, int)


def kernel(A, nf, rtol=1e-9):
    """Orthonormal basis (nf, k) of the null space of A."""
    if len(A) == 0:
        return np.eye(nf)
    _, s, vt = np.linalg.svd(A, full_matrices=True)
    rank = int(np.sum(s > rtol * max(s[0], 1.0)))
    return vt[rank:].T


def classes(N, tol=1e-4):
    """Facets whose rows of the kernel basis coincide, to tol times the largest row (they
    share one stretch factor in every mode): the classes of the dual graph."""
    size = np.linalg.norm(N, axis=1).max()
    uf = _UnionFind(len(N))
    for a, b in cKDTree(N).query_pairs(tol * size):
        uf.union(a, b)
    return uf.labels()


def vanishing_set(N, cls, forced, tol=1e-6):
    """A mode kappa = N y with kappa = -1 on the classes 'forced' and kappa >= -1 on the
    others, keeping as many of them as possible (maximizes the sum over classes of
    min(1 + kappa_c, 1)). The kernel rows are averaged per class, so that an approximate
    kernel still gives one factor per class. Returns the boolean mask of the facets that
    flatten, or None if no such mode exists."""
    nc = cls.max() + 1
    k = N.shape[1]
    R = np.zeros((nc, k))
    np.add.at(R, cls, N)
    R /= np.bincount(cls, minlength=nc)[:, None]
    forced = np.isin(np.arange(nc), list(forced))
    free = np.nonzero(~forced)[0]
    nfree = len(free)
    # variables: y (k), s (nfree, in [0, 1]); maximize sum s
    c = np.concatenate([np.zeros(k), -np.ones(nfree)])
    A_ub = np.hstack([-R[free], np.eye(nfree)])  # s_c - (1 + R_c y) <= 0
    b_ub = np.ones(nfree)
    A_eq = np.hstack([R[forced], np.zeros((forced.sum(), nfree))])
    b_eq = -np.ones(forced.sum())
    bounds = [(None, None)] * k + [(0.0, 1.0)] * nfree
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
                  method="highs")
    if res.status != 0:
        return None
    kappa = R @ res.x[:k]
    return (kappa < -1.0 + tol)[cls]


def merge(n, facets, mask):
    uf = _UnionFind(n)
    for i, j in facets[mask]:
        uf.union(i, j)
    return uf.labels()


def coarsenings(comb, tau_ang=0.0, rtol=1e-9):
    """The elementary coarsenings: for each class of facets (except the homothety-only
    case), the coarsest diagram that flattens it. Returns the kernel basis, the class of
    each facet, and a list of (class, vanishing mask, cell labels), one per distinct
    partition."""
    A, _ = comb.closure_system(tau_ang)
    nf = len(comb.facets)
    N = kernel(A, nf, rtol)
    cls = classes(N)
    out, seen = [], set()
    if N.shape[1] <= 1:
        return N, cls, out
    for c in range(cls.max() + 1):
        mask = vanishing_set(N, cls, [c])
        if mask is None or mask.all():
            continue
        lab = merge(len(comb.p), comb.facets, mask)
        key = tuple(lab)
        if key in seen:
            continue
        seen.add(key)
        out.append((c, mask, lab))
    return N, cls, out


def partition_agreement(lab, ref, weights=None):
    """Adjusted Rand index between two cell partitions (optionally area-weighted)."""
    lab, ref = np.asarray(lab), np.asarray(ref)
    w = np.ones(len(lab)) if weights is None else np.asarray(weights, float)
    a = np.unique(lab, return_inverse=True)[1]
    b = np.unique(ref, return_inverse=True)[1]
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), w)
    comb2 = lambda x: 0.5 * x * (x - 1) if weights is None else 0.5 * x * x
    total = comb2(w.sum())
    sum_ij = comb2(table).sum()
    sum_a, sum_b = comb2(table.sum(1)).sum(), comb2(table.sum(0)).sum()
    expected = sum_a * sum_b / total
    top = 0.5 * (sum_a + sum_b)
    return (sum_ij - expected) / (top - expected) if top != expected else 1.0


def coarsening_of(comb, N, cls, chosen):
    """The coarsest diagram that flattens every facet of the classes 'chosen' (None if no
    mode does): cell labels and the vanishing mask."""
    mask = vanishing_set(N, cls, chosen)
    if mask is None:
        return None, None
    return merge(len(comb.p), comb.facets, mask), mask
