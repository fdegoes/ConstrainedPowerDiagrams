"""Reducible power diagrams: the gallery of latex/appendix-reducible.tex (drawn by
latex/figures/nullspace_reducible.py) and the recovery tests of run_reducible.py.

A power diagram is reducible when its cells can be grouped into the cells of a
coarser power diagram. The cases are built in three ways:
  * symmetry: generators symmetric under the eight reflections of the square,
    whose mirror lines are unions of facets (sym8, as in the paper);
  * overlay: for power diagrams P and Q with affine functions a_i and b_j,
    max_i a_i + max_j b_j = max_ij (a_i + b_j), so the cells A_i n B_j form the
    power diagram of the sites y_i + z_j with weights 2 y_i . z_j + w_i + u_j,
    which reduces to both P and Q (overlay-line, overlay-fan, overlay-two,
    overlay-stripes). Its vertices where a facet of P crosses one of Q are
    shared by four cells;
  * cut cells: generators in general position with cells whose removal
    disconnects the dual graph (cut-1, cut-chain, cut-4branch). Contracting the
    branch of a cut cell onto it (its arm mode, appendix-arms.tex) merges the
    branch with the cut cell, so the coarser diagram drops the branch sites.
Every case checks that its coarser power diagram is the union of its cells, and
predicts the dimension of the Hessian null-space of H from its dual graph
(appendix-nullspace.tex): (m - 1 - r) + (d + 2), with m the classes (dual edges
linked through dual triangles) and r the rank of the closure conditions
sum_e kappa_e (y_j - y_i) = 0 around the vertices shared by more than three
cells.

Power cells: cell_i = {x : |x - y_i|^2 - w_i <= |x - y_j|^2 - w_j for all j}.
"""

import math

import numpy as np

EPS = 1e-12
VTOL = 1e-7                 # vertices closer than this are one vertex
MARGIN = 0.02               # generators keep this distance from the mirror lines
UNIT = (0.0, 0.0, 1.0, 1.0)
CUT_BOX = (0.0, 0.0, 2.5, 1.0)             # the rectangle of the cut-cell examples
MIN_AREA = 0.05             # overlay seeds are rejected if a cell is smaller than this times the mean
MIN_FACET = 0.03            # seeds are rejected if a facet is shorter than this times the mean cell size


# --------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------

def clip(poly, a, b):
    """The part of the polygon with a . x <= b (Sutherland-Hodgman)."""
    out = []
    for k in range(len(poly)):
        P, Q = np.asarray(poly[k]), np.asarray(poly[(k + 1) % len(poly)])
        fp, fq = a @ P - b, a @ Q - b
        if fp <= EPS:
            out.append(tuple(P))
        if (fp < -EPS and fq > EPS) or (fp > EPS and fq < -EPS):
            out.append(tuple(P + fp / (fp - fq) * (Q - P)))
    return out


def box_polygon(box):
    x0, y0, x1, y1 = box
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def clip_power(poly, Y, w, i):
    """The part of the polygon in the power cell of site i."""
    for j in np.argsort(np.linalg.norm(Y - Y[i], axis=1)):
        if j == i or not poly:
            continue
        poly = clip(poly, 2.0 * (Y[j] - Y[i]), Y[j] @ Y[j] - Y[i] @ Y[i] - w[j] + w[i])
    return poly


def cell(Y, i, w=None, box=UNIT):
    """The power cell of site i (weights w, zero by default) clipped to the box."""
    w = np.zeros(len(Y)) if w is None else w
    return np.array(clip_power(box_polygon(box), Y, w, i))


def voronoi(Y, w=None, box=UNIT):
    return [cell(Y, i, w, box) for i in range(len(Y))]


def area(P):
    if len(P) < 3:
        return 0.0
    x, y = np.asarray(P).T
    return 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))


def centroid(P):
    x, y = np.asarray(P).T
    c = x * np.roll(y, -1) - np.roll(x, -1) * y
    return np.array([((x + np.roll(x, -1)) * c).sum(), ((y + np.roll(y, -1)) * c).sum()]) / (3.0 * c.sum())


def inside(P, y):
    """Whether y lies in the counter-clockwise convex polygon P."""
    Q = np.roll(P, -1, axis=0)
    return bool(np.all((Q[:, 0] - P[:, 0]) * (y[1] - P[:, 1]) - (Q[:, 1] - P[:, 1]) * (y[0] - P[:, 0]) >= -EPS))


def vertices(cells):
    """The distinct vertices of the cells, and the set of cells of each."""
    pts, owners = [], []
    for i, P in enumerate(cells):
        for p in P:
            for k, q in enumerate(pts):
                if abs(q[0] - p[0]) + abs(q[1] - p[1]) < VTOL:
                    owners[k].add(i)
                    break
            else:
                pts.append(p)
                owners.append({i})
    return np.array(pts), owners


def dual_edges(owners):
    """The pairs of cells that share a facet (two vertices)."""
    shared = {}
    for k, o in enumerate(owners):
        for i in o:
            for j in o:
                if i < j:
                    shared.setdefault((i, j), set()).add(k)
    return [e for e, ks in shared.items() if len(ks) >= 2]


def facet(e, pts, owners):
    """The two endpoints of the facet of the dual edge e."""
    i, j = e
    return [pts[k] for k, o in enumerate(owners) if i in o and j in o][:2]


def interior(p, box):
    x0, y0, x1, y1 = box
    return min(p[0] - x0, p[1] - y0, x1 - p[0], y1 - p[1]) > VTOL


def degenerate(pts, owners, cells, box):
    """(vertex, its cells in cyclic order) for the interior vertices shared by k > 3 cells."""
    out = []
    for p, o in zip(pts, owners):
        if len(o) > 3 and interior(p, box):
            idx = sorted(o, key=lambda i: math.atan2(*(centroid(cells[i]) - p)[::-1]))
            out.append((p, idx))
    return out


def lloyd_box(n, box, rng, iters=300):
    """A centroidal Voronoi diagram of n sites in the box."""
    x0, y0, x1, y1 = box
    Y = np.column_stack([x0 + (x1 - x0) * rng.random(n), y0 + (y1 - y0) * rng.random(n)])
    for _ in range(iters):
        Y = np.array([centroid(P) for P in voronoi(Y, None, box)])
    return Y


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------

class Reducible:
    """A reducible power diagram: sites Y, weights w and cells in the box; part,
    the group of each cell drawn with one tint (bold facets between groups);
    cut, the cut cells; and the coarser power diagram (Yc, wc), whose cell
    coarse[i] contains cell i."""

    def __init__(self, name, box, Y, w, cells, part, coarse, Yc, wc, cut=()):
        self.name, self.box, self.Y, self.w, self.cells = name, box, np.asarray(Y), np.asarray(w), cells
        self.part, self.coarse, self.Yc, self.wc, self.cut = list(part), list(coarse), np.asarray(Yc), wc, list(cut)
        assert all(len(P) >= 3 for P in cells), "%s: empty cell" % name
        self.volumes = np.array([area(P) for P in cells])
        self.centroids = np.array([centroid(P) for P in cells])
        self.pts, self.owners = vertices(cells)
        self.edges = dual_edges(self.owners)
        self.cycles = degenerate(self.pts, self.owners, cells, box)
        # a short facet is a vertex nearly shared by four cells, which leaves near-zero modes
        self.min_facet = min(np.linalg.norm(np.subtract(*facet(e, self.pts, self.owners))) for e in self.edges)
        self._check_coarse()
        self.classes, self.rank = self._classes()
        # zero modes of the Hessian of H beyond the d + 2 homotheties
        self.extra = len(set(self.classes.values())) - 1 - self.rank

    @property
    def n(self):
        return len(self.Y)

    @property
    def m(self):
        return len(self.Yc)

    def _check_coarse(self):
        cc = voronoi(self.Yc, self.wc, self.box)
        for I, P in enumerate(cc):
            mine = [k for k, c in enumerate(self.coarse) if c == I]
            V = self.volumes[mine].sum()
            assert abs(area(P) - V) < 1e-9, "%s: coarse cell %d is not the union of its cells" % (self.name, I)
            c = (self.volumes[mine, None] * self.centroids[mine]).sum(0) / V
            assert np.linalg.norm(centroid(P) - c) < 1e-9, "%s: coarse cell %d has another centroid" % (self.name, I)

    def _classes(self):
        """The class of each dual edge, and the rank r of the closure conditions."""
        eid = {e: k for k, e in enumerate(self.edges)}
        parent = list(range(len(self.edges)))

        def find(k):
            while parent[k] != k:
                parent[k] = parent[parent[k]]
                k = parent[k]
            return k

        for p, o in zip(self.pts, self.owners):
            if len(o) == 3 and interior(p, self.box):
                i, j, k = sorted(o)
                a, b, c = eid[(i, j)], eid[(i, k)], eid[(j, k)]
                parent[find(b)] = find(a)
                parent[find(c)] = find(a)
        roots = sorted({find(k) for k in range(len(self.edges))})
        cls = {e: roots.index(find(k)) for e, k in eid.items()}
        if not self.cycles:
            return cls, 0
        M = np.zeros((2 * len(self.cycles), len(roots)))
        for t, (_, idx) in enumerate(self.cycles):
            for a in range(len(idx)):
                i, j = idx[a], idx[(a + 1) % len(idx)]
                M[2 * t:2 * t + 2, cls[(min(i, j), max(i, j))]] += self.Y[j] - self.Y[i]
        return cls, int(np.linalg.matrix_rank(M, tol=1e-9 * max(1.0, np.abs(M).max())))

    def well_shaped(self):
        return self.min_facet >= MIN_FACET * math.sqrt(self.volumes.mean())

    def general_position(self):
        return not any(len(o) > 3 for p, o in zip(self.pts, self.owners) if interior(p, self.box))

    def summary(self):
        m = len(set(self.classes.values()))
        return ("%-16s n = %3d, coarse m = %2d, %3d dual edges, %3d classes, %2d vertices shared by > 3 cells, "
                "rank %2d: %d extra null-space modes (dim %d)" % (
                    self.name, self.n, self.m, len(self.edges), m, len(self.cycles), self.rank, self.extra,
                    self.extra + 4))


# symmetry ------------------------------------------------------------------

def images(p):
    """The eight images of p under the reflections of the square about its centre."""
    u, v = p[0] - 0.5, p[1] - 0.5
    return [(0.5 + a, 0.5 + b) for a, b in ((u, v), (v, u), (-v, u), (-u, v), (-u, -v), (-v, -u), (v, -u), (u, -v))]


def fold(p):
    """The image of p in the fundamental triangle 0 <= v <= u (sector 0), kept off the mirror lines."""
    u, v = abs(p[0] - 0.5), abs(p[1] - 0.5)
    u, v = max(u, v), min(u, v)
    v = min(max(v, MARGIN), u - MARGIN)
    return (0.5 + u, 0.5 + v)


def symmetric_cvt(per_sector, seed, iters=300):
    """Lloyd iterations on the orbits of per_sector points of sector 0."""
    rng = np.random.default_rng(seed)
    F = []
    while len(F) < per_sector:
        u, v = 0.5 * rng.random(2)
        if v < u:
            F.append(fold((0.5 + u, 0.5 + v)))
    for _ in range(iters):
        Y = np.array([q for p in F for q in images(p)])
        F = [fold(centroid(cell(Y, 8 * k))) for k in range(len(F))]
    return np.array([q for p in F for q in images(p)])


def sector_of(P):
    c = centroid(P) - 0.5
    return int(math.floor(math.atan2(c[1], c[0]) / (math.pi / 4))) % 8


def sym8(per_sector=12, seed=3):
    """The centroidal Voronoi diagram symmetric under the reflections of the square, and its
    eight sectors, the Voronoi diagram of their centroids."""
    Y = symmetric_cvt(per_sector, seed)
    cells = voronoi(Y)
    assert all(np.linalg.norm(centroid(P) - y) < 1e-3 for P, y in zip(cells, Y)), "Lloyd has not converged"
    sec = [sector_of(P) for P in cells]
    C = np.array([centroid(np.array([(0.5, 0.5), images((1.0, 0.5))[k], images((1.0, 1.0))[k]])) for k in range(8)])
    return Reducible("sym8", UNIT, Y, np.zeros(len(Y)), cells, sec, sec, C, np.zeros(8))


# overlay -------------------------------------------------------------------

def overlay(name, P, Q, box=UNIT):
    """The common refinement of the power diagrams P = (Y, w) and Q = (Z, u): the power
    diagram of the sites y_i + z_j with weights 2 y_i . z_j + w_i + u_j, without its empty
    cells, which reduces to Q. None if a cell is a sliver (area below MIN_AREA times the mean) or
    a facet is short (below MIN_FACET times the mean cell size)."""
    (Y, w), (Z, u) = P, Q
    A = voronoi(Y, w, box)
    S, W, cells, coarse = [], [], [], []
    for i in range(len(Y)):
        for j in range(len(Z)):
            poly = clip_power([tuple(p) for p in A[i]], Z, u, j)
            if len(poly) >= 3 and area(poly) > 1e-12:
                S.append(Y[i] + Z[j])
                W.append(2.0 * Y[i] @ Z[j] + w[i] + u[j])
                cells.append(np.array(poly))
                coarse.append(j)
    S, W = np.array(S), np.array(W)
    V = np.array([area(c) for c in cells])
    if V.min() < MIN_AREA * V.mean():
        return None
    # the sum of the affine functions is the power diagram of the summed sites
    for k, c in enumerate(cell(S, i, W, box) for i in range(len(S))):
        assert abs(area(c) - V[k]) < 1e-10, "%s: the overlay is not a power diagram" % name
    r = Reducible(name, box, S, W, cells, coarse, coarse, Z, u)
    return r if r.well_shaped() else None


def _first(build, seed, tries=500):
    """The first case built from the seeds seed, seed + 1, ... without slivers or short facets."""
    for s in range(seed, seed + tries):
        r = build(np.random.default_rng(s))
        if r is not None:
            return r
    raise RuntimeError("no seed without slivers or short facets")


def overlay_line(n=50, seed=1):
    """A centroidal Voronoi diagram of n sites cut in two by an oblique line."""
    Y = lloyd_box(n, UNIT, np.random.default_rng(seed))

    def build(rng):
        t = rng.uniform(0.15, 0.35) * math.pi
        nrm = np.array([math.cos(t), math.sin(t)])
        c = 0.5 + rng.uniform(-0.1, 0.1, 2)
        return overlay("overlay-line", (Y, np.zeros(n)), (np.array([c - 0.25 * nrm, c + 0.25 * nrm]), np.zeros(2)))

    return _first(build, seed)


def overlay_fan(n=50, k=5, seed=2):
    """A centroidal Voronoi diagram of n sites cut by a fan of k rays at irregular angles, from
    an off-centre apex: the Voronoi diagram of k sites at the same distance from the apex,
    whose angular gaps are below pi."""
    Y = lloyd_box(n, UNIT, np.random.default_rng(seed))

    def build(rng):
        while True:
            phi = np.sort(rng.uniform(0, 2 * math.pi, k))
            gaps = np.diff(np.append(phi, phi[0] + 2 * math.pi))
            if gaps.min() > 0.5 and gaps.max() < 0.8 * math.pi:
                break
        apex = rng.uniform(0.4, 0.6, 2)
        Z = apex + 0.3 * np.column_stack([np.cos(phi), np.sin(phi)])
        return overlay("overlay-fan", (Y, np.zeros(n)), (Z, np.zeros(k)))

    return _first(build, seed)


def overlay_two(n=30, k=4, seed=3):
    """A centroidal Voronoi diagram of n sites refining a random Voronoi diagram of k sites."""
    Y = lloyd_box(n, UNIT, np.random.default_rng(seed))

    def build(rng):
        Z = rng.uniform(0.1, 0.9, (k, 2))
        if np.min([np.linalg.norm(a - b) for i, a in enumerate(Z) for b in Z[i + 1:]]) < 0.25:
            return None
        return overlay("overlay-two", (Y, np.zeros(n)), (Z, np.zeros(k)))

    return _first(build, seed)


def stripes(angle, breaks):
    """Parallel stripes of normal (cos angle, sin angle) between the values breaks of the
    normal coordinate: collinear sites at the stripe midpoints, with weights that put their
    bisectors at the breaks."""
    nrm = np.array([math.cos(angle), math.sin(angle)])
    s = 0.5 * (np.asarray(breaks[:-1]) + np.asarray(breaks[1:]))
    w = np.zeros(len(s))
    for k in range(len(s) - 1):
        # |t - s_k|^2 - w_k = |t - s_k+1|^2 - w_k+1 at t = breaks[k + 1]
        t = breaks[k + 1]
        w[k + 1] = w[k] + (t - s[k + 1]) ** 2 - (t - s[k]) ** 2
    return np.outer(s, nrm), w


def overlay_stripes(seed=4):
    """Two families of parallel stripes of irregular widths at oblique angles: parallelograms,
    which reduce to either family."""

    def family(rng, angle, k):
        nrm = np.array([math.cos(angle), math.sin(angle)])
        t = [c @ nrm for c in np.array(box_polygon(UNIT))]
        while True:
            b = np.sort(rng.uniform(min(t), max(t), k - 1))
            if np.diff(np.concatenate([[min(t)], b, [max(t)]])).min() > 0.6 * (max(t) - min(t)) / k:
                break
        return stripes(angle, np.concatenate([[min(t) - 1.0], b, [max(t) + 1.0]]))

    def build(rng):
        return overlay("overlay-stripes", family(rng, math.radians(20), 6), family(rng, math.radians(115), 5))

    return _first(build, seed)


# cut cells -----------------------------------------------------------------

def cut_cells(name, box, parts, cuts, n_part, w_cut, seed, merge, iters=300):
    """Centroidal Voronoi diagrams of n_part sites in the boxes parts, separated by cut sites
    (cuts, weights w_cut), in general position. The coarser diagram merges the branches merge
    (indices of parts) with their cut cell (the index of the cut site in cuts) by dropping their
    sites."""
    rng = np.random.default_rng(seed)
    Ys, side = [], []
    for k, b in enumerate(parts):
        Ys.append(lloyd_box(n_part, b, rng, iters))
        side += [k] * n_part
    Y = np.vstack(Ys + [np.asarray(cuts)])
    cut = list(range(len(side), len(Y)))
    side += [-1 - k for k in range(len(cuts))]
    w = np.where(np.array(side) < 0, w_cut, 0.0)
    cells = voronoi(Y, w, box)
    assert all(len(P) >= 3 for P in cells), "%s: empty cell" % name
    assert all(inside(P, y) for P, y in zip(cells, Y)), "%s: a generator lies outside its cell" % name
    _, owners = vertices(cells)
    assert not any(side[i] != side[j] and side[i] >= 0 and side[j] >= 0 for i, j in dual_edges(owners)), \
        "%s: two parts are neighbors" % name
    keep = [i for i in range(len(Y)) if side[i] not in [p for p, _ in merge]]
    into = {p: cut[c] for p, c in merge}
    coarse = [keep.index(into.get(side[i], i)) for i in range(len(Y))]
    r = Reducible(name, box, Y, w, cells, side, coarse, Y[keep], w[keep], cut)
    assert r.general_position(), "%s: not in general position" % name
    assert r.well_shaped(), "%s: a facet is short" % name
    return r


def cut_1(n_side=9, seed=1, w_cut=0.12, gap=0.35):
    """The cut-cell example of the paper: a cut site of weight w_cut whose cell spans the
    rectangle CUT_BOX from its bottom to its top edge, between two centroidal Voronoi diagrams."""
    x0, y0, x1, y1 = CUT_BOX
    xm = 0.5 * (x0 + x1)
    r = cut_cells("cut-1", CUT_BOX, [(x0, y0, xm - gap, y1), (xm + gap, y0, x1, y1)], [(xm, 0.5 * (y0 + y1))],
                  n_side, w_cut, seed, merge=[(1, 0)])
    k = r.cut[0]
    assert min(r.cells[k][:, 1]) < y0 + VTOL and max(r.cells[k][:, 1]) > y1 - VTOL, "not a cut cell"
    return r


def cut_chain(n_part=6, seed=1, w_cut=0.1, gap=0.3):
    """Two cut cells in a row in CUT_BOX: three blocks of centroidal Voronoi diagrams of equal
    widths, separated by gaps around the cut sites, the last merged with its cut cell."""
    x0, y0, x1, y1 = CUT_BOX
    P = (x1 - x0 - 4 * gap) / 3
    xs = [x0 + P + gap, x1 - P - gap]
    parts = [(x0, y0, x0 + P, y1), (xs[0] + gap, y0, xs[1] - gap, y1), (x1 - P, y0, x1, y1)]
    r = cut_cells("cut-chain", CUT_BOX, parts, [(x, 0.5 * (y0 + y1)) for x in xs], n_part, w_cut, seed,
                  merge=[(2, 1)])
    for k in r.cut:
        assert min(r.cells[k][:, 1]) < y0 + VTOL and max(r.cells[k][:, 1]) > y1 - VTOL, "not a cut cell"
    return r


def cut_4branch(n_corner=6, a=0.25, seed=8):
    """A heavy centre site whose cell touches the four sides of the unit square, cutting off
    four corner blocks of centroidal Voronoi diagrams; two of them are merged with it. Its
    weight is the one, among those with which it touches the four sides, that keeps the
    smallest corner cell largest."""
    corners = [(0, 0, a, a), (1 - a, 0, 1, a), (1 - a, 1 - a, 1, 1), (0, 1 - a, a, 1)]
    rng = np.random.default_rng(seed)
    Y = np.vstack([lloyd_box(n_corner, b, rng) for b in corners] + [[(0.5, 0.5)]])
    c = len(Y) - 1

    def smallest(wc):
        """The smallest corner cell over their mean, 0 if the centre cell misses a side."""
        w = np.zeros(len(Y))
        w[c] = wc
        cells = voronoi(Y, w)
        P = cells[c]
        on = [np.sum(np.abs(P[:, 0] - 0) < VTOL), np.sum(np.abs(P[:, 0] - 1) < VTOL),
              np.sum(np.abs(P[:, 1] - 0) < VTOL), np.sum(np.abs(P[:, 1] - 1) < VTOL)]
        V = np.array([area(Q) for Q in cells[:c]])
        return V.min() / V.mean() if min(on) >= 2 else 0.0

    wc = max(np.linspace(0.1, 0.25, 151), key=smallest)
    assert smallest(wc) > 0.3, "no weight cuts the four corners"
    return cut_cells("cut-4branch", UNIT, corners, [(0.5, 0.5)], n_corner, wc, seed, merge=[(1, 0), (3, 0)])


CASES = {"sym8": sym8, "overlay-line": overlay_line, "overlay-fan": overlay_fan, "overlay-two": overlay_two,
         "overlay-stripes": overlay_stripes, "cut-4branch": cut_4branch, "cut-1": cut_1, "cut-chain": cut_chain}


def make(names=None):
    return [CASES[k]() for k in (names or CASES)]


if __name__ == "__main__":
    for r in make():
        print(r.summary())
