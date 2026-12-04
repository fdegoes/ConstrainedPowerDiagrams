"""Point-set and cell measures for the anchored Lloyd test (run_anchored.py),
in the unit square.

  cell_moments   areas, centroids and second moments of the solveCells polygons
  structure      valences, fraction of hexagons and bond-orientational order
                 psi6 of the interior cells (neighbours from the solveCells edges)
  pair_corr      pair correlation g(r) with r in units of the hexagonal spacing
  spectrum       windowed periodogram, radial average and anisotropy
  quadrature     equal-weight integration error on Gaussians and half-planes
"""

import math

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import erf


def hex_spacing(n):
    """Nearest-neighbour distance of the hexagonal lattice with n points per unit area."""
    return math.sqrt(2.0 / (math.sqrt(3.0) * n))


def cell_moments(polys, n):
    """Area A_i, centroid c_i and second moment about the centroid I_i of each cell
    from the polygons {i: (m, 2) array} (one loop per cell)."""
    A, C, I = np.zeros(n), np.zeros((n, 2)), np.zeros(n)
    for i, P in polys.items():
        x, y = P[:, 0], P[:, 1]
        x1, y1 = np.roll(x, -1), np.roll(y, -1)
        cr = x * y1 - x1 * y
        a = cr.sum() / 2
        cx, cy = ((x + x1) * cr).sum() / (6 * a), ((y + y1) * cr).sum() / (6 * a)
        J = ((x * x + x * x1 + x1 * x1) * cr).sum() / 12 + ((y * y + y * y1 + y1 * y1) * cr).sum() / 12
        A[i], C[i], I[i] = a, (cx, cy), J - a * (cx * cx + cy * cy)
    return A, C, I


def boundary_cells(polys, tol=1e-9):
    """Cells with a polygon vertex on the boundary of the unit square."""
    out = set()
    for i, P in polys.items():
        if np.any((P < tol) | (P > 1 - tol)):
            out.add(i)
    return out


def structure(x, edges, polys):
    """Valence histogram, fraction of hexagons, mean local |psi6| and global
    |mean psi6| over the interior cells; x are the points (one per cell)."""
    n = len(x)
    nbrs = [[] for _ in range(n)]
    for i, j in edges:
        nbrs[i].append(j)
        nbrs[j].append(i)
    bnd = boundary_cells(polys)
    inner = [i for i in range(n) if i not in bnd]
    val = np.array([len(nbrs[i]) for i in inner])
    psi = np.array([np.mean(np.exp(6j * np.arctan2(*(x[nbrs[i]] - x[i])[:, ::-1].T))) for i in inner])
    hist = {int(k): float(np.mean(val == k)) for k in range(3, 11)}
    return {"hex": float(np.mean(val == 6)), "valence_std": float(val.std()), "psi6_local": float(np.mean(np.abs(psi))),
            "psi6_global": float(np.abs(psi.mean())), "valences": hist}


def closest_pair(x):
    d, _ = cKDTree(x).query(x, 2)
    return float(d[:, 1].min() / hex_spacing(len(x))), float(d[:, 1].mean() / hex_spacing(len(x)))


def pair_corr(x, rmax=3.0, bins=90, margin=0.15):
    """g(r), r in hexagonal spacings, from reference points at least margin from the
    boundary (so that the annuli up to rmax lie in the square)."""
    n = len(x)
    s = hex_spacing(n)
    assert rmax * s < margin
    ref = np.all((x > margin) & (x < 1 - margin), 1)
    tree = cKDTree(x)
    edges = np.linspace(0, rmax, bins + 1)
    counts = np.zeros(bins)
    for i in np.nonzero(ref)[0]:
        idx = tree.query_ball_point(x[i], rmax * s)
        d = np.linalg.norm(x[idx] - x[i], axis=1) / s
        counts += np.histogram(d[d > 0], edges)[0]
    shell = math.pi * (edges[1:] ** 2 - edges[:-1] ** 2) * s * s
    g = counts / (ref.sum() * n * shell)
    return 0.5 * (edges[1:] + edges[:-1]), g


def spectrum(x, kmax_rel=4.0, rings=None):
    """Periodogram P(k) = |sum_j w_j exp(-2 pi i k.x_j)|^2 / sum_j w_j^2 on the
    integer frequencies |k| <= kmax_rel sqrt(n), with a separable Hann-type window
    w (cos^2 taper over the outer 15%) against the boundary. Returns the ring
    radii in units of sqrt(n), the radial mean and the anisotropy
    10 log10(var / mean^2) of each ring."""
    n = len(x)
    K = int(math.ceil(kmax_rel * math.sqrt(n)))

    def taper(t, a=0.15):
        return np.where(t < a, np.sin(0.5 * math.pi * t / a) ** 2, np.where(t > 1 - a, np.sin(0.5 * math.pi * (1 - t) / a) ** 2, 1.0))

    w = taper(x[:, 0]) * taper(x[:, 1])
    k = np.arange(-K, K + 1)
    ex = np.exp(-2j * math.pi * np.outer(k, x[:, 0]))  # (2K+1, n)
    ey = np.exp(-2j * math.pi * np.outer(k, x[:, 1]))
    F = (ex * w) @ ey.T  # F[a, b] = sum_j w_j e^{-2 pi i (k_a x_j + k_b y_j)}
    P = np.abs(F) ** 2 / np.sum(w * w)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    r = np.sqrt(kx ** 2 + ky ** 2) / math.sqrt(n)
    if rings is None:
        rings = np.linspace(0, kmax_rel, int(kmax_rel * 25) + 1)
    mid, mean, aniso = [], [], []
    for a, b in zip(rings[:-1], rings[1:]):
        m = (r >= a) & (r < b) & (r > 0)
        if m.sum() < 4:
            continue
        v = P[m]
        mid.append(0.5 * (a + b))
        mean.append(v.mean())
        aniso.append(10 * math.log10(max(v.var() / v.mean() ** 2, 1e-30)))
    return np.array(mid), np.array(mean), np.array(aniso)


def _halfplane_area(nrm, off):
    """Area of {x in [0,1]^2 : nrm.x <= off} (Sutherland-Hodgman on the square)."""
    P = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    out = []
    for a, b in zip(P, P[1:] + P[:1]):
        fa, fb = nrm @ a - off, nrm @ b - off
        if fa <= 0:
            out.append(a)
        if fa * fb < 0:
            t = fa / (fa - fb)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    if len(out) < 3:
        return 0.0
    q = np.array(out)
    return 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))


def make_integrands(count=100, seed=0):
    rng = np.random.default_rng(seed)
    gauss = [(rng.uniform(0.2, 0.8, 2), rng.uniform(0.05, 0.2)) for _ in range(count)]
    half = []
    for _ in range(count):
        t = rng.uniform(0, 2 * math.pi)
        nrm = np.array([math.cos(t), math.sin(t)])
        half.append((nrm, float(nrm @ rng.uniform(0.25, 0.75, 2))))
    return gauss, half


def quadrature(x, integrands):
    """RMS error of (1/n) sum_j f(x_j) against the exact integral over the unit
    square, for the Gaussians exp(-|x - m|^2 / (2 s^2)) and the half-plane
    indicators of make_integrands."""
    gauss, half = integrands
    eg, eh = [], []
    for m, s in gauss:
        f = np.exp(-np.sum((x - m) ** 2, 1) / (2 * s * s)).mean()
        c = s * math.sqrt(math.pi / 2)
        exact = np.prod([c * (erf((1 - mk) / (math.sqrt(2) * s)) + erf(mk / (math.sqrt(2) * s))) for mk in m])
        eg.append(f - exact)
    for nrm, off in half:
        eh.append(np.mean(x @ nrm <= off) - _halfplane_area(nrm, off))
    return float(np.sqrt(np.mean(np.square(eg)))), float(np.sqrt(np.mean(np.square(eh))))
