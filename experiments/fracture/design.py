"""Art-directed fracture designs in 2D (experiments/fracture/run_fracture.py).

A design is a target partition of the domain, the crack pattern an artist would draw,
whose fragments need not be convex. Its fragment areas V_i and centroids x_i are the
targets of the power diagram; they are measured on a fine grid of the domain (a
fragment that the domain clips keeps only its part inside).

  glass  concentric rings x radial rays about the impact point: ring radii grow
         geometrically, each ring rotated at random, so the fragments are small near
         the impact (sectors of annuli: not power cells)
  swirl  Voronoi cells of dart-throwing seeds, with a size growing with the distance
         to the impact, in coordinates swirled about the impact (curved cracks)

Designs whose areas are prescribed independently of the centroids, e.g. V ~ s(r)^2
at dart-throwing points, are generally far from any partition, and no power diagram
comes close (README.md).
"""

import numpy as np
from matplotlib.path import Path

DOMAINS = {
    "plate": np.array([[0, 0], [2, 0], [2, 1], [0, 1]], float),
    # a non-convex bracket
    "bracket": np.array([[0, 0], [2, 0], [2, 0.5], [0.7, 0.5], [0.7, 1.4], [0, 1.4]], float),
}


def inside(domain, pts, margin=0.0):
    return Path(domain).contains_points(pts, radius=-margin)


def grid(domain, res):
    """Centres of the pixels of a res-per-unit grid inside the domain, and the pixel area."""
    lo, hi = domain.min(0), domain.max(0)
    g = [(np.arange(int(np.ceil(res * (hi[c] - lo[c])))) + 0.5) / res + lo[c] for c in range(2)]
    X, Y = np.meshgrid(*g)
    P = np.stack([X.ravel(), Y.ravel()], 1)
    return P[inside(domain, P)], 1.0 / res ** 2


def measure(P, pixel, lab):
    """Areas and centroids of the labelled fragments (labels compacted to 0..n-1)."""
    _, inv = np.unique(lab, return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    C = np.stack([np.bincount(inv, P[:, 0]), np.bincount(inv, P[:, 1])], 1) / cnt[:, None]
    return C, cnt * pixel, inv


def glass(domain, impact, rings=9, rays=14, r0=0.05, growth=1.45, seed=1, res=1500):
    rng = np.random.default_rng(seed)
    radii = r0 * growth ** np.arange(rings + 1)
    radii[-1] = np.inf  # the last ring takes the rest of the domain
    rots = rng.uniform(0, 2 * np.pi, rings)
    P, pixel = grid(domain, res)
    d = P - impact
    r, th = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    k = np.clip(np.searchsorted(radii, r) - 1, 0, rings - 1)
    m = np.where(k > 0, rays, max(5, rays // 2))
    j = np.floor(((th - rots[k]) % (2 * np.pi)) / (2 * np.pi) * m).astype(int)
    C, A, inv = measure(P, pixel, k * rays + j)
    return C, A, (P, inv)


def _darts(domain, impact, s0, k, rng, tries=60000):
    lo, hi = domain.min(0), domain.max(0)
    cand = lo + (hi - lo) * rng.random((tries, 2))
    cand = cand[inside(domain, cand, 1e-3)]
    size = s0 + k * np.linalg.norm(cand - impact, axis=1)
    order = np.argsort(size)  # small sizes first, so the region near the impact fills up
    pts, sz = [], []
    for c, s in zip(cand[order], size[order]):
        if pts and np.any(np.linalg.norm(np.array(pts) - c, axis=1) < 0.5 * (s + np.array(sz))):
            continue
        pts.append(c)
        sz.append(s)
    return np.array(pts)


def _swirl(pts, impact, strength):
    d = pts - impact
    r = np.hypot(d[:, 0], d[:, 1])
    a = strength * np.exp(-r / 0.5)  # rotation angle decaying with the distance
    c, s = np.cos(a), np.sin(a)
    return impact + np.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], 1)


def swirl(domain, impact, s0=0.03, k=0.25, strength=2.0, seed=1, res=1500):
    rng = np.random.default_rng(seed)
    seeds = _swirl(_darts(domain, impact, s0, k, rng), impact, strength)
    P, pixel = grid(domain, res)
    Q = _swirl(P, impact, strength)
    best = np.full(len(P), np.inf)
    lab = np.zeros(len(P), int)
    for i, s in enumerate(seeds):
        e = np.sum((Q - s) ** 2, axis=1)
        m = e < best
        best[m], lab[m] = e[m], i
    C, A, inv = measure(P, pixel, lab)
    return C, A, (P, inv)


DESIGNS = {"glass": glass, "swirl": swirl}
