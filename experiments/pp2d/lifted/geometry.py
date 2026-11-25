"""Power cells in the box [-1/2, 1/2]^2 with their moments up to order 2 and the exact derivatives of
the moments with respect to the generators p and the weights w (power distance |x - p_i|^2 - w_i,
the pysdot convention).

Moments of cell i: m0 = int 1, m1 = int x, m2 = int x x^T. Under a perturbation of (p, w) a cell
moves through its facets only (the box is fixed); by the Reynolds transport theorem, for the facet
F_ij between cells i and j (bisector phi_ij = |x - p_i|^2 - w_i - |x - p_j|^2 + w_j = 0),
  d/dp_i int_{C_i} g =  int_{F_ij} g (x - p_i) / |p_j - p_i| ds,
  d/dp_j int_{C_i} g = -int_{F_ij} g (x - p_j) / |p_j - p_i| ds,
  d/dw_i int_{C_i} g =  int_{F_ij} g / (2 |p_j - p_i|) ds,   d/dw_j = -(the same).
The facet integrals of polynomials of degree <= 3 are exact with 2-point Gauss-Legendre.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import ConvexHull

BOX = (-0.5, -0.5, 0.5, 0.5)
GL_T = np.array([0.5 - 0.5 / np.sqrt(3), 0.5 + 0.5 / np.sqrt(3)])  # Gauss-Legendre on [0, 1], weights 1/2


def _clip(poly, labels, a, b, lab):
    """Clip the polygon (with edge labels: edge k from vertex k to k+1) by {x: a.x <= b}."""
    out, outl = [], []
    m = len(poly)
    s = poly @ a - b
    for k in range(m):
        k1 = (k + 1) % m
        if s[k] <= 0:
            out.append(poly[k]); outl.append(labels[k])
            if s[k1] > 0:
                t = s[k] / (s[k] - s[k1]); out.append(poly[k] + t * (poly[k1] - poly[k])); outl.append(lab)
        elif s[k1] <= 0:
            t = s[k] / (s[k] - s[k1]); out.append(poly[k] + t * (poly[k1] - poly[k])); outl.append(labels[k])
    return np.array(out).reshape(-1, 2), outl


def neighbours(p, w):
    L = np.c_[p, (p * p).sum(1) - w]
    hull = ConvexHull(L)
    nb = [set() for _ in range(len(p))]
    for s, eq in zip(hull.simplices, hull.equations):
        if eq[2] < 0:
            for i in s:
                nb[i].update(int(j) for j in s if j != i)
    return nb


def cells(p, w):
    """Polygons (counter-clockwise) and edge labels: the neighbour j >= 0, or -1 for the box."""
    x0, y0, x1, y1 = BOX
    nb = neighbours(p, w)
    polys, labs = [], []
    for i in range(len(p)):
        poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        lab = [-1, -1, -1, -1]
        for j in nb[i]:
            # |x-p_i|^2 - w_i <= |x-p_j|^2 - w_j  <=>  2 x.(p_j - p_i) <= |p_j|^2 - |p_i|^2 - w_j + w_i
            a = 2 * (p[j] - p[i]); b = p[j] @ p[j] - p[i] @ p[i] - w[j] + w[i]
            poly, lab = _clip(poly, lab, a, b, j)
            if len(poly) == 0:
                break
        polys.append(poly); labs.append(lab)
    return polys, labs


def moments(polys):
    """m0 (n), m1 (n, 2), m2 (n, 2, 2) of the polygons."""
    n = len(polys)
    m0, m1, m2 = np.zeros(n), np.zeros((n, 2)), np.zeros((n, 2, 2))
    for i, P in enumerate(polys):
        x, y = P[:, 0], P[:, 1]; xn, yn = np.roll(x, -1), np.roll(y, -1); cr = x * yn - xn * y
        m0[i] = cr.sum() / 2
        m1[i] = [((x + xn) * cr).sum() / 6, ((y + yn) * cr).sum() / 6]
        xx = ((x * x + x * xn + xn * xn) * cr).sum() / 12
        yy = ((y * y + y * yn + yn * yn) * cr).sum() / 12
        xy = ((x * yn + 2 * x * y + 2 * xn * yn + xn * y) * cr).sum() / 24
        m2[i] = [[xx, xy], [xy, yy]]
    return m0, m1, m2


def _g(x):
    """The 6 monomials 1, x, y, xx, xy, yy at the points x (k, 2) -> (k, 6)."""
    return np.c_[np.ones(len(x)), x[:, 0], x[:, 1], x[:, 0] ** 2, x[:, 0] * x[:, 1], x[:, 1] ** 2]


def moment_derivatives(p, w, polys, labs):
    """Derivatives of the 6 moments (1, x, y, xx, xy, yy) of every cell with respect to (p, w).

    Returns sparse Dp (6n x 2n) and Dw (6n x n); row 6 i + a is moment a of cell i, column 2 k + d
    is p_k[d], column k is w_k."""
    rp, cp, vp, rw, cw, vw = [], [], [], [], [], []
    for i, (P, lab) in enumerate(zip(polys, labs)):
        m = len(P)
        for k in range(m):
            j = lab[k]
            if j < 0:
                continue
            a, b = P[k], P[(k + 1) % m]
            L = np.linalg.norm(b - a)
            if L == 0:
                continue
            xg = a + GL_T[:, None] * (b - a)  # 2 points, weights L/2
            G = _g(xg) * (L / 2)                # (2, 6): g ds at the points
            dij = np.linalg.norm(p[j] - p[i])
            Ii = G.T @ (xg - p[i]) / dij        # (6, 2): int g (x - p_i) / |p_ij|
            Ij = -G.T @ (xg - p[j]) / dij
            I0 = G.sum(0) / (2 * dij)
            for aa in range(6):
                for d in range(2):
                    rp += [6 * i + aa, 6 * i + aa]; cp += [2 * i + d, 2 * j + d]; vp += [Ii[aa, d], Ij[aa, d]]
                rw += [6 * i + aa, 6 * i + aa]; cw += [i, j]; vw += [I0[aa], -I0[aa]]
    n = len(p)
    Dp = coo_matrix((vp, (rp, cp)), shape=(6 * n, 2 * n)).tocsr()
    Dw = coo_matrix((vw, (rw, cw)), shape=(6 * n, n)).tocsr()
    return Dp, Dw
