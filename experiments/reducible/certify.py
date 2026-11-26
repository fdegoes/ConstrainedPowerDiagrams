"""Certificates for "is / is not a power diagram" of a tiling of a convex polygon by
convex polygons (Maxwell-Cremona; experiments/reducible/NOTE.md, section 8).

A tiling is a power diagram iff its interior edges carry a strictly positive equilibrium
stress: A w = 0, w > 0, with two rows per interior vertex v, sum_e w_e (u_e - v) = 0.
By Gordan's theorem exactly one of these holds:
  (a) there is w > 0 with A w = 0                         (a power diagram)
  (b) there is y with A^T y >= 0 and A^T y != 0           (not a power diagram)
y is an infinitesimal motion of the interior vertices (boundary vertices fixed) under
which no edge shortens and some edge lengthens: (A^T y)_e = (u - v).(y_u - y_v).

Proving (a) by an LP with w >= 1 is ill-conditioned when the stress spans many orders of
magnitude (refinements: each level's creases are eps times weaker). So:
  is a power diagram      constructive: sites that reproduce the cells (checked by the
                          caller, e.g. the flat sites of a refinement)
  is not a power diagram  certify_not(): an LP for y (maximize sum_e r_e, 0 <= r <= 1,
                          r = A^T y with the columns scaled by the edge lengths), then
                          the certificate is checked directly: r_min >= -tol and
                          r_max >> tol, reported with the margins.
"""

import os
import sys

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stress as T  # noqa: E402


def make_boundary_test(domain, tol=1e-9):
    """on_boundary(v) for a convex polygon domain."""
    domain = np.asarray(domain, float)

    def on_boundary(v):
        for k in range(len(domain)):
            a, b = domain[k], domain[(k + 1) % len(domain)]
            d = b - a
            L = np.linalg.norm(d)
            t = (v - a) @ d / (L * L)
            if -tol <= t <= 1 + tol and abs(d[0] * (v - a)[1] - d[1] * (v - a)[0]) / L < tol:
                return True
        return False

    return on_boundary


def graph(faces, domain):
    T.on_boundary = make_boundary_test(domain)  # build_graph uses the module's test
    return T.build_graph(faces)


def equilibrium_matrix(P, edges, on_boundary):
    interior = [k for k in range(len(P)) if not on_boundary(P[k])]
    row = {k: i for i, k in enumerate(interior)}
    A = np.zeros((2 * len(interior), len(edges)))
    for e, (a, b, f, g) in enumerate(edges):
        for v, u in ((a, b), (b, a)):
            if v in row:
                A[2 * row[v]:2 * row[v] + 2, e] += (P[u] - P[v]) / np.linalg.norm(P[u] - P[v])
    return A


def certify_not(faces, domain, tol=1e-9):
    """Gordan certificate that the tiling is NOT a power diagram. Returns a dict with
    'not' (True when a certificate y was found and checked), the margins r_min (must be
    >= -tol) and r_max (must be >> tol), and the number of strictly lengthened edges."""
    P, edges = graph(faces, domain)
    on_b = make_boundary_test(domain)
    A = equilibrium_matrix(P, edges, on_b)
    m, n = A.shape
    if m == 0:
        return {"not": False, "reason": "no interior vertex"}
    # variables y (m, free); r = A^T y in [0, 1]; maximize sum r
    res = linprog(-np.ones(n) @ A.T, A_ub=np.vstack([-A.T, A.T]), b_ub=np.concatenate([np.zeros(n), np.ones(n)]),
                  bounds=[(None, None)] * m, method="highs")
    if res.status != 0:
        return {"not": False, "reason": res.message}
    y = res.x
    r = A.T @ y
    scale = np.max(np.abs(y)) + 1e-300
    out = {"r_min": float(r.min() / scale), "r_max": float(r.max() / scale),
           "lengthened": int(np.sum(r / scale > 1e3 * tol)), "edges": n}
    out["not"] = out["r_min"] >= -tol and out["r_max"] > 1e3 * tol
    return out
