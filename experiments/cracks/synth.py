"""Exactly reducible 2D power diagrams with a known coarse level, to calibrate coarsen.py.

overlay(): the cells of a coarse diagram A~ (functions a~_I) intersected with those of a
second diagram B (functions b_m), as the single power diagram a~_I + t b_m
(experiments/reducible/NOTE.md, section 1): generators p~_I + t q_m. Each fine cell knows
its coarse cell I and its B cell m.
"""

import numpy as np

import cells as C


def clip(poly, a, b):
    """The part of the convex polygon where a . x <= b (Sutherland-Hodgman)."""
    out = []
    m = len(poly)
    for k in range(m):
        x, y = poly[k], poly[(k + 1) % m]
        fx, fy = a @ x - b, a @ y - b
        if fx <= 0:
            out.append(x)
        if fx * fy < 0:
            out.append(x + (fx / (fx - fy)) * (y - x))
    return np.array(out).reshape(-1, 2)


def intersect(P, Q):
    """Intersection of two convex counterclockwise polygons."""
    R = P
    m = len(Q)
    for k in range(m):
        x, y = Q[k], Q[(k + 1) % m]
        e = y - x
        normal = np.array([e[1], -e[0]])  # outward for a ccw polygon
        R = clip(R, normal, normal @ x)
        if len(R) < 3:
            return R
    return R


def diagram(p, lam, box):
    return C.solve("diagram", p, box=box, warm={"generators": p, "shiftedWeights": lam},
                   polygons=True)


def lifted(p, lam):
    """a(x) = 2 p . x - |p|^2 + lam as (gradient/2 = p, constant)."""
    return p, lam - np.sum(p * p, axis=1)


def overlay(pa, la, pb, lb, box, t=1.0, min_area=1e-9):
    """Fine generators, shifted weights, coarse labels, B labels."""
    ra = diagram(pa, la, box)
    rb = diagram(pb, lb, box)
    polys_a = {i: P for i, P in ra["polys"]}
    polys_b = {m: Q for m, Q in rb["polys"]}
    _, ca = lifted(pa, la)
    _, cb = lifted(pb, lb)
    P, L, I, M = [], [], [], []
    for i, Pi in polys_a.items():
        for m, Qm in polys_b.items():
            R = intersect(Pi, Qm)
            if len(R) < 3 or C.polygon_area(R) < min_area:
                continue
            g = pa[i] + t * pb[m]
            const = ca[i] + t * cb[m]
            P.append(g)
            L.append(const + g @ g)
            I.append(i)
            M.append(m)
    return np.array(P), np.array(L), np.array(I), np.array(M)


def random_voronoi(k, rng, box=(0, 0, 1, 1)):
    lo, hi = np.array(box[:2]), np.array(box[2:])
    return lo + (hi - lo) * rng.random((k, 2)), np.zeros(k)
