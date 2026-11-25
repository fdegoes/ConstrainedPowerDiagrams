#!/usr/bin/env python3
"""Checks the layout of pysdot's der_centroids_and_integrals_wrt_weight_and_positions against
finite differences (centroids or first moments; row and column order)."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "benchmarks", "bourne"))
import bourne_ref as ref
from pysdot import PowerDiagram
from scipy.sparse import csr_matrix

om = ref.make_box(-0.5, -0.5, 0.5, 0.5)
rng = np.random.default_rng(0)
n = 12
x = rng.uniform(-0.4, 0.4, (n, 2)); w = rng.uniform(-1e-3, 1e-3, n)

def cv(x, w):
    pd = PowerDiagram(positions=x, weights=w, domain=om)
    return np.asarray(pd.centroids()), np.asarray(pd.integrals())

pd = PowerDiagram(positions=x, weights=w, domain=om)
r = pd.der_centroids_and_integrals_wrt_weight_and_positions()
J = csr_matrix((r.m_values, r.m_columns, r.m_offsets), shape=(3 * n, 3 * n)).toarray()
eps = 1e-7
fd = np.zeros((3 * n, 3 * n))
for j in range(n):
    for k in range(3):
        xp, xm, wp, wm = x.copy(), x.copy(), w.copy(), w.copy()
        if k < 2:
            xp[j, k] += eps; xm[j, k] -= eps
        else:
            wp[j] += eps; wm[j] -= eps
        cp, vp = cv(xp, wp); cm, vm = cv(xm, wm)
        fd[:, 3 * j + k] = (np.c_[cp, vp] - np.c_[cm, vm]).ravel() / (2 * eps)
print("max |pysdot - fd| (centroids):", np.abs(J - fd).max(), " scale", np.abs(fd).max())
print("v_values vs centroids and volumes:", np.abs(np.asarray(r.v_values) - np.c_[cv(x, w)[0], cv(x, w)[1]].ravel()).max())
