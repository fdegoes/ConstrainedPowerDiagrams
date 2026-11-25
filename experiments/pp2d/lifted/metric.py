"""The kinetic metrics on the generator velocities at fixed volumes.

With the weights slaved to the volumes (dw = -Vw^+ Vp dp), a generator velocity pdot moves the
centroids by J_c pdot and the central second moments S_i = int (x - c_i)(x - c_i)^T by J_S pdot.
  centroid metric   M_c  = J_c^T diag(V) J_c
  Bures-Wasserstein M_BW = sum_i of tr(X_i S_i X_i), X_i S_i + S_i X_i = dS_i (X_i symmetric):
                    the kinetic energy of the minimal affine velocity field x -> B_i (x - c_i)
                    that changes the cell's second moments by dS_i, i.e. the Wasserstein metric of
                    the Gaussian with the cell's mean and covariance.
"""
import numpy as np
from scipy.sparse import csr_matrix, block_diag
from scipy.sparse.linalg import splu
import geometry as G


def state(p, w):
    polys, labs = G.cells(p, w)
    m0, m1, m2 = G.moments(polys)
    c = m1 / m0[:, None]
    S = m2 - m0[:, None, None] * np.einsum("ia,ib->iab", c, c)
    return polys, labs, m0, c, S


def jacobians(p, w, polys, labs, m0, c):
    """J_c (2n x 2n) and J_S (3n x 2n, rows Sxx, Sxy, Syy) at fixed volumes, dense."""
    n = len(p)
    Dp, Dw = G.moment_derivatives(p, w, polys, labs)
    Vp, Vw = Dp[0::6].toarray(), Dw[0::6].tocsc()
    # Vw is a graph Laplacian (its kernel the constant weights, and 1^T Vp = 0): pin w_0.
    dwdp = np.zeros((n, 2 * n))
    dwdp[1:] = -splu(Vw[1:, 1:].tocsc()).solve(Vp[1:])
    D = Dp.toarray() + Dw @ dwdp            # 6n x 2n, total derivatives at fixed volumes
    dm1 = np.stack([D[1::6], D[2::6]], 1)   # n x 2 x 2n
    Jc = (dm1 / m0[:, None, None]).reshape(2 * n, 2 * n)
    dc = dm1 / m0[:, None, None]
    # dS = dm2 - V (dc c^T + c dc^T)
    dxx = D[3::6] - m0[:, None] * 2 * c[:, 0:1] * dc[:, 0]
    dxy = D[4::6] - m0[:, None] * (c[:, 0:1] * dc[:, 1] + c[:, 1:2] * dc[:, 0])
    dyy = D[5::6] - m0[:, None] * 2 * c[:, 1:2] * dc[:, 1]
    JS = np.stack([dxx, dxy, dyy], 1).reshape(3 * n, 2 * n)
    return Jc, JS


def bw_forms(S):
    """Per cell 3x3 form Q on (dSxx, dSxy, dSyy) with tr(X S X) = dS^T Q dS."""
    Qs = []
    for Si in S:
        # Lyapunov operator on symmetric X = [[a, b], [b, d]]: X S + S X = dS
        a_, b_, d_ = Si[0, 0], Si[0, 1], Si[1, 1]
        L = np.array([[2 * a_, 2 * b_, 0], [b_, a_ + d_, b_], [0, 2 * b_, 2 * d_]])  # (a, b, d) -> (dSxx, dSxy, dSyy)
        Li = np.linalg.inv(L)
        # tr(X S X) = 1/2 tr(X dS) = 1/2 (a dSxx + 2 b dSxy + d dSyy)
        E = 0.5 * np.diag([1.0, 2.0, 1.0]) @ Li
        Qs.append(0.5 * (E + E.T))
    return Qs


def metrics(p, w):
    polys, labs, m0, c, S = state(p, w)
    Jc, JS = jacobians(p, w, polys, labs, m0, c)
    Mc = Jc.T @ (np.repeat(m0, 2)[:, None] * Jc)
    Q = block_diag(bw_forms(S)).toarray()
    Mbw = JS.T @ Q @ JS
    return Mc, Mbw, Jc, JS, m0, c, S
