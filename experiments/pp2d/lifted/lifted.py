#!/usr/bin/env python3
"""Branch 1: a variational integrator whose configuration is the generators of the power diagram
(the weights slaved to the prescribed volumes), with the kinetic energy of the cells' motion.

Discrete Lagrangian (no potential, no parameter):
  L_d(p_k, p_{k+1}) = 1/(2 dt) sum_i [ V_i |c_i^{k+1} - c_i^k|^2 + BW(S_i^k, S_i^{k+1}) ],
c_i the centroids, S_i = int_{C_i} (x - c_i)(x - c_i)^T the central second moments, and
BW(A, B) = tr(A + B - 2 (A^1/2 B A^1/2)^1/2) the Bures-Wasserstein cost between the Gaussians of the
cells' means and covariances (times the volume): a lower bound (Gelbrich) of the transport cost
between consecutive cells. With the centroid term alone, the discrete Euler-Lagrange equations are
the SHAKE step of Sec. 5.2 with no potential; the second-moment term gives the soft generator modes
their inertia.

Discrete Euler-Lagrange equations, pi_k = D2 L_d(p_{k-1}, p_k):
  Jc_k^T V (c(p) - c_k) + 1/2 JS_k^T g(T(S_k, S(p)) - I) = dt pi_k,
  pi_{k+1} = 1/dt [ Jc(p)^T V (c(p) - c_k) + 1/2 JS(p)^T g(I - T(S(p), S_k)) ],
with T(A, B) the linear transport map from N(0, A) to N(0, B), g(X) = (Xxx, 2 Xxy, Xyy), solved by
quasi-Newton iterations with the matrix Mc_k + Mbw_k, bordered by the gauge (translations and the
dilation of the generators, which leave the diagram unchanged).

Reports, against the four-vortex field (a steady Euler solution, also the initial velocity): the
kinetic energy, the rms error of the centroid velocities against the field at the centroids, the
generator offsets |p - c|, the normalized second moment of the cells, and the closest centroids.
Power Particles (beta = 1/2) is run alongside for reference.

Usage:
  external/bourne/.venv/bin/python experiments/pp2d/lifted/lifted.py [particles.pp] [--dt 0.01] [--T 1]
"""

import argparse
import os
import sys

import numpy as np
from scipy.sparse import block_diag
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "detached"))
import metric as M  # noqa: E402
import prototype as P  # noqa: E402


# Weight of the deformation (Bures-Wasserstein) term of the kinetic energy (--bw).
EPS_BW = 1.0


def field(x, s=0.1):
    a, b = 2 * np.pi * x[:, 0], 2 * np.pi * (x[:, 1] - 0.25)
    v = s * np.c_[np.sin(a) * np.sin(b), np.cos(a) * np.cos(b)]
    k = 2 * np.pi * s
    grad = np.stack([np.c_[k * np.cos(a) * np.sin(b), k * np.sin(a) * np.cos(b)],
                     np.c_[-k * np.sin(a) * np.cos(b), -k * np.cos(a) * np.sin(b)]], 1)  # grad[i, row, col]
    return v, grad


def sqrtm2(A):
    """Square root of a 2x2 SPD matrix."""
    s = np.sqrt(np.linalg.det(A))
    t = np.sqrt(np.trace(A) + 2 * s)
    return (A + s * np.eye(2)) / t


def transport(A, B):
    """T with T A T = B, T SPD: the map from N(0, A) to N(0, B)."""
    Ah = sqrtm2(A)
    Ahi = np.linalg.inv(Ah)
    return Ahi @ sqrtm2(Ah @ B @ Ah) @ Ahi


def gvec(X):
    return np.c_[X[:, 0, 0], 2 * X[:, 0, 1], X[:, 1, 1]].ravel()


def T_all(SA, SB):
    return np.array([transport(a, b) for a, b in zip(SA, SB)])


def _lyap(R, C):
    """The symmetric Y with R Y + Y R = C (R SPD, 2x2)."""
    a, b, d = R[0, 0], R[0, 1], R[1, 1]
    L = np.array([[2 * a, 2 * b, 0], [b, a + d, b], [0, 2 * b, 2 * d]])
    y = np.linalg.solve(L, [C[0, 0], C[0, 1], C[1, 1]])
    return np.array([[y[0], y[1]], [y[1], y[2]]])


def dT_dB(A, B):
    """3x3 matrix: (dBxx, dBxy, dByy) -> g(dT) for T = T(A, B)."""
    Ah = sqrtm2(A)
    Ahi = np.linalg.inv(Ah)
    R = sqrtm2(Ah @ B @ Ah)
    out = np.zeros((3, 3))
    for k, E in enumerate((np.array([[1.0, 0], [0, 0]]), np.array([[0, 1.0], [1.0, 0]]), np.array([[0, 0], [0, 1.0]]))):
        dT = Ahi @ _lyap(R, Ah @ E @ Ah) @ Ahi
        out[:, k] = [dT[0, 0], 2 * dT[0, 1], dT[1, 1]]
    return out


class Frame:
    """Everything at the generators p: weights, cells, moments, Jacobians and the metric."""

    def __init__(self, p, V, w0, jac=True):
        self.p = p
        try:
            self.w = P.solve_weights(p, V, w0)
        except Exception:  # noqa: BLE001  (the warm start leaves an empty cell: start from init_w)
            self.w = P.solve_weights(p, V, P.ref.init_w(p, P.OM))
        polys, labs, m0, self.c, self.S = M.state(p, self.w)
        self.polys = polys
        if jac:
            self.Jc, self.JS = M.jacobians(p, self.w, polys, labs, m0, self.c)
            Q = block_diag(M.bw_forms(self.S)).tocsr()
            Wc = np.repeat(V, 2)
            self.K = self.Jc.T @ (Wc[:, None] * self.Jc) + EPS_BW * self.JS.T @ (Q @ self.JS)
            n = len(V)
            G = np.zeros((2 * n, 3))
            G[0::2, 0] = 1; G[1::2, 1] = 1
            G[:, 2] = (p - (V[:, None] * p).sum(0)).ravel()
            self.G = np.repeat(V, 2)[:, None] * G
            self.B = np.block([[self.K, self.G], [self.G.T, np.zeros((3, 3))]])

    def solve(self, r, gauge=None):
        """K x = r with G^T x = gauge (0 by default)."""
        rhs = np.r_[r, np.zeros(3) if gauge is None else gauge]
        return np.linalg.solve(self.B, rhs)[:len(r)]


def momentum(prev, cur, V, dt):
    Wc = np.repeat(V, 2)
    T = T_all(cur.S, prev.S)
    I = np.broadcast_to(np.eye(2), T.shape)
    return (cur.Jc.T @ (Wc * (cur.c - prev.c).ravel()) + 0.5 * EPS_BW * cur.JS.T @ gvec(I - T)) / dt


def potential_gradient(f, kappa):
    """Gradient of U = kappa sum_i tr S_i (the quantization error about the centroids)."""
    return kappa * f.JS.T @ np.tile([1.0, 0.0, 1.0], len(f.S))


def step(cur, pi, V, dt, kappa=0.0, tol=1e-9, iters=30):
    Wc = np.repeat(V, 2)
    target = dt * pi - dt * dt * potential_gradient(cur, kappa)
    p_prev, p = cur.p, cur.p + dt * cur.solve(pi).reshape(-1, 2)
    w = cur.w
    for it in range(iters):
        # Backtrack an iterate whose weights cannot be found (an empty cell).
        for _ in range(12):
            try:
                f = Frame(p, V, w)
                break
            except Exception:  # noqa: BLE001
                p = 0.5 * (p_prev + p)
        else:
            raise RuntimeError("no valid iterate along the Newton step at iteration %d" % it)
        w = f.w
        T = T_all(cur.S, f.S)
        I = np.broadcast_to(np.eye(2), T.shape)
        R = cur.Jc.T @ (Wc * (f.c - cur.c).ravel()) + 0.5 * EPS_BW * cur.JS.T @ gvec(T - I) - target
        if np.abs(R).max() < tol * max(np.abs(target).max(), 1e-30):
            return f, it
        # Newton: dR/dp = Jc_k^T V Jc(p) + 1/2 JS_k^T dg(T)/dS JS(p), bordered by the gauge at p_k.
        D = block_diag([dT_dB(a, b) for a, b in zip(cur.S, f.S)]).tocsr()
        # g() doubles the off-diagonal entry of dT, while JS rows hold dSxy once: the columns match.
        Jn = cur.Jc.T @ (Wc[:, None] * f.Jc) + 0.5 * EPS_BW * cur.JS.T @ (D @ f.JS)
        A = np.block([[Jn, cur.G], [cur.G.T, np.zeros((3, 3))]])
        p_prev, p = p, p - np.linalg.solve(A, np.r_[R, cur.G.T @ (p - cur.p).ravel()])[:len(R)].reshape(-1, 2)
    raise RuntimeError("DEL did not converge, residual %.1e" % (np.abs(R).max() / np.abs(target).max()))


def diagnostics(c, cdot, V, polys, p=None):
    h = 1 / np.sqrt(len(V))
    ve, _ = field(c)
    err = np.sqrt((V[:, None] * (cdot - ve) ** 2).sum() / (V[:, None] * ve ** 2).sum())
    nsm = []
    for poly in polys:
        m0, m1, m2 = M.G.moments([poly])
        cc = m1[0] / m0[0]
        nsm.append((np.trace(m2[0]) - m0[0] * cc @ cc) / m0[0] ** 2)
    dd, _ = cKDTree(c).query(c, k=2)
    s = "K %.4f  vel.err %.3f  NSM %.4f/%.4f  pair %.2f h" % (
        (V[:, None] * cdot ** 2).sum(), err, np.mean(nsm), np.max(nsm), dd[:, 1].min() / h)
    if p is not None:
        dp, _ = cKDTree(p).query(p, k=2)
        s += "  |p-c| %.2f h  gen.pair %.2f h" % (np.linalg.norm(p - c, axis=1).max() / h, dp[:, 1].min() / h)
    return s


def run_lifted(q0, V, w0, dt, steps, every, kappa=0.0, lloyd=0.0):
    v0, grad = field(q0)
    cur = Frame(q0, V, w0)
    # Initial generator velocity: the least-squares fit of the centroid velocities to the field and
    # of the second-moment rates to the affine flow of the field (dS = B S + S B^T), in the metric.
    dS = np.einsum("iab,ibc->iac", grad, cur.S)
    dS = dS + np.transpose(dS, (0, 2, 1))
    Q = block_diag(M.bw_forms(cur.S)).tocsr()
    rhs = cur.Jc.T @ (np.repeat(V, 2) * v0.ravel()) + EPS_BW * cur.JS.T @ (Q @ np.c_[dS[:, 0, 0], dS[:, 0, 1], dS[:, 1, 1]].ravel())
    pi = rhs  # = K pdot for the fitted pdot
    pdot = cur.solve(pi)
    U = lambda f: kappa * sum(np.trace(S) for S in f.S)
    E0 = pi @ pdot + 2 * U(cur)
    out = ["t 0.00 " + diagnostics(cur.c, (cur.Jc @ pdot).reshape(-1, 2), V, cur.polys, cur.p) + "  E %.4f" % E0]
    print(out[-1], flush=True)
    its = []
    for k in range(1, steps + 1):
        nxt, it = step(cur, pi, V, dt, kappa)
        its.append(it)
        pi = momentum(cur, nxt, V, dt)
        cur = nxt
        if lloyd > 0:
            # Not variational: a partial Lloyd step of the generators, the momentum kept (as PP keeps
            # its velocities).
            # The velocities are transferred, not the momentum: the centroid velocities and the
            # second-moment rates are fitted again at the new generators.
            pdot = cur.solve(pi)
            cdot, Sdot = cur.Jc @ pdot, cur.JS @ pdot
            cur = Frame(cur.p + lloyd * (cur.c - cur.p), V, cur.w)
            Q = block_diag(M.bw_forms(cur.S)).tocsr()
            pi = cur.Jc.T @ (np.repeat(V, 2) * cdot) + EPS_BW * cur.JS.T @ (Q @ Sdot)
            g = cur.G / np.repeat(V, 2)[:, None]
            pi = pi - g @ np.linalg.solve(g.T @ g, g.T @ pi)
        if k % every == 0:
            pdot = cur.solve(pi)
            out.append("t %.2f " % (k * dt) + diagnostics(cur.c, (cur.Jc @ pdot).reshape(-1, 2), V, cur.polys, cur.p)
                       + "  H/H0 %.4f  2U/H0 %.4f  its %d" % ((pi @ pdot + 2 * U(cur)) / E0, 2 * U(cur) / E0,
                                                              int(np.median(its[-every:]))))
            print(out[-1], flush=True)
    return out


def run_pp(q0, V, w0, dt, steps, every, beta=0.5):
    q, v, w = q0.copy(), field(q0)[0], P.solve_weights(q0, V, w0)
    for k in range(1, steps + 1):
        q, v, w, _ = P.step("pp", q, v, w, V, dt, beta)
        if k % every == 0:
            wq = P.solve_weights(q, V, w)
            polys, _ = M.G.cells(q, wq)
            print("t %.2f " % (k * dt) + diagnostics(q, v, V, polys), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("particles", nargs="?", default=os.path.join(HERE, "n200_4vort.pp"))
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--T", type=float, default=1.0)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--scheme", nargs="+", default=["lifted", "pp"])
    ap.add_argument("--bw", type=float, default=1.0, help="weight of the deformation term of the kinetic energy")
    ap.add_argument("--lloyd", type=float, default=0.0, help="partial Lloyd step of the generators after each step")
    ap.add_argument("--kappa", type=float, default=0.0, help="stiffness of U = kappa sum_i tr S_i")
    args = ap.parse_args()
    global EPS_BW
    EPS_BW = args.bw
    q0, _, w0, V = P.load(args.particles)
    steps = int(round(args.T / args.dt))
    for s in args.scheme:
        print("== %s, n = %d, dt = %g" % (s, len(V), args.dt), flush=True)
        try:
            if s == "lifted":
                print("kappa", args.kappa, "bw", args.bw)
                print("lloyd", args.lloyd)
                run_lifted(q0, V, w0, args.dt, steps, args.every, args.kappa, args.lloyd)
            else:
                run_pp(q0, V, w0, args.dt, steps, args.every)
        except Exception as e:  # noqa: BLE001
            print("failed:", type(e).__name__, e, flush=True)


if __name__ == "__main__":
    main()
