"""The subdivision rule of a cell with prescribed targets (experiments/reducible/NOTE.md,
sections 3-5): the convex pit
    phi(x) = max( max_e mu_e d_e(x),  max_j l_j(x) )
of a convex polygon C (one wedge per edge e, d_e the signed distance to its line,
negative inside, mu_e > 0; interior pieces l_j(x) = b_j.x + c_j), fitted to targets by
the joint dual restricted to this affine family of lifted functions,
    H(phi) = sum_k Vbar_k phi_k(cbar_k) - int_C max_k phi_k,
whose gradient is, for interior piece j, (Vbar cbar - V c, Vbar - V) (area and centroid),
and for wedge e, Mbar_e - M_e with M_e = int_{cell e} d_e (its first moment about its
edge line; Mbar_e = Vbar_e d_e(cbar_e) from a target area and centroid).

Softened, proximal solve. The children of a cell I are the sites p_k = p~_I + eps b_k / 2
(b_k the gradient of piece k). With sites q_k = p~_I + eps b_k^ref / 2, the softened dual
H_alpha subtracts a multiple of sum_k Vbar_k |b_k - b_k^ref|^2: each solve maximizes
    H(theta) - kappa / 2 sum_k Vbar_k |b_k - b_k^ref|^2,
strongly concave (it also fixes the global scale, a null mode of H), by
Levenberg-Marquardt steps on the facet Laplacian of the lifted functions; the reference
then moves to the solution (proximal point iterations), which converges to the maximizer
of H when the targets are realizable, and otherwise keeps improving the fit.

H is positively homogeneous (H(t theta) = t H(theta), the global scale is a null mode),
so whenever H < 0 shrinking the pit raises H without changing the cells: the scale is
fixed by holding mu_0 at its start value (gauge), not left to the proximal term.

When no power diagram of the family realizes the targets, H is unbounded along some
direction, and with a weak proximal term the iterates run off along it. solve() therefore
continues in kappa: it starts stiff (kappa0), divides kappa by 10 at each outer step
(warm-started, the reference at the previous solution), keeps the best fit, and stops
when the fit degrades (3 steps beyond 1.5 times the best) (realizable targets: down to kappa_min, to tolerance).
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
import cells  # noqa: E402


def ccw(poly):
    poly = np.asarray(poly, float)
    return poly if cells.polygon_area(poly) > 0 else poly[::-1]


def edge_lines(loop):
    """(n_e, c_e) with d_e(x) = n_e.x + c_e, n_e the outward unit normal."""
    out = []
    for k in range(len(loop)):
        a, b = loop[k], loop[(k + 1) % len(loop)]
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([t[1], -t[0]])
        out.append((n, -n @ a))
    return out


class Rule:
    """The pit family of the polygon loop (ccw) with nint interior pieces."""

    def __init__(self, loop, nint):
        self.loop = ccw(loop)
        self.lines = edge_lines(self.loop)
        self.m = len(self.lines)
        self.nint = nint
        self.nk = self.m + nint
        self.nth = self.m + 3 * nint
        J = np.zeros((3 * self.nk, self.nth))
        for e, (n, c) in enumerate(self.lines):
            J[3 * e:3 * e + 3, e] = [n[0], n[1], c]
        for j in range(nint):
            k = self.m + j
            J[3 * k:3 * k + 3, self.m + 3 * j:self.m + 3 * j + 3] = np.eye(3)
        self.J = J

    def pieces(self, th):
        z = self.J @ th
        return z.reshape(-1, 3)  # rows (b_x, b_y, c)

    def sites(self, th):
        z = self.pieces(th)
        gen = z[:, :2] / 2
        return gen, np.sum(gen * gen, 1) + z[:, 2]

    def cells(self, th, polygons=False):
        gen, lam = self.sites(th)
        return cells.solve("diagram", gen, domain=self.loop, polygons=polygons,
                           warm={"generators": gen, "shiftedWeights": lam})

    def start(self, apex, Cint, Vint):
        """The star cone with apex at apex (value -1) and, about it, the flattened lifted
        Voronoi diagram of the interior targets, inside the cone (every cell nonempty when
        the cluster is well inside the polygon)."""
        mu = np.array([1.0 / abs(n @ apex + c) for n, c in self.lines])
        th = list(mu)
        if self.nint:
            rho = max(np.sqrt(np.sum(Vint) / np.pi), np.max(np.linalg.norm(Cint - apex, axis=1)) * 1.2)
            smax, D = mu.max(), 1.0 / mu.min()
            delta = min(1.05 * smax * rho, 0.6)
            kappa = min(0.1 * smax / rho, 0.5 * (1 - delta) / (2 * rho * D))
            for y in Cint - apex:
                g = 2 * kappa * y
                th += [g[0], g[1], -1.0 + delta - kappa * (y @ y) - g @ apex]
        return np.array(th)

    def evaluate(self, th, Vbar, Cbar, hessian=False):
        """H, its gradient and (negated) Hessian in theta, and the cells. Vbar, Cbar: the
        targets (for the wedges, only Vbar_e d_e(Cbar_e) matters)."""
        r = self.cells(th, polygons=hessian)
        if not r["ok"]:
            return None
        z = self.pieces(th)
        V, C = r["volumes"], r["centroids"]
        H = 0.0
        gz = np.zeros(3 * self.nk)
        for k in range(self.nk):
            b, c = z[k, :2], z[k, 2]
            H += Vbar[k] * (b @ Cbar[k] + c) - V[k] * (b @ C[k] + c)
            gz[3 * k:3 * k + 2] = Vbar[k] * Cbar[k] - V[k] * C[k]
            gz[3 * k + 2] = Vbar[k] - V[k]
        out = {"H": H, "g": self.J.T @ gz, "res": r}
        if hessian:
            polys = {}
            for i, l in r["polys"]:
                polys[i] = l
            Nz = np.zeros((3 * self.nk, 3 * self.nk))
            for i, j in r["edges"]:
                if i not in polys or j not in polys:
                    continue
                seg = _shared_segment(polys[i], polys[j])
                if seg is None:
                    continue
                a, b = seg
                L = np.linalg.norm(b - a)
                Xa, Xm, Xb = np.append(a, 1), np.append((a + b) / 2, 1), np.append(b, 1)
                M = L / 6 * (np.outer(Xa, Xa) + 4 * np.outer(Xm, Xm) + np.outer(Xb, Xb))
                M /= np.linalg.norm(z[i, :2] - z[j, :2])
                for p, q, sg in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                    Nz[3 * p:3 * p + 3, 3 * q:3 * q + 3] += sg * M  # -Hessian of H
            out["N"] = self.J.T @ Nz @ self.J
        return out

    def residuals(self, r, Vbar, Cbar):
        """Interior: max relative area error, rms centroid error / sqrt(Vbar); wedges: max
        moment error / Vbar^1.5 and max relative area error."""
        V, C = r["volumes"], r["centroids"]
        m = self.m
        out = {"wedge_area": float(np.max(np.abs(V[:m] - Vbar[:m]) / Vbar[:m]))}
        mom = [abs(V[e] * (n @ C[e] + c) - Vbar[e] * (n @ Cbar[e] + c)) / Vbar[e] ** 1.5
               for e, (n, c) in enumerate(self.lines)]
        out["wedge_moment"] = float(max(mom))
        if self.nint:
            out["int_area"] = float(np.max(np.abs(V[m:] - Vbar[m:]) / Vbar[m:]))
            ec = np.linalg.norm(C[m:] - Cbar[m:], axis=1) / np.sqrt(Vbar[m:])
            out["int_centroid"] = float(np.sqrt(np.mean(ec ** 2)))
        else:
            out["int_area"] = out["int_centroid"] = 0.0
        return out

    def gradient_rows(self):
        """Indices of the gradient components b_k of each piece in theta, with weights:
        wedge e: |b_e| = mu_e (one component), interior j: (b_x, b_y)."""
        rows = [[e] for e in range(self.m)]
        rows += [[self.m + 3 * j, self.m + 3 * j + 1] for j in range(self.nint)]
        return rows

    def _prox(self, th, cur, ref, w, kap, Vbar, Cbar, lo, inner):
        """Levenberg-Marquardt on H(theta) - kap / 2 sum w (theta - ref)^2 from th."""
        mu = 1e-4
        n = 0

        def model(z, ev):
            d = z - ref
            return ev["H"] - 0.5 * kap * np.sum(w * d * d)

        val = model(th, cur)
        free = np.arange(1, self.nth)  # mu_0 fixed: the gauge of the global scale
        for it in range(inner):
            g = (cur["g"] - kap * w * (th - ref))[free]
            N = (cur["N"] + kap * np.diag(w))[np.ix_(free, free)]
            if np.max(np.abs(g)) < 1e-14 * max(1.0, np.sum(Vbar)):
                break
            accepted = False
            # damping metric: diag(N), floored relative to its largest entry (the constant of an
            # empty cell has no curvature)
            D = np.diag(np.maximum(np.diag(N), 1e-8 * np.max(np.diag(N))))
            nonempty = cur["res"]["volumes"] > 0
            while mu < 1e12:
                trial = th.copy()
                trial[free] += np.linalg.solve(N + mu * D, g)
                trial = np.maximum(trial, lo)
                ev = self.evaluate(trial, Vbar, Cbar, hessian=True)
                if ev is not None and np.all(ev["res"]["volumes"][nonempty] > 0):
                    dz = (trial - th)[free]
                    pred = g @ dz - 0.5 * dz @ N @ dz
                    if pred > 0 and model(trial, ev) - val >= 1e-4 * pred:
                        th, cur, val = trial, ev, model(trial, ev)
                        mu = max(mu / 3, 1e-12)
                        accepted = True
                        break
                mu *= 4
            n += 1
            if not accepted or np.max(np.abs(dz)) < 1e-14 * (1 + np.max(np.abs(th))):
                break
        return th, cur, n

    @staticmethod
    def score(res):
        return max(res["int_area"], res["int_centroid"], res["wedge_moment"])

    def solve(self, th0, Vbar, Cbar, kappa0=1e-1, kappa_min=1e-6, outer=40, inner=100, tol=3e-7, log=None):
        """Softened proximal solve with continuation in kappa (see the module); kappa is
        relative to the curvature of H at the start. Returns theta, the cells, the
        residuals and (outer steps, Newton steps)."""
        th = th0.copy()
        cur = self.evaluate(th, Vbar, Cbar, hessian=True)
        w = np.zeros(self.nth)
        for k, idx in enumerate(self.gradient_rows()):
            w[idx] = Vbar[k]
        diagN = np.maximum(np.diag(cur["N"]), 1e-300)
        scale = np.median(diagN[w > 0] / w[w > 0])
        lo = np.full(self.nth, -np.inf)
        lo[:self.m] = 1e-9
        best = (self.score(self.residuals(cur["res"], Vbar, Cbar)), th, cur)
        kap, worse, n_inner = kappa0, 0, 0
        for out in range(outer):
            th, cur, n = self._prox(th, cur, th.copy(), w, kap * scale, Vbar, Cbar, lo, inner)
            n_inner += n
            res = self.residuals(cur["res"], Vbar, Cbar)
            if log:
                log(out, dict(res, kappa=kap))
            if self.score(res) < best[0]:
                best, worse = (self.score(res), th, cur), 0
            elif self.score(res) > 1.5 * best[0]:
                worse += 1  # running off: the targets are not realized by the family
            if best[0] < tol or worse >= 3:
                break
            kap = max(kap / 10, kappa_min)
        _, th, cur = best
        return th, cur["res"], self.residuals(cur["res"], Vbar, Cbar), (out + 1, n_inner)


def _shared_segment(P, Q, tol=1e-9):
    common = [p for p in P if np.min(np.linalg.norm(Q - p, axis=1)) < tol]
    if len(common) < 2:
        return None
    common = np.array(common)
    d = common[:, None, :] - common[None, :, :]
    i, j = np.unravel_index(np.argmax(np.sum(d * d, 2)), (len(common), len(common)))
    return common[i], common[j]
