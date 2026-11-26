#!/usr/bin/env python3
"""A second impact refines one fragment of a fracture *within the same power diagram*, by
the subdivision rule of NOTE.md (section 3): inside the parent cell I, the lifted
function becomes a~_I + eps phi with
    phi(x) = max( max_e mu_e d_e(x),  max_j l_j(x) ),
one piece per interior facet e of I (d_e the signed distance to its line, negative
inside, mu_e > 0) and one per impact fragment j (affine, negative on the interior facets
of I). Every other fragment keeps its cell and its lifted function.

The parent's children are then a wedge per interior facet, whose cracks run to the
parent's corners, and the impact fragments. Their targets come from a design about the
impact point: the impact fragments are the sectors of a small glass pattern (areas and
centroids), and each wedge gets the area of the rest between the rays to its facet's
endpoints (area only: the rule leaves the wedges 2 degrees of freedom short of a
centroid). The parameters (mu_e, l_j) maximize the joint dual restricted to the rule's
affine family of lifted functions: in lifted form H(a) = sum_k Vbar_k a_k(cbar_k) -
int_I max_k a_k (concave, independent of the sites), so the restriction is concave too. Its
gradient is, for an impact fragment, (Vbar - V, Vbar cbar - V c) (exact area and centroid
at the maximum), and for a wedge Vbar_e d_e(cbar_e) - V_e d_e(c_e): its first moment about
its facet line. Each evaluation is the power diagram of the pieces in I; L-BFGS-B with
mu_e > 0. The children are then
embedded with an eps small enough to leave the neighbours unchanged, and the rule is
applied again to one impact fragment (recursion).

The coarse diagram is a 24-fragment plate with prescribed areas (refine.py); the rule
needs the impact cluster well inside its parent (radius at most 0.4 of the distance to
the nearest facet), which the shards of the glass designs are too thin for.
Writes runs/impact.pdf. Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/impact.py
"""

import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import least_squares, minimize  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
sys.path.insert(0, os.path.join(HERE, "..", "fracture"))
import cells  # noqa: E402
import design  # noqa: E402
import refine as R  # noqa: E402

PLATE = design.DOMAINS["plate"]


def ccw(poly):
    poly = np.asarray(poly, float)
    return poly if cells.polygon_area(poly) > 0 else poly[::-1]


def interior_facets(loop, domain_edge):
    """Edges (a, b) of the ccw polygon that are not on the domain boundary."""
    out = []
    for k in range(len(loop)):
        a, b = loop[k], loop[(k + 1) % len(loop)]
        if not domain_edge(a, b):
            out.append((a, b))
    return out


def plate_edge(a, b, eps=1e-9):
    return ((abs(a[0] - b[0]) < eps and (abs(a[0]) < eps or abs(a[0] - 2) < eps)) or
            (abs(a[1] - b[1]) < eps and (abs(a[1]) < eps or abs(a[1] - 1) < eps)))


def facet_piece(a, b, mu):
    """mu d_e(x) as (g, c), d_e the signed distance to the line ab, positive outside."""
    t = (b - a) / np.linalg.norm(b - a)
    nout = np.array([t[1], -t[0]])  # outward for a ccw polygon
    return mu * nout, -mu * nout @ a


def pieces_to_sites(pieces):
    g = np.array([p[0] for p in pieces])
    c = np.array([p[1] for p in pieces])
    gen = g / 2
    return gen, np.sum(gen * gen, 1) + c


def design_targets(loop, facets, x1, radius, rays=6, seed=1, res=1500):
    """Impact fragments: a small glass about x1 (inner disk split in rays // 2, then a
    ring of rays sectors); wedges: the rest of the parent split by the rays from x1 to the
    endpoints of each interior facet (one wedge per facet, area only)."""
    rng = np.random.default_rng(seed)
    P, pixel = design.grid(loop, res)
    d = P - x1
    r, th = np.hypot(d[:, 0], d[:, 1]), np.arctan2(d[:, 1], d[:, 0])
    rot = rng.uniform(0, 2 * np.pi)
    j = np.floor(((th - rot) % (2 * np.pi)) / (2 * np.pi) * rays).astype(int)
    inner = r < 0.45 * radius
    impact = np.where(inner, j // 2, rays // 2 + j)
    # the wedge of each pixel: the facet whose angular range from x1 contains it
    wedge = np.full(len(P), -1)
    for e, (a, b) in enumerate(facets):
        ta, tb = np.arctan2(*(a - x1)[::-1]), np.arctan2(*(b - x1)[::-1])
        span = (tb - ta) % (2 * np.pi)
        wedge[((th - ta) % (2 * np.pi)) <= span] = e
    # pixels behind a boundary edge of the plate: the nearest wedge in angle
    lab = np.where(r < radius, len(facets) + impact, wedge)
    ok = lab >= 0
    C, A, inv = design.measure(P[ok], pixel, lab[ok])
    labels = np.unique(lab[ok])
    return labels, C, A, (P[ok], inv), len(facets)


def evaluate(theta, facets, nimpact, loop):
    m = len(facets)
    pieces = [facet_piece(a, b, np.exp(theta[e])) for e, (a, b) in enumerate(facets)]
    for j in range(nimpact):
        g = theta[m + 3 * j:m + 3 * j + 2]
        pieces.append((g, theta[m + 3 * j + 2]))
    gen, lam = pieces_to_sites(pieces)
    res = cells.solve("diagram", gen, domain=loop, warm={"generators": gen, "shiftedWeights": lam})
    return res, pieces


def fit(loop, facets, x1, targetsV, targetsC, nimpact):
    """Least-squares fit of the rule's parameters to the targets: all areas, and the
    centroids of the impact fragments."""
    m = len(facets)
    # start: a star with apex x1 (phi(x1) = -1 for every facet piece), and impact pieces
    # tilted towards their target centroids, cutting a small cluster about x1
    theta0 = []
    slopes = []
    for a, b in facets:
        t = (b - a) / np.linalg.norm(b - a)
        nout = np.array([t[1], -t[0]])
        mu = 1.0 / abs(nout @ (x1 - a))
        theta0.append(np.log(mu))
        slopes.append(mu)
    s = min(slopes)
    rho = np.sqrt(np.sum(targetsV[m:]) / np.pi)
    for j in range(nimpact):
        u = targetsC[m + j] - x1
        u = u / (np.linalg.norm(u) + 1e-12)
        gam = 0.5 * s
        g = gam * u
        c = -1.0 + (s - gam) * rho * 0.8 - g @ x1
        theta0 += [g[0], g[1], c]
    theta0 = np.array(theta0)
    scale = np.sqrt(targetsV)
    inner_v = np.array([a for a, b in facets] + [b for a, b in facets])

    def resid(theta):
        res, pieces = evaluate(theta, facets, nimpact, loop)
        if not res["ok"]:
            return np.full(len(targetsV) + 2 * nimpact + nimpact * len(inner_v), 10.0)
        rv = (res["volumes"] - targetsV) / targetsV
        rc = ((res["centroids"][m:] - targetsC[m:]) / scale[m:, None]).ravel()
        # the impact pieces must be below the facet pieces on the interior facets
        pen = []
        for j in range(nimpact):
            g, c = pieces[m + j]
            pen += list(np.maximum(0.0, inner_v @ g + c) * 10)
        return np.concatenate([rv, rc, pen])

    sol = least_squares(resid, theta0, diff_step=1e-6, max_nfev=400, xtol=1e-12, ftol=1e-12)
    res, pieces = evaluate(sol.x, facets, nimpact, loop)
    return sol, res, pieces


def fit_dual(loop, facets, x1, targetsV, targetsC, nimpact):
    """Maximize the joint dual restricted to the rule's family; returns the result, the
    cells and the pieces."""
    m = len(facets)
    lines = []
    for a, b in facets:
        t = (b - a) / np.linalg.norm(b - a)
        nout = np.array([t[1], -t[0]])
        lines.append((nout, -nout @ a))  # d_e(x) = nout.x + c
    # start: the star with apex x1 (d_e(x1) mu_e = -1), and impact pieces just above it at x1
    mu0 = np.array([1.0 / abs(nl @ x1 + c) for nl, c in lines])
    s = mu0.min()
    rho = np.sqrt(np.sum(targetsV[m:]) / np.pi)
    th0 = list(mu0)
    for j in range(nimpact):
        u = targetsC[m + j] - x1
        u = u / (np.linalg.norm(u) + 1e-12)
        g = 0.5 * s * u
        th0 += [g[0], g[1], -1.0 + 0.4 * s * rho - g @ x1]
    th0 = np.array(th0)

    def pieces_of(th):
        out = [(th[e] * lines[e][0], th[e] * lines[e][1]) for e in range(m)]
        out += [(th[m + 3 * j:m + 3 * j + 2], th[m + 3 * j + 2]) for j in range(nimpact)]
        return out

    def negH(th):
        pieces = pieces_of(th)
        gen, lam = pieces_to_sites(pieces)
        res = cells.solve("diagram", gen, domain=loop, warm={"generators": gen, "shiftedWeights": lam})
        V, C = res["volumes"], res["centroids"]
        H, grad = 0.0, np.zeros_like(th)
        for k, (g, c) in enumerate(pieces):
            H += targetsV[k] * (g @ targetsC[k] + c) - V[k] * (g @ C[k] + c)
        for e, (nl, c) in enumerate(lines):
            grad[e] = targetsV[e] * (nl @ targetsC[e] + c) - V[e] * (nl @ C[e] + c)
        for j in range(nimpact):
            k = m + j
            grad[k + 2 * j:k + 2 * j + 2] = targetsV[k] * targetsC[k] - V[k] * C[k]
            grad[k + 2 * j + 2] = targetsV[k] - V[k]
        return -H, -grad

    # H is positively homogeneous in the pieces (the global scale is a null mode): fix the
    # scale with mu_0, and add a proximal term tau/2 |th - centre|^2 (scaled by the start),
    # moving the centre to each solution (proximal point iterations on the concave H)
    free = np.arange(1, len(th0))
    scl = np.maximum(np.abs(th0[free]), 1e-3 * np.abs(th0).max())
    tau = 1e-3 * targetsV.sum() / np.mean(scl ** 2) * np.mean(np.abs(th0)) ** 0
    bounds = [(1e-6, None)] * (m - 1) + [(None, None)] * (3 * nimpact)
    centre = th0[free].copy()
    evals = 0
    for outer in range(30):
        def f(z, centre=centre):
            th = th0.copy()
            th[free] = z
            v, g = negH(th)
            dz = (z - centre) / scl
            return v + 0.5 * tau * dz @ dz, g[free] + tau * dz / scl
        sol = minimize(f, centre, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 500, "ftol": 1e-15, "gtol": 1e-14})
        evals += sol.nfev
        step = np.max(np.abs(sol.x - centre) / scl)
        centre = sol.x
        if step < 1e-7:
            break
    th = th0.copy()
    th[free] = centre
    sol.x, sol.nfev, sol.message = th, evals, "%d proximal iterations" % (outer + 1)
    pieces = pieces_of(sol.x)
    gen, lam = pieces_to_sites(pieces)
    res = cells.solve("diagram", gen, domain=loop, warm={"generators": gen, "shiftedWeights": lam})
    return sol, res, pieces, lines


def _shared_segment(P, Q, tol=1e-9):
    """The common edge of two adjacent convex polygons (their two shared vertices)."""
    common = [p for p in P if np.min(np.linalg.norm(Q - p, axis=1)) < tol]
    if len(common) < 2:
        return None
    common = np.array(common)
    d = common[:, None, :] - common[None, :, :]
    i, j = np.unravel_index(np.argmax(np.sum(d * d, 2)), (len(common), len(common)))
    return common[i], common[j]


def fit_newton(loop, facets, x1, targetsV, targetsC, nimpact, max_iter=100, tol=1e-10):
    """Damped Newton on the joint dual restricted to the rule's family (the facet
    Laplacian of the lifted functions, mapped through the family's linear map), with mu_0
    held fixed (the global scale). Returns (theta, sub-diagram, pieces, lines, iterations)."""
    m = len(facets)
    lines = []
    for a, b in facets:
        t = (b - a) / np.linalg.norm(b - a)
        nout = np.array([t[1], -t[0]])
        lines.append((nout, -nout @ a))
    nk = m + nimpact
    nth = m + 3 * nimpact
    # the linear map from theta to the lifted coefficients z_k = (beta_k, alpha_k)
    J = np.zeros((3 * nk, nth))
    for e, (nl, c) in enumerate(lines):
        J[3 * e:3 * e + 3, e] = [nl[0], nl[1], c]
    for j in range(nimpact):
        k = m + j
        J[3 * k:3 * k + 3, m + 3 * j:m + 3 * j + 3] = np.eye(3)
    mu0 = np.array([1.0 / abs(nl @ x1 + c) for nl, c in lines])
    s = mu0.min()
    rho = np.sqrt(np.sum(targetsV[m:]) / np.pi)
    # start: the star cone with apex x1 (value -1), and, where the impact pieces cut it
    # (about the disk of radius rho), the lifted Voronoi diagram of the impact targets,
    # flattened (kappa) so that every impact cell is nonempty
    th = list(mu0)
    # the cluster region must reach rho on the steepest side of the cone (delta), the impact
    # pieces must stay below the cone on every facet (delta + 2 kappa rho D < 1 for the
    # farthest facet D), and the Voronoi tilt kappa only needs to separate the impact cells
    smax = mu0.max()
    D = 1.0 / mu0.min()
    delta = 1.05 * smax * rho
    kappa = min(0.1 * smax / rho, 0.5 * (1 - delta) / (2 * rho * D))
    for j in range(nimpact):
        y = targetsC[m + j] - x1
        g = 2 * kappa * y
        th += [g[0], g[1], -1.0 + delta - kappa * (y @ y) - g @ x1]
    th = np.array(th)
    free = np.arange(1, nth)

    def evaluate(th, hessian=False):
        z = J @ th
        gen = np.stack([z[0::3], z[1::3]], 1) / 2
        lam = np.sum(gen * gen, 1) + z[2::3]
        r = cells.solve("diagram", gen, domain=loop, polygons=hessian,
                        warm={"generators": gen, "shiftedWeights": lam})
        if not r["ok"]:
            return None
        Vv, Cc = r["volumes"], r["centroids"]
        H = 0.0
        gz = np.zeros(3 * nk)
        for k in range(nk):
            b, al = z[3 * k:3 * k + 2], z[3 * k + 2]
            H += targetsV[k] * (b @ targetsC[k] + al) - Vv[k] * (b @ Cc[k] + al)
            gz[3 * k:3 * k + 2] = targetsV[k] * targetsC[k] - Vv[k] * Cc[k]
            gz[3 * k + 2] = targetsV[k] - Vv[k]
        out = {"H": H, "g": J.T @ gz, "res": r, "empty": int(np.sum(Vv < 1e-14))}
        if hessian:
            polys = {}
            for i, l in r["polys"]:
                polys[i] = l
            Hz = np.zeros((3 * nk, 3 * nk))
            for i, j in r["edges"]:
                if i not in polys or j not in polys:
                    continue
                seg = _shared_segment(polys[i], polys[j])
                if seg is None:
                    continue
                a, b = seg
                L = np.linalg.norm(b - a)
                # int_seg X X^T ds, X = (x, y, 1): Simpson on the linear segment
                Xa, Xm, Xb = np.append(a, 1), np.append((a + b) / 2, 1), np.append(b, 1)
                M = L / 6 * (np.outer(Xa, Xa) + 4 * np.outer(Xm, Xm) + np.outer(Xb, Xb))
                M /= np.linalg.norm(z[3 * i:3 * i + 2] - z[3 * j:3 * j + 2])
                for (p, q, sg) in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                    Hz[3 * p:3 * p + 3, 3 * q:3 * q + 3] -= sg * M  # Hessian of -int max a
            out["Hess"] = J.T @ Hz @ J
        return out

    cur = evaluate(th, hessian=True)
    mu_damp = 1e-6
    it = 0
    for it in range(max_iter):
        g = cur["g"][free]
        resid = max(np.max(np.abs(cur["res"]["volumes"] - targetsV) / targetsV),
                    np.max(np.abs(g)) / targetsV.sum())
        if resid < tol:
            break
        N = -cur["Hess"][np.ix_(free, free)]
        D = np.diag(np.maximum(np.diag(N), 1e-14 * np.max(np.diag(N))))
        while True:
            step = np.linalg.solve(N + mu_damp * D, g)
            trial = th.copy()
            trial[free] += step
            if trial[:m].min() > 0:
                new = evaluate(trial, hessian=True)
                if new is not None and new["empty"] == 0 and new["H"] >= cur["H"] + 1e-4 * g @ step * 0:
                    if new["H"] > cur["H"] - 1e-15 * abs(cur["H"]):
                        th, cur = trial, new
                        mu_damp = max(mu_damp / 3, 1e-12)
                        break
            mu_damp *= 4
            if mu_damp > 1e12:
                break
        if mu_damp > 1e12:
            break
    z = J @ th
    pieces = [(z[3 * k:3 * k + 2], z[3 * k + 2]) for k in range(nk)]
    return th, cur["res"], pieces, lines, it


def embed(coarse_gen, coarse_lam, I, pieces, eps):
    pI, lI = coarse_gen[I], coarse_lam[I]
    others = [k for k in range(len(coarse_gen)) if k != I]
    gens = [coarse_gen[k] for k in others]
    lams = [coarse_lam[k] for k in others]
    for g, c in pieces:
        p = pI + eps * g / 2
        gens.append(p)
        lams.append(p @ p + (-pI @ pI + lI) + eps * c)
    return np.array(gens), np.array(lams), others


def refine_in_place(gen, lam, vol, polys, I, x1, radius, rays, label):
    loop = ccw(polys[I])
    facets = interior_facets(loop, plate_edge)
    labels, C, A, _, m = design_targets(loop, facets, x1, radius, rays=rays)
    nimpact = len(labels) - m
    assert np.all(labels[:m] == np.arange(m)), "every facet needs a wedge"
    th, sub, pieces, lines, its = fit_newton(loop, facets, x1, A, C, nimpact)
    ev = np.abs(sub["volumes"] - A) / A
    ec = np.linalg.norm(sub["centroids"][m:] - C[m:], axis=1) / np.sqrt(A[m:])
    mom = [abs(sub["volumes"][e] * (nl @ sub["centroids"][e] + c) - A[e] * (nl @ C[e] + c)) /
           (A[e] * np.sqrt(A[e])) for e, (nl, c) in enumerate(lines)]
    print("%s: parent %d, %d wedges + %d impact fragments; restricted H, %d Newton iterations:" % (
        label, I, m, nimpact, its))
    print("  impact fragments: area error max %.1e, centroid error rms %.1e; wedges: moment error max %.1e, "
          "area error max %.2f" % (ev[m:].max(), np.sqrt(np.mean(ec ** 2)), max(mom), ev[:m].max()))
    eps = 1e-2
    for _ in range(40):
        g2, l2, others = embed(gen, lam, I, pieces, eps)
        res = cells.solve("diagram", g2, domain=PLATE, polygons=True,
                          warm={"generators": g2, "shiftedWeights": l2})
        err = np.max(np.abs(res["volumes"][:len(others)] - vol[others]) / vol[others]) if res["ok"] else np.inf
        if err < 1e-9:
            break
        eps *= 0.5
    kids = res["volumes"][len(others):]
    print("  embedded with eps %.2g: other fragments unchanged to %.1e; children tile the parent to %.1e" % (
        eps, err, abs(kids.sum() / vol[I] - 1)))
    return res, others, m, nimpact, C, A


def facet_distance(loop, x):
    return min(abs((np.array([(b - a)[1], -(b - a)[0]]) / np.linalg.norm(b - a)) @ (x - a))
               for a, b in interior_facets(ccw(loop), plate_edge))


def main():
    # a fracture of the plate into 24 fragments with prescribed areas (one power diagram)
    coarse = R.coarse_diagram()
    gen, lam, vol = coarse["generators"], coarse["shiftedWeights"], coarse["volumes"]
    polys = R.polys_of(coarse)
    n = len(vol)
    interior = [J for J, l in polys.items() if not any(R.on_boundary(v) for v in l)]
    I = max(interior, key=lambda k: vol[k])
    x1 = coarse["centroids"][I]
    rad = min(0.3 * np.sqrt(vol[I]), 0.4 * facet_distance(polys[I], x1))
    res1, others1, m1, ni1, _, _ = refine_in_place(gen, lam, vol, polys, I, x1, rad, 6, "level 1")

    # recursion: refine the largest impact fragment again, about its centroid
    polys1 = R.polys_of(res1)
    kids = np.arange(len(others1) + m1, len(others1) + m1 + ni1)
    K = int(kids[np.argmax(res1["volumes"][kids])])
    x2 = res1["centroids"][K]
    rad2 = min(0.3 * np.sqrt(res1["volumes"][K]), 0.4 * facet_distance(polys1[K], x2))
    res2, others2, m2, ni2, _, _ = refine_in_place(res1["generators"], res1["shiftedWeights"], res1["volumes"],
                                                   polys1, K, x2, rad2, 4, "level 2")

    fig, axes = plt.subplots(1, 3, figsize=(13, 2.9))
    loop = polys[I]
    lo, hi = loop.min(0) - 0.12, loop.max(0) + 0.12
    for ax, res, new, title in [(axes[0], coarse, [], "fracture (one power diagram)"),
                                (axes[1], res1, list(range(len(others1), len(res1["volumes"]))),
                                 "impact: same diagram, neighbours unchanged"),
                                (axes[2], res2, list(range(len(others2), len(res2["volumes"]))),
                                 "second impact (recursion)")]:
        for i, l in res["polys"]:
            ax.add_patch(Polygon(l, fc=(1.0, 0.65, 0.3) if i in new else "0.88", ec="k", lw=0.5))
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title, fontsize=9)
    axes[1].plot(*x1, "*", c="gold", mec="k", ms=8, mew=0.5)
    axes[2].plot(*x2, "*", c="gold", mec="k", ms=8, mew=0.5)
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, "runs"), exist_ok=True)
    fig.savefig(os.path.join(HERE, "runs", "impact.pdf"))
    fig.savefig(os.path.join(HERE, "runs", "impact.png"), dpi=130)


if __name__ == "__main__":
    main()
