#!/usr/bin/env python3
"""Grains with subgrains: recovering a two-scale microstructure that is a reducible power
diagram (experiments/reducible/NOTE.md, sections 3-6).

Ground truth: a power diagram of the plate [0, 2] x [0, 1] with ~30 grains (prescribed
log-normal areas), each grain subdivided by the rule (rule.py): one boundary-layer
subgrain (wedge) per grain edge, with random slopes mu_e, and 2-4 interior subgrains, all
embedded at once with the closed-form eps, so that the whole is one power diagram that
reduces to the grains.

Measurements: the area and centroid of every subgrain and the grain it belongs to, with
multiplicative area noise and centroid noise of sigma times the subgrain size.

Recovery (ours, two scales):
  (a) grains: the joint dual H (H_alpha if H fails) on the grouped measurements (grain
      area = sum of its subgrains' areas, grain centroid = their area-weighted mean);
  (b) subgrains: in each fitted grain, Rule.solve on the subgrain measurements (interior:
      area and centroid; wedges: matched to the fitted grain's edges, moment only), then
      all grains embedded at once.
Alternatives, on all subgrain measurements at once: our global H_alpha (sites at the
targets, the paper's fitting) and prescribed areas at the measured centroids (F).

Metrics against the truth: subgrain area error (relative) and centroid error (/ sqrt of
the true area), the fraction of the domain in the right grain and in the right subgrain,
and the grain areas of the cells grouped by grain (every result is the power diagram of
its sites; the question is whether it reduces to the grains). The ground truth is
certified by Maxwell-Cremona (stress.py): stress space dimension 1 + number of grains.

Writes runs/subgrains/sigma<s>.png and summary.txt. Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/subgrains.py [--grains 30]
"""

import argparse
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
sys.path.insert(0, os.path.join(HERE, "..", "fracture"))
import cells  # noqa: E402
import refine as R  # noqa: E402
import stress as T  # noqa: E402
from rule import Rule  # noqa: E402
from subdivide import ccw, clean  # noqa: E402

PLATE = R.PLATE
OUT = os.path.join(HERE, "runs", "subgrains")


def polys_of(res):
    out = {}
    for i, l in res["polys"]:
        out[i] = l
    return out


def embed(coarse, pieces):
    """One flat set of sites: cell I with pieces (rows g_x, g_y, c) becomes its children,
    p = p_I + eps g / 2; cells without pieces stay. eps from the closed form over the
    facets of the coarse diagram."""
    gen, lam = coarse["generators"], coarse["shiftedWeights"]
    eps = np.inf
    for i, j in coarse["edges"]:
        nrm = (gen[j] - gen[i]) / np.linalg.norm(gen[j] - gen[i])
        si = max(pieces[i][:, :2] @ nrm) if i in pieces else 0.0
        sj = max(-pieces[j][:, :2] @ nrm) if j in pieces else 0.0
        if si + sj > 0:
            eps = min(eps, 2 * np.linalg.norm(gen[i] - gen[j]) / (si + sj))
    eps = 0.5 * eps if np.isfinite(eps) else 1.0
    G, L, par = [], [], []
    for I in range(len(gen)):
        rows = pieces.get(I, np.zeros((1, 3)))
        for g0, g1, c in rows:
            p = gen[I] + eps * np.array([g0, g1]) / 2
            G.append(p)
            L.append(p @ p + (-gen[I] @ gen[I] + lam[I]) + eps * c)
            par.append(I)
    G, L, par = np.array(G), np.array(L), np.array(par)
    res = cells.solve("diagram", G, domain=PLATE, polygons=True, warm={"generators": G, "shiftedWeights": L})
    return res, par, eps


def make_truth(n_grains, rng):
    q = np.column_stack([2 * rng.random(n_grains), rng.random(n_grains)])
    V = rng.lognormal(0, 0.4, n_grains)
    coarse = cells.solve("F", q, V, domain=PLATE, polygons=True)
    assert coarse["ok"], coarse["stderr"]
    polys = polys_of(coarse)
    pieces, kids = {}, {}
    for I, loop in polys.items():
        loop = clean(ccw(loop))
        A = cells.polygon_area(loop)
        cen = coarse["centroids"][I]
        for attempt in range(50):
            nint = int(rng.integers(2, 5))
            rule = Rule(loop, nint)
            dmin = min(abs(n @ cen + c) for n, c in rule.lines)
            seeds = cen + 0.35 * dmin * rng.standard_normal((nint, 2))
            th = rule.start(cen, seeds, np.full(nint, 0.05 * A))
            th[:rule.m] *= np.exp(0.25 * rng.standard_normal(rule.m))
            z = rule.pieces(th)
            # interior pieces must be negative on the boundary (the rule)
            if np.max(z[rule.m:, :2] @ loop.T + z[rule.m:, 2:3]) >= -1e-9:
                continue
            sub = rule.cells(th)
            if sub["ok"] and np.all(sub["volumes"] > 2e-3 * A):
                break
        else:
            raise SystemExit("grain %d: no valid subdivision" % I)
        pieces[I] = z
        kids[I] = {"loop": loop, "m": rule.m, "V": sub["volumes"], "C": sub["centroids"]}
    truth, par, eps = embed(coarse, pieces)
    # the flat diagram reproduces the per-grain subdivisions
    V = np.concatenate([kids[I]["V"] for I in range(n_grains)])
    err = np.max(np.abs(truth["volumes"] - V) / V)
    return coarse, kids, truth, par, eps, err


def measure(kids, sigma, rng):
    meas = {}
    for I, k in kids.items():
        V = k["V"] * np.exp(sigma * rng.standard_normal(len(k["V"])))
        C = k["C"] + sigma * np.sqrt(k["V"])[:, None] * rng.standard_normal(k["C"].shape)
        meas[I] = {"V": V, "C": C, "m": k["m"], "loop": k["loop"]}
    return meas


def fit_grains(meas, n):
    Vg = np.array([meas[I]["V"].sum() for I in range(n)])
    Cg = np.array([meas[I]["V"] @ meas[I]["C"] / meas[I]["V"].sum() for I in range(n)])
    r = cells.solve("H", Cg, Vg, targets=Cg, domain=PLATE, polygons=True, max_iter=400)
    used = "H"
    for a in (100.0, 10.0, -0.99):
        if r["ok"]:
            break
        r = cells.solve("Halpha", Cg, Vg, targets=Cg, alpha=a, domain=PLATE, polygons=True, max_iter=400)
        used = "Halpha %g" % a
    assert r["ok"], r["stderr"]
    return r, used


def match_wedges(true_loop, fit_loop):
    """Map the edges of the fitted grain to the true wedges (by edge midpoint and normal);
    returns for each fitted edge the true wedge index or -1."""
    def feats(loop):
        out = []
        for k in range(len(loop)):
            a, b = loop[k], loop[(k + 1) % len(loop)]
            t = (b - a) / np.linalg.norm(b - a)
            out.append(np.concatenate([(a + b) / 2, 0.3 * np.array([t[1], -t[0]])]))
        return np.array(out)
    Ft, Ff = feats(true_loop), feats(fit_loop)
    cost = np.linalg.norm(Ff[:, None, :] - Ft[None, :, :], axis=2)
    rows, cols = linear_sum_assignment(cost)
    m = -np.ones(len(fit_loop), int)
    m[rows] = cols
    return m


def fit_subgrains(grains, meas, n):
    gpolys = polys_of(grains)
    pieces, maps, fits = {}, {}, []
    for I in range(n):
        if I not in gpolys:
            continue
        loop = clean(ccw(gpolys[I]))
        M = meas[I]
        m_true = M["m"]
        wm = match_wedges(M["loop"], loop)
        nint = len(M["V"]) - m_true
        rule = Rule(loop, nint)
        # targets: wedges from their matched true wedge (or a tiny one at the edge)
        Vb, Cb = [], []
        for e, t in enumerate(wm):
            if t >= 0:
                Vb.append(M["V"][t])
                Cb.append(M["C"][t])
            else:
                a, b = loop[e], loop[(e + 1) % len(loop)]
                Vb.append(1e-3 * M["V"].mean())
                Cb.append(0.9 * (a + b) / 2 + 0.1 * loop.mean(0))
        Vb = np.concatenate([Vb, M["V"][m_true:]])
        Cb = np.vstack([np.array(Cb), M["C"][m_true:]])
        apex = M["C"][m_true:].mean(0)
        th0 = rule.start(apex, Cb[rule.m:], Vb[rule.m:])
        th, sub, res, its = rule.solve(th0, Vb, Cb)
        fits.append(res)
        pieces[I] = rule.pieces(th)
        # child order: fitted edges then interior; truth index of each child (-1: none)
        maps[I] = np.concatenate([wm, m_true + np.arange(nint)])
    return pieces, maps, fits


def evaluate(res, child_truth, truth_index, kids, truth, pts, n, label):
    """Errors against the truth. child_truth[k] = (grain, local truth index or -1) of each
    cell of res; truth_index[(I, t)] = index of that subgrain in the truth diagram."""
    Vt, Ct = truth["volumes"], truth["centroids"]
    ea, ec = [], []
    for k, (I, t) in enumerate(child_truth):
        if t < 0 or (I, t) not in truth_index:
            continue
        j = truth_index[(I, t)]
        ea.append(abs(res["volumes"][k] - Vt[j]) / Vt[j])
        ec.append(np.linalg.norm(res["centroids"][k] - Ct[j]) / np.sqrt(Vt[j]))
    lt = cells.labels(truth, pts)
    lr = cells.labels(res, pts)
    truth_grain = np.array([g for g, _ in truth_index.keys()])[np.argsort(list(truth_index.values()))]
    grain_r = np.array([g for g, _ in child_truth])[lr]
    grain_t = truth_grain[lt]
    sub_t = np.array([truth_index_inv for truth_index_inv in range(len(Vt))])[lt]
    sub_r = np.array([truth_index.get(ct, -1) for ct in child_truth])[lr]
    # reduction to the grains: the cells grouped by grain vs the true grains (area); every
    # result here is the power diagram of its sites, so the question is reducibility
    grouped = np.zeros(n)
    np.add.at(grouped, np.array([g for g, _ in child_truth]), res["volumes"])
    tg = np.zeros(n)
    np.add.at(tg, truth_grain, Vt)
    return {"label": label, "area_med": np.median(ea), "area_max": np.max(ea), "cen_rms": np.sqrt(np.mean(np.square(ec))),
            "grain_ok": np.mean(grain_r == grain_t), "sub_ok": np.mean(sub_r == sub_t),
            "grain_area": np.max(np.abs(grouped - tg) / tg)}


def draw(ax, res, owner, title, cols, grain_edges=None):
    ax.add_collection(PolyCollection([l for _, l in res["polys"]], facecolors=[cols[owner(i) % len(cols)] for i, _ in res["polys"]],
                                     edgecolors="k", linewidths=0.25))
    if grain_edges is not None:
        ax.add_collection(LineCollection(grain_edges, colors="k", linewidths=1.0))
    ax.set_xlim(-0.005, 2.005)
    ax.set_ylim(-0.005, 1.005)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--grains", type=int, default=30)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.0, 0.01, 0.03])
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    n = args.grains
    coarse, kids, truth, tpar, teps, terr = make_truth(n, rng)
    nsub = len(truth["volumes"])
    print("truth: %d grains, %d subgrains; one flat power diagram (eps %.1e) reproducing the per-grain "
          "subdivisions to %.1e" % (n, nsub, teps, terr))
    faces = [T.ccw(l) for _, l in truth["polys"]]
    P, edges = T.build_graph(faces)
    w, dim = T.stress(P, edges)
    print("truth certificate: %s power diagram, stress space dim %d (1 + %d grains expected)" % (
        "a" if w is not None else "NOT a", dim, n))
    truth_index = {}
    k = 0
    for I in range(n):
        for t in range(len(kids[I]["V"])):
            truth_index[(I, t)] = k
            k += 1
    pts = np.random.default_rng(0).random((150000, 2)) * [2, 1]
    lines = []
    rgb = plt.get_cmap("tab20")(np.arange(20))[:, :3] * 0.6 + 0.4
    for sigma in args.sigmas:
        mrng = np.random.default_rng(100 + int(1000 * sigma))
        meas = measure(kids, sigma, mrng)
        grains, used = fit_grains(meas, n)
        pieces, maps, fits = fit_subgrains(grains, meas, n)
        ours, opar, oeps = embed(grains, pieces)
        child_truth = []
        for I in range(n):
            for t in maps.get(I, [-1]):
                child_truth.append((I, int(t)))
        out = [evaluate(ours, child_truth, truth_index, kids, truth, pts, n, "ours (two scales)")]
        # alternatives on all subgrain measurements at once
        Vall = np.concatenate([meas[I]["V"] for I in range(n)])
        Call = np.vstack([meas[I]["C"] for I in range(n)])
        ct_all = [(I, t) for I in range(n) for t in range(len(meas[I]["V"]))]
        best = None
        for a in (100.0, 10.0, -0.99):
            r = cells.solve("Halpha", Call, Vall, targets=Call, alpha=a, domain=PLATE, polygons=True, max_iter=400)
            if r["ok"]:
                best = (a, r)
                break
        if best is not None:
            out.append(evaluate(best[1], ct_all, truth_index, kids, truth, pts, n, "global H_alpha (%g)" % best[0]))
        rF = cells.solve("F", Call, Vall, domain=PLATE, polygons=True)
        if rF["ok"]:
            out.append(evaluate(rF, ct_all, truth_index, kids, truth, pts, n, "prescribed areas (F)"))
        lines.append("sigma %.2f (grains by %s; ours: eps %.1e, subgrain fit median score %.1e):" % (
            sigma, used, oeps, np.median([max(f["int_area"], f["int_centroid"], f["wedge_moment"]) for f in fits])))
        for o in out:
            lines.append("  %-22s area err med %.1e max %.1e | centroid rms %.1e | right grain %.4f, right subgrain %.4f "
                         "| grain areas %.1e" % (o["label"], o["area_med"], o["area_max"], o["cen_rms"],
                                                o["grain_ok"], o["sub_ok"], o["grain_area"]))
        print("\n".join(lines[-len(out) - 1:]))
        # figure
        grain_edges = []
        for _, l in coarse["polys"]:
            grain_edges += [(l[i], l[(i + 1) % len(l)]) for i in range(len(l))]
        fig, axes = plt.subplots(1, 4, figsize=(15, 2.2))
        draw(axes[0], truth, lambda i: tpar[i], "ground truth (%d grains, %d subgrains)" % (n, nsub), rgb, grain_edges)
        draw(axes[1], ours, lambda i: opar[i], "ours: grains, then subgrains", rgb, grain_edges)
        if best is not None:
            gr = np.array([g for g, _ in ct_all])
            draw(axes[2], best[1], lambda i: gr[i], "global H_alpha", rgb, grain_edges)
            draw(axes[3], rF, lambda i: gr[i], "prescribed areas", rgb, grain_edges)
        fig.suptitle("measurement noise sigma = %.2f (thick lines: true grains)" % sigma, fontsize=9, y=1.02)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT, "sigma%.2f.png" % sigma), dpi=170, bbox_inches="tight")
        plt.close(fig)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
