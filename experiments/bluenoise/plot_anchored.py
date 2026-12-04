#!/usr/bin/env python3
"""Figures of the anchored Lloyd test (run_anchored.py).

  anchored-tradeoff.png  structure (fraction of hexagons, psi6) against quality
                         (NSM, quadrature error on half-planes): fixed points of
                         every alpha (seed means) and the alpha = 0 trajectories
                         (early-stopped Lloyd), per family, plus the input
  anchored-spectra.png   radial power and anisotropy, g(r), per alpha (seed 0)
  anchored-cells.png     the points of seed 0 for a few alphas

  external/bourne/.venv/bin/python experiments/bluenoise/plot_anchored.py [--runs DIR]
"""

import argparse
import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics as M  # noqa: E402

FAM = {"volume": ("exact volumes (BNOT at $\\alpha = 0$)", "#1f6fb4"), "voronoi": ("Voronoi (CVT at $\\alpha = 0$)", "#c2571a"),
       "jitter": ("jittered capacities $\\tau$ [Xin et al. 2016]", "#3a8a3a")}


def load(dirs):
    rows, seen = [], set()
    for d in dirs:
        if not os.path.exists(os.path.join(d, "metrics.csv")):
            continue
        for r in csv.DictReader(open(os.path.join(d, "metrics.csv"))):
            # the first directory wins for runs repeated in several
            key = (r["family"], r["alpha"], r["seed"], r["iteration"])
            if key not in seen:
                seen.add(key)
                rows.append(r)
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except ValueError:
                pass
    return rows


def tradeoff(rows, out):
    pairs = [("nsm_inner", "hex"), ("nsm_inner", "psi6_local"), ("quad_half", "hex"), ("quad_gauss", "hex")]
    labels = {"nsm_inner": "NSM (interior cells)", "hex": "fraction of hexagons", "psi6_local": "mean local $|\\psi_6|$",
              "quad_half": "RMS error, half-planes", "quad_gauss": "RMS error, Gaussians"}
    fig, axs = plt.subplots(1, len(pairs), figsize=(4.2 * len(pairs), 3.8))
    for ax, (xk, yk) in zip(axs, pairs):
        for fam, (name, col) in FAM.items():
            fin = defaultdict(list)
            traj = defaultdict(list)
            for r in rows:
                if r["family"] != fam or str(r["status"]).startswith("failed"):
                    continue
                if r["final"] == 1:
                    fin[r["alpha"]].append((r[xk], r[yk]))
                if r["alpha"] == 0:
                    traj[r["iteration"]].append((r[xk], r[yk]))
            al = sorted(fin)
            if al:
                P = np.array([np.mean(fin[a], 0) for a in al])
                ax.plot(P[:, 0], P[:, 1], "o-", color=col, label=name + ", fixed points over $\\alpha$")
                for a, p in zip(al, P):
                    ax.annotate("%g" % a, p, fontsize=7, xytext=(3, 3), textcoords="offset points", color=col)
            it = sorted(traj)
            if it:
                T = np.array([np.mean(traj[i], 0) for i in it])
                ax.plot(T[:, 0], T[:, 1], ":", marker=".", color=col, alpha=0.6, label=name + ", $\\alpha = 0$ iterations")
                ax.plot(*T[0], "k*", ms=10, label="first Lloyd step from the input (= fixed point at $\\alpha = 1$)" if fam == "volume" else None)
        ax.set_xlabel(labels[xk])
        ax.set_ylabel(labels[yk])
        if xk.startswith("quad"):
            ax.set_xscale("log")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def spectra(runs, rows, out, seed=0):
    alphas = sorted({r["alpha"] for r in rows})
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    for row, fam in enumerate(["volume", "voronoi"]):
        cmap = plt.get_cmap("viridis")
        for j, a in enumerate(alphas):
            path = os.path.join(runs, "%s-a%g-s%d.npz" % (fam, a, seed))
            if not os.path.exists(path):
                continue
            d = np.load(path)
            if not len(d["points"]):
                continue  # failed run
            x = d["points"][-1]
            col = cmap(j / max(1, len(alphas) - 1))
            f, P, an = M.spectrum(x)
            axs[row, 0].plot(f, P, color=col, lw=1, label="$\\alpha = %g$" % a)
            axs[row, 1].plot(f, an, color=col, lw=1)
            r, g = M.pair_corr(x)
            axs[row, 2].plot(r, g, color=col, lw=1)
        x0 = np.load(os.path.join(runs, "%s-a0-s%d.npz" % (fam, seed)))["q0"]
        f, P, an = M.spectrum(x0)
        axs[row, 0].plot(f, P, "k--", lw=1, label="input")
        axs[row, 1].plot(f, an, "k--", lw=1)
        r, g = M.pair_corr(x0)
        axs[row, 2].plot(r, g, "k--", lw=1)
        axs[row, 0].set_title(FAM[fam][0])
        axs[row, 0].set_xlabel("frequency / $\\sqrt{n}$")
        axs[row, 0].set_ylabel("radial power")
        axs[row, 1].set_xlabel("frequency / $\\sqrt{n}$")
        axs[row, 1].set_ylabel("anisotropy (dB)")
        axs[row, 2].set_xlabel("$r$ / hexagonal spacing")
        axs[row, 2].set_ylabel("$g(r)$")
        axs[row, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def cells(runs, out, seed=0, show=(0, 0.25, 1, 4)):
    fig, axs = plt.subplots(2, len(show) + 1, figsize=(3 * (len(show) + 1), 6.2))
    for row, fam in enumerate(["volume", "voronoi"]):
        x0 = np.load(os.path.join(runs, "%s-a0-s%d.npz" % (fam, seed)))["q0"]
        axs[row, 0].plot(*x0.T, "k.", ms=1.5)
        axs[row, 0].set_title("input", fontsize=9)
        for ax, a in zip(axs[row, 1:], show):
            path = os.path.join(runs, "%s-a%g-s%d.npz" % (fam, a, seed))
            if os.path.exists(path) and len(np.load(path)["points"]):
                ax.plot(*np.load(path)["points"][-1].T, ".", color=FAM[fam][1], ms=1.5)
            ax.set_title("%s, $\\alpha = %g$" % (fam, a), fontsize=9)
        for ax in axs[row]:
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(out, dpi=200)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(HERE, "runs"))
    ap.add_argument("--extra", nargs="*", default=[os.path.join(HERE, "runs-jitter"), os.path.join(HERE, "runs-chain")], help="more run directories (metrics only)")
    args = ap.parse_args()
    rows = load([args.runs] + args.extra)
    tradeoff(rows, os.path.join(args.runs, "anchored-tradeoff.png"))
    spectra(args.runs, rows, os.path.join(args.runs, "anchored-spectra.png"))
    cells(args.runs, os.path.join(args.runs, "anchored-cells.png"))


if __name__ == "__main__":
    main()
