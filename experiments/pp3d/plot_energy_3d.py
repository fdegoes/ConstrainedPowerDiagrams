#!/usr/bin/env python3
"""Total energy E = kinetic + gravitational of each frame of the 3D free-surface runs, PP (alpha = 0) against
PPa (alpha = 8), without and with viscosity, one panel per scene: E / E_0 over t, with the energy of the fluid at
rest as a flat layer, E_rest / E_0 (stats_pp3d.py), dotted. In the fonts of the paper (acmart).

  python3 experiments/pp3d/plot_energy_3d.py --scene corridor:DIR:VISCOUS_DIR --scene drop:DIR:VISCOUS_DIR --out FILE
writes FILE.pdf and FILE.png.
"""
import argparse
import csv
import os

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import stats_pp3d  # noqa: E402

plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7})
plt.rcParams["text.usetex"] = True
plt.rcParams["text.latex.preamble"] = r"\usepackage[tt=false, type1=true]{libertine}\usepackage[libertine]{newtxmath}"
INK, GRID, BLUE = "#2b2a27", "#e4e2dc", "#2a78d6"
RUNS = (("pp", "$\\alpha = 0$", INK, 1.0), ("ppa8", "$\\alpha = 8$", BLUE, 1.2))


def energy(d):
    rows = list(csv.DictReader(open(os.path.join(d, "energy.csv"))))
    t = np.array([float(r["t"]) for r in rows])
    return t, np.array([float(r["kinetic"]) + float(r["gravity"]) for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scene", action="append", required=True, help="NAME:DIR:VISCOUS_DIR")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fig, axes = plt.subplots(1, len(a.scene), figsize=(7.0, 2.0))
    for ax, spec in zip(np.atleast_1d(axes), a.scene):
        name, d, dv = spec.split(":")
        rest = stats_pp3d.scene_of(os.path.join(d, "pp"))["E_rest"]
        e0 = None
        for r, label, color, lw in RUNS:
            for directory, ls, suffix in ((d, "-", ""), (dv, (0, (4, 2)), ", viscous")):
                t, E = energy(os.path.join(directory, r))
                e0 = e0 or E[0]
                ax.plot(t, E / e0, color=color, lw=lw, ls=ls, label=label + suffix)
        ax.axhline(rest / e0, color=INK, lw=0.6, ls=(0, (1, 2)))
        ax.text(0.01 * t[-1], rest / e0, "at rest", ha="left", va="bottom", fontsize=7, color=INK)
        ax.set_xlim(0, t[-1])
        ax.set_xlabel("$t$", labelpad=1)
        ax.set_title(name, fontsize=8, color=INK, loc="left")
        ax.grid(True, color=GRID, lw=0.6)
        ax.tick_params(colors=INK)
        for s in ax.spines.values():
            s.set_color(GRID)
    np.atleast_1d(axes)[0].set_ylabel("$E / E_0$")
    np.atleast_1d(axes)[-1].legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    for ext in (".pdf", ".png"):
        fig.savefig(a.out + ext, dpi=300, bbox_inches="tight")
    print("wrote %s.pdf, %s.png" % (a.out, a.out))


if __name__ == "__main__":
    main()
