#!/usr/bin/env python3
"""GM (and PP0 for reference) on the Beltrami flow of Gallouet & Merigot (2018, sec. 5.2): the steady field
v = U (-cos(pi x) sin(pi y), sin(pi x) cos(pi y)) on [-1/2, 1/2]^2, U = 1, from a centroidal equal-volume
power diagram (their sec. 5.1.1) with V0 = v0(M0) (their sec. 5.1.2). Their run: N = 900, tau = 1/50,
eps = 0.1, 50 steps (t = 1).

Every run: runPP2D --integrator gm --stiffness 1/eps^2 (symplectic Euler, their (1.11)), or
--integrator powerparticles --sigma 1 --fdiagram (PP0), with no substeps (cfl 1e9), volume tolerance
1e-8, one thread. For each run: the relative rms velocity error against the steady field and K(t)/K(0) at
every frame, the Hamiltonian H = K + potential of energy.csv, and the gaps of the diagram of each step.
With --alpha A > 0, GMa: --gadiagram --alpha A (the diagram of G_alpha, force kappa (1 + alpha) (c - q)).

  PP_RUNPP2D=build-det/runPP2D external/bourne/.venv/bin/python experiments/pp2d/gm-check/run_beltrami.py \
      --pp experiments/pp2d/gm-check/beltrami_900.pp --eps 0.1 --dt 0.02 --t-end 1 [--pp0] [--out DIR]
"""
import argparse
import csv
import glob
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
BIN = os.environ.get("PP_RUNPP2D", os.path.join(ROOT, "build", "runPP2D"))
DOMAIN = os.path.join(ROOT, "experiments", "pp2d", "yesweights", "square.line")


def beltrami(x, U):
    a, b = np.pi * x[:, 0], np.pi * x[:, 1]
    return U * np.c_[-np.cos(a) * np.sin(b), np.sin(a) * np.cos(b)]


def gresho(x, U=1.0):
    """The Gresho vortex in the disk of radius 1/2 (make_disk_gresho.py), largest speed U."""
    r = np.hypot(x[:, 0], x[:, 1])
    s = np.where(r < 0.2, 5 * r, np.where(r < 0.4, 2 - 5 * r, 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        e = np.where(r[:, None] > 0, np.c_[-x[:, 1], x[:, 0]] / r[:, None], 0.0)
    return U * s[:, None] * e


FIELD = [beltrami]  # --field


def velocity_error(path, U):
    a = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 1, 2, 3, 8))
    q, v, V = a[:, :2], a[:, 2:4], a[:, 4]
    ve = FIELD[0](q, U)
    return np.sqrt((V[:, None] * (v - ve) ** 2).sum() / (V[:, None] * ve ** 2).sum())


def run(pp, out, dt, t_end, eps, every, alpha=0.0, domain=DOMAIN, extra=()):
    os.makedirs(out, exist_ok=True)
    param = os.path.join(out, "param.txt")
    with open(param, "w") as f:
        f.write("dt: %r\ncap_tol: 1e-6\ncap_max_iters: 5\ncfl: 1e9\n" % dt)
    steps = int(round(t_end / dt))
    cmd = [BIN, domain, pp, param, out, "--frames", str(steps), "--csv-every", str(every), "--volumetol", "1e-8",
           "--lloydtol", "1e-6", "--threads", "1"]
    cmd += (["--integrator", "gm", "--stiffness", repr(1.0 / eps ** 2)] if eps else
            ["--integrator", "powerparticles", "--sigma", "1", "--fdiagram"])
    if eps and alpha > 0:
        cmd += ["--gadiagram", "--alpha", repr(alpha)]
    cmd += list(extra)
    if not os.path.exists(os.path.join(out, "energy.csv")):
        with open(out + ".log", "w") as log:
            log.write(" ".join(cmd) + "\n")
            log.flush()
            subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)


def summarize(out, dt, U, h):
    """Per run: t, K, H (energy.csv: total = K + the potential of the scheme), the gaps of the diagram used by
    each step (rms sqrt(R / |Omega|) and largest, in h), the velocity errors of the frames, the solve time."""
    rows = list(csv.DictReader(open(os.path.join(out, "energy.csv"))))
    col = lambda k: np.array([float(r[k]) for r in rows])
    t, K, H = col("t"), col("kinetic"), col("total")
    rms, big = np.sqrt(col("centroidResidual")[1:]) / h, col("maxCentroidGap")[1:] / h
    frames = sorted(glob.glob(os.path.join(out, "frame_*.csv")))
    err = [(int(os.path.basename(p)[6:10]) * dt, velocity_error(p, U)) for p in frames]
    tm = os.path.join(out, "timing.csv")
    T = np.loadtxt(tm, delimiter=",", skiprows=1, ndmin=2) if os.path.exists(tm) else np.full((1, 3), np.nan)
    fb = col("fallback")[1:] if "fallback" in rows[0] else np.zeros(len(rows) - 1)
    return t, K, H, rms, big, err, 1e3 * T[:, 2].mean(), np.mean(fb > 0)


def frame_every(t_end, dt, target):
    """A csv interval near target / dt that divides the number of steps, so that the last step has a frame."""
    steps = int(round(t_end / dt))
    k = max(1, int(round(target / dt)))
    while steps % k:
        k -= 1
    return k


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pp", required=True)
    ap.add_argument("--eps", nargs="*", type=float, default=[0.1])
    ap.add_argument("--alpha", nargs="*", type=float, default=[0.0], help="0: GM; > 0: GMa (--gadiagram)")
    ap.add_argument("--dt", nargs="+", type=float, default=[0.02])
    ap.add_argument("--t-end", type=float, default=1.0)
    ap.add_argument("--U", type=float, default=1.0)
    ap.add_argument("--pp0", action="store_true", help="also run PP0")
    ap.add_argument("--frame-every", type=float, default=0.1)
    ap.add_argument("--domain", default=DOMAIN, help="the .line of the domain (default the square)")
    ap.add_argument("--field", choices=["beltrami", "gresho"], default="beltrami", help="the exact steady field")
    ap.add_argument("--extra", nargs="*", default=[], help="more runPP2D options, e.g. --fallback (also tags the run)")
    ap.add_argument("--out", default=os.path.join(HERE, "runs"))
    a = ap.parse_args()
    FIELD[0] = gresho if a.field == "gresho" else beltrami
    name = os.path.splitext(os.path.basename(a.pp))[0]
    vols = [float(line.split()[1]) for line in open(a.pp) if line.startswith("<targetVol")]
    n = len(vols)
    h = np.sqrt(sum(vols) / n)
    print("N = %d, h = %.4f; gaps of the diagram used by each step, in h (rms: mean over the steps; largest: max)" % (n, h))
    print("| run | dt | eps | eps/h | alpha | t reached | rms gap | largest gap | vel. err. (end) | max vel. err. | K(end)/K(0) | H drift | solve ms/step | fallback steps |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    jobs = [(dt, 0.0, 0.0) for dt in a.dt] if a.pp0 else []
    jobs += [(dt, eps, al) for dt in a.dt for eps in a.eps for al in a.alpha]
    for dt, eps, al in jobs:
        tag = "pp0" if eps == 0 else ("gm-eps%g" % eps if al == 0 else "gma-eps%g-alpha%g" % (eps, al))
        tag += "".join(x.replace("-", "_") for x in a.extra)
        out = os.path.join(a.out, name, "dt%g" % dt, tag)
        run(a.pp, out, dt, a.t_end, eps, frame_every(a.t_end, dt, a.frame_every), al, os.path.abspath(a.domain), a.extra)
        t, K, H, rms, big, err, ms, fb = summarize(out, dt, a.U, h)
        meth = "PP0" if eps == 0 else ("GM" if al == 0 else "GMa")
        print("| %s | %g | %s | %s | %s | %.2f | %.4f | %.3f | %.3f | %.3f | %.3f | %.1e | %.0f | %.0f%% |" % (
            meth, dt, "-" if eps == 0 else "%g" % eps, "-" if eps == 0 else "%.1f" % (eps / h), "-" if al == 0 else "%g" % al,
            t[-1], rms.mean(), big.max(), err[-1][1] if err else np.nan, max(v for _, v in err) if err else np.nan,
            K[-1] / K[0], (H[-1] - H[0]) / H[0], ms, 100 * fb), flush=True)


if __name__ == "__main__":
    main()
