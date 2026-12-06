#!/usr/bin/env python3
"""The 2D splash of Power Particles (de Goes et al. 2015, data/2D/splash, copied to
experiments/pp2d/splash/) with a free surface (Domain::SetFreeSurface(): the cells are clipped by the
balls of radius sqrt(lambda_i), the air particles of the 2015 input are dropped).

dt = 0.01 and gravity 9.8 from param.txt, and its viscosity 0.001 with --viscous (off by default: runPP2D
--no-viscosity, as the runs reported before it was supported); the CFL factor of the substeps is
--cfl (default 0.5, written with param.txt to <out>/param.txt): with the 2015 value 1, the G_alpha solves
of PPa stall (damping failed) at frames 41-164, which no tolerance or --retry avoids.
  pp                Power Particles, sigma = 1, the diagram of F solved at the sites of each step (--fdiagram)
  ppa1 ... ppa8     PPa: sigma = 1, the diagram of G_alpha with alpha = 1, 2, 4, 8, started from the previous
                    diagram (--fdiagram --gadiagram; without --fdiagram it starts from u = 0 and an F solve)
  pp-2015           Power Particles in the order of the 2015 code (weights solved after the advection)
  pp-s0.1, pp-s0.5  Power Particles with sigma = 0.1 (the matching fraction of eps = 3 dt) and 0.5
  gm                Gallouet & Merigot at eps = 3 dt (Levy et al. 2022 with the free surface)
  penalty           the softened integrator, alpha = 1, eps = 3 dt
Each run writes <out>/<run>/ and <out>/<run>.log; complete runs are skipped.

Usage:
  python3 experiments/pp2d/run_splash.py [--out DIR] [--frames N] [--input initial_med.pp] [--cfl C]
      [--jobs J] [--threads T] [--run NAME ...] [--keep-frames] [--csv-every K] [--viscous]
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
BIN = os.path.join(ROOT, "build", "runPP2D")
INPUTS = os.path.join("experiments", "pp2d", "splash")
PP = ["--integrator", "powerparticles", "--sigma", "1"]
PPA = PP + ["--fdiagram", "--gadiagram", "--alpha"]
RUNS = {
    "pp": PP + ["--fdiagram"],
    "pp-2015": PP,
    "ppa1": PPA + ["1"],
    "ppa2": PPA + ["2"],
    "ppa4": PPA + ["4"],
    "ppa8": PPA + ["8"],
    "pp-s0.1": ["--integrator", "powerparticles", "--sigma", "0.1"],
    "pp-s0.5": ["--integrator", "powerparticles", "--sigma", "0.5"],
    "gm": ["--integrator", "gm", "--epsdt", "3"],
    "penalty": ["--integrator", "softened", "--alpha", "1", "--epsdt", "3"],
}


def run(job):
    name, out, frames, particles, threads, keep, param, csv_every, viscous = job
    d = os.path.join(out, name)
    if os.path.exists(os.path.join(d, "wall.txt")):
        return d, "skipped"
    cmd = [BIN, os.path.join(INPUTS, "rect.line"), os.path.join(INPUTS, particles), param,
           d, "--frames", str(frames), "--lloydtol", "1e-6", "--volumetol", "1e-8", "--threads", str(threads),
           "--free-surface", "--csv-every", str(csv_every)] + ([] if keep else ["--no-csv"]) + RUNS[name] + \
          ([] if viscous else ["--no-viscosity"])
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    with open(d + ".log", "w") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        code = subprocess.call(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "wall.txt"), "w") as f:
        f.write("%.1f %d\n" % (time.time() - t0, code))
    return d, "exit %d, %.0f s" % (code, time.time() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(ROOT, "experiments", "pp2d", "runs", "splash-2026-11-26"))
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--input", default="initial_med.pp")
    ap.add_argument("--cfl", type=float, default=0.5, help="CFL factor of the substeps (2015 param.txt: 1)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--run", nargs="+", choices=list(RUNS), default=list(RUNS))
    ap.add_argument("--csv-every", type=int, default=1, help="write every n-th frame CSV (with --keep-frames)")
    ap.add_argument("--keep-frames", action="store_true", help="write the per-frame CSVs (off: energy.csv and logs only)")
    ap.add_argument("--viscous", action="store_true",
                    help="apply the viscosity of param.txt (Integrator::ApplyViscosity(); off: --no-viscosity)")
    a = ap.parse_args()
    if not os.path.exists(BIN):
        sys.exit("missing %s" % BIN)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    param = os.path.join(out, "param.txt")
    with open(os.path.join(ROOT, INPUTS, "param.txt")) as f:
        lines = [l for l in f if not l.startswith("cfl:")]
    with open(param, "w") as f:
        f.writelines(lines + ["cfl: %r\n" % a.cfl])
    jobs = [(r, out, a.frames, a.input, a.threads, a.keep_frames, param, a.csv_every, a.viscous)
            for r in a.run]
    with ThreadPoolExecutor(a.jobs) as pool:
        for d, status in pool.map(run, jobs):
            print("%-50s %s" % (os.path.basename(d), status), flush=True)


if __name__ == "__main__":
    main()
