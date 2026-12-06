#!/usr/bin/env python3
"""3D free-surface runs (Domain::SetFreeSurface(): the cells are clipped exactly by the balls of radius
sqrt(lambda_i), sphereClip.h) with runPP3D, as experiments/pp2d/run_splash.py in 2D.

Scenes (experiments/pp3d/<scene>/: box.vol, param.txt, the particles):
  drop     a ball falling into a pool in [0,1]^3 (make_drop.py, initial.pp)
  splash   the 3D splash of Power Particles (de Goes et al. 2015, data/3D/splash: initialSmall.pp,
           8619 particles; its air particles are dropped)
  corridor the 3D corridor of Power Particles (de Goes et al. 2015, data/3D/corridor: initial64k.pp,
           64000 particles, a cube collapsing along a U-shaped corridor; its air particles are dropped)
dt and gravity are those of the scene's param.txt, and its viscosity with --viscous (off by default:
runPP3D --no-viscosity, as the runs reported before it was supported); the CFL factor of the substeps is --cfl (default 0.5,
as for the 2D PPa splash), written with param.txt to <out>/param.txt. Runs:
  pp                Power Particles, sigma = 1, the diagram of F solved at the sites of each step (--fdiagram)
  ppa1 ... ppa8     PPa: sigma = 1, the diagram of G_alpha with alpha = 1, 2, 4, 8 (--fdiagram --gadiagram)
  gm                Gallouet & Merigot at eps = 3 dt
Each run writes <out>/<run>/ and <out>/<run>.log; complete runs are skipped.

Usage:
  python3 experiments/pp3d/run_pp3d.py --scene drop|splash|corridor [--out DIR] [--frames N] [--input FILE]
      [--cfl C] [--volumetol T] [--linear-solver cholesky|pcg|pardiso] [--pcgtol T] [--jobs J] [--threads T] [--run NAME ...] [--keep-frames] [--csv-every K]
      [--maxiter N] [--fallback] [--points-every K] [--viscous]
The binary is $BUILD_DIR/runPP3D (default build/).
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
BIN = os.path.join(ROOT, os.environ.get("BUILD_DIR", "build"), "runPP3D")
SCENES = {"drop": "initial.pp", "splash": "initialSmall.pp", "corridor": "initial64k.pp"}
PP = ["--integrator", "powerparticles", "--sigma", "1"]
PPA = PP + ["--fdiagram", "--gadiagram", "--alpha"]
RUNS = {
    "pp": PP + ["--fdiagram"],
    "ppa1": PPA + ["1"],
    "ppa2": PPA + ["2"],
    "ppa4": PPA + ["4"],
    "ppa8": PPA + ["8"],
    "gm": ["--integrator", "gm", "--epsdt", "3"],
}


def run(job):
    name, inputs, out, frames, particles, threads, keep, param, csv_every, tol, solver = job
    d = os.path.join(out, name)
    if os.path.exists(os.path.join(d, "wall.txt")):
        return d, "skipped"
    cmd = [BIN, os.path.join(inputs, "box.vol"), os.path.join(inputs, particles), param,
           d, "--frames", str(frames), "--lloydtol", "1e-6", "--volumetol", tol, "--threads", str(threads),
           "--free-surface", "--csv-every", str(csv_every)] + ([] if keep else ["--no-csv"]) + RUNS[name] + solver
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
    ap.add_argument("--scene", choices=list(SCENES), required=True)
    ap.add_argument("--out", help="default experiments/pp3d/runs/<scene>")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--input", help="particles file in the scene directory (default: %s)" % SCENES)
    ap.add_argument("--cfl", type=float, default=0.5, help="CFL factor of the substeps")
    ap.add_argument("--volumetol", default="1e-8", help="tolerance of the diagram solves (volumes and shifts)")
    ap.add_argument("--linear-solver", choices=["cholesky", "pcg", "pardiso"], default="cholesky",
                    help="linear solves of the Newton steps and of the pressure (pcg: incomplete-Cholesky CG; pardiso: MKL PARDISO)")
    ap.add_argument("--pcgtol", help="relative residual of the CG solves of the Newton steps (default 1e-3)")
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--run", nargs="+", choices=list(RUNS), default=["pp", "ppa1", "ppa2"])
    ap.add_argument("--csv-every", type=int, default=1, help="write every n-th frame CSV (with --keep-frames)")
    ap.add_argument("--keep-frames", action="store_true", help="write the per-frame CSVs (off: energy.csv and logs only)")
    ap.add_argument("--fallback", action="store_true",
                    help="PP/PPa: a failed G_alpha solve falls back to F, a failed F solve to the reset diagram")
    ap.add_argument("--maxiter", type=int, help="Newton iterations per solve (default: runPP3D's, 100)")
    ap.add_argument("--points-every", type=int,
                    help="write the render points frame_NNNN.f32 (cell centroid and |v|, float32) every n-th frame")
    ap.add_argument("--viscous", action="store_true",
                    help="apply the viscosity of param.txt (Integrator::ApplyViscosity(); off: --no-viscosity)")
    a = ap.parse_args()
    if not os.path.exists(BIN):
        sys.exit("missing %s" % BIN)
    inputs = os.path.join("experiments", "pp3d", a.scene)
    out = os.path.abspath(a.out or os.path.join(ROOT, "experiments", "pp3d", "runs", a.scene))
    os.makedirs(out, exist_ok=True)
    param = os.path.join(out, "param.txt")
    with open(os.path.join(ROOT, inputs, "param.txt")) as f:
        lines = [l for l in f if not l.startswith("cfl:")]
    with open(param, "w") as f:
        f.writelines(lines + ["cfl: %r\n" % a.cfl])
    particles = a.input or SCENES[a.scene]
    solver = ["--linear-solver", a.linear_solver] + (["--pcgtol", a.pcgtol] if a.pcgtol else [])
    solver += (["--fallback"] if a.fallback else []) + (["--maxiter", str(a.maxiter)] if a.maxiter else []) + \
              (["--points-every", str(a.points_every)] if a.points_every else []) + \
              ([] if a.viscous else ["--no-viscosity"])
    jobs = [(r, inputs, out, a.frames, particles, a.threads, a.keep_frames, param, a.csv_every, a.volumetol, solver)
            for r in a.run]
    with ThreadPoolExecutor(a.jobs) as pool:
        for d, status in pool.map(run, jobs):
            print("%-50s %s" % (os.path.basename(d), status), flush=True)


if __name__ == "__main__":
    main()
