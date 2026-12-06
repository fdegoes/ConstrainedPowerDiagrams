# Prompt: the 3D corridor (64k) and drop (100k), PP0 vs PP8, runs and Karma renders on the Linux machine

For the user, before pasting: commit and push the 3D work, so that `git pull` on the Linux machine gets it:
`src/core/` (the 3D free surface, PCG, the mean centroid gap of `integrator.h/.cpp`, and the
`--fallback` chain of `powerParticlesIntegrator.cpp/.h`), `benchmarks/pp2d/runPP2D.cpp` (multi-box
`.vol` domains, `meanCentroidGap` and `fallback` in energy.csv, `--points-every`, `--fallback`), `CMakeLists.txt`, `tests/`, and `experiments/pp3d/` without `runs/`, `videos/` and
the large `drop/initial_*k.pp`. It does include `corridor/initial64k.pp` (16 MB, the 2015 input, which
cannot be regenerated). The results come back by `git pull`: the tables, the CSVs and the videos. The
render points and the PNG frames (several GB) stay on the Linux machine.

This prompt replaces `LINUX_DROP_100K_PROMPT.md`. The 3D runs use `--fallback` (a failed G_alpha
solve falls back to F, a failed F solve to the reset diagram), and the linear solver that the
calibration finds faster on Linux (PCG or CHOLMOD). It is a list of tasks. The session runs one task,
reports it, and waits for the user before the next one.

Paste everything below the line into a Claude Code session on the Linux machine, from the project root.

---

You are running fluid simulations for a research paper on power diagrams (Power Particles, "PP"), and
rendering them. There are two scenes, both with a free surface (each power cell is clipped exactly by
the ball of radius sqrt(lambda_i) about its site), gravity -y, dt = 0.01, CFL factor 0.25:

- **corridor:** the 3D corridor of Power Particles (2015). A cube of 64000 particles collapses along a
  U-shaped corridor (the union of three boxes in [0,45] x [0,90] x [0,30],
  `experiments/pp3d/corridor/README`). 2000 frames (t = 0 to 20).
- **drop:** a ball of water falls into a pool in [0,1]^3. 104241 particles (lattice n = 67, 10 pool
  layers, `experiments/pp3d/drop/make_drop.py`). 300 frames (t = 0 to 3).

Each scene has two runs:
- **PP0:** Power Particles with the diagram of F solved at the sites (`--run pp`).
- **PP8:** PPa, the diagram of G_alpha at alpha = 8 (`--run ppa8`).

Settings: solve tolerance 1e-4, at most 20 Newton iterations per solve, no viscosity (`run_pp3d.py`
passes `--no-viscosity` unless `--viscous` is given, so the corridor's 2015 viscosity is not applied). The linear solver (PCG or the direct
CHOLMOD) is chosen in task 4. A step whose diagram solve fails does not stop the run (`--fallback`):
a failed G_alpha solve falls back to the diagram of F for that step, and a failed F solve to the reset
diagram (shifts 0, the default weights, no solve). The `fallback` column of energy.csv records it per
frame (0, 1 or 2), and the log has a `fallback` line for each such step.

Each run writes, per frame:
- **energy.csv:** kinetic and gravitational energy, centroid residual, mean and largest centroid gap,
  Newton iterations;
- **timing.csv:** step and diagram-solve times;
- **render points** `frame_NNNN.f32`: per particle the centroid of its cell and its speed, raw float32,
  4 per particle. Every 2nd frame for the corridor (1 MB each, about 1 GB per run), every frame for the
  drop (1.7 MB each, about 0.5 GB per run).

No frame CSVs are written. `experiments/pp3d/stats_pp3d.py` turns the CSVs into a table (`stats.md`).
`experiments/pp3d/render_karma.py` (run with Houdini's `hython`, rendered by `husk`/Karma) turns the
render points into one video per run.

## Rules

- **One task at a time.** Run the task, report its completion, then **stop and wait for the user's
  confirmation before starting the next task**, even when the next one seems obvious. A task with
  background runs is complete when they end. Until then, only check and report progress; do not start
  anything else. The user may confirm the next task while background runs are still going; then start
  it, and keep reporting on both.
- **Report every task.** Append its outcome to `$OUT/STATUS.md` (the task number, the time, what the
  task asks for, anything unexpected) and tell the user in a short message. Report the numbers as they
  are.
- Do not edit `src/`, `tests/`, `benchmarks/` or any script. If a step fails, stop and report the
  command, its output and the log. Do not work around it.
- No `sudo`, no system packages, no `pip install`. If something is missing, stop and report it.
- Long steps go in the background (`nohup`). Check their logs every 20 to 30 minutes, not more often.
- A run that is restarted starts again from frame 0. Never delete or restart a run without asking
  the user. The run scripts skip runs that have a `wall.txt`, finished or failed. The render skips
  frames that are already rendered.
- `OUT` is set in task 2. In a new shell, set it again to the same directory before going on.

## Task 1. Update the repository

```sh
git status --short | head      # report any local changes; do not discard them
git pull
git submodule update --init --recursive
git log -1 --oneline           # report the commit
ls src/core/sphereClip.h experiments/pp3d/run_pp3d.py experiments/pp3d/stats_pp3d.py experiments/pp3d/render_karma.py \
   experiments/pp3d/run_corridor.sh experiments/pp3d/run_drop.sh experiments/pp3d/corridor/initial64k.pp \
   experiments/pp3d/drop/make_drop.py      # all must exist
```

If a file is missing, stop: the 3D commit is not pushed.

## Task 2. Build, test and record the environment

Use the same sparse-solver configuration as the paper's other runs on this machine: CHOLMOD of the VFX
set with its own (multithreaded) BLAS, not `external/detblas`, which is single-threaded and would make
PP8 take months. Each run's thread count is fixed in tasks 6 and 7 so that the runs are comparable.

```sh
env | grep -E '^(OMP_|MKL_|OPENBLAS_|GOTO_|BLIS_|VECLIB_|NUMEXPR_)' || echo "no thread variables set"
grep '^SUITESPARSE_DIR:' build/CMakeCache.txt       # expect the VFX set (/pixar/d2/sets/vfx2025.002), not external/detblas
```

If a thread variable is set, `unset` it in this shell and report it. If `SUITESPARSE_DIR` points at
`external/detblas`, stop and report it.

```sh
if [ -f build/build.ninja ]; then ninja -C build runPP3D testFreeSurface testPcg
else make -C build -j"$(nproc)" runPP3D testFreeSurface testPcg; fi
build/testFreeSurface | tail -25        # expect PASSED (0 failures)
build/testPcg | tail -5                 # expect PASSED (0 failures): PCG solves agree with Cholesky
ldd build/runPP3D | grep -E 'cholmod|blas|lapack|mkl|gomp|iomp|not found'   # paths, no "not found"
build/runPP3D 2>&1 | grep -c -e points-every -e '\[--fallback\]'   # expect 2 (render points and fallback options)

OUT=experiments/pp3d/runs/linux-$(date +%Y-%m-%d)
mkdir -p "$OUT"
{ git log -1 --format='commit %H %cd'; git status --short | sed 's/^/  /'; uname -a; lscpu | grep -E 'Model name|^CPU\(s\)'; nproc;
  grep MemTotal /proc/meminfo; df -h . | tail -1;
  env | grep -E '^(OMP_|MKL_|OPENBLAS_|GOTO_|BLIS_|NUMEXPR_)' || echo "thread variables: none";
  ldd build/runPP3D | grep -E 'cholmod|blas|lapack|mkl|gomp|iomp';
  grep -E '^(CMAKE_BUILD_TYPE|PP_SPARSE_SOLVER|SUITESPARSE_DIR|CMAKE_CXX_COMPILER):' build/CMakeCache.txt; uptime; } > "$OUT/environment.txt"
cat "$OUT/environment.txt"
```

If the build or the test fails, stop and report the end of its output. If `ldd` shows MKL
(`libmkl_*`), report it: MKL results vary from run to run unless `MKL_CBWR` is set. Do not set it
yourself; the user decides. The runs and renders need about 6 GB of free disk (`df` above). Report it
if less is free. Report the value of `OUT`.

## Task 3. Generate the drop particles (about 1 minute)

```sh
python3 experiments/pp3d/drop/make_drop.py --n 67 --layers 10 --out experiments/pp3d/drop/initial_100k.pp
grep -c '<Particle>' experiments/pp3d/corridor/initial64k.pp     # expect 123091 (64000 fluid + 59091 air, dropped)
```

Expect `104241 particles: pool 84094, ball 20147; target volume 1.66244e-06, fluid volume 0.173294`.
If the numbers differ, stop and report them.

## Task 4. Calibration: 2 frames of each run, PCG against the direct solver (about 2 to 6 hours)

The linear solves (Newton steps and pressure) can use PCG (incomplete-Cholesky conjugate gradients,
`--linear-solver pcg`) or the direct solver (CHOLMOD, `cholesky`). On the Mac, PCG was 5 to 10 times
faster for PP0 at 100k particles, and Cholesky did not finish one PP8 frame in 30 minutes. This task
measures both on this machine; **if PCG is faster for PP8 on both scenes, every later 3D run uses
PCG.** One run at a time, with all the cores, so that the times measure one run alone. The other
settings are those of `run_corridor.sh` and `run_drop.sh`:

```sh
CAL=$OUT/calibration
for S in pcg cholesky; do
  COMMON="--frames 2 --cfl 0.25 --volumetol 1e-4 --maxiter 20 --fallback --linear-solver $S --jobs 1 --threads $(nproc) --run pp ppa8"
  echo "python3 experiments/pp3d/run_pp3d.py --scene corridor --out $CAL/$S/corridor --points-every 2 $COMMON
python3 experiments/pp3d/run_pp3d.py --scene drop --input initial_100k.pp --out $CAL/$S/drop --points-every 1 $COMMON"
done > "$OUT/calibration.sh"
nohup sh "$OUT/calibration.sh" > "$OUT/calibration.log" 2>&1 &
```

The PCG runs go first. A Cholesky run that is still going 3 hours after it started counts as slower:
stop it with `pkill -f 'runPP3D.*--linear-solver cholesky'` (only those processes), note it in
STATUS.md, and let the script go on. When `$OUT/calibration.log` has eight `exit` lines (or the
Cholesky runs were stopped), report, for each solver, scene and run:
- the last 3 lines of `$CAL/<solver>/<scene>/<run>.log`;
- `ls -l $CAL/pcg/<scene>/<run>/*.f32 | head -3` (corridor 1024000 bytes, drop 1667856);
- this table.

```sh
python3 - <<EOF
import csv, os
# Substeps per frame at CFL 0.25 grow as the fluid speeds up. Rough totals, from the small 3D drop
# (about 5 per frame after the impact) and the corridor's dam-break speed (about sqrt(2 g 10) = 14):
SUBSTEPS = {"corridor": 2000 * 4.5, "drop": 300 * 5}
best = {}
for scene in ("corridor", "drop"):
    for r in ("pp", "ppa8"):
        for solver in ("pcg", "cholesky"):
            d = "$CAL/%s/%s/%s" % (solver, scene, r)
            try:
                t = list(csv.DictReader(open(d + "/timing.csv")))
                e = list(csv.DictReader(open(d + "/energy.csv")))[1:]
                assert len(t) >= 2 and len(e) >= 2
            except Exception:
                print("%-8s %-5s %-8s did not reach frame 2" % (scene, r, solver)); best.setdefault((scene, r), {})[solver] = float("inf"); continue
            # frame 2 (warm-started) is the representative one; frame 1 includes the start from the lattice
            sec = float(t[-1]["stepSeconds"]) / max(1, int(e[-1]["substeps"]))
            best.setdefault((scene, r), {})[solver] = sec
            print("%-8s %-5s %-8s %.1f s per substep at frame 2, %s Newton iterations, max vol err %s, fallback %s -> about %.1f days"
                  % (scene, r, solver, sec, e[-1]["iterations"], e[-1]["maxVolumeError"], e[-1]["fallback"], sec * SUBSTEPS[scene] / 86400))
pcg = all(best[(s, "ppa8")]["pcg"] < best[(s, "ppa8")]["cholesky"] for s in ("corridor", "drop"))
print("PCG faster for PP8 on both scenes:", pcg)
EOF
```

If PCG is faster for PP8 on both scenes, write `pcg` to `$OUT/solver.txt` and to STATUS.md: tasks 6
and 7 use it for every run. Otherwise write nothing and report the table: the user chooses, and you
write their choice to `$OUT/solver.txt`. If a run fails (`exit 1`) or a `fallback` column is not 0,
report the end of its log.

## Task 5 (independent). Check that Karma renders work (about 10 to 30 minutes)

This task does not depend on the runs: it renders one frame of each scene from its input particles
(coloured by height, so that the whole speed ramp shows). The user may confirm it at any time after
task 1, also while tasks 3 to 7 are running. It then runs in parallel with them. If `OUT` is not set
yet (task 2 not done), set it as in task 2 (`OUT=experiments/pp3d/runs/linux-$(date +%Y-%m-%d)`,
`mkdir -p "$OUT"`) and report it. While runs are going, give the render a quarter of the cores
(`THR=$(( $(nproc) / 4 ))`, below); otherwise `THR=$(nproc)`.

Find Houdini. Use `hython` and `husk` if they are on the PATH; otherwise look for an install
(`ls -d /opt/hfs* /pixar/*/hfs* 2>/dev/null`) and `cd` into it to run `source houdini_setup`, then
come back. Check the license and the render delegates:

```sh
which hython husk
hython -c "import hou; print(hou.applicationVersionString(), hou.licenseCategory())"
husk --list-renderers
```

Render the test frames at the full settings (1920x1080, 64 samples), one scene at a time, timing each:

```sh
mkdir -p "$OUT/render-test"
for s in corridor drop; do
  /usr/bin/time -p hython experiments/pp3d/render_karma.py --from-input $s --out $OUT/render-test/$s --jobs 1 --threads ${THR:-$(nproc)} --alpha 2>&1 | tail -6
done
ls -l $OUT/render-test/*/input/png*/
python3 -c "from PIL import Image; im = Image.open('$OUT/render-test/drop/input/png_alpha/frame_0000.png'); print(im.mode, im.getextrema())"
```

If both scenes render: copy each `$OUT/render-test/<scene>/input/png/frame_0000.png` to
`$OUT/render-test/<scene>.png` (committed in task 10). Report:
- the Houdini version and license;
- the threads used and the `real` time of each scene: 2 PNGs, beauty and alpha;
- the PNG paths;
- the alpha check: mode RGBA, alpha down to 0. Report it if it is not.

If Karma does not work (no license, a husk error, a crash, or an empty or black image): stop and
report the error and the last 30 lines of output. Do not try to fix the script. Also report what else
could render on this machine, so that the user can decide how to render:
- `husk --list-renderers` (other Hydra delegates, e.g. RenderMan's `HdPrmanLoaderRendererPlugin`);
- `which prman blender mantra mitsuba 2>/dev/null; ls -d /opt/pixar* /pixar/*/RenderManProServer* 2>/dev/null | head`;
- `python3 -c "import pxr; print(pxr.__file__)"` (a USD outside Houdini);
- `nvidia-smi -L` (GPUs).

## Task 6. The corridor runs (several days for PP8)

PP8 needs more cores than PP0. With P = `nproc`, give PP0 P/6 threads and PP8 P/3, rounded down (with
15 CPUs: 2 and 5), so that the drop can run at the same time on the same split. Use other numbers if
the user gives them.

```sh
P=$(nproc); A=$((P / 6)); B=$((P / 3))
export LINEAR_SOLVER=$(cat "$OUT/solver.txt")     # from task 4; stop if the file is missing
FULL=$OUT/full; mkdir -p "$FULL"
OUT=$FULL/corridor RUNS=pp   THREADS=$A JOBS=1 nohup sh experiments/pp3d/run_corridor.sh > "$FULL-corridor-pp.log" 2>&1 &
OUT=$FULL/corridor RUNS=ppa8 THREADS=$B JOBS=1 nohup sh experiments/pp3d/run_corridor.sh > "$FULL-corridor-ppa8.log" 2>&1 &
```

Report:
- the threads and the linear solver used;
- after the first hour, the frame reached by each run (`grep '^frame [0-9]*/' $FULL/corridor/<run>.log | tail -1`),
  the measured seconds per frame and the projected end;
- then the frame reached about twice a day;
- each time, the frames that used a fallback so far, by level
  (`python3 -c "import csv,sys; r=list(csv.DictReader(open(sys.argv[1]))); print({l: sum(x['fallback']==l for x in r) for l in '12'})" $FULL/corridor/<run>/energy.csv`).
  Level 2 (the reset diagram) loses the prescribed volumes for that step. If more than 10 frames in a
  row use it, report it at once: the user decides whether to stop the run.

The task is complete when both runs have ended. Then run the stats and report the table and the wall
times (`$FULL/corridor/<run>/wall.txt`):

```sh
python3 experiments/pp3d/stats_pp3d.py "$FULL/corridor"
```

With the fallback, a run should only stop if even the reset diagram fails (`step failed`); if PP8 stops early, do not restart it. The stats compare both runs over the common span
and also give each run its own span. Report the frame and the end of its log.

## Task 7. The drop runs (about a day for PP8)

As task 6, with the drop:

```sh
P=$(nproc); A=$((P / 6)); B=$((P / 3)); FULL=$OUT/full; mkdir -p "$FULL"
export LINEAR_SOLVER=$(cat "$OUT/solver.txt")     # from task 4; stop if the file is missing
OUT=$FULL/drop RUNS=pp   THREADS=$A JOBS=1 nohup sh experiments/pp3d/run_drop.sh > "$FULL-drop-pp.log" 2>&1 &
OUT=$FULL/drop RUNS=ppa8 THREADS=$B JOBS=1 nohup sh experiments/pp3d/run_drop.sh > "$FULL-drop-ppa8.log" 2>&1 &
```

Report as in task 6. At the end, run `python3 experiments/pp3d/stats_pp3d.py "$FULL/drop"` and report
the table and the wall times.

## Task 8. Render the corridor

Both runs go through one call, so that they share the speed scale (`vmax.txt`). Only start while no
run is using the cores, unless the user says otherwise.

```sh
FULL=$OUT/full
nohup hython experiments/pp3d/render_karma.py $FULL/corridor --out $FULL/render/corridor --jobs 2 --alpha \
    > "$FULL-render-corridor.log" 2>&1 &
```

About 1000 frames per run, each in two passes. Report the progress lines of the log, the measured
seconds per frame and the projected end. The task is complete when `pp.mp4` and `ppa8.mp4` are in
`$FULL/render/corridor/`. Report their sizes and durations
(`ffprobe -v error -show_entries format=duration -of csv=p=0 <mp4>`) and the value in `vmax.txt`.

## Task 9. Render the drop

As task 8, with `$FULL/drop` and `--out $FULL/render/drop` (300 frames per run).

## Task 10. Commit the results

The render points, the PNG frames and the run directories stay out of git (`experiments/*/runs/` is
ignored). Commit the logs, timings, energies, tables, test frames and videos:

```sh
git add -f "$OUT"/{environment.txt,STATUS.md,calibration.log,calibration.sh,solver.txt} "$OUT"/calibration/*/*/*.log \
    "$OUT"/calibration/*/*/*/{energy.csv,timing.csv,run.txt,wall.txt} "$OUT"/render-test/*.png
git add -f "$OUT"/full-*.log "$OUT"/full/*/*.log "$OUT"/full/*/stats.md "$OUT"/full/*/param.txt \
    "$OUT"/full/*/*/{energy.csv,timing.csv,run.txt,wall.txt} "$OUT"/full/render/*/*.mp4 "$OUT"/full/render/*/vmax.txt
git commit -m "3D corridor (64k) and drop (100k), PP0 vs PP8: runs and Karma renders on the Linux machine"
git push
```

Report:
- the commit hash;
- the paths of the render points (`$OUT/full/<scene>/<run>/frame_*.f32`) and of the alpha PNGs
  (`$OUT/full/render/<scene>/<run>/png_alpha/`);
- their total size (`du -sh $OUT/full/*/* $OUT/full/render/*/*`), so that the user can copy them
  for editing.
