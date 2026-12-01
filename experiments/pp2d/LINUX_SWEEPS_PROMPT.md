# Prompt: the GM / GMa and PP / PPa sweeps, on the Linux machine

For the user, before pasting: bring the commit that adds this file to the Linux
machine (the branch `integrator-sweeps`). Do not run this at the same time as
another benchmark.

Paste everything below the line into a Claude Code session on the Linux
machine (the one that ran `benchmarks/OVERNIGHT_LINUX_PLAN.md`), from the
project root.

---

You are running simulations for a research paper on power diagrams with
prescribed volumes and centroids. A 2D incompressible fluid (the four-vortex
flow, 5000 particles, three initial layouts: `uniform`, `band`, `radial`) is
advanced to t = 1 by two families of integrators:

- **GM** (Gallouët–Mérigot) and **GMa**: GM with the diagram of the softened
  objective G_alpha. Parameters: time step `dt`, time scale `eps = C h / U0`
  (stiffness 1 / eps^2) and `alpha` (alpha = 0 is GM).
- **PP** (Power Particles) and **PPa**: the diagram step solves F (PP) or
  G_alpha (PPa). Parameters: `dt` and `alpha`.

Every solve stops at the tolerance 1e-4 on both residuals. For each run the
driver reports the centroid gaps of the diagram of each step, the Newton
iterations, the solve time per step, the kinetic energy and the velocity
error. The timings matter, so the machine must be idle while it runs. Work
from the project root (the folder with `CMakeLists.txt`) and follow the steps
in order.

## Rules

- Do not edit `src/`, `tests/`, `benchmarks/` or any script under
  `experiments/`. If a step fails, stop and report the command, its output
  and the log. Do not work around it.
- No `sudo`, and no system packages. If a download or network access is
  needed and fails, stop and report it.
- Never run two sweeps at the same time, and run nothing else heavy while
  they run. Check first that no other benchmark is running
  (`pgrep -af 'runPP2D|run_ebsd|run_table1|run_synthetic|run_theirs'`).
- Long steps go in the background (`nohup`). Check their logs every 10 to 15
  minutes, not more often.
- Keep the disk use small: always pass `--frame-every 1` (only the first and
  the last frame of each run are written; about 4 MB per run).

## 1. Update the repository

```sh
git status --short | head      # report any local changes; do not discard them
git log -1 --oneline           # report the commit; it must be on integrator-sweeps
test -f experiments/pp2d/run_pp_diagram.py && echo ok
ls experiments/pp2d/yesweights/{square.line,uniform_5k_4vort_centroidal.pp,band2_5k_4vort_centroidal.pp,radial_5k_4vort_centroidal.pp}
df -h .                        # report the free space; at least 10 GB are needed
```

If `run_pp_diagram.py` or an input is missing, the commit is not the right
one. Stop and tell the user.

## 2. Build runPP2D

```sh
if [ -f build/build.ninja ]; then ninja -C build runPP2D testIntegrators
else make -C build -j"$(nproc)" runPP2D testIntegrators; fi
grep '^PP_SPARSE_SOLVER:' build/CMakeCache.txt     # expect Cholmod
ldd build/runPP2D | grep -E 'cholmod|not found'    # a path, no "not found"
build/testIntegrators 2>&1 | tail -1               # expect "PASSED (0 failures)"
```

If there is no `build/` directory, configure it as in `OVERNIGHT_LINUX_PLAN.md`
(Release, Cholmod) with `-DPP_BUILD_HOUDINI=OFF`. If the build fails, stop and
report the end of its output.

## 3. Check the Python environment

```sh
export MPLCONFIGDIR=/tmp/mplcfg
PY=external/bourne/.venv/bin/python
$PY -c "import numpy, scipy, matplotlib; print(numpy.__version__, scipy.__version__, matplotlib.__version__)"
```

If the import fails, run `benchmarks/setup_bourne.sh` as in
`OVERNIGHT_LINUX_PLAN.md` step 4. Report the versions.

## 4. Smoke test (about 1 minute)

```sh
$PY experiments/pp2d/run_pp_diagram.py --method gm --tol 1e-4 --dt 0.03 --epsC 1 --alpha 8 \
    --frame-every 1 --no-plot --jobs 2 --out /tmp/sweep-smoke
```

It prints a table with two rows (GM, and G with alpha = 8), both with
`t reached` 0.99. The values on the Mac were, for GM and alpha = 8:
rms gap mean 0.0449 and 0.0053, max gap max 0.229 and 0.027, iters/step 1.2
and 5.8, K(1)/K(0) 0.977 and 0.976, vel err 0.073 and 0.062. The gaps and the
energies should agree to about two digits; the times will differ. If a row
says `(failed)` or the gaps differ by more than 10%, stop and report it.

## 5. The GM / GMa sweep (about 1 to 2 hours)

dt in {0.005, 0.01, 0.02, 0.03}, eps = C h / U0 with C in {1/8, 1/4, 1/2, 1},
alpha in {0, 1, 2, 4, 8, 16, 32}, for the three layouts. The driver skips the
(dt, C, alpha) that violate the stability bound dt < 2 eps / sqrt(1 + alpha)
and lists them first: about 94 runs per layout and 18 skipped.

```sh
nohup sh -c 'for f in uniform band radial; do
  external/bourne/.venv/bin/python experiments/pp2d/run_pp_diagram.py --method gm --flow $f --tol 1e-4 \
    --dt 0.005 0.01 0.02 0.03 --epsC 0.125 0.25 0.5 1 --alpha 1 2 4 8 16 32 \
    --frame-every 1 --no-plot --jobs 7 > experiments/pp2d/runs/gm-diagram-dt-$f.log 2>&1
done' > /tmp/gm-sweep.out 2>&1 &
```

Each layout writes its table to `experiments/pp2d/runs/gm-diagram-dt-<layout>.log`
when it is done (the log stays empty until then), and its runs to
`experiments/pp2d/runs/gm-diagram-tol0.0001-<layout>/`. Progress:
`ls experiments/pp2d/runs/gm-diagram-tol0.0001-*/*/*/*/wall.txt | wc -l`
(about 282 at the end). Some runs with large alpha may fail; that is a result,
not an error (the table marks them `(failed)`). If the driver itself stops
with a Python traceback, stop and report it.

## 6. The PP / PPa sweep (about 30 minutes)

First the same dt and alpha grid, then the scan of large alpha at dt = 0.01
(alpha = 64 to 1024, of which 128 and above are expected to fail early).

```sh
nohup sh -c 'for f in uniform band radial; do
  external/bourne/.venv/bin/python experiments/pp2d/run_pp_diagram.py --method pp --flow $f --tol 1e-4 \
    --dt 0.005 0.01 0.02 0.03 --alpha 1 2 4 8 16 32 \
    --frame-every 1 --no-plot --jobs 7 > experiments/pp2d/runs/pp-diagram-dt-$f.log 2>&1
  external/bourne/.venv/bin/python experiments/pp2d/run_pp_diagram.py --method pp --flow $f --tol 1e-4 \
    --dt 0.01 --alpha 64 128 256 512 1024 \
    --frame-every 1 --no-plot --jobs 5 > experiments/pp2d/runs/pp-diagram-scan-$f.log 2>&1
done' > /tmp/pp-sweep.out 2>&1 &
```

The runs go to `experiments/pp2d/runs/pp-diagram-tol0.0001-<layout>/` (28 runs
per layout, plus 5 for the scan). Note: the scan rewrites `summary.csv` of that
directory with its own rows only; the tables of both invocations are in the
two logs.

## 7. Check and package the results

```sh
cd experiments/pp2d/runs
for f in gm-diagram-dt-*.log pp-diagram-dt-*.log pp-diagram-scan-*.log; do
  echo "$f: $(grep -c '^| 0' $f) rows, $(grep -c failed $f) failed"; done
tar czf ~/sweeps-linux.tgz --exclude='frame_*.csv' \
    gm-diagram-dt-*.log pp-diagram-dt-*.log pp-diagram-scan-*.log \
    gm-diagram-tol0.0001-* pp-diagram-tol0.0001-*
ls -lh ~/sweeps-linux.tgz
```

Report to the user: the commit, the build and Python versions, the smoke-test
table, the row and failure counts per log, the size of `~/sweeps-linux.tgz`,
and the machine load before and after (`uptime`). Do not summarize or
interpret the tables; the user will copy the archive back.
