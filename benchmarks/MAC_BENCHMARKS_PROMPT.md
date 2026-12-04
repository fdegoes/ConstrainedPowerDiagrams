# Prompt: every benchmark of Sec. 6.1 on the Mac (ours first, OVT first, Bourne et al.'s methods last)

For the user, before pasting: push the commit with this file (it has the coarse correction of
`src/core/dualSolver.cpp`, on by default for H, and the OVT ratios R = 2, 4, 8), and pull it on the
Mac. Close other heavy applications and keep the Mac on power. Ours takes about 2 to 3 hours in all
(most of it generating the cases); Bourne et al.'s methods take another 7 to 12 hours, at the end.

Paste everything below the line into a Claude Code session on the Mac, from the project root.

---

You are running the benchmarks of a research paper on power diagrams with prescribed volumes and
centroids, on this Mac, so that the paper can quote Mac timings. The paper calls our objective G
(the joint dual over shifts and weights); the code and the scripts call it H (`solver H`). Our
solver now has a coarse correction (`DualSolver::Parameters::_coarseGridSize`, on by default for H),
so every run of ours is redone. The timings are the point, so the machine must be idle. Work from
the project root (the folder with `CMakeLists.txt`) and follow the steps in order: our solver on
every benchmark first (OVT first), then Bourne et al.'s methods, last.

## Rules

- Do not edit `src/`, `tests/` or any script under `benchmarks/` or `reproduce/`. If a step fails,
  or a run of ours does not converge where this prompt expects it to, **stop** and report the
  command, its output and the log. Do not work around it.
- No `sudo`, and no system packages. If a download or network access is needed and fails, stop and
  report it.
- One benchmark at a time, and nothing else heavy meanwhile. Check first that none is running
  (`pgrep -af 'run_synthetic|run_theirs|run_table1|run_ebsd|runPP2D'`), and check `uptime` before
  every timed step (load average below 1; if not, report the load and the top processes and wait for
  the user).
- Do not fix any thread count (the paper does not): no `OMP_*`, `VECLIB_*` or similar variables.
- Long steps go in the background with `nohup caffeinate -i ...` (so the Mac does not sleep). Check
  their logs every 20 to 30 minutes, not more often.
- **Report after every task.** Each numbered step below (and each lettered part of steps 7 and 8)
  is a task: when it ends, append its outcome to `STATUS.md` in its output folder (the step, the
  time, what the step asks you to report, and anything unexpected), and tell the user in a short
  message. Report the numbers as they are.

## 1. Repository and build

```sh
git status --short | head      # report any local changes; do not discard them
git pull
git submodule update --init --recursive
git log -1 --oneline           # report the commit
grep -c _coarseGridSize src/core/dualSolver.h      # expect 2 or more; if 0, stop: the commit is not pulled
grep -n '^RATIOS' benchmarks/ovt/ovt.py            # expect RATIOS = (2.0, 4.0, 8.0)
env | grep -E '^(OMP_|MKL_|OPENBLAS_|GOTO_|BLIS_|VECLIB_|NUMEXPR_)' || echo "no thread variables set"
if [ -f build/build.ninja ]; then ninja -C build benchBourne makeSynthetic solveCells
else make -C build -j"$(sysctl -n hw.ncpu)" benchBourne makeSynthetic solveCells; fi
grep -E '^(PP_SPARSE_SOLVER|CMAKE_BUILD_TYPE|SUITESPARSE_DIR):' build/CMakeCache.txt   # expect Cholmod, Release
otool -L build/benchBourne | grep -E -i 'cholmod|accelerate'
sysctl -n machdep.cpu.brand_string; sysctl -n hw.ncpu hw.memsize; sw_vers -productVersion
export MPLCONFIGDIR=/tmp/mplcfg
PY=external/bourne/.venv/bin/python
$PY -c "import numpy, scipy, matplotlib, pysdot; print(numpy.__version__, scipy.__version__, matplotlib.__version__)"
DATE=$(date +%Y-%m-%d); echo $DATE
uptime
```

If a thread variable is set, `unset` it and report it. If the build fails, stop and report the end
of its output. If `SUITESPARSE_DIR` points at `external/detblas`, stop and report it (that build is
for the splash only, and slower). Keep `PY`, `MPLCONFIGDIR` and `DATE` for all the steps below (set
them again in a new shell, with the same `DATE`).

## 2. Sanity check (about 2 minutes, not timed)

Seed 1 of the uniform and Voronoi cases against the paper's earlier run (Linux, 2026-11-20): with
the coarse correction, the Linux machine converges on all 120, with the same iterations except
`noise2-voronoi-6952-1` (59 -> 63). Another machine may differ in a few iterations.

```sh
$PY benchmarks/synthetic/run_synthetic.py --seeds 1 --out /tmp/mac-sanity --no-save > /tmp/mac-sanity.log 2>&1
$PY - <<'EOF'
import csv
old = {r["case"]: r for r in csv.DictReader(open("benchmarks/overnight/2026-11-20/log-synthetic.csv"))
       if r["method"] == "our H" and r["seed"] == "1"}
new = {r["case"]: r for r in csv.DictReader(open("/tmp/mac-sanity/ours.csv"))}
print("compared %d cases, converged %d" % (sum(c in old for c in new), sum(r["converged"] == "True" for r in new.values())))
for c in new:
    if c in old and old[c]["iterations"] != new[c]["iterations"]:
        print("  %s: iterations %s -> %s" % (c, old[c]["iterations"], new[c]["iterations"]))
EOF
```

Report the output. Stop if fewer than 120 converge.

## 3. OVT 2D, ours (cases about 20 to 40 minutes, then the timed run)

300 cases: 20 sizes n from 10 to 10000, Hessian ratios R = 2, 4, 8 (the noise index 0, 1, 2 of the
cases `noise<k>-ovt-<n>-<seed>`), seeds 1 to 5. The script writes `environment.txt`, generates the
cases (deterministic, not timed), then runs our H (timed) and writes the summary.

```sh
OVT=benchmarks/synthetic/results-ovt-mac-$DATE
uptime
OUT=$OVT nohup caffeinate -i bash reproduce/synthetic.sh ovt2d > /tmp/mac-ovt2d.log 2>&1 &
```

When it ends (`results: ...` at the end of `/tmp/mac-ovt2d.log`), report:

```sh
cp /tmp/mac-ovt2d.log $OVT/
ls -d $OVT/noise*-ovt-*/ | wc -l     # expect 300
grep -c Traceback $OVT/generate.log  # expect 0
$PY -c "
import json, glob, statistics as S
for k in (0, 1, 2):
    t = [json.load(open(p)) for p in glob.glob('$OVT/noise%d-ovt-*/truth.json' % k)]
    print('R %g: %d cases, aspect median %.2f max %.2f' % (t[0]['ratio'], len(t),
          S.median(x['aspectMedian'] for x in t), max(x['aspectMax'] for x in t)))
" | tee $OVT/ovt-cases.txt
$PY -c "
import csv, statistics as S
r = list(csv.DictReader(open('$OVT/ours.csv')))
for k in ('0', '1', '2'):
    s = [x for x in r if x['noise'] == k]; ok = [x for x in s if x['converged'] == 'True']
    print('R index %s: converged %d/%d, iterations median %g max %d, attempts max %s, seconds median %.3f max %.2f'
          % (k, len(ok), len(s), S.median(int(x['iterations']) for x in ok), max(int(x['iterations']) for x in ok),
             max(x['attempts'] for x in ok), S.median(float(x['seconds']) for x in ok), max(float(x['seconds']) for x in ok)))
print('failed:', [x['case'] + ' ' + x['status'] for x in r if x['converged'] != 'True'])
"
head -40 $OVT/ours-summary.md
```

Expect 300/300 converged (aspect maxima about 1.4, 2 and 2.8). If any case fails, stop and report
the list.

## 4. Synthetic 2D, uniform and Voronoi volumes, ours (about 30 minutes)

600 cases (the paper's Fig. scaling), into a new folder (the cases are regenerated, as the
OVT ones).

```sh
SYN=benchmarks/synthetic/results-mac-$DATE
uptime
OUT=$SYN nohup caffeinate -i bash reproduce/synthetic.sh ours2d > /tmp/mac-ours2d.log 2>&1 &
```

When it ends, `cp /tmp/mac-ours2d.log $SYN/` and report the last 15 lines of `$SYN/run.log`, the
same convergence summary as step 3 (with `$SYN/ours.csv`, grouped by `noise` and `volumes`), and
`head -40 $SYN/ours-summary.md`. Stop if any case fails.

## 5. 3D, ours

a. **Uniform and Voronoi volumes**, 600 cases (about 1 to 2 hours; the cases need about 3 GB, check
   `df -h .`):

   ```sh
   S3=benchmarks/synthetic/results3d-mac-$DATE
   uptime
   OUT=$S3 nohup caffeinate -i bash reproduce/synthetic.sh ours3d > /tmp/mac-ours3d.log 2>&1 &
   ```

   Report as in step 4. On Linux every 3D case converged (two after restarts, one of which ends at
   the iteration limit within 0.1 % of the tolerance, `noise2-voronoi-43-*`): report every case that
   does not converge, with its residuals, and stop only if one ends far from the tolerance (centroid
   residual above 1e-7).

b. **Lognormal volumes**, 48 cases (about 10 to 20 minutes):

   ```sh
   S3L=benchmarks/synthetic/results3d-lognormal-mac-$DATE
   uptime
   OUT=$S3L nohup caffeinate -i bash reproduce/synthetic.sh lognormal3d > /tmp/mac-lognormal3d.log 2>&1 &
   ```

   Report as in step 4.

## 6. Table 1 and EBSD, ours only

a. **Table 1** (the realizable examples of Bourne et al., `tab:realizable`), ours (a few minutes):

   ```sh
   T1=benchmarks/bourne/results/table1-own-mac-$DATE; mkdir -p $T1
   uptime > $T1/load-start-ours.txt
   nohup caffeinate -i $PY benchmarks/bourne/run_table1.py --own-rules --method ours --out $T1 > $T1/run-ours.log 2>&1 &
   ```

   When it ends: `uptime > $T1/load-end-ours.txt`, and report `cat $T1/results.csv`.

b. **EBSD**, ours, in the two folders of the paper's runs (own rules, and the common rule with
   600 s caps), each with its 10 repeats per alpha (a few minutes each):

   ```sh
   E1=benchmarks/bourne/results/ebsd-own-mac-$DATE; E2=benchmarks/bourne/results/ebsd-common-mac-$DATE; mkdir -p $E1 $E2
   uptime > $E1/load-start-ours.txt
   nohup caffeinate -i sh -c "$PY benchmarks/bourne/run_ebsd.py --own-rules --method ours --out $E1 > $E1/run-ours.log 2>&1;
       uptime > $E2/load-start-ours.txt;
       $PY benchmarks/bourne/run_ebsd.py --max-seconds 600 --method ours --out $E2 > $E2/run-ours.log 2>&1" &
   ```

   When both end, report `cat $E1/summary.md` and `cat $E2/summary.md` (ours only for now).

Our solver is now done on every benchmark: tell the user, with a one-line summary per step.

## 7. Bourne et al.'s methods (last; about 7 to 12 hours in all)

Their time caps on the synthetic cases are max(60 s, our time on the case), from the `ours.csv` of
the same folder, so these runs use the folders of steps 3 and 4. Each run resumes where it stopped
if restarted with the same command.

a. **OVT 2D**, seed 1 (FW and the subgradient on 60 cases, SLSQP on n <= 500; about 2 to 4 hours):

   ```sh
   uptime
   OUT=$OVT nohup caffeinate -i bash reproduce/synthetic.sh theirs-ovt > /tmp/mac-theirs-ovt.log 2>&1 &
   ```

   When it ends (153 rows in `$OVT/theirs.csv`), `cp /tmp/mac-theirs-ovt.log $OVT/` and report:

   ```sh
   $PY -c "
   import csv, collections, statistics as S
   r = list(csv.DictReader(open('$OVT/theirs.csv')))
   for m in ('fw', 'subgrad', 'slsqp'):
       s = [x for x in r if x['method'] == m]
       print(m, len(s), dict(collections.Counter(x['stopped'] for x in s)),
             'rule 3 met %d' % sum(x['rule3Met'] == 'True' for x in s),
             'median final centroid residual %.1e' % S.median(float(x['finalShiftResidual']) for x in s))
   "
   ```

b. **Uniform and Voronoi 2D**, seed 1 (about 2.5 to 5 hours):

   ```sh
   uptime
   OUT=$SYN nohup caffeinate -i bash reproduce/synthetic.sh theirs2d > /tmp/mac-theirs2d.log 2>&1 &
   ```

   Report as in 7a, with `$SYN/theirs.csv`.

c. **Table 1**, their methods (about 35 to 45 minutes), then the table of all four methods:

   ```sh
   uptime > $T1/load-start-theirs.txt
   nohup caffeinate -i sh -c "$PY benchmarks/bourne/run_table1.py --own-rules --method slsqp fw subgrad --out $T1 > $T1/run-theirs.log 2>&1;
       uptime > $T1/load-end-theirs.txt;
       $PY benchmarks/bourne/run_table1.py --report --out $T1 > $T1/report.log 2>&1" &
   ```

   Report `cat $T1/table.tex` and `cat $T1/results.csv`.

d. **EBSD**, their methods: own rules (about 35 to 40 minutes), then the common rule (about 2 hours),
   then the reports:

   ```sh
   uptime > $E1/load-start-theirs.txt
   nohup caffeinate -i sh -c "$PY benchmarks/bourne/run_ebsd.py --own-rules --method fw subgrad slsqp --out $E1 > $E1/run-theirs.log 2>&1;
       uptime > $E2/load-start-theirs.txt;
       $PY benchmarks/bourne/run_ebsd.py --max-seconds 600 --method fw subgrad slsqp --out $E2 > $E2/run-theirs.log 2>&1;
       uptime > $E2/load-end-theirs.txt;
       $PY benchmarks/bourne/run_ebsd.py --report --out $E1 > $E1/report.log 2>&1;
       $PY benchmarks/bourne/run_ebsd.py --report --out $E2 > $E2/report.log 2>&1" &
   ```

   Report the own-rules results as soon as `$E1/run-theirs.log` ends (a task of its own), then
   `cat $E1/summary.md` and `cat $E2/summary.md` at the end.

## 8. Hand the results back

The case directories stay out of git (they are regenerated deterministically). Do not commit;
list the files and give the user these commands (with the dates filled in):

```sh
git add -f $OVT/{environment.txt,STATUS.md,generate.log,ovt-cases.txt,load-start.txt,load-end.txt,run.log,ours.csv,ours-summary.md,mac-ovt2d.log,theirs-command.txt,theirs.log,theirs.csv,mac-theirs-ovt.log}
git add -f $SYN/{environment.txt,STATUS.md,generate.log,load-start.txt,load-end.txt,run.log,ours.csv,ours-summary.md,mac-ours2d.log,theirs-command.txt,theirs.log,theirs.csv,mac-theirs2d.log}
git add -f $S3/{environment.txt,STATUS.md,generate.log,load-start.txt,load-end.txt,run.log,ours.csv,ours-summary.md}
git add -f $S3L/{environment.txt,STATUS.md,load-start.txt,load-end.txt,run.log,ours.csv,ours-summary.md}
git add -f $T1 $E1 $E2
git commit -m "Mac runs of the Sec. 6.1 benchmarks with the coarse correction (ours, then Bourne et al.)"
git push
```

Some of the listed files may not exist (e.g. a step with nothing to report); drop those from the
commands rather than creating them. Then tell the user that everything is done, with the folders
and a one-line summary per task.
