# Prompt: OVT synthetic runs (ours and Bourne et al.'s) on the Linux machine

For the user, before pasting: commit and push this file together with `benchmarks/ovt/ovt.py` and the
OVT changes of `benchmarks/synthetic/` (generate.py, run_theirs.py, stats.py, plot_scaling.py,
gallery.py), so that `git pull` on the Linux machine gets them. The results come back by `git pull`.
Part 1 is 2D (about 3 to 5 hours, most of it Bourne et al.'s methods); part 2 (3D, ours only, about
1 hour) is run later, when the user asks for it.

Paste everything below the line into a Claude Code session on the Linux machine (the one that ran
`benchmarks/OVERNIGHT_LINUX_PLAN.md` and `benchmarks/LINUX_3D_PROMPT.md`), from the project root.

---

You are running a benchmark for a research paper on power diagrams with prescribed volumes and
centroids. The paper calls our objective G (the joint dual over shifts and weights); the code and
the scripts call it H (`solver H` in the case files). The synthetic benchmark of the paper has two
families of realizable cases (uniform and Voronoi volumes, three noise levels); these runs add a
third, anisotropic family: optimal Voronoi tessellations (OVT, `benchmarks/ovt/ovt.py`), with the
Hessian ratio R = 4, 16, 64 in place of the noise level (cases `noise<k>-ovt-<n>-<seed>`, k = 0, 1,
2). The timings are the point of the run, so the machine must be idle while it runs. Work from the
project root (the folder with `CMakeLists.txt`). Follow the steps in order.

## Rules

- Do not edit `src/`, `tests/` or any script under `benchmarks/`. If a step fails, stop and report
  the command, its output and the log. Do not work around it.
- No `sudo`, and no system packages. If a download or network access is needed and fails, stop and
  report it.
- Never run two benchmark steps at the same time, and run nothing else heavy during the timed steps
  (5 and 6). Check first that no other benchmark is running
  (`pgrep -af 'run_synthetic|run_theirs|run_table1|runPP2D'`).
- Long steps go in the background (`nohup`). Check their logs every 20 to 30 minutes, not more often.
- **Report after every step.** When a step is done, append its outcome to `$OUT/STATUS.md` (the step
  number, the time, what it printed that the step asks for, and anything unexpected) and tell the
  user in a short message, so that they can pass it on. Report the numbers as they are.

## 1. Update the repository

```sh
git status --short | head      # report any local changes; do not discard them
git pull
git submodule update --init --recursive
git log -1 --oneline           # report the commit
ls benchmarks/ovt/ovt.py       # must exist; if not, stop: the OVT commit is not pushed
```

## 2. Build and record the environment

The runs must use the same threading and sparse-solver configuration as the paper's other runs on
this machine (the 2D runs of 2026-11-20, the 3D runs of 2026-11-24/25, Table 1 of 2026-11-24): no
thread count fixed for any method (results.tex: "We did not fix the number of threads of any
method"), and CHOLMOD 3.0.14 of the VFX set with its own BLAS, not the deterministic BLAS of
`external/detblas` (single-threaded and slower). Check both first:

```sh
env | grep -E '^(OMP_|MKL_|OPENBLAS_|GOTO_|BLIS_|VECLIB_|NUMEXPR_|OMP)' || echo "no thread variables set"
grep '^SUITESPARSE_DIR:' build/CMakeCache.txt       # expect the VFX set (/pixar/d2/sets/vfx2025.002), not external/detblas
```

If a thread variable is set, `unset` it in this shell (and in the `nohup` commands below, which
inherit it) and report it. If `SUITESPARSE_DIR` points at `external/detblas`, stop and report it:
the build differs from the one of the paper's timings.

```sh
if [ -f build/build.ninja ]; then ninja -C build benchBourne makeSynthetic solveCells
else make -C build -j"$(nproc)" benchBourne makeSynthetic solveCells; fi
grep '^PP_SPARSE_SOLVER:' build/CMakeCache.txt      # expect Cholmod
ldd build/benchBourne | grep -E 'cholmod|blas|lapack|mkl|gomp|iomp|not found' # paths, no "not found"

export MPLCONFIGDIR=/tmp/mplcfg
PY=external/bourne/.venv/bin/python
OUT=benchmarks/synthetic/results-ovt-linux-$(date +%Y-%m-%d)
mkdir -p "$OUT"
{ git log -1 --format='commit %H %cd'; git status --short | sed 's/^/  /'; uname -a; lscpu | grep -E 'Model name|^CPU\(s\)'; nproc;
  env | grep -E '^(OMP_|MKL_|OPENBLAS_|GOTO_|BLIS_|NUMEXPR_)' || echo "thread variables: none";
  ldd build/benchBourne | grep -E 'cholmod|blas|lapack|mkl|gomp|iomp';
  grep -E '^(CMAKE_BUILD_TYPE|PP_SPARSE_SOLVER|SUITESPARSE_DIR|CMAKE_CXX_COMPILER):' build/CMakeCache.txt;
  "$PY" -c 'import numpy, scipy; print("numpy", numpy.__version__, "scipy", scipy.__version__)'; uptime; } > "$OUT/environment.txt"
cat "$OUT/environment.txt"
```

If the build fails, stop and report the end of its output.

## 3. Check that the new commit reproduces the published 2D runs (about 1 minute)

The paper's 2D numbers come from `benchmarks/overnight/2026-11-20/log-synthetic.csv` (commit
ff47a20). Rerun our H on seed 1 of the uniform and Voronoi cases and compare the iterations and the
convergence (not the times):

```sh
"$PY" benchmarks/synthetic/run_synthetic.py --seeds 1 --out /tmp/ovt-sanity --no-save > "$OUT/sanity.log" 2>&1
"$PY" - <<'EOF' | tee -a "$OUT/sanity.log"
import csv
old = {r["case"]: r for r in csv.DictReader(open("benchmarks/overnight/2026-11-20/log-synthetic.csv"))
       if r["method"] == "our H" and r["seed"] == "1"}
new = {r["case"]: r for r in csv.DictReader(open("/tmp/ovt-sanity/ours.csv"))}
diff = [(c, old[c]["iterations"], new[c]["iterations"], old[c]["converged"], new[c]["converged"])
        for c in new if c in old and (old[c]["iterations"] != new[c]["iterations"] or old[c]["converged"] != new[c]["converged"])]
print("compared %d cases, %d differ" % (sum(c in old for c in new), len(diff)))
for d in diff:
    print("  %s: iterations %s -> %s, converged %s -> %s" % d)
EOF
```

Expect 120 cases compared. If some differ, report the list to the user and wait for their answer
before going on.

## 4. Generate the 2D OVT cases (not timed, about 20 to 40 minutes)

300 cases (20 sizes n from 10 to 10000, R = 4, 16, 64, seeds 1 to 5), deterministic (seeded): dart
throwing, then 100 OVT Lloyd iterations with `build/solveCells`.

```sh
nohup "$PY" -c "
import sys; sys.path.insert(0, 'benchmarks/synthetic')
import generate as G, run_synthetic as RS
for n in RS.NS:
    for noise in G.NOISE:
        for seed in (1, 2, 3, 4, 5):
            G.make_case('$OUT', n, noise, 'ovt', seed)
    print('n =', n, 'done', flush=True)
" > "$OUT/generate.log" 2>&1 &
```

Wait for `n = 10000 done` in `$OUT/generate.log`, then:

```sh
ls -d "$OUT"/noise*-ovt-*/ | wc -l     # expect 300
"$PY" benchmarks/synthetic/stats.py --volumes ovt --out "$OUT" --md "$OUT/stats.md" > /dev/null 2>&1; cat "$OUT/stats.md"
"$PY" -c "
import json, glob, statistics as S
for k in (0, 1, 2):
    t = [json.load(open(p)) for p in glob.glob('$OUT/noise%d-ovt-*/truth.json' % k)]
    print('R %g: %d cases, Lloyd residual median %.1e max %.1e, aspect median %.2f max %.2f'
          % (t[0]['ratio'], len(t), S.median(x['lloydResidual'] for x in t), max(x['lloydResidual'] for x in t),
             S.median(x['aspectMedian'] for x in t), max(x['aspectMax'] for x in t)))
" | tee "$OUT/ovt-cases.txt"
```

If the count is not 300, or the log has a traceback (e.g. "empty cells"), stop and report it.
Report `stats.md` and `ovt-cases.txt` (expected aspect maxima about 2, 4 and 8).

## 5. Our H on the 2D OVT cases (timed, about 10 to 30 minutes)

Check that the machine is idle first: `uptime` should show a load average below 1. If it does not,
report the load and the top processes to the user before you start.

```sh
uptime > "$OUT/load-start.txt"
nohup "$PY" benchmarks/synthetic/run_synthetic.py --volumes ovt --force --out "$OUT" > "$OUT/run.log" 2>&1 &
echo $! > "$OUT/run.pid"
```

When it ends (`converged ... / 300` at the end of `run.log`): `uptime > "$OUT/load-end.txt"`, then
report the last 15 lines of `run.log` and the summary below:

```sh
"$PY" benchmarks/synthetic/plot_scaling.py --log "$OUT/ours.csv" --out "$OUT" --name scaling-ovt.pdf \
    --md "$OUT/ours-summary.md" > /dev/null 2>&1; head -40 "$OUT/ours-summary.md"
"$PY" -c "
import csv, statistics as S
r = list(csv.DictReader(open('$OUT/ours.csv')))
for k in ('0', '1', '2'):
    s = [x for x in r if x['noise'] == k]; ok = [x for x in s if x['converged'] == 'True']
    print('noise %s: converged %d/%d, iterations median %g max %d, mismatch max %.1e, generator error max %.1e'
          % (k, len(ok), len(s), S.median(int(x['iterations']) for x in ok), max(int(x['iterations']) for x in ok),
             max(float(x['diagramMismatch']) for x in ok), max(float(x['generatorError']) for x in ok)))
print('failed:', [x['case'] + ' ' + x['status'] for x in r if x['converged'] != 'True'])
"
```

## 6. Bourne et al.'s methods on the 2D OVT cases, seed 1 (timed, about 2 to 4 hours)

FW and the subgradient method on all 60 seed-1 cases, SLSQP on n <= 500 (33 cases), each with the
time cap max(60 s, our time on the case) and their own stopping rules, as in the paper's runs on
the uniform and Voronoi cases. Check `uptime` again first.

```sh
cmd="$PY benchmarks/synthetic/run_theirs.py --volumes ovt --seeds 1 --method fw subgrad slsqp --out $OUT --ours $OUT/ours.csv"
echo "$cmd" > "$OUT/theirs-command.txt"
nohup $cmd > "$OUT/theirs.log" 2>&1 &
echo $! > "$OUT/theirs.pid"
```

The run resumes where it stopped if it is restarted with the same command (done (case, method)
pairs are skipped). When it ends (153 rows in `$OUT/theirs.csv`), report:

```sh
"$PY" -c "
import csv, collections, statistics as S
r = list(csv.DictReader(open('$OUT/theirs.csv')))
for m in ('fw', 'subgrad', 'slsqp'):
    s = [x for x in r if x['method'] == m]
    print(m, len(s), dict(collections.Counter(x['stopped'] for x in s)),
          'rule 3 met %d' % sum(x['rule3Met'] == 'True' for x in s),
          'median final centroid residual %.1e' % S.median(float(x['finalShiftResidual']) for x in s))
"
```

## 7. Commit the results

The case directories stay out of git (they are regenerated deterministically); commit the CSVs,
logs and notes only:

```sh
git add -f "$OUT"/{environment.txt,STATUS.md,sanity.log,generate.log,stats.md,ovt-cases.txt,load-start.txt,load-end.txt,run.log,ours.csv,ours-summary.md,theirs-command.txt,theirs.log,theirs.csv}
git commit -m "OVT synthetic runs (2D) on the Linux machine"
git push
```

Report the commit hash. Part 1 is done.

## Part 2: 3D (only when the user asks for it)

Our H only (Bourne et al.'s codes are 2D only). Same steps with `--dim 3` and
`OUT3=benchmarks/synthetic/results3d-ovt-linux-<date>`: step 2's `environment.txt` into `$OUT3`,
step 4 with `G.make_case('$OUT3', n, noise, 'ovt', seed, dim=3)` (expect 300; about 1 hour) and
`stats.py --dim 3 --volumes ovt --out "$OUT3"`, step 5 with
`run_synthetic.py --dim 3 --volumes ovt --force --out "$OUT3"` (about 1 hour), and step 7 for `$OUT3`
(without the theirs files). Report after each step as in part 1.
