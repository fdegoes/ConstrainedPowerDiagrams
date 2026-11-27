# Prompt: the EBSD runs (ours and Bourne et al.), on the Linux machine

For the user, before pasting: commit and push this file and
`benchmarks/bourne/run_ebsd.py` first, so that `git pull` on the Linux machine
gets them. Do not run this at the same time as another benchmark (e.g.
`benchmarks/LINUX_TABLE1_OWN_PROMPT.md` or `benchmarks/LINUX_3D_PROMPT.md`).

Paste everything below the line into a Claude Code session on the Linux
machine (the one that ran `benchmarks/OVERNIGHT_LINUX_PLAN.md`), from the
project root.

---

You are running a benchmark for a research paper on power diagrams with
prescribed volumes and centroids. It fits a measured grain map (EBSD, 243
grains, the data of Bourne et al.) with our Newton solver of the softened
objective (`H_alpha` in the code) and with three methods of Bourne et al.:
SLSQP (2025), and Frank–Wolfe and a subgradient method (2026). Our solver and
the last two run at four stiffnesses α. There are two runs:

- **own rules**: their methods stop as in their papers and code.
- **common rule**: their methods run until they meet our stopping rule, or
  until a time cap.

The timings are the point of the run, so the machine must be idle while it
runs. Work from the project root (the folder with `CMakeLists.txt`). Follow
the steps in order.

## Rules

- Do not edit `src/`, `tests/` or any script under `benchmarks/`. If a step
  fails, stop and report the command, its output and the log. Do not work
  around it.
- No `sudo`, and no system packages. If a download or network access is
  needed and fails, stop and report it.
- Never run two benchmark steps at the same time, and run nothing else heavy
  during steps 5 and 6. Check first that no other benchmark is running
  (`pgrep -af 'run_ebsd|run_table1|run_synthetic|run_theirs'`).
- Long steps go in the background (`nohup`). Check their logs every 10 to 15
  minutes, not more often.

## 1. Update the repository

```sh
git status --short | head      # report any local changes; do not discard them
git pull
git submodule update --init --recursive
git log -1 --oneline           # report the commit
test -f benchmarks/bourne/run_ebsd.py && echo ok
ls external/bourne/Laguerre-fitting/EBSD_data.txt
```

If `run_ebsd.py` is missing, the pull did not get it. Stop and tell the user.

## 2. Build benchBourne

```sh
if [ -f build/build.ninja ]; then ninja -C build benchBourne
else make -C build -j"$(nproc)" benchBourne; fi
grep '^PP_SPARSE_SOLVER:' build/CMakeCache.txt      # expect Cholmod
ldd build/benchBourne | grep -E 'cholmod|not found' # a path, no "not found"
```

If the build fails, stop and report the end of its output.

## 3. Check the Python environment

```sh
export MPLCONFIGDIR=/tmp/mplcfg
PY=external/bourne/.venv/bin/python
$PY -c "import numpy, scipy, matplotlib, pysdot; print(numpy.__version__, scipy.__version__, matplotlib.__version__)"
$PY benchmarks/bourne/run_ebsd.py --list --own-rules
```

If the import fails, run `benchmarks/setup_bourne.sh` as in
`OVERNIGHT_LINUX_PLAN.md` step 4. Report the versions. The list should show
13 runs, with α ≈ 0.0152 (bound), 0.938 (practical), 9.48 (practical10) and
9 (theirs).

## 4. Smoke test (about 2 minutes)

```sh
$PY benchmarks/bourne/run_ebsd.py --quick --own-rules --out /tmp/ebsd-quick-own
```

Expect (the times mean nothing here):

- `ours` at bound and practical: `converged` in 3 and 6 iterations. At
  practical10 and theirs: `failed: damping failed`. That is expected: these α
  are above our estimate.
- `fw` at bound, practical and theirs: `own rule`. At practical10: `time cap`
  at 10 s.
- `subgrad`: `own rule`, except at bound, where it stops at the
  `iteration cap` (600).
- `slsqp`: `time cap` after a few iterations.
- No `error` in the output.

If a run reports `error`, read `/tmp/ebsd-quick-own/<method>__<alpha>.log`,
then stop and report it.

## 5. Their own rules (about 35 to 40 minutes)

Check that the machine is idle first: `uptime` should show a load average
below 1. If it does not, report the load and the top processes to the user
before you start.

```sh
DATE=$(date +%Y-%m-%d)
OUT=benchmarks/bourne/results/ebsd-own-$DATE
mkdir -p "$OUT"; uptime > "$OUT/load-start.txt"
INH=""; command -v systemd-inhibit >/dev/null && INH="systemd-inhibit --what=sleep:idle --why=ebsd-benchmark"
nohup $INH "$PY" benchmarks/bourne/run_ebsd.py --own-rules --out "$OUT" > "$OUT/run.log" 2>&1 &
echo $! > "$OUT/run.pid"
```

A line `== <method> <alpha>` starts a run, and a result line ends it. Check
progress with `tail -n 3 "$OUT/run.log"`. Ours (10 repeats per α), FW and the
subgradient take a few minutes in all. The SLSQP run usually goes to its
1800 s cap. When the log ends with `wrote .../results.csv and summary.md`:

```sh
uptime > "$OUT/load-end.txt"; cat "$OUT/summary.md"
```

## 6. The common rule (about 2 hours)

Their FW and subgradient run until they meet our rule or reach a 600 s cap.
The rule is evaluated at every iterate, which roughly doubles the wall time
but is not counted in the times. SLSQP is skipped in this mode, since it
solves a different problem.

```sh
OUT=benchmarks/bourne/results/ebsd-common-$DATE
mkdir -p "$OUT"; uptime > "$OUT/load-start.txt"
nohup $INH "$PY" benchmarks/bourne/run_ebsd.py --max-seconds 600 --out "$OUT" > "$OUT/run.log" 2>&1 &
echo $! > "$OUT/run.pid"
```

Expected: FW and the subgradient at bound stop on the `common rule` within
seconds. The other six of their runs stop at the `time cap` (600 s). Report
it if the run goes past 3 hours. When it finishes:

```sh
uptime > "$OUT/load-end.txt"; cat "$OUT/summary.md"
```

## 7. Commit the results and report

The output directories are a few MB (JSON histories, logs, tables). They are
in an ignored folder, so add them with `-f`. Commit only these directories:

```sh
git add -f benchmarks/bourne/results/ebsd-own-$DATE benchmarks/bourne/results/ebsd-common-$DATE
git commit -m "EBSD runs: ours and Bourne et al., own and common rules (run_ebsd.py)" -- \
    benchmarks/bourne/results/ebsd-own-$DATE benchmarks/bourne/results/ebsd-common-$DATE
git push
```

If the push fails (no credentials or no network), stop and tell the user;
leave the commit in place.

Report to the user:

- the commit of step 1 and the commit of the results;
- the versions (step 3), and `uptime` at the start and end of each run;
- both `summary.md` tables;
- any run whose stop is `error`, with the end of its `.log`;
- the hardware: CPU model (`lscpu | grep 'Model name'`), `nproc`, and RAM
  (`free -g`).

---

## On the Mac, after `git pull`

```sh
export MPLCONFIGDIR=/tmp/mplcfg
PY=external/bourne/.venv/bin/python
$PY benchmarks/bourne/run_ebsd.py --report --out benchmarks/bourne/results/ebsd-own-<date>
$PY benchmarks/bourne/run_ebsd.py --report --out benchmarks/bourne/results/ebsd-common-<date>
```

The EBSD paragraph of `latex/results.tex` (`fig:ebsd`) quotes these runs.
