# OVT synthetic runs, R = 1, 2, 4, 6, 8, our H with the need-based pair regularization (Linux, 2026-12-04)

Solver change (uncommitted, off by default): DualSolver::Parameters::_pairNeedStretch / _pairNeedKeep
(benchBourne case key "pairneed s k"); this run uses "pairneed 0.5 0.3" via run_synthetic --case-extra.
Checks before the run (seed 1, uniform and Voronoi, 120 cases):
- default settings (rule off): 0 of 120 differ from benchmarks/overnight/2026-11-20/log-synthetic.csv;
- pairneed 0.5 0.3: 120/120 converged, median iteration change +0, max +16;
- the 7 OVT failures of the earlier attempts (R = 4 n = 4833-6952; R = 6 n = 2336-3360): 7/7 converged.
ovt.RATIOS = (1, 2, 4, 6, 8) (levels 0-4); environment.txt copied from results-ovt-linux-2026-12-03.
Stop rule (user): stop at the first case that does not converge.

## Step 4 (00:38:51)
500 OVT cases generated (R = 1, 2, 4, 6, 8; n = 10..10000; seeds 1-5), no traceback. ovt-cases.txt:
    R 1: 100 cases, Lloyd residual median 9.0e-03 max 2.4e-02, aspect median 1.00 max 1.00
    R 2: 100 cases, Lloyd residual median 8.8e-03 max 2.5e-02, aspect median 1.11 max 1.41
    R 4: 100 cases, Lloyd residual median 9.3e-03 max 2.6e-02, aspect median 1.30 max 1.99
    R 6: 100 cases, Lloyd residual median 1.1e-02 max 2.4e-02, aspect median 1.47 max 2.44
    R 8: 100 cases, Lloyd residual median 1.1e-02 max 3.1e-02, aspect median 1.62 max 2.82

## Step 5 started (00:38:51), load 0.66 1.08 1.36
run_synthetic --volumes ovt --noise 0 1 2 3 4 --case-extra "pairneed 0.5 0.3" --label pairneed; stops at the first non-converged case.

## Step 5 stopped (01:13:39)
First non-converged case: noise4-ovt-1624-2 (R = 8, n = 1624; max iterations, 400 it, 4 attempts, residuals 1.8e-02 / 5.7e-02),
case 372 of 500. The watcher killed only the wrapper and the run went on to 420 cases before the task was stopped
(bench.sh: kill hit the wrapper, not the Python process); those extra results are kept but not part of the stop rule.

Converged up to the first failure (372 cases, n <= 1624): R 1 75/75, R 2 75/75, R 4 75/75, R 6 75/75, R 8 71/72.
All 420 logged cases (n <= 3360, R 8 <= 2336): R 1 85/85, R 2 85/85, R 4 85/85, R 6 83/85, R 8 74/80.
Not converged: R 8 n = 1624 seeds 2, 4; n = 2336 seeds 1, 2, 4, 5; R 6 n = 3360 seeds 1, 3 (all max iterations, residuals 1e-2 .. 4e-1).
Load: about 1 at the start, 4-5.7 during the last part (another process on the machine), so the timings of the
later cases are not reliable; convergence is unaffected. Not run: n >= 4833 for all R.
