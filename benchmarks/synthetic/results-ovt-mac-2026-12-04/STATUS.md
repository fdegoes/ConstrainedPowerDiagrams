# Mac benchmarks, 2026-12-04 (MAC_BENCHMARKS_PROMPT.md)

Load rule waived by the user (load ~2 before the runs; loads recorded by the scripts).

## Step 1 (14:30)
Commit 55dd99f (up to date), _coarseGridSize 4, RATIOS (2, 4, 8), no thread variables. Release, Cholmod,
SUITESPARSE_DIR ~/MyLibs/SuiteSparse-5.4-arm64 (Accelerate BLAS). Apple M2, 8 cores, 16 GB, macOS 26.7.3.
numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2. Load 1.87 2.18 2.34. Disk 21 GiB free (df).

## Step 2 (14:34-14:35)
120/120 converged; iterations equal to 2026-11-20 except noise2-voronoi-6952-1: 59 -> 76 (Linux with the
coarse correction: 63). Load 2.64 -> 3.64.

## Step 3 restart (14:47)
Two starts killed (SIGKILL) during case generation: the Claude Code sandbox kills caffeinate. Partial cases
deleted; restarted without caffeinate, as a plain background job; the Mac is kept awake by the setting
"Prevent automatic sleeping on power adapter when the display is off".

## Step 3, second failure (15:28)
The 300 cases were generated (no tracebacks, ~15 min), then reproduce/synthetic.sh stopped before the timed
run: line 81, "${extra[@]}": unbound variable (macOS /bin/bash 3.2 with set -u, extra empty except for
lognormal3d). Fixed, with the user's approval, as ${extra[@]+"${extra[@]}"} (same arguments in every
bash). Cases deleted; step 3 rerun in full. Load: 3.17 3.47 3.08.

## Step 3 (15:00-16:45; timed run 15:44-16:44)
300 cases, 0 tracebacks. Aspect: R 2 median 1.11 max 1.41; R 4 1.30 / 1.99; R 8 1.62 / 2.82.
Converged 300/300. R index 0: iterations median 10.5 max 35, attempts max 1, s median 0.020 max 1.86.
R index 1: median 10 max 238, attempts max 3, s median 0.022 max 29.23. R index 2: median 13 max 243,
attempts max 3, s median 0.027 max 29.95. Median time at n = 10000: 3.22 s (40 iterations); slopes
1.08 / 1.18 / 1.32 (pooled 1.18). Load 2.03 -> 2.20 (run.log: ~2.8 per case at the end).
No Linux run with R = 2, 4, 8 to compare (results-ovt-linux-2026-12-04 has no ours.csv).
Cleanup: seeds 2-5 deleted, 60 seed-1 cases kept for step 7a.

## Step 7a (19:17-20:18), their methods on the OVT seed-1 cases
153 rows. None meets rule 3. fw 60: their rule 34, iteration cap 4, time cap 22; median final centroid residual 8.6e-03.
subgrad 60: their rule 26, iteration cap 19, time cap 15; median 8.2e-03. slsqp 33 (n <= 500): rule 1 25, time cap 8;
median 5.7e-05. Load 2.81 -> 5.52 (per-run load column 3.6-6.6; their numerical libraries are multithreaded).
Cleanup: the 60 seed-1 case folders deleted.
