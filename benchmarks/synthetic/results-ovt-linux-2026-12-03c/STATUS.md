# OVT synthetic runs (R = 2, 3, 4), Linux, 2026-12-03

Steps 1-3 as in results-ovt-linux-2026-12-03 (commit 730db2d plus the ratio change: benchmarks/ovt/ovt.py RATIOS = (2, 3, 4), generate.py docstring, plot_scaling.py labels); environment.txt and sanity.log copied (120/120 cases match). Earlier attempts: R = 4, 16, 64 (results-ovt-linux-2026-12-03, R = 16/64 fail from n ~ 500) and R = 2, 4, 6 (results-ovt-linux-2026-12-03b, R = 6 fails from n = 2336), both stopped in step 5.

## Step 4 (16:04:19)
300 OVT cases (R = 2, 3, 4) generated, no traceback. ovt-cases.txt:
    R 2: 100 cases, Lloyd residual median 8.6e-03 max 2.0e-02, aspect median 1.11 max 1.41
    R 3: 100 cases, Lloyd residual median 8.4e-03 max 3.0e-02, aspect median 1.21 max 1.73
    R 4: 100 cases, Lloyd residual median 9.3e-03 max 2.6e-02, aspect median 1.30 max 1.99

## Step 5 (16:41:13) STOPPED on failures (user rule)
288 of 300 cases logged. R = 4 fails at n = 4833 (seed 5) and 6952 (seeds 1, 2); R = 2, 3 all converged up to the stop.
