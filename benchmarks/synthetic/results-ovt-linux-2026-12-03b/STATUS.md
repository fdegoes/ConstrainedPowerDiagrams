# OVT synthetic runs (R = 2, 4, 6), Linux, 2026-12-03

Steps 1-3 as in benchmarks/synthetic/results-ovt-linux-2026-12-03 (same commit 730db2d plus the ratio change in benchmarks/ovt/ovt.py, generate.py docstring, plot_scaling.py labels; environment.txt and sanity.log copied: 120/120 cases match). The R = 4, 16, 64 attempt was stopped in step 5 (R = 16 and 64 failed from n ~ 500, see that folder).

## Step 4 (15:16:22)
300 OVT cases (R = 2, 4, 6) generated, no traceback. ovt-cases.txt:
    R 2: 100 cases, Lloyd residual median 8.6e-03 max 2.0e-02, aspect median 1.11 max 1.41
    R 4: 100 cases, Lloyd residual median 9.4e-03 max 2.2e-02, aspect median 1.30 max 1.99
    R 6: 100 cases, Lloyd residual median 9.7e-03 max 2.5e-02, aspect median 1.47 max 2.44

## Step 5 (15:33:55) STOPPED on failures (user rule: stop on any failure)
252 cases logged. Failures at R = 6 from n = 2336, see run.log.
