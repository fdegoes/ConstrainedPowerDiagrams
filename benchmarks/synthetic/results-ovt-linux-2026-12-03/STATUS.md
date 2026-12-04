# OVT synthetic runs, Linux, 2026-12-03

## Step 1 (13:14:15)
Commit 730db2d (includes 6ee60c5, the OVT commit); no local changes; submodules at their recorded commits; benchmarks/ovt/ovt.py present. git pull was run by the user outside the sandbox (.git is read-only here).

## Step 2 (13:14:15)
No thread variables. SUITESPARSE_DIR /pixar/d2/sets/vfx2025.002 (CHOLMOD 3.0.14, MKL BLAS), PP_SPARSE_SOLVER Cholmod, Release. Built benchBourne makeSynthetic solveCells (and runPP2D testIntegrators: PASSED). environment.txt written.

## Step 3 (13:16:49)
Sanity rerun of our H, seed 1: converged 120/120; compared 120 cases with benchmarks/overnight/2026-11-20/log-synthetic.csv, 0 differ (iterations and convergence identical).

## Step 4 (13:39:41)
300 OVT cases generated (generate.log ends with n = 10000 done, no traceback). ovt-cases.txt:
    R 4: 100 cases, Lloyd residual median 9.7e-03 max 2.7e-02, aspect median 1.30 max 1.99
    R 16: 100 cases, Lloyd residual median 1.4e-02 max 3.8e-02, aspect median 2.12 max 3.99
    R 64: 100 cases, Lloyd residual median 1.9e-02 max 1.0e-01, aspect median 3.93 max 7.98
stats.md written (aspect maxima 1.99 / 3.99 / 7.98 for R = 4 / 16 / 64, as expected ~2 / 4 / 8).

## Step 5 (14:23:44) STOPPED by the user
265 of 300 cases logged in run.log; stopped to investigate the R = 16 (noise1) failures before going on. Converged so far: R4 85/85, R16 57/85, R64 41/80 (at 250 cases). Step 5 must be rerun (--force) for clean timings.
