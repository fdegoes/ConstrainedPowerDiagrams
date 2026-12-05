# EBSD runs (benchmarks/bourne/run_ebsd.py)

Generated 2026-12-05 11:00 from the runs in this directory (host dynasty). Times are charged seconds: the evaluations of the common rule are excluded; ours is the median of its repeats.

Common rule: volume and shift residuals of H_alpha <= 1e-08. Fit: |c_i - b_i| / sqrt(Vbar_i), in grain sizes, at the last iterate.

| method | α | stop | iterations | solves | time (s) | volume | shift | common rule at | own rule at | fit median | fit max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours | bound 0.01522 | converged | 3 | 11 | 0.00979 (min 0.0082, 10 runs) | 3.9e-09 | 3.2e-09 | it 3, 0.00992 s | - | 0.117 | 1.552 |
| ours | practical 0.9381 | converged | 6 | 14 | 0.0134 (min 0.0129, 10 runs) | 2.2e-13 | 1.9e-13 | it 6, 0.0137 s | - | 0.085 | 1.230 |
| ours | practical10 9.476 | failed: damping failed | 99 | 137 | 0.136 (min 0.134, 10 runs) | 4.9e-02 | 1.1e-01 | - | - | 0.037 | 0.598 |
| ours | theirs 9 | failed: damping failed | 87 | 141 | 0.136 (min 0.134, 10 runs) | 8.1e-02 | 9.2e-02 | - | - | 0.037 | 0.623 |
| fw | practical 0.9381 | time cap | 29398 | 29399 | 600 | 3.3e-14 | 1.2e-05 | - | it 13, 0.284 s, shift 3.4e-02 | 0.085 | 1.230 |
