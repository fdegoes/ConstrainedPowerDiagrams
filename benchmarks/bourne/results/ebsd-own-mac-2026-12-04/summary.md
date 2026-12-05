# EBSD runs (benchmarks/bourne/run_ebsd.py)

Generated 2026-12-05 11:00 from the runs in this directory (host dynasty). Times are charged seconds: the evaluations of the common rule are excluded; ours is the median of its repeats.

Common rule: volume and shift residuals of H_alpha <= 1e-08. Fit: |c_i - b_i| / sqrt(Vbar_i), in grain sizes, at the last iterate.

| method | α | stop | iterations | solves | time (s) | volume | shift | common rule at | own rule at | fit median | fit max |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ours | bound 0.01522 | converged | 3 | 11 | 0.00974 (min 0.00931, 10 runs) | 3.9e-09 | 3.2e-09 | it 3, 0.00958 s | - | 0.117 | 1.552 |
| ours | practical 0.9381 | converged | 6 | 14 | 0.0132 (min 0.0127, 10 runs) | 2.2e-13 | 1.9e-13 | it 6, 0.0126 s | - | 0.085 | 1.230 |
| ours | practical10 9.476 | failed: damping failed | 99 | 137 | 0.134 (min 0.132, 10 runs) | 4.9e-02 | 1.1e-01 | - | - | 0.037 | 0.598 |
| ours | theirs 9 | failed: damping failed | 87 | 141 | 0.134 (min 0.133, 10 runs) | 8.1e-02 | 9.2e-02 | - | - | 0.037 | 0.623 |
| fw | practical 0.9381 | own rule | 13 | 14 | 0.284 | 3.0e-14 | 3.4e-02 | - | it 13, 0.284 s, shift 3.4e-02 | 0.085 | 1.230 |
| fw | theirs 9 | own rule | 401 | 402 | 9.53 | 2.6e-09 | 1.8e-01 | - | it 401, 9.53 s, shift 1.8e-01 | 0.037 | 0.622 |
| subgrad | practical 0.9381 | own rule | 73 | 73 | 0.509 | 3.9e-14 | 7.1e-04 | - | it 73, 0.509 s, shift 7.1e-04 | 0.085 | 1.230 |
| subgrad | theirs 9 | own rule | 424 | 424 | 3.95 | 2.6e-09 | 8.7e-02 | - | it 424, 3.95 s, shift 8.7e-02 | 0.037 | 0.622 |
| slsqp | none - | time cap | 421 | 205035 | 1.8e+03 | 6.1e-14 | - | - | not met | 0.048 | 2.971 |
