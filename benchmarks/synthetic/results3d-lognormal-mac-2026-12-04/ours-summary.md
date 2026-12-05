## Our H on the synthetic benchmark

Our H converged on 48 of 48 synthetic cases (rule 3 at 1e-08); the iterations range from 6 to 13, with a median of 9.

| n | median time (ms) | median iterations |
|---|---|---|
| 10 | 4.79 | 9 |
| 30 | 11.7 | 7 |
| 89 | 32 | 6.5 |
| 264 | 104 | 7.5 |
| 785 | 310 | 7.5 |
| 2336 | 710 | 9 |
| 6952 | 4.34e+03 | 10 |
| 10000 | 9.5e+03 | 10.5 |

Log-log slope of the median time against n (time ~ n^p), per group:
- all cases pooled: p = 1.07

## Matched cases (seed 1, n <= 500)

| method | stopped by | converged | median time (ms) | our residual met at its solution |
|---|---|---|---|---|
| our H | rule 3: 48 | 48/48 | 203 | by construction |
