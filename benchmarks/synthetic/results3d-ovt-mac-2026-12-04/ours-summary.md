## Our H on the synthetic benchmark

Our H converged on 298 of 300 synthetic cases (rule 3 at 1e-08); the iterations range from 4 to 65, with a median of 8.

| n | median time (ms) | median iterations |
|---|---|---|
| 10 | 3.84 | 8 |
| 14 | 4.17 | 6 |
| 21 | 6.17 | 6 |
| 30 | 7.99 | 5 |
| 43 | 11.2 | 5 |
| 62 | 17.1 | 6 |
| 89 | 24 | 6 |
| 127 | 33.7 | 6 |
| 183 | 49.3 | 6 |
| 264 | 71.7 | 6 |
| 379 | 114 | 7 |
| 546 | 167 | 7 |
| 785 | 238 | 7 |
| 1129 | 385 | 8 |
| 1624 | 595 | 8 |
| 2336 | 637 | 9 |
| 3360 | 1.14e+03 | 10 |
| 4833 | 2.11e+03 | 10 |
| 6952 | 4.34e+03 | 11 |
| 10000 | 9.05e+03 | 11 |

Log-log slope of the median time against n (time ~ n^p), per group:
- low noise, ovt: p = 1.12
- mid noise, ovt: p = 1.10
- high noise, ovt: p = 1.15
- all cases pooled: p = 1.09

## Matched cases (seed 1, n <= 500)

| method | stopped by | converged | median time (ms) | our residual met at its solution |
|---|---|---|---|---|
| our H | max iterations: 2, rule 3: 298 | 298/300 | 108 | by construction |
