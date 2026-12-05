## Our H on the synthetic benchmark

Our H converged on 300 of 300 synthetic cases (rule 3 at 1e-08); the iterations range from 4 to 243, with a median of 11.

| n | median time (ms) | median iterations |
|---|---|---|
| 10 | 1.31 | 6 |
| 14 | 1.36 | 6 |
| 21 | 1.53 | 6 |
| 30 | 1.84 | 6 |
| 43 | 2.41 | 7 |
| 62 | 3.18 | 7 |
| 89 | 4.22 | 8 |
| 127 | 6.29 | 8 |
| 183 | 10.8 | 9 |
| 264 | 18.3 | 10 |
| 379 | 27.5 | 11 |
| 546 | 33.1 | 12 |
| 785 | 51.5 | 13 |
| 1129 | 77.7 | 14 |
| 1624 | 153 | 16 |
| 2336 | 361 | 22 |
| 3360 | 554 | 23 |
| 4833 | 1.46e+03 | 32 |
| 6952 | 1.57e+03 | 31 |
| 10000 | 3.22e+03 | 40 |

Log-log slope of the median time against n (time ~ n^p), per group:
- low noise, ovt: p = 1.08
- mid noise, ovt: p = 1.18
- high noise, ovt: p = 1.32
- all cases pooled: p = 1.18

## Matched cases (seed 1, n <= 500)

| method | stopped by | converged | median time (ms) | our residual met at its solution |
|---|---|---|---|---|
| our H | rule 3: 300 | 300/300 | 23.3 | by construction |
