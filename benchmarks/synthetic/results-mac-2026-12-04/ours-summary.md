## Our H on the synthetic benchmark

Our H converged on 600 of 600 synthetic cases (rule 3 at 1e-08); the iterations range from 5 to 112, with a median of 10.

| n | median time (ms) | median iterations |
|---|---|---|
| 10 | 1.55 | 8 |
| 14 | 1.7 | 8 |
| 21 | 1.9 | 8 |
| 30 | 2.08 | 7 |
| 43 | 2.75 | 8 |
| 62 | 3.63 | 8 |
| 89 | 4.76 | 8.5 |
| 127 | 6.9 | 9 |
| 183 | 11.6 | 10 |
| 264 | 18.6 | 10 |
| 379 | 28.6 | 11 |
| 546 | 33.6 | 11 |
| 785 | 49.5 | 12.5 |
| 1129 | 67.2 | 11.5 |
| 1624 | 104 | 12.5 |
| 2336 | 147 | 12.5 |
| 3360 | 284 | 18 |
| 4833 | 424 | 18.5 |
| 6952 | 631 | 18 |
| 10000 | 1.12e+03 | 21.5 |

Log-log slope of the median time against n (time ~ n^p), per group:
- low noise, voronoi: p = 0.90
- low noise, uniform: p = 1.02
- mid noise, voronoi: p = 0.91
- mid noise, uniform: p = 1.06
- high noise, voronoi: p = 0.91
- high noise, uniform: p = 1.06
- all cases pooled: p = 0.99

## Matched cases (seed 1, n <= 500)

| method | stopped by | converged | median time (ms) | our residual met at its solution |
|---|---|---|---|---|
| our H | rule 3: 600 | 600/600 | 23.3 | by construction |
