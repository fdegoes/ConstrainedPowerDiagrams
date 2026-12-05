## Our H on the synthetic benchmark

Our H converged on 599 of 600 synthetic cases (rule 3 at 1e-08); the iterations range from 5 to 131, with a median of 7.

| n | median time (ms) | median iterations |
|---|---|---|
| 10 | 4.38 | 7.5 |
| 14 | 5.57 | 7 |
| 21 | 7.83 | 7 |
| 30 | 10.6 | 6 |
| 43 | 14.7 | 6 |
| 62 | 20.2 | 6 |
| 89 | 28.1 | 6 |
| 127 | 41.1 | 6.5 |
| 183 | 58.8 | 6 |
| 264 | 88.8 | 7 |
| 379 | 125 | 7 |
| 546 | 191 | 7 |
| 785 | 278 | 7 |
| 1129 | 416 | 8 |
| 1624 | 651 | 8 |
| 2336 | 622 | 8 |
| 3360 | 1.08e+03 | 8 |
| 4833 | 1.96e+03 | 8.5 |
| 6952 | 3.79e+03 | 9 |
| 10000 | 7.98e+03 | 9.5 |

Log-log slope of the median time against n (time ~ n^p), per group:
- low noise, voronoi: p = 1.02
- low noise, uniform: p = 1.08
- mid noise, voronoi: p = 1.01
- mid noise, uniform: p = 1.06
- high noise, voronoi: p = 0.99
- high noise, uniform: p = 1.05
- all cases pooled: p = 1.04

## Matched cases (seed 1, n <= 500)

| method | stopped by | converged | median time (ms) | our residual met at its solution |
|---|---|---|---|---|
| our H | max iterations: 1, rule 3: 599 | 599/600 | 118 | by construction |
