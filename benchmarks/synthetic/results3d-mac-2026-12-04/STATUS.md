# Step 5a, Mac, 2026-12-04 (MAC_BENCHMARKS_PROMPT.md)

## Step 5a (17:01-17:30; timed 17:04-17:30)
600 cases, 0 tracebacks. Converged 599/600, iterations 5 to 131 (median 7).
Not converged: noise2-voronoi-43-3, iteration limit (400 it, 4 attempts, 74 s), residuals 9.8e-09 / 1.3e-08
(volume / centroid in cell sizes): within 30% of the tolerance, below the 1e-7 stop threshold (Linux: the same
case, at the limit within 0.1%). Restarted: noise0-voronoi-62-4 (2 attempts, 131 it).
uniform noise 0/1/2: iterations median 7 / 7 / 8, max 10-11; s max 9.8-10.1.
voronoi noise 0/1/2: iterations median 6 / 7 / 7, max 131 / 11 / 11; s max 27.1 / 7.2 / 6.5.
Median time at n = 10000: 7.98 s (Linux: 26-41 s); slopes 0.99-1.08, pooled 1.04.
Load 4.52 -> 3.17 (per case ~3.5 at the end).
Cleanup: all case folders deleted.
