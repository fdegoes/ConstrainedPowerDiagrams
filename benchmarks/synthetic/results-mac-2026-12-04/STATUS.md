# Step 4, Mac, 2026-12-04 (MAC_BENCHMARKS_PROMPT.md; steps 1-3 in ../results-ovt-mac-2026-12-04/STATUS.md)

## Step 4 (16:45-17:00; timed 16:48-17:00)
600 cases, 0 tracebacks, converged 600/600. Iterations 5 to 112 (median 10).
uniform noise 0/1/2: iterations median 11 / 12 / 13.5, max 30 / 39 / 44, attempts 1; s median 0.023-0.029, max 2.04-2.51.
voronoi noise 0/1/2: iterations median 8 / 9 / 10.5, max 21 / 112 / 72, attempts max 1 / 2 / 3; s max 0.57 / 2.03 / 5.02.
Median time at n = 10000: 1.12 s (pooled); slopes voronoi 0.90-0.91, uniform 1.02-1.06, pooled 0.99.
Load 3.57 -> 4.28 (run.log up to 5.0 per case): higher than in step 3.
Cleanup: seeds 2-5 deleted (2.3 GB -> 508 MB), 120 seed-1 cases kept for step 7b.
Fig. scaling regenerated (17:03): plot_scaling.py --log results-mac-2026-12-04/ours.csv results-ovt-mac-2026-12-04/ours.csv.

## Step 7b (20:18-23:17), their methods on the uniform and Voronoi seed-1 cases
306 rows (Linux: 306). None meets rule 3. fw 120: their rule 84, iteration cap 3, time cap 33; median final centroid
residual 5.0e-03. subgrad 120: their rule 49, iteration cap 36, time cap 35; median 5.0e-03. slsqp 66 (n <= 500):
rule 1 54, time cap 12; median 5.1e-04 (Linux: 3.5e-04). Load 4.38 -> 3.98.
Cleanup: the 120 seed-1 case folders deleted.
