# Step 6b, Mac, 2026-12-04 (MAC_BENCHMARKS_PROMPT.md)

## Step 6b, ours (19:16; own rules and common rule, 10 repeats per alpha; identical iterations in both folders)
bound 0.01522: converged, 3 it, 0.0097 s, fit median 0.117 max 1.55 grain sizes.
practical 0.9381: converged, 6 it, 0.0132 s (common folder 0.0134), residuals 2.2e-13 / 1.9e-13, fit median 0.085 max 1.23
(paper: estimate 0.94, 6 iterations, median 0.09, max 1.2).
practical10 9.476 and theirs 9: failed (damping failed) after 99 and 87 it, residuals ~5e-2-1e-1 (paper: our damped
Newton steps stop making progress at alpha = 9). Load 2.50 -> 3.33.

## Step 7d, own rules (2026-12-05 10:10-10:41), their methods at alpha = practical and theirs only (user's choice)
The common rule is evaluated at every iterate (stops nothing): none of their runs meets it.
fw practical: own rule at 13 it, 0.28 s, shift 3.4e-2. fw theirs (9): 401 it, 9.5 s, shift 0.18.
subgrad practical: 73 it, 0.51 s, shift 7.1e-4. subgrad theirs: 424 it, 3.95 s, shift 8.7e-2.
slsqp: time cap 1800 s, 421 it, own rule not met, fit median 0.048 max 2.97. Load 6.46 at the start.
