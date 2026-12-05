# Step 6b, Mac, 2026-12-04 (MAC_BENCHMARKS_PROMPT.md)

## Step 6b, ours (19:16; own rules and common rule, 10 repeats per alpha; identical iterations in both folders)
bound 0.01522: converged, 3 it, 0.0097 s, fit median 0.117 max 1.55 grain sizes.
practical 0.9381: converged, 6 it, 0.0132 s (common folder 0.0134), residuals 2.2e-13 / 1.9e-13, fit median 0.085 max 1.23
(paper: estimate 0.94, 6 iterations, median 0.09, max 1.2).
practical10 9.476 and theirs 9: failed (damping failed) after 99 and 87 it, residuals ~5e-2-1e-1 (paper: our damped
Newton steps stop making progress at alpha = 9). Load 2.50 -> 3.33.

## Step 7d, common rule (2026-12-05 10:41-11:00): stopped by the user's choice
Only our residual at the end of their own-rule runs is needed (in ../ebsd-own-mac-2026-12-04). The one complete run
is kept: fw practical, 600 s cap, 29398 it, shift 1.2e-5 (FW continued past its own rule stalls at ~1e-5).
The interrupted fw theirs run (no summary) was deleted.
