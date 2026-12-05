# Step 6a, Mac, 2026-12-04 (MAC_BENCHMARKS_PROMPT.md)

## Step 6a (19:16)
voronoi (n = 20): rule 3, 7 it, 13 solves, 0.0018 s, residuals 9.7e-09 / 4.7e-09 (Linux: 7 it, 0.0123 s).
cross (n = 728): rule 3, 25 it, 30 solves, 0.119 s, residuals 8.2e-11 / 2.0e-10 (Linux: 27 it, 0.244 s,
4.6e-12 / 3.1e-12). Load 2.54 -> 2.32.

## Step 7c (2026-12-05 09:38-10:10), their methods, own rules
voronoi: Bourne 2025 261 it 1.12 s cen 6.1e-4; FW 456 it 1.27 s cen 3.5e-3; subgrad 600 it (cap) 2.26 s cen 0.25.
cross: SLSQP 68 it, time cap 1803 s, cen 0.19 (Linux: 212 it, 0.52); FW 1000 it (cap) 31.2 s cen 0.48; subgrad 600 it
(cap) 18.5 s cen 0.49. None meets rule 3. Load 3.03 -> 6.46 (1-min 9.9 at 10:10).
Steps 7b-7c ran with a pause: 7b ended 2026-12-04 23:17, 7c started 2026-12-05 09:38 (the session was idle overnight).
