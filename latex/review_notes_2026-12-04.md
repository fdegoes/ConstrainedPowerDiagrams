# Review notes removed from the paper body on 2026-12-04

Each \revnote (revision made) and \incnote (check still to do) that was in the text, with its file and line.

- intro.tex:39 revnote: Paragraph rewritten on 2026-12-04 (Power Particles is now an application of the Results; previous text in intro\_backup-2026-12-04.tex). Add ``in 3D'' once the drop and corridor runs are in.
- related.tex:25 revnote: Paragraph revised on 2026-12-04: the sentence on constrained Lagrangian integrators and SHAKE was a leftover of the deleted constrained integrator.
- related.tex:30 incnote: Methods of the older fits as described by \citet{Bourne2025Inverting} (pp.~842--843); the original papers are not in bib/.
- implementation.tex:75 revnote: New paragraph (2026-12-04): the coarse correction, \texttt{DualSolver::Parameters::\_coarseGridSize} (on for $\jointdual$ only, off in the integrators of \S\ref{sec:flow}).
- implementation.tex:76 incnote: On Linux: it fixed every OVT failure tested (14 cases, $R = 4$--$8$, $n$ up to 6952, each in one attempt), and among the 120 seed-1 uniform and Voronoi cases it triggers only on one ($n = 6952$, Voronoi, high noise: 59 to 63 iterations). Update with the Mac benchmark run.
- implementation.tex:90 revnote: New paragraph (2026-12-04): src/core/sphereClip.h; tests/testFreeSurface.cpp checks closed forms, additivity and the derivatives in 3D.
- implementation.tex:91 incnote: PCG (src/core/spdSolver.h, --linear-solver pcg): add one sentence if the Linux calibration keeps it for the 3D runs (Mac, 100k drop: PP$_0$ 4--8\,s per frame against 35--50\,s, PP$_8$ 12--18\,s against about 25\,min).
- results.tex:9 revnote: Opening written on 2026-12-04.
- results.tex:53 revnote: New row (2026-12-03, ratios $R = 2, 4, 8$ since 2026-12-04): the anisotropic (OVT) cases, panels by benchmarks/synthetic/gallery.py --volumes uniform voronoi ovt.
- results.tex:218 incnote: Numbers from the 11-20 Linux run and a 10\,s smoke test of \texttt{run\_ebsd.py}; update from \texttt{benchmarks/bourne/results/ebsd-own-<date>} and \texttt{ebsd-common-<date>} (\texttt{benchmarks/LINUX\_EBSD\_PROMPT.md}).
- results.tex:269 revnote: New subsection (2026-12-04): Sec.~5 (flow.tex, previous version in flow\_v17.tex) and the former subsection ``Incompressible Flows'' (results\_backup-2026-12-04.tex) merged and shortened; the GM experiments, the $\alpha$ sweeps and the long-run table moved out (supplemental material).
- results.tex:289 revnote: Runs and numbers: experiments/pp2d/PP\_GA\_REPORT.md (sections 10 and 11), the Linux runs of 2026-12-02 and data/ppa-long-runs-energy.tgz.
- results.tex:296 incnote: Limits: one flow (three layouts), $n \!=\! 5000$; the larger-time-step comparison is up to $t \!=\! 1$ and averaged over the layouts (the $\tstep \!=\! 0.03$ run of PP$_8$ against $\tstep \!=\! 0.005$ of PP$_0$). Timings on Linux (CHOLMOD 3.0.14 with MKL), seven concurrent single-threaded runs on 15 cores.
- results.tex:311 incnote: Splash (2026-12-03, deterministic BLAS): runs/splash-pp-cfl0.25-t10, experiments/pp2d/run\_splash.py --cfl 0.25 --frames 1000; table and energy figure (now supplemental) by plot\_splash\_ppa.py --t-end 8.04; frames by plot\_splash\_frames.py --frame 47 --frame 344.
- results.tex:321 revnote: Placeholder (2026-12-04): the 3D drop and corridor are running on the Linux machine (experiments/pp3d/LINUX\_PP3D\_PROMPT.md); numbers, figure and video to fill in.
- conclusion.tex:8 revnote: Written on 2026-12-04 from the outline latex/outline\_2026-12-04.md; the last three sentences take the place of the Discussion of the former Sec.~5 (flow\_v17.tex).
- conclusion.tex:19 incnote: The GM time-step bound and the exact-centroid tests are from the former Sec.~5 (flow\_v17.tex, eq:softened-time-step and the paragraph ``Exact centroids'', whose runs were deleted); check the Power PIC description against \citet{Qu2022PowerPIC}.
