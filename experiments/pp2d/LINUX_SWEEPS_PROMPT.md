# Prompt: the PPa and GMa sweeps, videos, figures and paper update, on the Linux machine

For the user, before pasting: bring the branch `integrator-sweeps` (the commit that adds this
version of the file) to the Linux machine. Do not run this at the same time as another
benchmark. It takes about 4 to 6 hours, most of it for the videos.

Paste everything below the line into a Claude Code session on the Linux machine (the one that
ran `benchmarks/OVERNIGHT_LINUX_PLAN.md`), from the project root.

---

You are running simulations for a research paper on power diagrams with prescribed volumes and
centroids, then updating the paper with the results. A 2D incompressible fluid (the four-vortex
flow, 5000 particles, three initial layouts: `uniform`, `band`, `radial`) is advanced to t = 1 by
two families of integrators:

- **PP** (Power Particles) and **PPa**: each step solves the diagram of F (PP) or of G_alpha (PPa,
  alpha > 0) at the sites, then projects the velocities and advects the sites to the centroids.
  Parameters: time step `dt` and `alpha`.
- **GM** (Gallouët–Mérigot, alpha = 0) and **GMa** (GM with the G_alpha diagram). Parameters:
  `dt`, the time scale `eps` (stiffness 1 / eps^2) and `alpha`.

Every solve stops at the tolerance 1e-4 on both residuals. For each run the driver
(`experiments/pp2d/run_pp_diagram.py`) reports the centroid gaps |c_i - q_i| of the diagram of each
step (rms and largest, in mean spacings h), the volume error, the Newton iterations, the solve time
per step, the kinetic energy and the velocity error against the steady field. It saves the
statistics of each run in `stats.json`, makes a video of its gaps (`render_gaps.py`), and deletes
its frames except those every 0.1 of time (used by the figures).

The timings matter, so the machine must be idle while the sweeps run. Work from the project root
(the folder with `CMakeLists.txt`) and follow the steps in order.

## Rules

- Do not edit `src/`, `tests/`, `benchmarks/` or any script under `experiments/`. If a step fails,
  stop and report the command, its output and the log. Do not work around it.
- You may edit `latex/` in step 9 only, as described there.
- No `sudo`, and no system packages. If a download or network access is needed and fails, stop and
  report it.
- Never run two sweeps at the same time, and run nothing else heavy while they run. Check first that
  no other benchmark is running (`pgrep -af 'runPP2D|run_ebsd|run_table1|run_synthetic|run_theirs'`).
- Long steps go in the background (`nohup`). Check their logs every 10 to 15 minutes, not more often.
- Report numbers as they are; do not round them into a story. If a result contradicts the
  expectations below, say so.

## 1. Update the repository

```sh
git status --short | head      # report any local changes; do not discard them
git log -1 --oneline           # report the commit; it must be on integrator-sweeps
for f in run_pp_diagram.py render_gaps.py plot_gap_frames.py plot_ppa_figure.py; do
  test -f experiments/pp2d/$f && echo "ok $f"; done
ls experiments/pp2d/yesweights/{square.line,uniform_5k_4vort_centroidal.pp,band2_5k_4vort_centroidal.pp,radial_5k_4vort_centroidal.pp}
df -h .                        # report the free space; at least 20 GB are needed
```

If a script or an input is missing, the commit is not the right one. Stop and tell the user.

## 2. Build runPP2D with the same sparse solver setup as the Mac

On the Mac, runPP2D uses SuiteSparse's CHOLMOD (`PP_SPARSE_SOLVER=Cholmod`, SuiteSparse 5.4 with
Apple's Accelerate BLAS). Since commit `eb33302`, CHOLMOD chooses its factorization itself (the
supernodal one for these systems) at any thread count, and its BLAS is limited to one thread by
the code. The speed of the G_alpha solves depends on the supernodal factorization calling an
optimized BLAS. On Linux this means CHOLMOD linked against OpenBLAS or MKL, not the reference BLAS.

```sh
if [ -f build/build.ninja ]; then ninja -C build runPP2D testIntegrators
else make -C build -j"$(nproc)" runPP2D testIntegrators; fi
grep -E '^(PP_SPARSE_SOLVER|SUITESPARSE_DIR|CMAKE_BUILD_TYPE):' build/CMakeCache.txt   # expect Cholmod, Release
ldd build/runPP2D | grep -E 'cholmod|blas|lapack|mkl|not found'
CH=$(ldd build/runPP2D | awk '/libcholmod/ {print $3}'); ldd "$CH" | grep -E 'blas|lapack|mkl'
build/testIntegrators 2>&1 | tail -1               # expect "PASSED (0 failures)"
```

Report the SuiteSparse prefix and version, and the BLAS that CHOLMOD loads. If it is the reference
BLAS (`libblas.so` from netlib, with no `openblas` or `mkl` anywhere), stop and tell the user. Do
not rebuild SuiteSparse on your own. If there is no `build/` directory, configure it as in
`OVERNIGHT_LINUX_PLAN.md` (Release, Cholmod) with `-DPP_BUILD_HOUDINI=OFF`. Do not set
`PP_MULTITHREADED_FACTORIZATION`.

Then check the speed against the Mac (about 1 minute):

```sh
export MPLCONFIGDIR=/tmp/mplcfg
Y=experiments/pp2d/yesweights; mkdir -p /tmp/speed && printf 'dt: 0.01\ncap_tol: 1e-6\ncap_max_iters: 5\n' > /tmp/speed/param.txt
for v in "F:" "G8:--gadiagram --alpha 8"; do n=${v%%:*}; f=${v#*:}
  build/runPP2D $Y/square.line $Y/uniform_5k_4vort_centroidal.pp /tmp/speed/param.txt /tmp/speed/$n \
    --frames 30 --no-csv --lloydtol 1e-6 --volumetol 1e-4 --threads 1 --integrator powerparticles --sigma 1 --fdiagram $f > /dev/null
  awk -F, -v n=$n 'NR>1{s+=$3;f+=$6;c++} END{printf "%s: solve %.0f ms/step, factorization %.0f ms/step\n", n, 1e3*s/c, 1e3*f/c}' /tmp/speed/$n/timing.csv
done
```

On the Mac: F about 29 ms per step (factorization 8 ms), G8 about 65 ms (factorization 30 ms), a
ratio of about 2.2. Report both lines. If the G8 / F ratio is above 4, or the G8 factorization is
above 100 ms, stop and tell the user: the factorization is not the supernodal one with a fast BLAS.

## 3. Check the Python environment and ffmpeg

```sh
PY=external/bourne/.venv/bin/python
$PY -c "import numpy, scipy, matplotlib, PIL; print(numpy.__version__, scipy.__version__, matplotlib.__version__)"
which ffmpeg || echo "no ffmpeg"
```

If the import fails, run `benchmarks/setup_bourne.sh` as in `OVERNIGHT_LINUX_PLAN.md` step 4. Without
ffmpeg, the videos are written as GIF files instead of MP4 (`render_gaps.py` does it by itself);
report which.

## 4. Smoke test (about 3 minutes)

```sh
$PY experiments/pp2d/run_pp_diagram.py --method gm --tol 1e-4 --dt 0.03 --epsC 1 --epsdt 1 --alpha 4 \
    --frame-every 0.01 --cleanup --video --no-plot --jobs 3 --out /tmp/sweep-smoke
ls /tmp/sweep-smoke/videos; ls /tmp/sweep-smoke/dt0.03/C1/Ga-alpha4 | grep -c frame_
```

It prints a table with three rows, all with `t reached` 0.99. On the Mac (uniform):

| eps | diagram | rms gap: mean | max gap: max | iters/step | K(1)/K(0) | vel err (1) |
|---|---|---|---|---|---|---|
| 0.030 (Cdt1) | GM | 0.0108 | 0.210 | 1.8 | 0.798 | 0.399 |
| 0.141 (C1) | GM | 0.0449 | 0.229 | 1.2 | 0.977 | 0.073 |
| 0.141 (C1) | G, alpha = 4 | 0.0098 | 0.044 | 2.6 | 0.974 | 0.059 |

The gaps and energies should agree to about two digits. There should be 3 videos and 12 frames.
If a row says `(failed)`, or the gaps differ by more than 10%, stop and report it.

## 5. The PPa sweep (about 1 to 1.5 hours)

dt in {0.005, 0.01, 0.02, 0.03}, alpha in {0 (F), 1, 2, 4, 8, 16, 32}, three layouts, with a
video per run; then the scan of large alpha at dt = 0.01 (64 to 1024; 128 and above are expected to
fail early), without videos.

```sh
nohup sh -c 'for f in uniform band radial; do
  external/bourne/.venv/bin/python experiments/pp2d/run_pp_diagram.py --method pp --flow $f --tol 1e-4 \
    --dt 0.005 0.01 0.02 0.03 --alpha 1 2 4 8 16 32 \
    --frame-every 0.01 --cleanup --video --no-plot --jobs 7 > experiments/pp2d/runs/pp-diagram-dt-$f.log 2>&1
  cp experiments/pp2d/runs/pp-diagram-tol0.0001-$f/summary.csv experiments/pp2d/runs/pp-diagram-tol0.0001-$f/summary-dt.csv
  external/bourne/.venv/bin/python experiments/pp2d/run_pp_diagram.py --method pp --flow $f --tol 1e-4 \
    --dt 0.01 --alpha 64 128 256 512 1024 --frame-every 1 --cleanup --no-plot --jobs 5 \
    > experiments/pp2d/runs/pp-diagram-scan-$f.log 2>&1
  cp experiments/pp2d/runs/pp-diagram-tol0.0001-$f/summary-dt.csv experiments/pp2d/runs/pp-diagram-tol0.0001-$f/summary.csv
done' > /tmp/pp-sweep.out 2>&1 &
```

28 runs per layout, plus 5 for the scan. The tables go to
`experiments/pp2d/runs/pp-diagram-dt-<layout>.log` and `pp-diagram-scan-<layout>.log`, the videos to
`experiments/pp2d/runs/pp-diagram-tol0.0001-<layout>/videos/`. (The scan rewrites `summary.csv`; the
commands put the dt sweep's back, which the figures read.)

## 6. The GMa sweep (about 2 to 3 hours)

dt in {0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1} (CFL substeps disabled with `--cfl 1000`, so
that every step is dt), eps = C h / U0 with C in {1/8, 1/4, 1/2, 1}, plus eps = dt (the baseline
recommended for GM by the user, from bib/levy-course.pdf), alpha in {0 (GM), 1, 2, 4, 8, 16, 32},
three layouts, a video per run. The driver skips the (dt, eps, alpha) that violate the stability
bound dt < 2 eps / sqrt(1 + alpha) and lists them first: 139 runs per layout.

```sh
nohup sh -c 'for f in uniform band radial; do
  external/bourne/.venv/bin/python experiments/pp2d/run_pp_diagram.py --method gm --flow $f --tol 1e-4 \
    --dt 0.005 0.01 0.02 0.03 0.05 0.075 0.1 --epsC 0.125 0.25 0.5 1 --epsdt 1 --alpha 1 2 4 8 16 32 \
    --cfl 1000 --frame-every 0.01 --cleanup --video --no-plot --jobs 7 \
    > experiments/pp2d/runs/gm-diagram-dt-$f.log 2>&1 || echo "driver failed for $f"
done' > /tmp/gm-sweep.out 2>&1 &
```

The tables go to `experiments/pp2d/runs/gm-diagram-dt-<layout>.log` (written when a layout is
done), the runs and videos to `experiments/pp2d/runs/gm-diagram-tol0.0001-<layout>/`. Some runs with
large alpha fail; that is a result, not an error (the table marks them `(failed)`). If the driver
itself stops with a Python traceback, stop and report it.

## 7. Plots and frame figures

PPa (the paper's Figure `flow-ppa` and the numbers of Table `tab:flow-ppa`):

```sh
$PY experiments/pp2d/plot_ppa_figure.py | tee experiments/pp2d/runs/ppa-table.txt   # Figure flow-ppa; the table rows
for f in uniform band radial; do
  $PY experiments/pp2d/plot_gap_frames.py --runs experiments/pp2d/runs/pp-diagram-tol0.0001-$f \
      --dt 0.01 --alpha 0 2 8 32 --magnify 20 --out latex/figures/flow-ppa-frames-$f.pdf
done
```

GMa (the stiff baseline eps = dt, GM at eps = h / U0, and ours at eps = h / U0):

```sh
for f in uniform band radial; do
  $PY experiments/pp2d/plot_gap_frames.py --runs experiments/pp2d/runs/gm-diagram-tol0.0001-$f --dt 0.01 \
      --col 'Cdt1:0:GM, $\varepsilon = \Delta t$' --col 'C1:0:GM, $\varepsilon = h/U_0$' \
      --col 'C1:2:ours, $\alpha = 2$' --col 'C1:4:ours, $\alpha = 4$' --col 'C1:8:ours, $\alpha = 8$' \
      --magnify 5 --out latex/figures/flow-gma-frames-$f.pdf
done
```

Look at every PNG written next to the PDFs. If a panel says "no frame (run stopped)", report which.
Each figure takes the frame with the largest gap of its first column and the same window in every
column.

## 8. Check, package, and erase the runs

```sh
cd experiments/pp2d/runs
for f in pp-diagram-dt-*.log pp-diagram-scan-*.log gm-diagram-dt-*.log; do
  echo "$f: $(grep -c '^| 0' $f) rows, $(grep -c failed $f) failed"; done
ls pp-diagram-tol0.0001-*/videos/* gm-diagram-tol0.0001-*/videos/* | wc -l
tar czf ~/sweeps-linux.tgz pp-diagram-dt-*.log pp-diagram-scan-*.log gm-diagram-dt-*.log ppa-table.txt \
    pp-diagram-tol0.0001-*/summary*.csv gm-diagram-tol0.0001-*/summary.csv \
    pp-diagram-tol0.0001-*/videos gm-diagram-tol0.0001-*/videos
ls -lh ~/sweeps-linux.tgz
cd ../../..
```

Expected: 28 rows per `pp-diagram-dt` log, 5 per scan log, 139 per `gm-diagram-dt` log; 84 PPa and
417 GMa videos. Only after the archive exists and its size is reported, and after step 7's figures
are written, erase the run directories (they hold the frames and per-run files; everything the
paper needs is in the archive and in `latex/figures/`):

```sh
rm -rf experiments/pp2d/runs/pp-diagram-tol0.0001-* experiments/pp2d/runs/gm-diagram-tol0.0001-*
df -h .
```

## 9. Update the paper

The results are in `latex/flow.tex`: Sec. 5.2 (`sec:flow-penalty`, paragraphs "Experiments" and
"Results", Table `tab:flow-gma`) for GM and GMa, and Sec. 5.3 (`sec:flow-pp-softened`, paragraphs
"Experiments" and "Results", Figure `fig:flow-ppa`, Table `tab:flow-ppa`) for PP and PPa. The old
results subsection in `latex/results.tex` is commented out on purpose; leave it. Back up
`latex/flow.tex` as `latex/flow_v10.tex` first. Then:

1. Replace every number in those paragraphs, tables, captions and `\incnote`s that comes from the
   sweeps with the Linux numbers (the logs of steps 5 and 6 and the output of `plot_ppa_figure.py`),
   for the same quantities and runs. Keep the sentences; change a statement only when the new
   numbers contradict it, and then list it in your report. (`experiments/pp2d/runs/ppa-table.txt` keeps
   the rows of `tab:flow-ppa` printed in step 7; the run directories are gone by now.) The costs in particular are now lower
   (the G_alpha solve starts from the previous diagram, and the factorization is supernodal): the
   sentences that quote cost ratios, Newton iterations and milliseconds must be recomputed from the
   new `iters/step` and `solve ms/step` columns.
2. Table `tab:flow-gma`: add a first row for GM with eps = dt (`Cdt1`, dt = 0.01), and keep the
   others (GM at the four eps = C h / U0, ours at eps = h / U0 with alpha 2, 4, 8 at dt = 0.01, and
   ours with alpha 4 at the largest dt that completed). In the "Results" paragraph of Sec. 5.2,
   compare ours at eps = h / U0 with GM at eps = dt as well, citing
   `\citet{PlateauHolleville2026Tutorial}` for that choice of eps. Check in `bib/levy-course.pdf`
   that the tutorial does recommend eps = dt for GM; if you cannot find it, write the comparison
   without the citation and tell the user.
3. Add one figure per method, from the uniform layout: `figures/flow-ppa-frames-uniform` in Sec. 5.3
   and `figures/flow-gma-frames-uniform` in Sec. 5.2, as `figure*` environments after the existing
   figure and table of each subsection, with labels `fig:flow-ppa-frames` and `fig:flow-gma-frames`.
   Each caption says what the panels show: the frame (step) with the largest gap of the first
   column, the zoom window about that particle, the cells coloured by gap / h on a log scale, the
   sites as squares and the centroids as dots at q + M (c - q), with M = 20 (PPa) or 5 (GMa), and
   the rms and largest gap of each panel. Refer to each figure once in its "Results" paragraph.
4. The rules of the paper: every display equation numbered and labelled; no forward references
   ("as shown below"); no `⟨·,·⟩` notation; mark new paragraphs with `\revnote{... (date)}`.
5. Build it: `cd latex && latexmk -pdf -interaction=nonstopmode main.tex`; report errors, undefined
   references and overfull boxes caused by your changes.
6. Commit on `integrator-sweeps`: the paper changes and the new figures, with a message listing what
   changed. Do not commit `experiments/pp2d/runs/`. Do not push.

## 10. Report to the user

The commit; the SuiteSparse prefix and version, the BLAS, and the step 2 speed check; the Python
versions and ffmpeg; the smoke-test table; the row, failure and video counts; the size of
`~/sweeps-linux.tgz`; the machine load before and after (`uptime`); the list of statements in the
paper that you changed because the numbers contradicted them; and the commit of the paper update.
