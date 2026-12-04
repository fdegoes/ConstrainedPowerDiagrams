# Reproducing the paper's results

Each result in the paper has a script in `reproduce/`. Run the scripts from any directory. Each one
prints its usage when called without arguments (or with a wrong one).

- **`figures`** rebuilds a result's figures and tables from the runs archived in git, in seconds to minutes.
- **`run`** (or a named step) redoes the runs into a new dated directory with an `environment.txt`
  (commit, machine, build, load).
- **`quick`** runs a small version of the same steps as a smoke test.

The paper's timings come from the machine and date listed for each result below. Timings depend on
the machine and its load, so new runs must be compared with each other, not with the paper's
numbers. Iteration counts, convergence and residuals should match up to round-off.

## Setup

```sh
git clone --recursive git@github.com:fdegoes/ConstrainedPowerDiagrams.git && cd ConstrainedPowerDiagrams
reproduce/setup.sh                      # build (no Houdini), tests, Python environment
reproduce/setup.sh --foam               # also the foam data (VoronoiCellSim @ 4e54890)
reproduce/setup.sh --detblas SUITESPARSE_5.4_SRC EIGEN_3.4_SRC   # deterministic BLAS (needed for the splash)
```

`setup.sh` runs:
- `config.sh` with `PP_BUILD_HOUDINI=OFF`. It honours `SUITESPARSE_PATH`, `EIGEN3_PATH` and
  `PP_SPARSE_SOLVER`; on Linux, `config.sh` finds the VFX-set SuiteSparse and cmake.
- the build of `benchBourne makeSynthetic solveCells introFigure runPP2D`, and the solver tests.
- `benchmarks/setup_bourne.sh`, which builds `external/bourne/.venv` with Bourne et al.'s pysdot 0.2.39
  plus our patch. Set `PYTHON`, `BOOST_INCLUDE`, and `UNPINNED=1` on a Python other than 3.12/3.13.

**Deterministic BLAS.** `external/detblas` builds CHOLMOD against Eigen's BLAS. With Accelerate (macOS)
or MKL, the round-off of the supernodal factorization varies from run to run. In the chaotic splash,
this changes whether a run stalls. The other results are robust to it.

**Threads.** The paper's runs fix no thread count for any method: no `OMP_*`, `MKL_*` or `OPENBLAS_*`
variables, so CHOLMOD's BLAS and Bourne et al.'s NumPy/SciPy use their default threads, and runPP2D runs
with `--threads 1`, where the scripts set it. Every `environment.txt` records these variables and the
linked BLAS. Timed runs that should compare with the paper's must leave the variables unset and use the
same CHOLMOD. On the Linux VM that is the VFX-set CHOLMOD 3.0.14, not `external/detblas`.

## Results

| Paper | Script | Paper's run: machine, date | Run time | Archived in git |
|---|---|---|---|---|
| Fig. synthetic-gallery, Fig. scaling, 2D numbers (Sec. 6.1) | `synthetic.sh figures` / `ours2d` | Linux VM, 2026-11-20 | ~30 min | `benchmarks/overnight/2026-11-20/log-synthetic.csv` |
| Their methods on the synthetic cases (Sec. 6.1 text) | `OUT=<ours2d dir> synthetic.sh theirs2d` | Linux VM, 2026-11-24 | 2.5–5 h | `benchmarks/synthetic/results/theirs.csv` |
| Fig. scaling3d, 3D numbers | `synthetic.sh ours3d`, `lognormal3d` | Linux VM, 2026-11-24 / 25 | ~1 h | `benchmarks/synthetic/results3d-linux-2026-11-24`, `results3d-lognormal-linux-2026-11-25` |
| OVT family (Sec. 6.1, in progress) | `synthetic.sh ovt2d`, `theirs-ovt`, `ovt3d` | Linux VM, `benchmarks/LINUX_OVT_PROMPT.md` | ~3–5 h (2D), ~2 h (3D) | `benchmarks/synthetic/results-ovt-linux-<date>` (after the run) |
| Table tab:realizable, Fig. convergence | `bourne_examples.sh figures` / `run` | Linux VM, 2026-11-24 | ~35 min | `benchmarks/bourne/results/table1-own-2026-11-24` |
| Fig. appendix-reducible (gallery) and its recovery claim | `external/bourne/.venv/bin/python latex/figures/nullspace_reducible.py`, `external/bourne/.venv/bin/python benchmarks/reducible/run_reducible.py` (needs `build/benchBourne`, `build/checkHessian`) | Linux workstation, 2026-12-03 | ~2 min each | `benchmarks/reducible/results/summary.txt` |
| Fig. alpha-ablation (Sec. 6.2) | `fitting.sh ablation` | Mac | ~1 min | — |
| Fig. ebsd and its numbers | `fitting.sh ebsd`, `ebsd-compare` | Mac (figure), Linux VM 2026-11-20 (comparison) | 1 min / ~40 min | `benchmarks/overnight/2026-11-20/bourne-approximate/summary.txt` |
| Fig. foam | `fitting.sh foam` | Mac | ~1 min | — (data: `setup.sh --foam`) |
| Four-vortex PPa: tab:flow-ppa-long, Figs. flow-ppa-long-gaps/-energy/-alpha (Sec. 5.3) | `ppa_vortex.sh figures` / `run` | Linux VM, 2026-12-02 | ~3 h (JOBS=3) | `experiments/pp2d/data/ppa-long-runs-energy.tgz` (no frames) |
| Splash PPa: tab:flow-ppa-splash, Figs. flow-ppa-splash-energy/-frames, video | `splash.sh run`, `figures`, `video` | Mac (detblas), 2026-12-03 | ~40 min | — (runs ~830 MB, not in git) |

## Notes and known gaps

- **Long four-vortex runs.** The paper's runs were launched by hand, not by
  `experiments/pp2d/run_pp_diagram.py`, under other names. `ppa_vortex.sh run` repeats them with
  `run_pp_diagram.py` and the same runPP2D flags (their `run.txt` in the archive).
  - `experiments/pp2d/table_long_runs.py` reproduces every row of tab:flow-ppa-long from the archive.
  - Fig. flow-ppa-long-alpha needs the frames at t = 20. The archive has none, so the figure needs
    the runs.
- **Their methods' time cap** is max(60 s, our time on the case). It reads our times from `--ours`,
  which defaults to `benchmarks/synthetic/results/ours.csv`.
- **Mac vs. Linux timings.** Sec. 6.1 and the four-vortex runs are timed on the Linux VM (AMD EPYC
  7763). The alpha ablation, foam and splash timings are from the Mac.
