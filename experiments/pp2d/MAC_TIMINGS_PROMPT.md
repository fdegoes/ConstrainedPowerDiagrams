# Prompt: the timings of the PPa and GMa sweeps, on the Mac

For the user, before pasting: bring the commit with this file to the Mac (it must contain `eb33302`,
the solver speedup). Close other heavy applications. It takes about 10 to 15 minutes.

The Linux sweeps (`LINUX_SWEEPS_PROMPT.md`, 2026-12-02) gave the gaps, energies, failures and Newton
iterations of the paper; they do not depend on the machine. This prompt only reruns, one at a time,
the runs whose solve times the paper quotes (Sec. 5.2 and 5.3), so that the times are the Mac's and
not those of seven concurrent runs. No videos and no data are kept, only the tables.

Paste everything below the line into a Claude Code session on the Mac, from the project root.

---

You are measuring the solve times of a 2D fluid integrator (four-vortex flow, 5000 particles) for a
research paper. Work from the project root (the folder with `CMakeLists.txt`) and follow the steps
in order.

## Rules

- Do not edit any file. If a step fails, stop and report the command, its output and the log.
- Run one simulation at a time (`--jobs 1`), and nothing else heavy meanwhile. The machine must be
  idle: check `uptime` first and report it.
- Report the numbers as they are.

## 1. Repository and build

```sh
git status --short | head
git log -1 --oneline
git merge-base --is-ancestor eb33302 HEAD && echo "has eb33302" || echo "MISSING eb33302"
if [ -f build/build.ninja ]; then ninja -C build runPP2D; else make -C build -j"$(sysctl -n hw.ncpu)" runPP2D; fi
grep -E '^(PP_SPARSE_SOLVER|CMAKE_BUILD_TYPE):' build/CMakeCache.txt      # expect Cholmod, Release
sysctl -n machdep.cpu.brand_string; sysctl -n hw.ncpu hw.memsize; sw_vers -productVersion
uptime
```

If `eb33302` is missing, stop and tell the user.

## 2. Speed check (about 1 minute)

```sh
export MPLCONFIGDIR=/tmp/mplcfg
Y=experiments/pp2d/yesweights; mkdir -p /tmp/speed && printf 'dt: 0.01\ncap_tol: 1e-6\ncap_max_iters: 5\n' > /tmp/speed/param.txt
for v in "F:" "G8:--gadiagram --alpha 8"; do n=${v%%:*}; f=${v#*:}
  build/runPP2D $Y/square.line $Y/uniform_5k_4vort_centroidal.pp /tmp/speed/param.txt /tmp/speed/$n \
    --frames 30 --no-csv --lloydtol 1e-6 --volumetol 1e-4 --threads 1 --integrator powerparticles --sigma 1 --fdiagram $f > /dev/null
  awk -F, -v n=$n 'NR>1{s+=$3;f+=$6;c++} END{printf "%s: solve %.0f ms/step, factorization %.0f ms/step\n", n, 1e3*s/c, 1e3*f/c}' /tmp/speed/$n/timing.csv
done
```

Expected: F about 29 ms per step, G8 about 65 ms (2026-12-01). Report both lines.

## 3. The timing runs (about 10 minutes)

```sh
PY=external/bourne/.venv/bin/python; O=/tmp/mac-timings; mkdir -p $O
# PP: the whole uniform sweep (Sec. 5.3 cost range, equal-gap comparison) and Table tab:flow-ppa
$PY experiments/pp2d/run_pp_diagram.py --method pp --flow uniform --tol 1e-4 --dt 0.005 0.01 0.02 0.03 \
    --alpha 1 2 4 8 16 32 --frame-every 1 --cleanup --no-plot --jobs 1 --out $O/pp-uniform > $O/pp-uniform.log 2>&1
for f in band radial; do
  $PY experiments/pp2d/run_pp_diagram.py --method pp --flow $f --tol 1e-4 --dt 0.01 --alpha 16 32 \
      --frame-every 1 --cleanup --no-plot --jobs 1 --out $O/pp-$f > $O/pp-$f.log 2>&1
done
# GM: ours at eps = h/U0, alpha = 4, dt = 0.1 against GM at eps = h/(8 U0), dt = 0.03 (Sec. 5.2)
for f in uniform band radial; do
  $PY experiments/pp2d/run_pp_diagram.py --method gm --flow $f --tol 1e-4 --dt 0.03 0.1 --epsC 0.125 1 \
      --alpha 4 --cfl 1000 --frame-every 1 --cleanup --no-plot --jobs 1 --out $O/gm-$f > $O/gm-$f.log 2>&1
done
uptime
for f in $O/*.log; do echo "== $f"; grep -E '^\| (dt|0)' $f; done
tar czf ~/mac-timings.tgz -C $O $(cd $O && ls *.log)
ls -lh ~/mac-timings.tgz
```

Expected: 28 rows in `pp-uniform.log`, 3 in each of `pp-band.log` and `pp-radial.log`, and in each
`gm-*.log` the rows for eps 0.018 (C0.125) and 0.141 (C1) at dt 0.03 and 0.1 that satisfy the
stability bound (the driver lists the skipped ones first). The gaps, `iters/step` and K(1)/K(0)
should agree to about two digits with the Linux logs (`experiments/pp2d/runs/*-diagram-*.log`, if
present); if a run that completed on Linux fails here, report it.

## 4. Report to the user

The commit; the machine (CPU, cores, memory, macOS) and `uptime` before and after; the two lines of
step 2; every table of step 3 as printed (they are short); and the path and size of
`~/mac-timings.tgz`. The user will bring that archive (a few kB) back to the Linux machine.
