# Prompt: step times of the t = 1 sweeps and the frame figures, on the Linux machine

For the user, before pasting: bring the commit that adds this version of the file to the Linux
machine (it has the `--row` option of `plot_alpha_frames.py`). No simulation is run; it takes about
10 minutes.

The long runs (t = 20) are already in the paper, from `experiments/pp2d/data/ppa-long-runs-energy.tgz`.
What is missing needs the files that only the Linux machine has: the logs of the t = 1 sweeps and
the saved frames of the runs.

Paste everything below the line into a Claude Code session on the Linux machine, from the project
root.

---

You are filling in numbers and figures of a research paper (`latex/flow.tex`, Sec. 5.2 and 5.3,
four-vortex flow, Power Particles "PP" and Gallouët–Mérigot "GM", with the diagram of F or of
G_alpha). The missing numbers are marked `\tbd` (printed as a red ??).

## Rules

- Run no simulation and change no code or script. Only `latex/flow.tex`, `latex/figures/` and
  `FIGS.md` may be edited.
- If a file or directory below is missing, stop and report it; do not substitute other runs.
- Report the numbers as they are.

## 1. Step times of the t = 1 sweeps

The logs `experiments/pp2d/runs/gm-diagram-dt-{uniform,band,radial}.log` and
`pp-diagram-dt-{uniform,band,radial}.log` (2026-12-02) have the columns `solve ms/step` and
`step ms`. Check `git log` / the dates that they are the runs of 2026-12-02 quoted in the paper
(e.g. pp-diagram-dt-uniform.log at dt 0.01: PP 52 ms solve, alpha = 16 218 ms; gm-diagram-dt-uniform.log: GM eps = dt at
dt 0.01 rms gap 0.0085).

Sec. 5.2 and 5.3 have no tables of the t = 1 sweeps any more; the step times go in the text:
- Sec. 5.2, the sentence that starts "Per step, the solve of $\jointdual_\alpha$ with $\tstep \!=\! 0.1$":
  the `step ms` of ours (C 1, alpha 4, dt 0.1) and of GM (C 1/8, dt 0.03), as ranges over the three
  layouts, and check the solve times quoted there (220 / 109 ms uniform, 280 / 88 band, 270 / 73
  radial; derived from run totals) against the logged `solve ms/step`.
- Sec. 5.3, the sentence that starts "The solve dominates the cost of the step": the range of
  `step ms` over all dt and alpha on the uniform layout, for F and for G_alpha.

## 2. Frame figure at t = 20

The frame figures up to t = 1 were removed from the paper.
Figure at t = 20 for the three layouts and both dt, from the frames of the long runs (the runs
of `data/ppa-long-runs-energy.tgz`: video5-* and ppa-video-uniform-a* at dt 0.01, vid02-* and
fig02-uniform-a* at dt 0.02; find their directories under experiments/pp2d/runs). Check that each
directory has a frame at t = 20 and that `--frame-dt` matches its `--csv-every` (video5: every 5
steps = 0.05; the others: 0.1); band and radial only have alpha 0 and 8 (dt 0.01) or 0 and 4
(dt 0.02), so their rows have two panels:

```sh
eval $PY experiments/pp2d/plot_alpha_frames.py --out latex/figures/flow-ppa-long-alpha.pdf --t 20 \
  --row '"uniform, Δt = 0.01"' --run <video5-uniform-a0>:PP_0 --run <ppa-video-uniform-a1>:PP_1 ... \
  --row '"band, Δt = 0.01"' ... --row '"radial, Δt = 0.02"' ...
```

If the runs of a row save their frames at different intervals, `plot_alpha_frames.py` cannot mix
them in one call (one `--frame-dt`); report it and make one figure per interval instead.
Look at every PNG and report how it reads.

## 3. Paper

Replace every `\tbd` in `latex/flow.tex` with the values of step 1. In `fig:flow-ppa-long-alpha`, remove the second
`\includegraphics{figures/flow-ppa-long-alpha-dt0.02}` once `flow-ppa-long-alpha.pdf` holds all
rows, and update its caption. Remove the `\revnote`s that only announce these placeholders. Keep the
style of the surrounding text and avoid forward references. Build the PDF (`latexmk -pdf main.tex`
in `latex/`), check for undefined references and overfull boxes, and update `FIGS.md`.

## 4. Report

The values of step 1 as a table, the figures made, the diff of `latex/flow.tex`, and anything
missing or odd.
