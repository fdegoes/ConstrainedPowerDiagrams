# /pixar/ws/users/fernando/ConstrainedPowerDiagrams/experiments/pp3d/runs/linux-2026-12-04/full-viscous/corridor

n = 64000, sum Vbar = 1000, h = 0.25, rest depth 1.14, energy scale 2 (E_rest = 11168.1)

| run | span | status | steps | mean gap | rms gap | largest gap | max (t >= 0.1) | kept t=1 | t=1.5 | t=3 | end | Newton it. | diagram ms | step ms | wall s | frames F / reset |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pp | common t <= 20.00 | done | 6425 | 0.0166 | 0.0183 | 0.067 | 0.106 | 0.990 | 0.978 | 0.903 | 0.030 | 1.78 | 5781 | 6338 | 40735 | 0 / 0 |
| ppa8 | common t <= 20.00 | done | 6698 | 0.0043 | 0.0049 | 0.022 | 0.036 | 0.995 | 0.991 | 0.942 | 0.023 | 3.34 | 16694 | 17299 | 115883 | 0 / 0 |

Gaps in h, averaged over the frames of the span; energy kept: (E - E_rest) / (E_0 - E_rest); Newton iterations and times per substep; wall: the whole run (wall.txt); frames F / reset: frames with a substep on the F diagram instead of G_alpha / on the reset diagram (--fallback).
