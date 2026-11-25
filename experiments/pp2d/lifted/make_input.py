#!/usr/bin/env python3
"""A centroidal power diagram with n equal volumes in [-1/2, 1/2]^2 (BNOT relaxation of a jittered
grid, experiments/pp2d/detached/pp_centroidal.py), with the four-vortex velocity, as a .pp file.

Usage: external/bourne/.venv/bin/python experiments/pp2d/lifted/make_input.py <n> <out.pp>
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "detached"))
import pp_centroidal as PC  # noqa: E402
import prototype as P  # noqa: E402
from lifted import field  # noqa: E402

n, out = int(sys.argv[1]), sys.argv[2]
m = int(np.ceil(np.sqrt(n)))
rng = np.random.default_rng(0)
g = (np.stack(np.meshgrid(np.arange(m), np.arange(m)), -1).reshape(-1, 2) + 0.5) / m - 0.5
q = g[rng.permutation(len(g))[:n]] + (rng.random((n, 2)) - 0.5) * 0.6 / m
V = np.full(n, 1.0 / n)
q, w, gap, nit = PC.relax(q, V, P.solve_weights(q, V, P.ref.init_w(q, P.OM)), 1e-8)
print("n %d centroid gap %.1e h after %d L-BFGS iterations" % (n, gap, nit))
v, _ = field(q)
with open(out, "w") as f:
    f.write("<Fluid>\n<size %d />\n<offset 0 />\n" % n)
    for i in range(n):
        f.write("<Particle>\n<pos %.15g %.15g />\n<vel %.15g %.15g />\n<mass %.15g />\n<pres 0 />\n<weight %.15g />\n"
                "<targetVol %.15g />\n</Particle>\n" % (q[i, 0], q[i, 1], v[i, 0], v[i, 1], V[i], w[i], V[i]))
    f.write("</Fluid>\n")
