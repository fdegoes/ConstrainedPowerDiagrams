"""Divergence-free velocity fields of the unit square, tangent to its boundary, for the
animated cellular textures (experiments/textures/run_textures.py).

Each field is u = (d psi/dy, -d psi/dx) for a stream function psi that vanishes on the
boundary, so the flow keeps the square and its area. Times are in [0, T].
"""

import numpy as np

PI = np.pi


def _vortex(x, y):
    # psi = sin(pi x) sin(pi y) / pi: one vortex, rigid-like rotation in the middle
    return np.sin(PI * x) * np.cos(PI * y), -np.cos(PI * x) * np.sin(PI * y)


def _four(x, y):
    # psi = sin(2 pi x) sin(2 pi y) / (2 pi): four counter-rotating vortices
    return np.sin(2 * PI * x) * np.cos(2 * PI * y), -np.cos(2 * PI * x) * np.sin(2 * PI * y)


def _stir(x, y):
    # psi = sin^2(pi x) sin^2(pi y) / pi (LeVeque's single vortex): strong stretching
    return (2 * np.sin(PI * x) ** 2 * np.sin(PI * y) * np.cos(PI * y),
            -2 * np.sin(PI * x) * np.cos(PI * x) * np.sin(PI * y) ** 2)


FIELDS = {
    # name: (spatial field, time modulation, final time T)
    "vortex": (_vortex, lambda t, T: 1.0, 1.0),
    "four": (_four, lambda t, T: 1.0, 1.0),
    # reverses at T/2, so every point is back at its start at T
    "stir": (_stir, lambda t, T: np.cos(PI * t / T), 2.0),
}


def velocity(name, pts, t):
    f, g, T = FIELDS[name]
    u, v = f(pts[:, 0], pts[:, 1])
    return g(t, T) * np.stack([u, v], axis=1)


def advect(name, pts, t0, t1, substeps=8):
    """RK4 from t0 to t1 (t1 < t0 integrates backwards)."""
    x = np.array(pts, float)
    h = (t1 - t0) / substeps
    t = t0
    for _ in range(substeps):
        k1 = velocity(name, x, t)
        k2 = velocity(name, x + 0.5 * h * k1, t + 0.5 * h)
        k3 = velocity(name, x + 0.5 * h * k2, t + 0.5 * h)
        k4 = velocity(name, x + h * k3, t + h)
        x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        t += h
    return np.clip(x, 1e-9, 1.0 - 1e-9)
