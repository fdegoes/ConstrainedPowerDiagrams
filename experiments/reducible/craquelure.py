#!/usr/bin/env python3
"""Hierarchical craquelure: multi-scale crack patterns by recursive subdivision of a power
diagram (NOTE.md, sections 3-5), every level one power diagram that reduces to all the
coarser ones.

Every cell is refined at every level by a randomized pit: one wedge per edge with a random
slope mu_e (log-normal), so that the cracks between wedges (which must end at the cell's
corners) meet inside in a random weighted skeleton, and, with some probability, one or two
tilted interior pieces (a central chip, or a chip split in two). No grout: the cracks are
drawn as lines whose width decreases with the level that created them; the fragments are
coloured with a painting (the synthetic image of image_mosaic.py), lightly varied per
fragment.

Limitation: a power-diagram refinement has no T-junctions (a new crack ends at a corner of
its parent, or crosses into the neighbour), while real craquelure is mostly T-junctions
(a new crack stops on an older one). The count of T-junctions is reported (0 here).

Writes runs/craquelure/{craquelure.png, craquelure.pdf, closeup.png}. Usage:
  external/bourne/.venv/bin/python -I experiments/reducible/craquelure.py [--levels 4]
"""

import argparse
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection, PolyCollection  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
sys.path.insert(0, os.path.join(HERE, "..", "fracture"))
import cells  # noqa: E402
import refine as R  # noqa: E402
from fractal import evaluate, flat_level, moments  # noqa: E402
from image_mosaic import pixels_in, synthetic_image  # noqa: E402
from subdivide import ccw, clean  # noqa: E402

OUT = os.path.join(HERE, "runs", "craquelure")


def crack_pit(loop, rng, sigma, p_chip):
    """Randomized pit: wedges with log-normal slopes, and possibly a tilted chip (one or
    two interior pieces) below 0 on the boundary."""
    loop = clean(ccw(loop))
    if len(loop) < 3 or cells.polygon_area(loop) < 1e-10:
        return loop, [(np.zeros(2), 0.0)]
    A, cen, S = moments(loop)
    pieces = []
    for k in range(len(loop)):
        a, b = loop[k], loop[(k + 1) % len(loop)]
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([t[1], -t[0]])
        mu = np.exp(sigma * rng.standard_normal())
        pieces.append((mu * n, -mu * n @ a))
    # the value of the wedge pit at the centroid, and a chip somewhat above it
    top = max(g @ cen + c for g, c in pieces)
    if rng.random() < p_chip:
        h = -top * rng.uniform(0.35, 0.7)  # depth of the chip (0 < h < -top)
        far = np.max(np.linalg.norm(loop - cen, axis=1))
        u = rng.standard_normal(2)
        u /= np.linalg.norm(u)
        g = rng.uniform(0.1, 0.6) * h / far * u
        pieces.append((g, -h - g @ cen))
        if rng.random() < 0.4:
            pieces.append((-g, -h + g @ cen))
    # every interior piece must be below 0 on the boundary (the rule)
    for g, c in pieces[len(loop):]:
        assert max(g @ v + c for v in loop) < 0
    return loop, pieces


def t_junctions(polys, tol=1e-9):
    """Vertices of a polygon lying in the interior of an edge of another one."""
    verts = np.unique(np.round(np.vstack([l for _, l in polys]), 9), axis=0)
    count = 0
    for _, l in polys:
        for k in range(len(l)):
            a, b = l[k], l[(k + 1) % len(l)]
            d = b - a
            L2 = d @ d
            if L2 < 1e-18:
                continue
            t = (verts - a) @ d / L2
            cr = np.abs(d[0] * (verts[:, 1] - a[1]) - d[1] * (verts[:, 0] - a[0])) / np.sqrt(L2)
            # strictly inside the edge: farther than 1e-7 from both endpoints (closer ones are
            # the endpoint itself, split by round-off of the hierarchical clipping)
            far = np.minimum(t, 1 - t) * np.sqrt(L2) > 1e-7
            count += int(np.sum((t > 0) & (t < 1) & far & (cr < tol)))
    return count


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", type=int, default=4)
    ap.add_argument("--sigma", type=float, default=0.5, help="log-normal spread of the wedge slopes")
    ap.add_argument("--chip", type=float, default=0.5, help="probability of an interior chip")
    ap.add_argument("--seed", type=int, default=4)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(OUT, exist_ok=True)

    coarse = R.coarse_diagram(seed=5, n=14)
    cur = sorted(coarse["polys"], key=lambda t: t[0])
    flat = coarse
    born = {}  # crack segments by level: the edges of each level's polygons
    levels = [cur]
    for lev in range(1, args.levels + 1):
        new, pits, skipped = [], {}, 0
        for i, loop in cur:
            loop_c, pieces = crack_pit(loop, rng, args.sigma, args.chip)
            pits[i] = pieces
            if len(pieces) == 1:
                new.append((len(new), loop))
                continue
            sub = evaluate(loop_c, pieces)
            area = abs(cells.polygon_area(loop_c))
            got = sum(abs(cells.polygon_area(l)) for _, l in sub["polys"]) if sub["ok"] else 0.0
            if abs(got / area - 1) > 1e-9:
                # a sliver too thin for the clipper: kept unrefined
                pits[i] = [(np.zeros(2), 0.0)]
                new.append((len(new), loop))
                skipped += 1
                continue
            base = len(new)
            # keep indices consistent with flat_level: piece k of cell i -> base + k
            idx = {k: l for k, l in sub["polys"]}
            for k in range(len(pieces)):
                if k in idx:
                    new.append((base + k, idx[k]))
            # placeholders for empty children so that indices stay aligned
            while len(new) < base + len(pieces):
                new.append((len(new), None))
        msg = ""
        if flat is not None and lev <= 2:
            G, L, par, eps = flat_level(flat, pits)
            f2 = cells.solve("diagram", G, domain=R.PLATE, polygons=True, warm={"generators": G, "shiftedWeights": L})
            if f2["ok"]:
                grouped = np.zeros(len(flat["volumes"]))
                np.add.at(grouped, par, f2["volumes"])
                err = np.max(np.abs(grouped - flat["volumes"]) / np.maximum(flat["volumes"], 1e-300))
                msg = "; one flat power diagram (eps %.1e): children sum to their parent to %.1e" % (eps, err)
                flat = f2 if err < 1e-8 else None
        else:
            flat = None
        cur = sorted([(k, l) for k, l in new if l is not None], key=lambda t: t[0])
        # renumber densely (empty children dropped) for the next level
        cur = [(k, l) for k, (_, l) in enumerate(cur)]
        if flat is not None and len(flat["volumes"]) != len(cur):
            flat = None
        levels.append(cur)
        print("level %d: %d fragments (%d slivers kept unrefined)%s" % (lev, len(cur), skipped, msg))
    print("T-junctions in the final pattern: %d (real craquelure: most junctions)" % t_junctions(cur))

    # render: fragments coloured by the painting, cracks by level (coarse = wide)
    img = synthetic_image()
    cols = []
    for _, l in cur:
        r, c = pixels_in(l)
        base = img[r, c].mean(0) if len(r) else np.array([0.6, 0.55, 0.45])
        tone = 0.92 + 0.12 * rng.random()
        cols.append(np.clip(0.75 * base * tone + 0.25 * np.array([0.85, 0.78, 0.6]), 0, 1))
    for name, box, size, scale in (("craquelure", (0, 0, 2, 1), (12, 6), 1.0),
                                   ("closeup", (0.7, 0.35, 1.2, 0.6), (8, 4), 2.5)):
        fig = plt.figure(figsize=size)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.add_collection(PolyCollection([l for _, l in cur], facecolors=cols, edgecolors="none"))
        for lev in range(len(levels) - 1, -1, -1):  # fine first, coarse on top
            segs = []
            for _, l in levels[lev]:
                segs += [(l[k], l[(k + 1) % len(l)]) for k in range(len(l))]
            ax.add_collection(LineCollection(segs, colors=(0.12, 0.09, 0.07),
                                             linewidths=scale * 2.2 * 0.5 ** lev, capstyle="round"))
        ax.set_xlim(box[0], box[2])
        ax.set_ylim(box[1], box[3])
        ax.set_aspect("equal")
        ax.axis("off")
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=170)
        if name == "craquelure":
            fig.savefig(os.path.join(OUT, name + ".pdf"))
        plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
