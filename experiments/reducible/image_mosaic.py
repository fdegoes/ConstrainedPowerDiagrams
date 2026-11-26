#!/usr/bin/env python3
"""Image-adaptive mosaic: recursive subdivision of a power diagram (NOTE.md, sections 3-7)
driven by an image, every level one power diagram that reduces to all the coarser ones.

Each tile is refined, by the mosaic rule (a thin grout ring of wedges, one per edge, and
interior tiles), only where the image varies inside it (colour standard deviation above a
threshold and enough pixels), up to --levels levels. The tiles of a refined cell are the
flattened lifted Voronoi diagram of the spatial centroids of a 2-means clustering of the
cell's pixel colours, so that the split follows the image's edges; the tilt keeps every
interior piece below 0 on the boundary (the rule). Grout is never refined.

Each tile is coloured with the mean image colour over it, grout dark. The reconstruction
error (PSNR of the piecewise-constant image over all cells, grout included) is compared
at equal cell count with a density-adapted Voronoi diagram (weighted Lloyd on the image
gradient energy, not reducible to anything) and with an adaptive quadtree.

The image is synthetic (a sunset with a sun, mountains, a lake and a building), on the
2:1 rectangle [0, 2] x [0, 1] of the coarse diagram (refine.coarse_diagram).
Writes runs/image/{input.png, mosaic.png, mosaic.pdf, closeup.png, baseline.png}.
Usage (from the repository root):
  external/bourne/.venv/bin/python -I experiments/reducible/image_mosaic.py [--levels 7]
"""

import argparse
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplcfg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.path import Path  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "apps"))
sys.path.insert(0, os.path.join(HERE, "..", "fracture"))
import cells  # noqa: E402
import refine as R  # noqa: E402
from fractal import evaluate, flat_level, moments  # noqa: E402
from subdivide import ccw, clean  # noqa: E402

W, H = 1024, 512
PIX = 1.0 / H  # pixel size in domain units (domain [0, 2] x [0, 1])
OUT = os.path.join(HERE, "runs", "image")


# --- the synthetic image -------------------------------------------------------------

def synthetic_image():
    x = (np.arange(W) + 0.5) / H
    y = (np.arange(H) + 0.5) / H
    X, Y = np.meshgrid(x, y)  # Y up
    # sky: a vertical sunset gradient
    t = np.clip((Y - 0.45) / 0.55, 0, 1)[..., None]
    sky = (1 - t) * np.array([0.98, 0.55, 0.25]) + t * np.array([0.20, 0.25, 0.55])
    img = sky.copy()
    # sun with a soft halo
    d = np.hypot(X - 1.35, Y - 0.62)
    halo = np.exp(-(d / 0.18) ** 2)[..., None]
    img = img * (1 - 0.5 * halo) + 0.5 * halo * np.array([1.0, 0.85, 0.5])
    img[d < 0.09] = [1.0, 0.92, 0.6]
    # mountains: two jagged ridges
    ridge1 = 0.45 + 0.12 * np.abs(np.sin(2.3 * X + 0.4)) + 0.03 * np.sin(17 * X)
    ridge2 = 0.40 + 0.08 * np.abs(np.sin(3.7 * X + 1.9)) + 0.02 * np.sin(29 * X)
    img[Y < ridge1] = [0.35, 0.22, 0.35]
    img[Y < ridge2] = [0.18, 0.14, 0.25]
    # lake with a reflection band of the sun
    lake = Y < 0.28
    shade = 0.25 + 0.25 * (Y / 0.28)
    img[lake] = np.stack([0.15 * np.ones_like(Y), 0.25 + 0.2 * shade, 0.45 + 0.25 * shade], -1)[lake]
    band = lake & (np.abs(X - 1.35) < 0.05 + 0.15 * (0.28 - Y)) & (np.sin(80 * Y) > 0.2)
    img[band] = [1.0, 0.8, 0.45]
    # a building on the left shore, with windows
    bld = (X > 0.25) & (X < 0.45) & (Y > 0.22) & (Y < 0.55)
    img[bld] = [0.10, 0.10, 0.12]
    win = bld & (np.mod((X - 0.25) * 40, 1) < 0.45) & (np.mod((Y - 0.22) * 30, 1) < 0.4) & (Y > 0.27)
    img[win] = [1.0, 0.85, 0.35]
    # shore
    shore = (Y >= 0.28) & (Y < 0.30 + 0.01 * np.sin(13 * X))
    img[shore & ~bld] = [0.25, 0.18, 0.12]
    return np.clip(img, 0, 1)  # row 0 is y = 0


def pixels_in(loop):
    """Row/column indices of the pixel centres inside a convex polygon."""
    lo = np.floor(loop.min(0) / PIX).astype(int)
    hi = np.ceil(loop.max(0) / PIX).astype(int)
    lo = np.maximum(lo, 0)
    hi = np.minimum(hi, [W, H])
    if np.any(hi <= lo):
        return np.zeros(0, int), np.zeros(0, int)
    cx, cy = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1]))
    pts = np.stack([(cx.ravel() + 0.5) * PIX, (cy.ravel() + 0.5) * PIX], 1)
    m = Path(loop).contains_points(pts)
    return cy.ravel()[m], cx.ravel()[m]


# --- the image-driven mosaic pit -----------------------------------------------------

def image_pit(loop, img, ring, rng):
    """Pieces (g, c) and kinds of the mosaic pit, with the core split along the image:
    seeds at the spatial centroids of a 2-means clustering of the pixel colours."""
    loop = clean(ccw(loop))
    A, cen, S = moments(loop)
    pieces, kinds, depth = [], [], np.inf
    for k in range(len(loop)):
        a, b = loop[k], loop[(k + 1) % len(loop)]
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array([t[1], -t[0]])
        pieces.append((n, -n @ a))
        kinds.append("grout")
        depth = min(depth, abs(n @ (cen - a)))
    h = ring * depth
    r, c = pixels_in(loop)
    cols = img[r, c]
    xy = np.stack([(c + 0.5) * PIX, (r + 0.5) * PIX], 1)
    # 2-means on colour (init: the two most different pixels along the main colour axis)
    u = np.linalg.svd(cols - cols.mean(0), full_matrices=False)[2][0]
    proj = (cols - cols.mean(0)) @ u
    lab = (proj > np.median(proj)).astype(int)
    for _ in range(10):
        m0, m1 = cols[lab == 0].mean(0), cols[lab == 1].mean(0)
        lab = (np.sum((cols - m1) ** 2, 1) < np.sum((cols - m0) ** 2, 1)).astype(int)
        if lab.min() == lab.max():
            break
    ys = []
    if lab.min() != lab.max() and min(np.sum(lab == 0), np.sum(lab == 1)) > 0.05 * len(lab):
        ys = [xy[lab == 0].mean(0), xy[lab == 1].mean(0)]
    if len(ys) < 2 or np.linalg.norm(ys[0] - ys[1]) < 0.05 * np.sqrt(A):
        # no clear structure: split along the long axis of the cell
        ev, U = np.linalg.eigh(S)
        sd = np.sqrt(ev[1])
        ys = [cen - U[:, 1] * sd, cen + U[:, 1] * sd]
    # elongated cells get a third seed in between, so that tiles stay squarish
    ev, U = np.linalg.eigh(S)
    if np.sqrt(ev[1] / ev[0]) > 2.5:
        ys.append(0.5 * (ys[0] + ys[1]) + 0.05 * np.sqrt(A) * rng.standard_normal(2))
    worst = max(max(2 * (y - cen) @ (v - cen) - (y - cen) @ (y - cen) for v in loop) for y in ys)
    kappa = 0.5 * h / max(worst, 1e-300)
    for y in ys:
        g = 2 * kappa * (y - cen)
        pieces.append((g, -h - kappa * (y - cen) @ (y - cen) - g @ cen))
        kinds.append("tile")
    return loop, pieces, kinds


def variation(loop, img):
    r, c = pixels_in(loop)
    if len(r) < 2:
        return 0.0, len(r)
    return float(np.sqrt(np.sum(img[r, c].var(0)))), len(r)


# --- piecewise-constant reconstruction ------------------------------------------------

def psnr(a, b):
    mse = np.mean((a - b) ** 2)
    return 10 * np.log10(1.0 / mse)


def render_cells(polys, img):
    """The image with every cell (polygon) filled with its mean colour."""
    out = np.zeros_like(img)
    for loop in polys:
        r, c = pixels_in(loop)
        if len(r):
            out[r, c] = img[r, c].mean(0)
    return out


def voronoi_baseline(img, n, rng, iters=15):
    """Density-adapted Voronoi with n cells: sites sampled with density ~ gradient energy
    (plus a floor), then weighted Lloyd iterations on the same density (pixel labels)."""
    gy, gx = np.gradient(img.mean(2))
    dens = np.hypot(gx, gy) * H
    dens = dens / dens.mean() + 0.3
    dens /= dens.sum()
    flat = rng.choice(dens.size, size=n, replace=False, p=dens.ravel())
    r, c = np.unravel_index(flat, dens.shape)
    sites = np.stack([(c + 0.5) * PIX, (r + 0.5) * PIX], 1)
    cy, cx = np.mgrid[0:H, 0:W]
    pts = np.stack([(cx.ravel() + 0.5) * PIX, (cy.ravel() + 0.5) * PIX], 1)
    w = dens.ravel()
    for _ in range(iters):
        lab = cKDTree(sites).query(pts)[1]
        ws = np.bincount(lab, w, n)
        ok = ws > 0
        sites[ok, 0] = np.bincount(lab, w * pts[:, 0], n)[ok] / ws[ok]
        sites[ok, 1] = np.bincount(lab, w * pts[:, 1], n)[ok] / ws[ok]
    lab = cKDTree(sites).query(pts)[1]
    out = np.zeros_like(img).reshape(-1, 3)
    cols = np.stack([np.bincount(lab, img.reshape(-1, 3)[:, k], n) for k in range(3)], 1)
    cnt = np.bincount(lab, minlength=n)[:, None]
    cols = cols / np.maximum(cnt, 1)
    out[:] = cols[lab]
    return out.reshape(img.shape), sites


def quadtree(img, n):
    """Adaptive quadtree with about n leaves (split the leaf of largest squared error)."""
    import heapq
    leaves = []

    def err(r0, r1, c0, c1):
        b = img[r0:r1, c0:c1].reshape(-1, 3)
        return float(np.sum((b - b.mean(0)) ** 2))

    heap = []
    for c0 in (0, H):  # two squares of side H
        heapq.heappush(heap, (-err(0, H, c0, c0 + H), (0, H, c0, c0 + H)))
    while len(heap) < n:
        e, (r0, r1, c0, c1) = heapq.heappop(heap)
        if r1 - r0 < 2:
            leaves.append((r0, r1, c0, c1))
            continue
        rm, cm = (r0 + r1) // 2, (c0 + c1) // 2
        for q in ((r0, rm, c0, cm), (r0, rm, cm, c1), (rm, r1, c0, cm), (rm, r1, cm, c1)):
            heapq.heappush(heap, (-err(*q), q))
    leaves += [q for _, q in heap]
    out = np.zeros_like(img)
    for r0, r1, c0, c1 in leaves:
        out[r0:r1, c0:c1] = img[r0:r1, c0:c1].reshape(-1, 3).mean(0)
    return out, len(leaves)


# --- main ----------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--levels", type=int, default=7)
    ap.add_argument("--ring", type=float, default=0.035, help="grout width / depth of the centroid")
    ap.add_argument("--decay", type=float, default=0.85, help="grout width factor per level")
    ap.add_argument("--threshold", type=float, default=0.06, help="colour std that triggers a refinement")
    ap.add_argument("--min-pixels", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    os.makedirs(OUT, exist_ok=True)

    img = synthetic_image()
    plt.imsave(os.path.join(OUT, "input.png"), img[::-1])

    coarse = R.coarse_diagram(seed=3, n=32)
    cur = sorted(coarse["polys"], key=lambda t: t[0])
    kinds = {i: "tile" for i, _ in cur}
    level_of = {i: 0 for i, _ in cur}
    flat = coarse
    for lev in range(1, args.levels + 1):
        new, nk, nl, pits = [], {}, {}, {}
        refined = 0
        for i, loop in cur:
            refine = False
            if kinds[i] == "tile":
                std, npx = variation(loop, img)
                refine = std > args.threshold and npx > args.min_pixels
            if not refine:
                pits[i] = [(np.zeros(2), 0.0)]
                k = len(nk)
                new.append((k, loop))
                nk[k], nl[k] = kinds[i], level_of[i]
                continue
            loop_c, pieces, kk = image_pit(loop, img, args.ring * args.decay ** (lev - 1), rng)
            pits[i] = pieces
            sub = evaluate(loop_c, pieces)
            base = len(nk)
            area = abs(cells.polygon_area(loop_c))
            got = sum(abs(cells.polygon_area(l)) for _, l in sub["polys"])
            assert abs(got / area - 1) < 1e-9, "children do not tile their parent"
            for k in range(len(pieces)):
                nk[base + k], nl[base + k] = kk[k], lev
            new += [(base + k, l) for k, l in sub["polys"]]
            refined += 1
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
        elif lev > 2:
            flat = None
        kinds, level_of, cur = nk, nl, sorted(new, key=lambda t: t[0])
        ntile = sum(v == "tile" for v in kinds.values())
        print("level %d: refined %d tiles -> %d cells (%d tiles, %d grout)%s" % (
            lev, refined, len(cur), ntile, len(cur) - ntile, msg))
        if refined == 0:
            break

    polys = [l for _, l in cur]
    n = len(polys)
    rec = render_cells(polys, img)
    rec_tiles = render_cells([l for i, l in cur if kinds[i] == "tile"], img)
    tile_mask = np.any(rec_tiles > 0, 2)
    p_all = psnr(rec, img)
    p_tiles = psnr(rec[tile_mask], img[tile_mask])
    base, _ = voronoi_baseline(img, n, rng)
    qt, nq = quadtree(img, n)
    nt = int(sum(v == "tile" for v in kinds.values()))
    print("cells %d (tiles %d): PSNR, all cells %.2f dB, tile pixels only %.2f dB; density-adapted Voronoi "
          "(%d cells, not reducible) %.2f dB; adaptive quadtree (%d leaves) %.2f dB" % (
              n, nt, p_all, p_tiles, n, psnr(base, img), nq, psnr(qt, img)))
    base_t, _ = voronoi_baseline(img, nt, rng)
    qt_t, nq_t = quadtree(img, nt)
    print("at the tile count %d: density-adapted Voronoi %.2f dB, quadtree (%d leaves) %.2f dB" % (
        nt, psnr(base_t, img), nq_t, psnr(qt_t, img)))
    plt.imsave(os.path.join(OUT, "baseline.png"), base[::-1])
    plt.imsave(os.path.join(OUT, "reconstruction.png"), rec[::-1])

    # the mosaic: tiles with their mean colour, grout dark
    cols = []
    for i, l in cur:
        if kinds[i] == "grout":
            cols.append((0.09, 0.08, 0.08))
        else:
            r, c = pixels_in(l)
            cols.append(tuple(img[r, c].mean(0)) if len(r) else (0.5, 0.5, 0.5))
    for name, box, size in (("mosaic", (0, 0, 2, 1), (12, 6)), ("closeup", (1.05, 0.18, 1.65, 0.48), (8, 4))):
        fig = plt.figure(figsize=size)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.add_collection(PolyCollection(polys, facecolors=cols, edgecolors=cols, linewidths=0.1))
        ax.set_xlim(box[0], box[2])
        ax.set_ylim(box[1], box[3])
        ax.set_aspect("equal")
        ax.axis("off")
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=170)
        if name == "mosaic":
            fig.savefig(os.path.join(OUT, name + ".pdf"))
        plt.close(fig)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
