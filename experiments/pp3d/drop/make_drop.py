#!/usr/bin/env python3
"""The 3D drop: a ball of fluid falling into a pool, in the box [0,1]^3 (box.vol), gravity -y.

The particles are the points of a BCC lattice of spacing a = 1 / N (corners (i + 1/2) a and body
centres (i + 1) a) inside the fluid: the pool 0 < y < D a (D lattice layers) and the ball of radius R
about (0.5, Y, 0.5). Every particle has the target volume (= mass, unit density) of its lattice
cell, a^3 / 2, so that the fluid fills its lattice: targets taken from the geometric volumes of the
pool and the ball differ from it by up to 18% (the lattice cut at y = D a has 3.5 effective layers),
which leaves air voids inside the fluid at the free-surface optimum. Written in the .pp format of the
2015 code (one <Fluid> block, no <Air>: run with --free-surface).

Usage:
  python3 experiments/pp3d/drop/make_drop.py [--n 26] [--layers 4] [--radius 0.2] [--height 0.6] [--out FILE]
"""
import argparse
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=26, help="lattice cells per unit length (a = 1 / n)")
    ap.add_argument("--layers", type=int, default=4, help="pool depth in lattice cells")
    ap.add_argument("--radius", type=float, default=0.2)
    ap.add_argument("--height", type=float, default=0.6, help="y of the ball centre")
    ap.add_argument("--out", default=os.path.join(HERE, "initial.pp"))
    a = ap.parse_args()
    h = 1.0 / a.n
    depth = a.layers * h
    c = (0.5, a.height, 0.5)
    if a.height - a.radius <= depth + h:
        raise SystemExit("the ball must start above the pool")
    pts = []
    for off, m in ((0.5, a.n), (1.0, a.n - 1)):
        for i in range(m):
            for j in range(m):
                for k in range(m):
                    p = ((i + off) * h, (j + off) * h, (k + off) * h)
                    in_pool = p[1] < depth
                    in_ball = sum((p[t] - c[t]) ** 2 for t in range(3)) < a.radius ** 2
                    if in_pool or in_ball:
                        pts.append(p)
    pts.sort(key=lambda p: (p[1], p[2], p[0]))
    pool = sum(1 for p in pts if p[1] < depth)
    ball = len(pts) - pool
    V = 0.5 * h ** 3
    with open(a.out, "w") as f:
        f.write("<Fluid>\n<size %d />\n<offset 0 />\n" % len(pts))
        for p in pts:
            f.write("<Particle>\n<pos %.17g %.17g %.17g />\n<vel 0 0 0 />\n<mass %.17g />\n<pres 0 />\n"
                    "<weight 0 />\n<targetVol %.17g />\n</Particle>\n" % (p[0], p[1], p[2], V, V))
        f.write("</End>\n")
    print("%d particles: pool %d, ball %d; target volume %.6g, fluid volume %.6g (geometric pool + ball %.6g)" %
          (len(pts), pool, ball, V, V * len(pts), depth + 4.0 / 3.0 * math.pi * a.radius ** 3))


if __name__ == "__main__":
    main()
