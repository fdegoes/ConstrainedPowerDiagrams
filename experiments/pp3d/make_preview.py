#!/usr/bin/env python3
"""Quick video preview of a runPP3D run (frame CSVs, --keep-frames), with numpy and PIL only: left, the
particles in perspective as depth-shaded discs (painter's order) in the box outline; right, the slice
|z - zc| < width through the middle of the box. Colours: where the particles start (blue below --split
in y at frame 0, e.g. the pool of the drop; orange above, the ball).

Usage:
  /usr/bin/python3 experiments/pp3d/make_preview.py RUN_DIR --out video.mp4
      [--box 0,1,0,1,0,1] [--split 0.2] [--width 0.04] [--fps 25] [--title TEXT]
"""
import argparse
import csv
import glob
import os
import shutil
import subprocess
import tempfile

import numpy as np
from PIL import Image, ImageDraw

W, H = 640, 600  # one panel
BLUE = np.array([28, 126, 214])
ORANGE = np.array([232, 89, 12])


def load(path):
    with open(path) as f:
        rows = list(csv.reader(f))
    head = rows[0]
    a = np.array(rows[1:], dtype=float)
    return np.stack([a[:, head.index("x")], a[:, head.index("y")], a[:, head.index("z")]], axis=1)


class Camera:
    """Perspective camera looking at the box centre from azimuth az, elevation el (y up)."""

    def __init__(self, lo, hi, az=-0.95, el=0.32, dist=2.6):
        self.c = 0.5 * (lo + hi)
        size = np.max(hi - lo)
        self.eye = self.c + dist * size * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
        f = self.c - self.eye
        self.f = f / np.linalg.norm(f)
        self.r = np.cross(self.f, [0.0, 1.0, 0.0])
        self.r /= np.linalg.norm(self.r)
        self.u = np.cross(self.r, self.f)
        # The box (seen from dist times its size) spans about 0.55 of the panel.
        self.scale = 0.55 * min(W, H) * dist

    def project(self, p):
        d = p - self.eye
        depth = d @ self.f
        sx = (d @ self.r) / depth
        sy = (d @ self.u) / depth
        return W / 2 + self.scale * sx, H / 2 - self.scale * sy, depth


def box_edges(lo, hi):
    corners = np.array([[hi[0] if k & 1 else lo[0], hi[1] if k & 2 else lo[1], hi[2] if k & 4 else lo[2]]
                        for k in range(8)])
    edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if bin(a ^ b).count("1") == 1]
    return corners, edges


def render_3d(p, colors, cam, lo, hi, radius):
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    corners, edges = box_edges(lo, hi)
    cx, cy, _ = cam.project(corners)
    for a, b in edges:
        d.line([(cx[a], cy[a]), (cx[b], cy[b])], fill=(150, 150, 150), width=1)
    x, y, depth = cam.project(p)
    order = np.argsort(-depth)  # far first
    dmin, dmax = depth.min(), depth.max()
    shade = 1.0 - 0.45 * (depth - dmin) / max(dmax - dmin, 1e-12)
    rad = radius * cam.scale / depth
    for i in order:
        c = tuple(int(v) for v in colors[i] * shade[i])
        r = max(rad[i], 1.0)
        d.ellipse([x[i] - r, y[i] - r, x[i] + r, y[i] + r], fill=c, outline=tuple(int(0.7 * v) for v in c))
    return img


def render_slice(p, colors, lo, hi, zc, width, radius):
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    s = 0.9 * min(W / (hi[0] - lo[0]), H / (hi[1] - lo[1]))
    ox, oy = (W - s * (hi[0] - lo[0])) / 2, (H - s * (hi[1] - lo[1])) / 2
    d.rectangle([ox, oy, ox + s * (hi[0] - lo[0]), oy + s * (hi[1] - lo[1])], outline=(150, 150, 150))
    m = np.where(np.abs(p[:, 2] - zc) < width)[0]
    r = max(radius * s, 1.5)
    for i in m:
        X = ox + s * (p[i, 0] - lo[0])
        Y = oy + s * (hi[1] - p[i, 1])
        d.ellipse([X - r, Y - r, X + r, Y + r], fill=tuple(int(v) for v in colors[i]))
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--box", default="0,1,0,1,0,1", help="xlo,xhi,ylo,yhi,zlo,zhi")
    ap.add_argument("--split", type=float, default=0.2, help="y at frame 0 separating the two colours")
    ap.add_argument("--width", type=float, default=0.04, help="half-width of the slice in z")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--title", default="")
    a = ap.parse_args()
    b = [float(v) for v in a.box.split(",")]
    lo, hi = np.array([b[0], b[2], b[4]]), np.array([b[1], b[3], b[5]])
    frames = sorted(glob.glob(os.path.join(a.run, "frame_*.csv")))
    with open(os.path.join(a.run, "run.txt")) as f:
        info = dict(l.strip().split(" ", 1) for l in f if " " in l.strip())
    dt = float(info.get("dt", 0.01))
    p0 = load(frames[0])
    colors = np.where((p0[:, 1] > a.split)[:, None], ORANGE, BLUE).astype(float)
    # Disc radius: 0.55 of the radius of the ball of the mean particle volume.
    with open(frames[0]) as f:
        rows = list(csv.reader(f))
    volume = np.mean(np.array([r[rows[0].index("volume")] for r in rows[1:]], dtype=float))
    radius = 0.55 * (3.0 / (4.0 * np.pi) * volume) ** (1.0 / 3.0)
    cam = Camera(lo, hi)
    zc = 0.5 * (lo[2] + hi[2])
    tmp = tempfile.mkdtemp()
    try:
        for k, path in enumerate(frames):
            p = load(path)
            frame = int(os.path.basename(path)[6:10])
            img = Image.new("RGB", (2 * W, H + 40), (255, 255, 255))
            img.paste(render_3d(p, colors, cam, lo, hi, radius), (0, 40))
            img.paste(render_slice(p, colors, lo, hi, zc, a.width, radius), (W, 40))
            d = ImageDraw.Draw(img)
            d.text((20, 12), "%s    t = %.2f" % (a.title, frame * dt), fill=(0, 0, 0))
            d.text((W + 20, 30), "slice |z - %.2g| < %.2g" % (zc, a.width), fill=(80, 80, 80))
            img.save(os.path.join(tmp, "img_%04d.png" % k))
        subprocess.check_call(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps), "-i",
                               os.path.join(tmp, "img_%04d.png"), "-pix_fmt", "yuv420p", "-vcodec", "libx264",
                               a.out])
    finally:
        shutil.rmtree(tmp)
    print("wrote %s (%d frames)" % (a.out, len(frames)))


if __name__ == "__main__":
    main()
