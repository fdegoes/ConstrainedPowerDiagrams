#!/usr/bin/env hython
"""Karma renders of the 3D runs of run_pp3d.py, in the style of the 2015 Power Particles video (the
"U-Shape" clip, which is the corridor): the particles as spheres at the centroids of their cells,
coloured by their speed (deep blue, through cyan, to white), on a green floor and background, with no
box walls drawn and, for the corridor, the solid inside of the U as a yellow block. One video per run
and no text, for editing; all the runs of a scene share the camera, the lights and the speed scale, so
that their videos can be overlaid.

Input: the render points frame_NNNN.f32 of each run (runPP3D --points-every: per particle the cell
centroid and |v|, float32). The stages are written with the pxr module of Houdini and rendered with
husk (Karma CPU):
  <out>/scene.usda              camera, set, lights, materials (shared by the runs)
  <out>/vmax.txt                the speed of the white end of the ramp (reused when it exists)
  <out>/<run>/frame_NNNN.usdc   the points of a frame over scene.usda (deleted after the render)
  <out>/<run>/png/frame_NNNN.png, <out>/<run>.mp4 (30 fps)
  with --alpha, also <out>/<run>/png_alpha/frame_NNNN.png: the particles alone, the set held out
Rendered frames are skipped, so a render can be restarted.

  hython experiments/pp3d/render_karma.py --from-input corridor|drop [--out DIR] ...   (a test, no run needed)
  hython experiments/pp3d/render_karma.py SCENE_DIR [--runs pp ppa8] [--out DIR] [--res 1920x1080]
      [--samples 64] [--every K] [--first N] [--last N] [--vmax V] [--alpha] [--jobs J] [--keep-usd]
SCENE_DIR is an output directory of run_pp3d.py (one subdirectory per run, e.g. runs/corridor-cfl0.25);
--out defaults to SCENE_DIR/render. husk and ffmpeg must be on the PATH, or under $HFS/bin for husk.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdRender, UsdShade, Vt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))

# Neutral grey floor and backdrop, for contrast with the yellow blocks and the blue-to-white fluid.
FLOOR = (0.36, 0.36, 0.38)
BACKDROP = (0.50, 0.50, 0.52)
YELLOW = (0.98, 0.95, 0.60)
# Karma: one diffuse bounce, no glossy or refractive ones (every material is diffuse), for speed.
KARMA_SETTINGS = {"karma:global:diffuselimit": 1, "karma:global:reflectlimit": 0, "karma:global:refractlimit": 0,
                  "karma:global:volumelimit": 0, "karma:global:ssslimit": 0}
# Speed ramp (|v| / vmax -> colour), piecewise linear, as the 2015 renders.
RAMP_T = np.array([0.0, 0.35, 0.65, 1.0])
RAMP_C = np.array([[0.10, 0.14, 0.80], [0.15, 0.45, 0.95], [0.25, 0.85, 0.80], [1.0, 1.0, 1.0]])
# --ramp gap: the gap scale of plot_cell_slice.py (one hue, light blue at 0 to dark blue at 1; not white), for render
# points whose 4th value is gap / reference (plot_gap_slice.py --points).
GAP_T = np.array([0.0, 1 / 3, 2 / 3, 1.0])
GAP_C = np.array([[0xc3, 0xdb, 0xf6], [0x7f, 0xb0, 0xea], [0x2a, 0x78, 0xd6], [0x0b, 0x3a, 0x75]]) / 255.0
# Per scene: camera eye and target (as fractions of the bounding box, y from the floor), focal length
# (mm, 36 mm aperture), height of the solid blocks (the corridor's inside of the U, in units of y).
CAMERAS = {
    "corridor": dict(eye=(1.55, 0.55, 1.75), target=(0.47, 0.0, 0.45), focal=35.0, block=15.0),
    "drop": dict(eye=(1.75, 1.25, 2.05), target=(0.5, 0.12, 0.5), focal=35.0, block=0.0),
}


def read_info(d):
    return dict(l.split(None, 1) for l in open(os.path.join(d, "run.txt")).read().splitlines() if " " in l)


def read_vol(path):
    """Bounding box (lo, hi) and the <bbox> components of a .vol domain."""
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip()]
    lo, hi = np.array(lines[0].split(), float), np.array(lines[1].split(), float)
    boxes = [np.array(l.replace("/>", "").split()[1:], float) for l in lines[2:] if l.startswith("<bbox")]
    return lo, hi, boxes


def solid_blocks(lo, hi, boxes, height):
    """The bounding box minus the union of the components, as boxes of the given height above lo[1]
    (the components span the height of the corridor)."""
    if not boxes or height <= 0:
        return []
    xs = sorted({lo[0], hi[0]} | {b[0] for b in boxes} | {b[3] for b in boxes})
    zs = sorted({lo[2], hi[2]} | {b[2] for b in boxes} | {b[5] for b in boxes})
    out = []
    for x0, x1 in zip(xs, xs[1:]):
        for z0, z1 in zip(zs, zs[1:]):
            m = (0.5 * (x0 + x1), 0.5 * (z0 + z1))
            if not any(b[0] < m[0] < b[3] and b[2] < m[1] < b[5] for b in boxes):
                out.append(((x0, lo[1], z0), (x1, lo[1] + height, z1)))
    return out


def spacing(pp_path):
    """h = (sum V / n)^(1/3) of the fluid particles of a .pp input."""
    s = open(pp_path).read()
    if "<Air>" in s:
        s = s[:s.index("<Air>")]
    v = np.array(re.findall(r"<targetVol (\S+) />", s), float)
    return (v.sum() / len(v)) ** (1 / 3)


def material(stage, path, color=None, roughness=0.8, specular=0.2, primvar=False):
    mat = UsdShade.Material.Define(stage, path)
    sh = UsdShade.Shader.Define(stage, path + "/surface")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    sh.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    sh.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(specular, specular, specular))
    diffuse = sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    if primvar:
        rd = UsdShade.Shader.Define(stage, path + "/displayColor")
        rd.CreateIdAttr("UsdPrimvarReader_float3")
        rd.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("displayColor")
        diffuse.ConnectToSource(rd.ConnectableAPI(), "result")
    else:
        diffuse.Set(Gf.Vec3f(*color))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    return mat


def box_mesh(stage, path, a, b, mat):
    """An axis-aligned box [a, b] as a mesh with outward faces."""
    m = UsdGeom.Mesh.Define(stage, path)
    p = [(x, y, z) for z in (a[2], b[2]) for y in (a[1], b[1]) for x in (a[0], b[0])]
    m.CreatePointsAttr([Gf.Vec3f(*q) for q in p])
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    m.CreateSubdivisionSchemeAttr("none")
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(mat)
    return m


def write_scene(path, scene, lo, hi, boxes, holdout):
    """camera /World/cam, floor, solid blocks, lights, the particle material; holdout: the set as
    holdout mattes and no visible background (the alpha pass)."""
    cam = CAMERAS[scene]
    stage = Usd.Stage.CreateNew(path)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
    UsdGeom.Xform.Define(stage, "/World")
    size = hi - lo
    span = float(max(size[0], size[2]))
    frac = lambda f: Gf.Vec3d(lo[0] + f[0] * size[0], lo[1] + f[1] * span, lo[2] + f[2] * size[2])
    eye, target = frac(cam["eye"]), frac(cam["target"])
    c = UsdGeom.Camera.Define(stage, "/World/cam")
    c.CreateFocalLengthAttr(cam["focal"])
    c.CreateHorizontalApertureAttr(36.0)
    c.CreateVerticalApertureAttr(20.25)
    c.CreateClippingRangeAttr(Gf.Vec2f(0.01 * span, 100 * span))
    view = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 1, 0))
    c.AddTransformOp().Set(view.GetInverse())
    # All diffuse (no specular): matte particles, and less noise per sample.
    floor = material(stage, "/World/mtl/floor", FLOOR, roughness=1.0, specular=0.0)
    block = material(stage, "/World/mtl/block", YELLOW, roughness=1.0, specular=0.0)
    material(stage, "/World/mtl/fluid", roughness=1.0, specular=0.0, primvar=True)
    big = 40 * span
    f = box_mesh(stage, "/World/set/floor", (lo[0] - big, lo[1] - 0.01 * span, lo[2] - big),
                 (hi[0] + big, lo[1], hi[2] + big), floor)
    prims = [f.GetPrim()]
    for k, (a, b) in enumerate(solid_blocks(lo, hi, boxes, cam["block"])):
        prims.append(box_mesh(stage, "/World/set/block%d" % k, a, b, block).GetPrim())
    if holdout:
        for p in prims:
            p.CreateAttribute("primvars:karma:object:holdoutmode", Sdf.ValueTypeNames.String).Set("matte")
    key = UsdLux.RectLight.Define(stage, "/World/lights/key")
    key.CreateWidthAttr(0.8 * span)
    key.CreateHeightAttr(0.8 * span)
    key.CreateIntensityAttr(4.0)
    key.CreateExposureAttr(0.0)
    kp = Gf.Vec3d(lo[0] + 0.9 * size[0], lo[1] + 1.4 * span, lo[2] + 1.3 * size[2])
    key.AddTransformOp().Set(Gf.Matrix4d().SetLookAt(kp, frac((0.5, 0.0, 0.5)), Gf.Vec3d(0, 1, 0)).GetInverse())
    dome = UsdLux.DomeLight.Define(stage, "/World/lights/dome")
    dome.CreateColorAttr(Gf.Vec3f(*BACKDROP))
    dome.CreateIntensityAttr(1.0)
    if holdout:
        dome.GetPrim().CreateAttribute("karma:light:renderlightgeo", Sdf.ValueTypeNames.Bool).Set(False)
        dome.GetPrim().CreateAttribute("primvars:karma:light:renderlightgeo", Sdf.ValueTypeNames.Bool).Set(False)
    settings = UsdRender.Settings.Define(stage, "/Render/settings")
    settings.CreateCameraRel().SetTargets([c.GetPath()])
    for k, v in KARMA_SETTINGS.items():
        settings.GetPrim().CreateAttribute(k, Sdf.ValueTypeNames.Int).Set(v)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.GetRootLayer().Save()


def write_frame(path, scene_layer, pts, radius, vmax, instanced=False, ramp=(RAMP_T, RAMP_C)):
    """The particles as points (Karma renders them as spheres) or, with instanced, as a PointInstancer of
    one sphere (Storm draws points as flat discs)."""
    stage = Usd.Stage.CreateNew(path)
    stage.GetRootLayer().subLayerPaths.append(os.path.relpath(scene_layer, os.path.dirname(path)))
    if instanced:
        p = UsdGeom.PointInstancer.Define(stage, "/World/fluid")
        ball = UsdGeom.Sphere.Define(stage, "/World/fluid/proto/ball")
        ball.CreateRadiusAttr(radius)
        p.CreatePrototypesRel().SetTargets([ball.GetPath()])
        p.CreatePositionsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts[:, :3])))
        p.CreateProtoIndicesAttr(Vt.IntArray(len(pts), 0))
        bound = ball.GetPrim()
    else:
        p = UsdGeom.Points.Define(stage, "/World/fluid")
        p.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts[:, :3])))
        p.CreateWidthsAttr(Vt.FloatArray([2.0 * radius]))
        p.SetWidthsInterpolation(UsdGeom.Tokens.constant)
        bound = p.GetPrim()
    s = np.clip(pts[:, 3] / vmax, 0.0, 1.0)
    col = np.stack([np.interp(s, ramp[0], ramp[1][:, k]) for k in range(3)], axis=1).astype(np.float32)
    # The ramp is in sRGB; the renderer works in linear colour.
    col = np.where(col <= 0.04045, col / 12.92, ((col + 0.055) / 1.055) ** 2.4).astype(np.float32)
    pv = UsdGeom.PrimvarsAPI(p).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray, UsdGeom.Tokens.vertex)
    pv.Set(Vt.Vec3fArray.FromNumpy(col))
    UsdShade.MaterialBindingAPI.Apply(bound).Bind(UsdShade.Material.Get(stage, "/World/mtl/fluid"))
    stage.GetRootLayer().Save()


RMANTREE = "/dist/sw/rman/27.0.148"


def usdrecord_bin():
    for h in (shutil.which("usdrecord"), "/dist/sw/pxr/27.01.005/bin/usdrecord"):
        if h and os.path.exists(h):
            return h
    sys.exit("usdrecord not found: put USD's bin on the PATH")


def husk_bin():
    h = shutil.which("husk")
    if h:
        return h
    if os.environ.get("HFS"):
        return os.path.join(os.environ["HFS"], "bin", "husk")
    sys.exit("husk not found: put $HFS/bin on the PATH (source houdini_setup)")


# --from-input: the domain and particles of each scene (the drop's small input, for a quick test).
INPUTS = {"corridor": ("experiments/pp3d/corridor/box.vol", "experiments/pp3d/corridor/initial64k.pp"),
          "drop": ("experiments/pp3d/drop/box.vol", "experiments/pp3d/drop/initial.pp")}


def input_points(pp_path, out_dir):
    """A render-points frame from the fluid particles of a .pp input, with the speed replaced by the height
    (0 at the bottom, 1 at the top), so that one frame shows the whole ramp: out_dir/frame_0000.f32."""
    s = open(pp_path).read()
    if "<Air>" in s:
        s = s[:s.index("<Air>")]
    x = np.array(re.findall(r"<pos (\S+) (\S+) (\S+) />", s), float)
    y = x[:, 1]
    speed = (y - y.min()) / max(y.max() - y.min(), 1e-30)
    os.makedirs(out_dir, exist_ok=True)
    np.c_[x, speed].astype(np.float32).tofile(os.path.join(out_dir, "frame_0000.f32"))
    with open(os.path.join(out_dir, "run.txt"), "w") as f:
        f.write("domain %s\nparticles %s\n" % (INPUTS[os.path.basename(os.path.dirname(out_dir))][0], pp_path))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", nargs="?", help="output directory of run_pp3d.py (one subdirectory per run)")
    ap.add_argument("--from-input", choices=list(INPUTS),
                    help="render test without a run: one frame of the scene's input particles, coloured by height "
                         "(into --out, default /tmp/render_karma_test/<scene>)")
    ap.add_argument("--runs", nargs="+", default=["pp", "ppa8"])
    ap.add_argument("--out")
    ap.add_argument("--res", default="1920x1080")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--every", type=int, default=1, help="render every n-th saved frame")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--last", type=int, default=10 ** 9)
    ap.add_argument("--vmax", type=float, help="speed of the white end of the ramp (default: vmax.txt, else "
                    "the 99th percentile of |v| over every 10th frame of the runs)")
    ap.add_argument("--radius", type=float, default=0.55, help="sphere radius in units of h")
    ap.add_argument("--alpha", action="store_true", help="also render the particles alone with alpha")
    ap.add_argument("--ramp", choices=["speed", "gap"], default="speed",
                    help="colour ramp of the 4th value of the render points over [0, vmax]: speed (blue to white) or "
                         "gap (light to dark blue, the scale of plot_cell_slice.py)")
    ap.add_argument("--jobs", type=int, default=2, help="husk processes at a time (threads shared)")
    ap.add_argument("--threads", type=int, help="threads per husk process (default: the cores / --jobs)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--keep-usd", action="store_true")
    ap.add_argument("--renderer", choices=["karma", "storm", "prman"], default="karma",
                    help="karma: husk (Houdini license); storm: usdrecord with USD's OpenGL renderer on the GPU "
                         "(no license; spheres instanced, no shadows); prman: usdrecord with RenderMan (RIS, path "
                         "traced; $RMANTREE, default %s; --threads per frame)" % RMANTREE)
    a = ap.parse_args()
    if a.from_input:
        a.out = os.path.abspath(a.out or os.path.join("/tmp/render_karma_test", a.from_input))
        a.dir = os.path.join(a.out, "runs", a.from_input)
        input_points(INPUTS[a.from_input][1], os.path.join(a.dir, "input"))
        a.runs, a.vmax = ["input"], 1.0
    elif not a.dir:
        ap.error("give a run directory or --from-input SCENE")
    runs = [r for r in a.runs if glob.glob(os.path.join(a.dir, r, "frame_*.f32"))]
    if not runs:
        sys.exit("no render points (frame_*.f32) for %s in %s" % (a.runs, a.dir))
    out = os.path.abspath(a.out or os.path.join(a.dir, "render"))
    os.makedirs(out, exist_ok=True)
    info = read_info(os.path.join(a.dir, runs[0]))
    domain = info["domain"].strip()
    scene = "corridor" if "corridor" in domain else "drop"
    lo, hi, boxes = read_vol(os.path.join(ROOT, domain))
    radius = a.radius * spacing(os.path.join(ROOT, info["particles"].strip()))
    frames = {r: [f for f in sorted(glob.glob(os.path.join(a.dir, r, "frame_*.f32")))
                  if a.first <= int(os.path.basename(f)[6:10]) <= a.last] for r in runs}
    vfile = os.path.join(out, "vmax.txt")
    if a.vmax:
        vmax = a.vmax
    elif os.path.exists(vfile):
        vmax = float(open(vfile).read().split()[0])
    else:
        # Every 10th frame after the start (at rest) and the last one.
        speeds = [np.fromfile(f, np.float32).reshape(-1, 4)[:, 3] for r in runs
                  for f in frames[r][1::10] + frames[r][-1:]]
        vmax = float(np.percentile(np.concatenate(speeds), 99)) if speeds else 0.0
        if not vmax > 0.0:
            sys.exit("the runs have no motion to set the speed scale; pass --vmax")
    open(vfile, "w").write("%.6g\n" % vmax)
    passes = [("png", os.path.join(out, "scene.usda"), False)]
    if a.alpha:
        passes.append(("png_alpha", os.path.join(out, "scene_alpha.usda"), True))
    for _, layer, holdout in passes:
        write_scene(layer, scene, lo, hi, boxes, holdout)
    w, h = a.res.split("x")
    threads = a.threads or max(1, (os.cpu_count() or 1) // max(1, a.jobs))
    storm, prman = a.renderer == "storm", a.renderer == "prman"
    if (storm or prman) and a.alpha:
        sys.exit("--alpha needs --renderer karma")
    husk = usdrecord_bin() if storm or prman else husk_bin()
    env = dict(os.environ)
    if prman:
        env.setdefault("RMANTREE", RMANTREE)
        env["HD_PRMAN_NTHREADS"] = str(threads)
    print("scene %s, runs %s, radius %.4g, vmax %.4g, %d husk jobs x %d threads" % (scene, runs, radius, vmax, a.jobs, threads),
          flush=True)

    def render(job):
        r, f, name, layer = job
        png = os.path.join(out, r, name, os.path.basename(f)[:-4] + ".png")
        if os.path.exists(png):
            return None
        usd = os.path.join(out, r, "%s_%s.usdc" % (os.path.basename(f)[:-4], name))
        write_frame(usd, layer, np.fromfile(f, np.float32).reshape(-1, 4), radius, vmax, instanced=storm,
                    ramp=(GAP_T, GAP_C) if a.ramp == "gap" else (RAMP_T, RAMP_C))
        if storm or prman:  # the height follows from the camera aperture (16:9)
            cmd = [husk, "--camera", "/World/cam", "--renderer", "Storm" if storm else "RenderMan RIS",
                   "--imageWidth", w, "--disableCameraLight", "--enableDomeLightVisibility", "--complexity", "high",
                   usd, png + ".tmp.png"]
        else:
                cmd = [husk, "-R", "BRAY_HdKarma", "-s", "/Render/settings", "-c", "/World/cam", "-r", w, h, "-p",
                   str(a.samples), "-j", str(threads), "-o", png + ".tmp.png", usd]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if p.returncode != 0 or not os.path.exists(png + ".tmp.png"):
            return "%s: %s failed (%d): %s" % (usd, os.path.basename(husk), p.returncode, (p.stderr or p.stdout)[-2000:])
        os.replace(png + ".tmp.png", png)
        if not a.keep_usd:
            os.remove(usd)
        return None

    for r in runs:
        jobs = []
        for name, layer, _ in passes:
            os.makedirs(os.path.join(out, r, name), exist_ok=True)
            jobs += [(r, f, name, layer) for f in frames[r][::a.every]]
        done = 0
        with ThreadPoolExecutor(a.jobs) as pool:
            for err in pool.map(render, jobs):
                if err:
                    sys.exit(err)
                done += 1
                if done % 50 == 0 or done == len(jobs):
                    print("%s: %d / %d frames" % (r, done, len(jobs)), flush=True)
        pngs = sorted(glob.glob(os.path.join(out, r, "png", "frame_*.png")))
        if len(pngs) > 1 and shutil.which("ffmpeg"):
            lst = os.path.join(out, r, "frames.txt")
            with open(lst, "w") as fl:
                fl.writelines("file '%s'\nduration %r\n" % (p, 1.0 / a.fps) for p in pngs)
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst,
                            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2,fps=%d" % a.fps, "-pix_fmt", "yuv420p",
                            "-c:v", "libx264", "-crf", "16", os.path.join(out, r + ".mp4")], check=True)
            print("wrote", os.path.join(out, r + ".mp4"), flush=True)


if __name__ == "__main__":
    main()
