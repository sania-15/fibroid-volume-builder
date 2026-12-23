"""Labelled, photo-style cutaway of a uterus with three fibroids.

Sizes are in mm and follow typical adult anatomy. Illustration, not a patient.
Usage: python uterus.py [samples] [width]
"""
import json
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
from PIL import Image
from scipy.interpolate import CubicSpline

import shapes as P
from tissue import S, X_MAP, Z_MAP, tissue

OUT = Path(__file__).parent / "output"
TMP = Path(tempfile.gettempdir())
SAMPLES = int(sys.argv[1]) if len(sys.argv) > 1 else 24
WIDTH = int(sys.argv[2]) if len(sys.argv) > 2 else 900
INTRA, SUBM, SUBS = (-18, 0, 9), (9, 0, 10), (12, 1, 38.5)


def smax(a, b, k):
    return -P.smin(-a, -b, k)


# ---------- shapes (negative inside) ----------
def fib_intra(p):
    d = P.ell(p, INTRA, (8.6, 8, 7.8))
    d = P.smin(d, P.ell(p, (-14.5, 0, 14), (5, 5, 4.6)), 3)
    return P.smin(d, P.ell(p, (-21, 1, 4.5), (4.6, 5, 4.4)), 3)


def fib_subm(p):
    return P.smin(P.ell(p, SUBM, (6.2, 6, 5.8)), P.ell(p, (11, 0, 6.5), (4.2, 4, 3.8)), 3)


def fib_subs(p):
    d = P.ell(p, SUBS, (10.5, 9.5, 9))
    d = P.smin(d, P.ell(p, (18, -2, 41), (6.5, 6, 6)), 4)
    return P.smin(d, P.ell(p, (7.5, -1, 43), (5, 5, 5)), 4)


def womb(p):
    d = P.ell(p, (0, 0, 14), (27.5, 18, 21))
    d = P.smin(d, P.capsule((p[0], p[1] * 1.3, p[2]), (0, 0, 8), (0, 0, -18), 20, 10), 7)
    d = P.smin(d, P.capsule(p, (0, 0, -12), (0, 0, -33), 11, 11.3), 9)
    return P.smin(d, fib_intra(p) - 3.5, 6)


def cavity(p):
    """Flat triangular cavity, narrowing at the internal and external os."""
    x, y, z = p
    t = np.clip((z + 12) / 36, 0, 1)
    canal = np.clip((-12 - z) / 32, 0, 1)
    half = np.where(z > -12, 1.0 + 13.5 * t**1.35, 1.0 + 1.7 * np.sin(np.pi * canal))
    side = (np.abs(x) - half) * 0.85
    top = z - (24 + 0.004 * x**2)
    d = smax(np.maximum(side, -46 - z), top, 1.5)
    return smax(d, -(fib_subm(p) - 1.0), 1.0)


def slit(p, depth=1.8):
    return smax(cavity(p), np.abs(p[1]) - depth, 1)


def vag_half(z):
    return 11 + 4 * np.clip((z + 72) / 38, 0, 1)


def vagina_in(p):
    x, y, z = p
    d = smax(np.abs(x) - vag_half(z), np.abs(y) - (6.5 + 0.22 * np.sin(z * 1.7 + 0.9 * np.sin(x * 0.45) + 0.6 * np.sin(z * 0.6))), 4)
    return smax(d, z + 32, 5)


def vagina_out(p):
    x, y, z = p
    d = smax(np.abs(x) - vag_half(z) - 3.4, np.abs(y) - 10, 6)
    return np.maximum(smax(d, z + 27, 5), -72 - z)


KNOTS = np.array([(19, 5, 28), (33, 6, 33), (49, 7, 36.5), (63, 7, 32), (70, 5, 22), (66, 2, 14.5)], float)
SPL = CubicSpline(np.linspace(0, 1, 6), KNOTS)
RAD = CubicSpline(np.linspace(0, 1, 6), [2.3, 1.7, 2.4, 3.3, 3.9, 4.4])
OVARY = (49, 3, 12)


def tube(p, s):
    u = np.linspace(0, 1, 26)
    pts, r = SPL(u), RAD(u) + 0.22 * np.sin(u * 34)
    pts[:, 2] += 0.7 * np.sin(u * 17)
    d = np.full(np.broadcast(*p).shape, 1e3)
    for a, b, ra, rb in zip(pts, pts[1:], r, r[1:]):
        d = P.smin(d, P.capsule(p, (s * a[0], *a[1:]), (s * b[0], *b[1:]), ra, rb), 1.0)
    end = pts[-1]
    for i, ang in enumerate(np.linspace(0, 2 * np.pi, 11, endpoint=False)):  # fimbriae
        out = np.array([-0.35, np.cos(ang) * 0.95, np.sin(ang) * 0.95])
        mid = end + out * 5.2 + np.array([-2.0, 0, -1.8])
        tip = mid + out * (2.6 + 1.2 * (i % 3)) + np.array([-3.4, -0.4, -1.8])
        for a, b, ra, rb in ((end, mid, 2.6, 1.35), (mid, tip, 1.35, 0.8)):
            d = P.smin(d, P.capsule(p, (s * a[0], *a[1:]), (s * b[0], *b[1:]), ra, rb), 0.8)
    return d


def ovary(p, s):
    d = P.ell(p, (s * OVARY[0], *OVARY[1:]), (14, 7.5, 8))
    for a, b, r in (((43, -1, 15), 3.6, 0), ((54, -1, 9), 3.4, 0), ((52, 0, 17), 3.2, 0)):
        d = P.smin(d, P.ell(p, (s * a[0], *a[1:]), (b,) * 3), 3)
    return d


def ligament(p, s):
    return P.capsule(p, (s * 37, 4, 13.5), (s * 20, 8, 19), 1.7, 2.1)


def grid(lo, hi, step):
    ax = [np.arange(a, b, step) for a, b in zip(lo, hi)]
    return ax, np.meshgrid(*ax, indexing="ij", sparse=True)


def build(fn, lo, hi, step=0.5, iters=18):
    ax, p = grid(lo, hi, step)
    m = P.mesh(fn(p), ax).smooth_taubin(n_iter=iters, pass_band=0.1)
    return m.points, m.regular_faces


def organ(p):
    front = -p[1]
    d = P.smin(womb(p), vagina_out(p), 3)
    d = np.maximum(d, -np.maximum(vagina_in(p), -np.minimum(womb(p), 1e3)))
    d = np.maximum(np.maximum(d, -slit(p)), front)
    return np.maximum(d, -np.minimum(fib_intra(p), fib_subm(p)))


def dome(fn):
    """A cut fibroid whose face swells slightly, as fresh ones do."""
    def f(p):
        flat = fn((p[0], np.zeros_like(p[1]), p[2]))
        rise = 1.5 * np.sqrt(np.clip(-flat / 6, 0, 1))
        return np.maximum(fn(p) + 0.3, -(p[1] + rise))
    return f


# ---------- painted colour maps ----------
def paint():
    x, z = np.arange(X_MAP[0], sum(X_MAP), 0.1), np.arange(Z_MAP[0], sum(Z_MAP), 0.1)
    g = [q[:, 0] for q in np.meshgrid(x, [0.0], z, indexing="ij")]
    cav, vag, w = cavity(g), vagina_in(g), womb(g)
    n = cav.shape
    img = np.array([0.80, 0.46, 0.42]) * (1 + 0.035 * P.noise(n, (5, 3)) + 0.045 * P.noise(n, 26))[..., None]

    def blend(colour, weight, img):
        a = np.clip(weight, 0, 1)[..., None]
        return img * (1 - a) + np.array(colour) * a

    edge = 0.16 * P.noise(n, 14)
    thick = 2.7 * np.clip((g[2] + 14) / 9, 0, 1)
    upper = g[2] > -12
    img = blend((0.60, 0.10, 0.13), np.where(upper, (thick + edge - cav) / 0.6, 0), img)
    img = blend((0.86, 0.50, 0.48), np.where(~upper & (g[2] > -47), (1.3 - cav) / 0.5, 0), img)
    img = blend((0.72, 0.17, 0.19), np.where(upper, (0.2 - cav) / 0.4, 0), img)
    img = blend((0.62, 0.20, 0.21), np.where(~upper & (w < 0), (0.1 - cav) / 0.4, 0), img)
    img = blend((0.84, 0.48, 0.47), np.where(w > 0.5, (1.2 - vag) / 0.6, 0), img)
    fib, height = np.tile([0.93, 0.83, 0.66], (*n, 1)), np.full(n, 0.5)
    for fn, c, r in ((fib_intra, INTRA, 9), (fib_subm, SUBM, 6.5)):
        m, dx, dz = fn(g) < 1, g[0] - c[0], g[2] - c[2]
        rr, a = np.hypot(dx, dz), np.arctan2(dz, dx)
        v = 0.5 * np.sin(3.0 * rr + 3 * np.sin(2 * a + 0.4 * rr) + 3 * P.noise(n, 22))
        v += 0.4 * np.sin(2.4 * np.hypot(dx - 0.4 * r, dz + 0.3 * r) + 3 * P.noise(n, 18)) + 0.3 * P.noise(n, 3)
        fib[m] = (np.array([0.93, 0.83, 0.66]) + 0.05 * v[..., None] * np.array([1, 1.2, 1.4]))[m]
        height[m] = (0.5 + 0.12 * v)[m]
    for name, arr in (("muscle", img), ("fibroid", fib), ("height", np.repeat(height[..., None], 3, -1))):
        Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8).transpose(1, 0, 2)[::-1]).save(TMP / f"{name}.png")


# ---------- scene ----------
def add(name, mesh, mat):
    v, f = mesh
    me = bpy.data.meshes.new(name)
    me.from_pydata((np.asarray(v) * S).tolist(), [], np.asarray(f).tolist())
    me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    me.materials.append(mat)
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)


def broad_ligament(s, nu=70, nv=40):
    """Thin folded sheet hanging from the tube to the side of the uterus."""
    u, v = np.linspace(0.0, 0.93, nu), np.linspace(0, 1, nv)
    low = CubicSpline([0, 0.45, 0.93], [(12, 9, -14), (34, 11, -8), (62, 9, 6)])
    pts, faces = [], []
    for i, a in enumerate(u):
        t, b = SPL(a), low(a)
        t = t + np.array([0, 1.5, 0.7 * np.sin(a * 17)])
        for w in v:
            q = t * (1 - w) + b * w
            q[1] += 1.0 * np.sin(a * 30 + 2 * w) * w + 4 * w * (1 - w)
            pts.append((s * q[0], q[1], q[2]))
    for i in range(nu - 1):
        for j in range(nv - 1):
            k = i * nv + j
            faces.append((k, k + 1, k + nv + 1, k + nv))
    return pts, faces


def area(loc, size, power, colour):
    l = bpy.data.lights.new("a", "AREA")
    l.size, l.energy, l.color = size, power, colour
    o = bpy.data.objects.new("a", l)
    o.location = loc
    aim(o, (0, 0, -0.5))


def aim(o, at):
    t = bpy.data.objects.new("t", None)
    t.location = at
    k = o.constraints.new("TRACK_TO")
    k.target, k.track_axis, k.up_axis = t, "TRACK_NEGATIVE_Z", "UP_Y"
    bpy.context.collection.objects.link(t)
    bpy.context.collection.objects.link(o)


ANCHORS = {  # points in mm that the labels touch
    "subserosal": (16, -8, 41), "tube": (-49, 5, 38), "fimbriae": (-61, -3, 9),
    "ovary": (-47, -5, 12), "intramural": (-20, -1, 7), "muscle": (-12, 0, -5),
    "canal": (0, 0, -26), "cavity": (-5, 1, 20), "submucosal": (10, -1, 9),
    "lining": (4.8, 0, -3), "ovlig": (31, 4, 15.2), "broad": (38, 9, 1),
    "cervix": (7.5, 0, -30), "vagina": (13, 0, -56)}


def main():
    OUT.mkdir(exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    paint()
    flesh = tissue("flesh", str(TMP / "muscle.png"), vessels=0.18, bump=0.4, sss=0.3)
    cut = tissue("cut", str(TMP / "fibroid.png"), bump_image=str(TMP / "height.png"), bump=0.12, rough=0.4, sss=0.3)
    whole = tissue("whole", colour=(0.86, 0.70, 0.52), vessels=0.32, bump=0.3, sss=0.3)
    ov = tissue("ovary", colour=(0.60, 0.42, 0.46), vessels=0.2, bump=0.8, rough=0.38)
    tb = tissue("tube", colour=(0.80, 0.36, 0.32), vessels=0.4, bump=0.35, sss=0.3)
    lig = tissue("ligament", colour=(0.80, 0.56, 0.50), vessels=0.1, bump=0.3)
    sheet = tissue("sheet", colour=(0.62, 0.30, 0.28), vessels=0.7, bump=0.4)
    next(n for n in sheet.node_tree.nodes if n.type == "BSDF_PRINCIPLED").inputs["Alpha"].default_value = 0.5
    add("organ", build(organ, (-38, -1.5, -74), (38, 22, 42)), flesh)
    add("intramural", build(dome(fib_intra), (-32, -3, -6), (-4, 12, 24), 0.35), cut)
    add("submucosal", build(dome(fib_subm), (0, -3, 0), (18, 10, 19), 0.35), cut)
    add("subserosal", build(fib_subs, (-4, -14, 25), (30, 15, 53)), whole)
    for s in (-1, 1):
        lo, hi = sorted((s * 14, s * 80))
        add("tube", build(lambda p: tube(p, s), (lo, -14, -4), (hi, 20, 46), 0.45, 8), tb)
        add("ovary", build(lambda p: ovary(p, s), (lo, -9, 0), (hi, 14, 26)), ov)
        add("ligament", build(lambda p: ligament(p, s), (lo, -2, 6), (hi, 14, 26)), lig)
        add("sheet", broad_ligament(s), sheet)
    sc = bpy.context.scene
    world = bpy.data.worlds.new("w")
    sc.world, world.use_nodes = world, True
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value = (0.012, 0.022, 0.028, 1)
    area((-6, -11, 8), 3.5, 1500, (1, 0.96, 0.9))
    area((9, -9, 0), 5, 420, (0.85, 0.93, 1))
    area((3, 9, 9), 4, 900, (0.8, 0.92, 1))
    cam = bpy.data.cameras.new("c")
    cam.lens = 82
    co = bpy.data.objects.new("c", cam)
    co.location = (0, -25, 1.2)
    aim(co, (0, 0, -0.45))
    sc.camera = co
    sc.render.engine = "CYCLES"
    sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.max_bounces = SAMPLES, True, 6
    sc.render.resolution_x, sc.render.resolution_y = WIDTH, round(WIDTH * 0.62)
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.render.filepath = str(OUT / "uterus_plain.png")
    bpy.context.view_layer.update()
    pts = {k: list(world_to_camera_view(sc, co, Vector(v) * S))[:2] for k, v in ANCHORS.items()}
    json.dump(pts, open(OUT / "anchors.json", "w"))
    bpy.ops.render.render(write_still=True)


main()
