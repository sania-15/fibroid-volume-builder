"""Building blocks for smooth 3D shapes. Values are distances in mm, negative inside."""
import numpy as np
import pyvista as pv
from scipy import ndimage
from skimage.measure import marching_cubes

rng = np.random.default_rng(3)


def ell(p, c, r):
    return (np.sqrt(sum(((p[i] - c[i]) / r[i]) ** 2 for i in range(3))) - 1) * min(r)


def capsule(p, a, b, ra, rb):
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    t = np.clip(sum((p[i] - a[i]) * d[i] for i in range(3)) / d.dot(d), 0, 1)
    return np.sqrt(sum((p[i] - a[i] - t * d[i]) ** 2 for i in range(3))) - (ra + (rb - ra) * t)


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def mesh(field, axes):
    step = [a[1] - a[0] for a in axes]
    v, f, _, _ = marching_cubes(field, 0, spacing=step)
    v += [a[0] for a in axes]
    return pv.PolyData.from_regular_faces(v, f).compute_normals(auto_orient_normals=True)


def noise(shape, sigma):
    n = ndimage.gaussian_filter(rng.normal(size=shape), sigma)
    return n / n.std()
