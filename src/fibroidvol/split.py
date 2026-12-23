"""Separate fibroids that touch, where the bridge between them is narrow."""

import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

# Split where the bridge is thinner than this share of the smaller fibroid.
MAX_BRIDGE = 0.6
MIN_PART_ML = 0.5  # never cut off a piece smaller than this


def _depth(mask: np.ndarray, spacing, step: float):
    """Depth below the surface in mm, on an even grid, plus that grid's axes."""
    inside = ndimage.distance_transform_edt(mask, sampling=spacing)
    outside = ndimage.distance_transform_edt(~mask, sampling=spacing)
    axes = [np.arange(0, (n - 1) * mm + 1e-6, step) / mm for n, mm in zip(mask.shape, spacing)]
    grid = np.meshgrid(*axes, indexing="ij")
    return ndimage.gaussian_filter(ndimage.map_coordinates(inside - outside, grid, order=1), 1)


def _bridges(parts: np.ndarray, depth: np.ndarray) -> dict[tuple[int, int], float]:
    """Deepest point of the contact between each pair of touching parts."""
    bridges: dict[tuple[int, int], float] = {}
    for axis in range(3):
        a, b = np.moveaxis(parts, axis, 0)[:-1], np.moveaxis(parts, axis, 0)[1:]
        d = np.moveaxis(depth, axis, 0)
        contact = (a != b) & (a > 0) & (b > 0)
        level = np.minimum(d[:-1], d[1:])[contact]
        for i, j, value in zip(a[contact], b[contact], level):
            pair = (int(min(i, j)), int(max(i, j)))
            bridges[pair] = max(bridges.get(pair, 0.0), float(value))
    return bridges


def split_touching(mask: np.ndarray, spacing, max_bridge: float = MAX_BRIDGE) -> np.ndarray:
    """Number the separate fibroids inside one connected mask, from 1 up.

    Think of depth below the surface as a landscape. Each fibroid is a basin,
    and two basins stay separate only if the pass between them is shallow.
    A higher max_bridge splits more eagerly.
    """
    spacing = np.asarray(spacing, float)
    solid = np.pad(mask, 2)
    volume = mask.sum() * spacing.prod() / 1000
    if volume < 2 * MIN_PART_ML:
        return mask.astype(np.int32)
    step = float(np.clip((volume * 1000) ** (1 / 3) / 40, min(spacing), 2.5))
    depth = _depth(solid, spacing, step)
    body = depth > 0
    tops = (depth == ndimage.maximum_filter(depth, 5)) & body
    markers, count = ndimage.label(tops, np.ones((3, 3, 3)))
    if count < 2:
        return mask.astype(np.int32)
    parts = watershed(-depth, markers, mask=body)

    # Join parts across the widest bridges first, until only narrow ones are left.
    while True:
        ids = [i for i in np.unique(parts) if i]
        peak = dict(zip(ids, ndimage.maximum(depth, parts, ids)))
        size = dict(zip(ids, ndimage.sum(body, parts, ids) * step**3 / 1000))
        worst, pair = max_bridge, None
        for (i, j), level in _bridges(parts, depth).items():
            share = level / min(peak[i], peak[j])
            if min(size[i], size[j]) < MIN_PART_ML:
                share += 1  # tiny pieces are always joined
            if share >= worst:
                worst, pair = share, (i, j)
        if pair is None:
            break
        parts[parts == pair[1]] = pair[0]

    # Carry the result back to the original voxels.
    voxels = np.argwhere(solid)
    nearest = ndimage.distance_transform_edt(parts == 0, return_distances=False,
                                             return_indices=True)
    where = np.minimum(np.rint(voxels * spacing / step).astype(int), np.array(parts.shape) - 1)
    found = parts[tuple(nearest[(slice(None), *where.T)])]
    result = np.zeros(solid.shape, dtype=np.int32)
    result[tuple(voxels.T)] = np.unique(found, return_inverse=True)[1].ravel() + 1
    return result[2:-2, 2:-2, 2:-2]
