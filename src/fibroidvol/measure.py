"""Turn a label map into volumes and sizes."""

from itertools import product

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, Delaunay
from scipy.spatial.distance import pdist

from .scan import CAVITY, CYST, FIBROID, WALL, Case
from .split import MAX_BRIDGE, split_touching

# Join voxels that touch at a face, edge or corner. MRI slices are thick, so a
# small fibroid can shift sideways between slices and only touch at a corner.
CONNECTIVITY = np.ones((3, 3, 3), dtype=int)


def corner_points_mm(mask: np.ndarray, spacing) -> np.ndarray:
    """Corners of the outer voxels, in mm. Works for 2D slices and 3D masks."""
    surface = np.argwhere(mask & ~ndimage.binary_erosion(mask))
    offsets = product((-0.5, 0.5), repeat=mask.ndim)
    corners = np.concatenate([surface + np.array(o) for o in offsets])
    return np.unique(corners, axis=0) * np.asarray(spacing)


def clinical_diameters_mm(mask: np.ndarray, spacing) -> tuple[float, float, float]:
    """Three diameters, measured the way a radiologist would.

    d1: longest line within one slice, over all slices
    d2: widest extent at a right angle to d1, in that same slice
    d3: extent across the slices
    Slices are the planes across the axis with the widest voxel spacing.
    """
    axis = int(np.argmax(spacing))
    in_plane = np.delete(np.asarray(spacing), axis)
    slices = [s for s in np.moveaxis(mask, axis, 0) if s.any()]
    d1, d2 = 0.0, 0.0
    for image in slices:
        points = corner_points_mm(image, in_plane)
        hull = points[ConvexHull(points).vertices]
        lengths = pdist(hull)
        if lengths.max() > d1:
            d1 = float(lengths.max())
            first, second = np.triu_indices(len(hull), 1)
            pair = lengths.argmax()
            along = (hull[second[pair]] - hull[first[pair]]) / d1
            d2 = float(np.ptp(hull @ np.array([-along[1], along[0]])))
    return d1, d2, len(slices) * float(spacing[axis])


def solidity(mask: np.ndarray) -> float:
    """Share of its tightest wrapping that the fibroid fills, from 0 to 1.

    1 means no dents. It compares voxel centres with voxel centres, so the
    stair-step edges of a small fibroid do not count as dents.
    """
    centres = np.argwhere(mask)
    centres = centres[:, np.ptp(centres, axis=0) > 0]  # one-slice fibroids are flat
    if centres.shape[1] < 2 or np.linalg.matrix_rank(centres - centres[0]) < centres.shape[1]:
        return float("nan")
    wrapping = Delaunay(centres[ConvexHull(centres).vertices])
    low, high = centres.min(axis=0), centres.max(axis=0) + 1
    nearby = np.stack(np.meshgrid(*map(np.arange, low, high), indexing="ij"), -1)
    inside = wrapping.find_simplex(nearby.reshape(-1, centres.shape[1])) >= 0
    filled = np.zeros(high - low, dtype=bool)
    filled[tuple((centres - low).T)] = True
    return float(filled.sum() / (inside | filled.ravel()).sum())


def number_fibroids(case: Case, split: bool = False,
                    max_bridge: float = MAX_BRIDGE) -> tuple[np.ndarray, list[int]]:
    """Give each fibroid a number, and note which connected lump it came from."""
    lumps, count = ndimage.label(case.labels == FIBROID, structure=CONNECTIVITY)
    if not split:
        return lumps, list(range(1, count + 1))
    numbers, origin = np.zeros_like(lumps), []
    for lump, box in enumerate(ndimage.find_objects(lumps), start=1):
        inside = lumps[box] == lump
        parts = split_touching(inside, case.spacing, max_bridge)
        numbers[box][inside] = parts[inside] + len(origin)
        origin += [lump] * int(parts.max())
    return numbers, origin


def measure_fibroids(case: Case, min_ml: float = 0.1, split: bool = False,
                     max_bridge: float = MAX_BRIDGE) -> tuple[list[dict], int]:
    """Measure each separate fibroid, largest first.

    Returns the measurements and the number of specks below min_ml that were
    left out. Fibroids that touch are counted as one unless split is on.
    """
    parts, origin = number_fibroids(case, split, max_bridge)
    rows, skipped = [], 0
    for index, box in enumerate(ndimage.find_objects(parts), start=1):
        mask = np.pad(parts[box] == index, 1)
        volume = float(mask.sum()) * case.voxel_ml
        if volume < min_ml:
            skipped += 1
            continue
        d1, d2, d3 = clinical_diameters_mm(mask, case.spacing)
        points = corner_points_mm(mask, case.spacing)
        hull = ConvexHull(points)
        ellipsoid = np.pi / 6 * d1 * d2 * d3 / 1000
        rows.append({
            "case_id": case.case_id,
            "volume_ml": volume,
            # The quick clinical estimate: treat the fibroid as an ellipsoid.
            "ellipsoid_ml": ellipsoid,
            "ellipsoid_error_percent": 100 * (ellipsoid / volume - 1),
            "solidity": solidity(mask),
            "max_diameter_mm": float(pdist(points[hull.vertices]).max()),
            "d1_mm": d1,
            "d2_mm": d2,
            "d3_mm": d3,
            # How many fibroids the connected lump was split into.
            "parts_in_lump": origin.count(origin[index - 1]),
            # Few slices means the volume and shape are only roughly known.
            "slices": round(d3 / max(case.spacing)),
        })
    rows.sort(key=lambda r: r["volume_ml"], reverse=True)
    for number, row in enumerate(rows, start=1):
        row["fibroid"] = number
    return rows, skipped


def summarise(case: Case, min_ml: float = 0.1, split: bool = False,
              max_bridge: float = MAX_BRIDGE) -> tuple[dict, list[dict]]:
    """One summary row for the case, plus one row per fibroid."""
    fibroids, skipped = measure_fibroids(case, min_ml, split, max_bridge)
    ml = {label: float((case.labels == label).sum()) * case.voxel_ml
          for label in (WALL, CAVITY, FIBROID, CYST)}
    uterus = sum(ml.values())
    summary = {
        "case_id": case.case_id,
        "uterus_ml": uterus,
        "wall_ml": ml[WALL],
        "cavity_ml": ml[CAVITY],
        "fibroid_ml": ml[FIBROID],
        "cyst_ml": ml[CYST],
        "fibroid_percent": 100 * ml[FIBROID] / uterus if uterus else float("nan"),
        "fibroid_count": len(fibroids),
        "specks_skipped": skipped,
        "slice_spacing_mm": max(case.spacing),
        "position_from_scan": case.position_from_scan,
    }
    return summary, fibroids
