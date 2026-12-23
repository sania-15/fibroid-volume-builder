"""A made-up uterus with fibroids of known volume, for demos and tests.

It copies the voxel size reported for the UMD dataset (0.8 x 0.8 mm in the
slice, 4.0 mm slices with a 0.4 mm gap) but contains no patient data.
"""

from pathlib import Path

import nibabel as nib
import numpy as np

from .scan import CAVITY, CYST, FIBROID, SEG_SUFFIX, T2_SUFFIX, WALL

CASE_ID = "DEMO_001"
SPACING = (4.4, 0.8, 0.8)
SHAPE = (28, 220, 220)

# Centre and half-widths in mm, as (left-right, back-front, foot-head).
FIBROIDS = [((8, 30.8, 26), (17, 19, 16)),       # subserosal: bulges off the front
            ((-26.4, -2.4, 17.2), (11, 10, 12)),  # intramural: inside the wall
            ((7.2, 1.2, 14), (8, 7, 7))]          # submucosal: pushes into the cavity
BRIGHTNESS = {0: 90, WALL: 120, CAVITY: 230, FIBROID: 45, CYST: 250}


def true_volumes_ml() -> list[float]:
    """Exact volume of each fibroid, largest first."""
    return sorted((4 / 3 * np.pi * np.prod(r) / 1000 for _, r in FIBROIDS), reverse=True)


def _ellipsoid(grid, centre, radii):
    """Roughly the distance to an ellipsoid in mm, negative inside."""
    r = np.sqrt(sum(((g - c) / r) ** 2 for g, c, r in zip(grid, centre, radii)))
    return (r - 1) * min(radii)


def _blend(a, b, width):
    """Join two shapes with a smooth, rounded transition."""
    h = np.clip(0.5 + 0.5 * (b - a) / width, 0, 1)
    return b + (a - b) * h - width * h * (1 - h)


def _uterus(grid):
    """Pear-shaped body that narrows into the cervix."""
    x, y, z = grid
    along = np.clip((z + 50) / 56, 0, 1)  # 0 at the cervix, 1 in the body
    neck = np.hypot(x, y * 1.15) - (14 + 9 * along**2)
    neck = np.maximum(neck, np.maximum(z - 6, -52 - z))
    shape = _blend(_ellipsoid(grid, (0, 0, 16), (36, 25, 29)), neck, 14)
    for centre, radii in FIBROIDS[1:]:  # the wall stretches around inner fibroids
        shape = _blend(shape, _ellipsoid(grid, centre, [r + 4 for r in radii]), 8)
    return shape


def _cavity(grid):
    """Flat triangle that narrows into the cervical canal."""
    x, y, z = grid
    half_width = 2.6 + 16 * np.clip((z + 14) / 44, 0, 1) ** 1.3
    return (np.abs(x) <= half_width) & (np.abs(y) <= 2.6) & (z <= 30) & (z >= -51)


def make_labels() -> np.ndarray:
    grid = np.meshgrid(*[(np.arange(n) - (n - 1) / 2) * s for n, s in zip(SHAPE, SPACING)],
                       indexing="ij", sparse=True)
    labels = np.zeros(SHAPE, dtype=np.uint8)
    labels[_uterus(grid) <= 0] = WALL
    labels[_cavity(grid) & (labels == WALL)] = CAVITY
    labels[_ellipsoid(grid, (6.6, -7, -40), (5, 4, 4)) <= 0] = CYST
    for centre, radii in FIBROIDS:
        labels[_ellipsoid(grid, centre, radii) <= 0] = FIBROID
    return labels


def write_demo(folder: str | Path) -> Path:
    """Save the demo as a scan and label file; returns the label path."""
    folder = Path(folder) / CASE_ID
    folder.mkdir(parents=True, exist_ok=True)
    labels = make_labels()
    noise = np.random.default_rng(0).normal(0, 9, SHAPE)
    t2 = np.vectorize(BRIGHTNESS.get)(labels) + noise

    # Store the slices as the last axis, as sagittal scans often are, so that
    # the loader's re-ordering step is exercised too.
    order = (1, 2, 0)
    affine = np.zeros((4, 4))
    for column, axis in enumerate(order):
        affine[axis, column] = SPACING[axis]
    affine[3, 3] = 1
    for data, suffix in ((labels, SEG_SUFFIX), (t2.astype(np.float32), T2_SUFFIX)):
        nib.save(nib.Nifti1Image(data.transpose(order), affine), folder / (CASE_ID + suffix))
    return folder / (CASE_ID + SEG_SUFFIX)
