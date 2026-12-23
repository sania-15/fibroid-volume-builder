"""Load label maps and scans, and find them on disk."""

import gzip
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

# Label numbers used by the UMD dataset (Pan et al., 2024).
WALL, CAVITY, FIBROID, CYST = 1, 2, 3, 4
LABEL_NAMES = {WALL: "uterine wall", CAVITY: "uterine cavity",
               FIBROID: "fibroid", CYST: "nabothian cyst"}

SEG_SUFFIX = "_seg.nii.gz"
# 33 of the 300 UMD outline files are spelled "_seq" instead of "_seg".
SEG_SUFFIXES = (SEG_SUFFIX, "_seq.nii.gz")
T2_SUFFIX = "_t2.nii.gz"


@dataclass
class Case:
    """One patient. Array axes run left-right, back-front, foot-head."""

    case_id: str
    labels: np.ndarray
    spacing: tuple[float, float, float]  # mm, in the same axis order
    t2: np.ndarray | None = None
    position_from_scan: bool = False  # the label file did not say how it lies

    @property
    def voxel_ml(self) -> float:
        return float(np.prod(self.spacing)) / 1000


def read_nifti(path: Path) -> nib.Nifti1Image:
    """Read a NIfTI file by its content, whatever its name says.

    Some UMD outline files end in .gz but are not compressed.
    """
    data = path.read_bytes()
    if data[:2] == b"\x1f\x8b":  # every gzip file starts with these two bytes
        data = gzip.decompress(data)
    return nib.Nifti1Image.from_bytes(data)


def load_case(seg_path: str | Path) -> Case:
    """Load a label file, plus the matching T2 scan if it is next to it."""
    seg_path = Path(seg_path)
    suffix = next((s for s in SEG_SUFFIXES if seg_path.name.endswith(s)), None)
    if suffix is None:
        raise ValueError(f"{seg_path.name} should end in {' or '.join(SEG_SUFFIXES)}")
    case_id = seg_path.name.removesuffix(suffix)
    t2_path = seg_path.with_name(case_id + T2_SUFFIX)
    scans = [p for p in seg_path.parent.glob(f"*{T2_SUFFIX}") if not p.name.startswith("._")]
    if not t2_path.exists() and len(scans) == 1:
        # One UMD outline file has a typo in its number, so trust the scan's name.
        t2_path = scans[0]
        case_id = t2_path.name.removesuffix(T2_SUFFIX)

    seg = read_nifti(seg_path)
    if seg.ndim != 3:
        raise ValueError(f"expected a 3D label map, got shape {seg.shape}")
    scan = read_nifti(t2_path) if t2_path.exists() else None
    borrowed = False
    if scan is not None:
        if scan.shape != seg.shape:
            raise ValueError(f"scan {scan.shape} and labels {seg.shape} differ in size")
        if not np.allclose(scan.affine, seg.affine, atol=0.1):
            # Same grid, but the labels do not say how it lies in the body (33 UMD
            # files). Take that from the scan. If the labels were also mirrored,
            # pictures would look wrong, but volumes and diameters would not change.
            seg = nib.Nifti1Image(np.asarray(seg.dataobj), scan.affine)
            borrowed = True

    # Files can store axes in any order, so put them all in one standard order.
    seg = nib.as_closest_canonical(seg)
    values = np.asarray(seg.dataobj)
    labels = np.rint(values).astype(np.int16)
    if not np.allclose(values, labels):
        raise ValueError("label map contains non-integer values")
    unknown = set(np.unique(labels).tolist()) - {0, *LABEL_NAMES}
    if unknown:
        raise ValueError(f"unknown label numbers: {sorted(unknown)}")
    spacing = tuple(float(s) for s in seg.header.get_zooms()[:3])

    t2 = None
    if scan is not None:
        t2 = np.asarray(nib.as_closest_canonical(scan).dataobj, dtype=np.float32)
    return Case(case_id, labels, spacing, t2, borrowed)


def find_cases(folder: str | Path) -> list[Path]:
    """All label files under a folder, sorted by path."""
    paths = [p for suffix in SEG_SUFFIXES for p in Path(folder).rglob(f"*{suffix}")]
    return sorted(p for p in paths if not p.name.startswith("._"))  # skip macOS extras
