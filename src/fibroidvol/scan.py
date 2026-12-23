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
    # Files can store axes in any order, so put them all in one standard order.
    seg = nib.as_closest_canonical(read_nifti(seg_path))
    if seg.ndim != 3:
        raise ValueError(f"expected a 3D label map, got shape {seg.shape}")

    values = np.asarray(seg.dataobj)
    labels = np.rint(values).astype(np.int16)
    if not np.allclose(values, labels):
        raise ValueError("label map contains non-integer values")
    unknown = set(np.unique(labels).tolist()) - {0, *LABEL_NAMES}
    if unknown:
        raise ValueError(f"unknown label numbers: {sorted(unknown)}")

    spacing = tuple(float(s) for s in seg.header.get_zooms()[:3])
    case_id = seg_path.name.removesuffix(suffix)

    t2 = None
    t2_path = seg_path.with_name(case_id + T2_SUFFIX)
    scans = [p for p in seg_path.parent.glob(f"*{T2_SUFFIX}") if not p.name.startswith("._")]
    if not t2_path.exists() and len(scans) == 1:
        # One UMD outline file has a typo in its number, so trust the scan's name.
        t2_path = scans[0]
        case_id = t2_path.name.removesuffix(T2_SUFFIX)
    if t2_path.exists():
        img = nib.as_closest_canonical(read_nifti(t2_path))
        if img.shape != seg.shape:
            raise ValueError(f"scan {img.shape} and labels {seg.shape} differ in size")
        if not np.allclose(img.affine, seg.affine, atol=0.1):
            raise ValueError("scan and labels are not aligned in space")
        t2 = np.asarray(img.dataobj, dtype=np.float32)
    return Case(case_id, labels, spacing, t2)


def find_cases(folder: str | Path) -> list[Path]:
    """All label files under a folder, sorted by path."""
    paths = [p for suffix in SEG_SUFFIXES for p in Path(folder).rglob(f"*{suffix}")]
    return sorted(p for p in paths if not p.name.startswith("._"))  # skip macOS extras
