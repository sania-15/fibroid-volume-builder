import gzip

import nibabel as nib
import numpy as np
import pytest

from fibroidvol import phantom
from fibroidvol.measure import solidity, summarise
from fibroidvol.render import surface
from fibroidvol.scan import FIBROID, Case, find_cases, load_case


@pytest.fixture
def demo(tmp_path):
    return load_case(phantom.write_demo(tmp_path))


def block(shape_voxels, spacing):
    labels = np.zeros((20, 20, 20), dtype=np.int16)
    labels[tuple(slice(5, 5 + n) for n in shape_voxels)] = FIBROID
    return Case("block", labels, spacing)


def test_loader_restores_axis_order(demo):
    assert demo.labels.shape == phantom.SHAPE
    assert demo.spacing == pytest.approx(phantom.SPACING)
    assert np.array_equal(demo.labels, phantom.make_labels())


def test_misspelled_umd_files_are_found(tmp_path):
    path = phantom.write_demo(tmp_path)
    path.rename(path.with_name("DEMO_001_seq.nii.gz"))
    path.with_name("._DEMO_001_seg.nii.gz").touch()
    (found,) = find_cases(tmp_path)
    case = load_case(found)
    assert case.case_id == "DEMO_001"
    assert case.t2 is not None


def test_uncompressed_file_named_gz_is_read(tmp_path):
    path = phantom.write_demo(tmp_path)
    path.write_bytes(gzip.decompress(path.read_bytes()))
    assert np.array_equal(load_case(path).labels, phantom.make_labels())


def test_missing_position_is_taken_from_the_scan(tmp_path):
    path = phantom.write_demo(tmp_path)
    known = load_case(path)
    blank = nib.Nifti1Image(np.asarray(nib.load(path).dataobj), None)
    path.write_bytes(blank.to_bytes())
    case = load_case(path)
    assert case.position_from_scan and not known.position_from_scan
    assert case.spacing == pytest.approx(known.spacing)
    assert np.array_equal(case.labels, known.labels)


@pytest.mark.parametrize("flip", [np.s_[::-1], np.s_[:, ::-1], np.s_[:, :, ::-1]])
def test_mirroring_does_not_change_measurements(demo, flip):
    mirrored = Case("m", demo.labels[flip], demo.spacing)
    for a, b in zip(summarise(demo)[1], summarise(mirrored)[1]):
        for key in ("volume_ml", "ellipsoid_ml", "solidity"):
            assert a[key] == pytest.approx(b[key], rel=0.01)


def test_typo_in_case_number_is_corrected(tmp_path):
    path = phantom.write_demo(tmp_path)
    path = path.rename(path.with_name("DEMO_0001_seg.nii.gz"))
    case = load_case(path)
    assert case.case_id == "DEMO_001"
    assert case.t2 is not None


def test_volumes_match_known_truth(demo):
    _, fibroids = summarise(demo)
    measured = [f["volume_ml"] for f in fibroids]
    assert measured == pytest.approx(phantom.true_volumes_ml(), rel=0.05)


def test_block_has_exact_size():
    # 2 x 10 x 5 voxels of 4 x 1 x 2 mm is 8 x 10 x 10 mm, so 0.8 mL.
    _, (fibroid,) = summarise(block((2, 10, 5), (4.0, 1.0, 2.0)))
    assert fibroid["volume_ml"] == pytest.approx(0.8)
    assert fibroid["d1_mm"] == pytest.approx(np.sqrt(10**2 + 10**2))
    assert fibroid["d3_mm"] == pytest.approx(8)
    assert fibroid["solidity"] == pytest.approx(1)
    assert fibroid["slices"] == 2
    assert fibroid["max_diameter_mm"] == pytest.approx(np.sqrt(8**2 + 10**2 + 10**2))


def ellipsoid(radii, angle=0.0):
    """Ellipsoid on a 1 mm grid, turned by an angle within the slice plane."""
    x, y, z = np.indices((60, 60, 60)) - 29.5
    y, z = y * np.cos(angle) + z * np.sin(angle), z * np.cos(angle) - y * np.sin(angle)
    return (x / radii[0]) ** 2 + (y / radii[1]) ** 2 + (z / radii[2]) ** 2 <= 1


def measure_mask(mask):
    _, (fibroid,) = summarise(Case("shape", mask * FIBROID, (1.0, 1.0, 1.0)))
    return fibroid


@pytest.mark.parametrize("angle", [0, 0.4, 0.8])
def test_formula_works_for_a_tilted_ellipsoid(angle):
    fibroid = measure_mask(ellipsoid((14, 22, 12), angle))
    assert abs(fibroid["ellipsoid_error_percent"]) < 10


@pytest.mark.parametrize("size", [4, 8, 20])
def test_smooth_shapes_score_one_at_any_size(size):
    assert solidity(ellipsoid((size, size * 1.2, size))) == pytest.approx(1, abs=0.01)


def test_one_slice_fibroid_is_measured():
    assert measure_mask(ellipsoid((0.6, 12, 12)))["solidity"] == pytest.approx(1, abs=0.01)


def test_dented_shape_has_lower_solidity():
    smooth = ellipsoid((20, 20, 20))
    dented = smooth.copy()
    dented[:, 35:, 25:35] = False
    assert measure_mask(dented)["solidity"] < measure_mask(smooth)["solidity"] - 0.05


def test_specks_are_left_out_but_counted():
    case = block((10, 10, 10), (1.0, 1.0, 1.0))
    case.labels[0, 0, 0] = FIBROID
    summary, fibroids = summarise(case)
    assert len(fibroids) == 1
    assert summary["specks_skipped"] == 1


def test_no_fibroid_gives_empty_result():
    summary, fibroids = summarise(Case("empty", np.zeros((5, 5, 5), int), (1.0, 1.0, 1.0)))
    assert fibroids == []
    assert summary["fibroid_ml"] == 0


def test_unknown_label_is_rejected(tmp_path):
    path = tmp_path / "x_seg.nii.gz"
    nib.save(nib.Nifti1Image(np.full((4, 4, 4), 9, np.uint8), np.eye(4)), path)
    with pytest.raises(ValueError, match="unknown label"):
        load_case(path)


def test_surface_is_in_millimetres():
    case = block((4, 10, 10), (4.0, 1.0, 1.0))
    vertices, _ = surface(case.labels == FIBROID, case.spacing, smooth_mm=0.01)
    assert np.ptp(vertices, axis=0) == pytest.approx([16, 10, 10], abs=0.1)
