# Fibroid volume builder

Measures uterine fibroids from labelled MRI scans and draws them in 3D.

Give it a scan where the fibroids have already been outlined, and it reports the
volume, size and shape of each one, how much of the uterus they take up, and an
interactive 3D view.

![Four fibroids from smooth to very lumpy. The quick formula was more than 20% off for 12%, 45%, 68% and 79% of them](docs/shape_result.png)

*Main result, from 300 patients' scans. The numbers are measured; the fibroids pictured are invented.*

![Labelled illustration of a uterus with three fibroids](docs/anatomy.png)

*Where fibroids grow. Illustration from an invented 3D model, not a patient, and not yet checked by an anatomy expert.*

![3D view of a made-up uterus with three fibroids](docs/demo_3d.png)

*A made-up example, not a patient. The tool shows only what is outlined in the scan, so there are no tubes or ovaries.*

## Why

Fibroid size and position affect which treatments are suitable. A common quick
estimate measures three diameters and assumes the fibroid is an ellipsoid. A 2025
study of 99 patients found that this works on average, but was more than 20% off
for about one fibroid in five
([Bérczi et al.](https://doi.org/10.1186/s12880-025-01672-7)).

**This project asks: can a fibroid's shape tell us when the quick estimate will be
wrong?** The tool counts the outlined voxels, computes the quick estimate from the
same outline, and scores how dented or lumpy each fibroid is.

**Answer: largely, yes.** The lumpier the fibroid, the more often the quick estimate
was wrong. See [Results](#results).

## Try it

You need Python 3.11 or newer. The demo needs no download.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
fibroidvol demo
```

Then open `output/DEMO_001_3d.html` in a browser.

## Use it on real scans

The tool is written for the Uterine Myoma MRI Dataset (UMD): 300 patients, with
the uterine wall, cavity, fibroids and nabothian cysts outlined by doctors.
Download it from [Figshare](https://doi.org/10.6084/m9.figshare.23541312.v3)
(about 4 GB), check the licence shown there, and unzip it into `data/`. Git
ignores that folder, so scans are never uploaded.

```bash
fibroidvol case path/to/CASE_seg.nii.gz    # one patient, with pictures
fibroidvol batch data/                     # every patient, as tables
fibroidvol batch data/ --split             # same, separating touching fibroids
```

The outline files of 33 UMD patients end in `_seq.nii.gz` instead of
`_seg.nii.gz`, 34 are not compressed although their names end in `.gz`, and one has
a typo in its case number. 33 also do not say how they lie in the body, so the tool
takes that from the matching scan and marks them `position_from_scan` in `cases.csv`.

| File in `output/` | What it holds |
|---|---|
| `CASE_3d.html` | 3D view you can rotate |
| `CASE_overlay.png` | One MRI slice with the outlines on top |
| `CASE_fibroids.csv` | Size of each fibroid in that case |
| `cases.csv` | One row per patient (batch) |
| `fibroids.csv` | One row per fibroid (batch) |
| `failed.csv` | Files that could not be read, and why (batch) |

## How it works

1. **Load.** Put the scan axes in a standard order and check that the labels are valid.
2. **Separate.** Group touching fibroid voxels into individual fibroids.
3. **Measure.** Volume is the number of voxels times the size of one voxel.
4. **Estimate.** Find the longest diameter in a slice, the width at a right angle to it, and the extent across slices. The quick estimate is π/6 times all three.
5. **Score the shape.** Solidity is the share of its tightest wrapping that a fibroid fills. A smooth fibroid scores 1; dents lower it.
6. **Draw.** Build a smoothed surface. Smoothing affects the picture, never the numbers.

## Does it measure correctly?

The demo is a simple uterus shape with three ellipsoid fibroids whose exact volumes are known, on a grid with
the voxel size reported for UMD.

| Fibroid | True volume (mL) | Counting voxels (mL) | Ellipsoid estimate (mL) |
|---|---|---|---|
| 1 | 21.6 | 21.7 | 23.2 |
| 2 | 5.5 | 5.3 | 4.6 |
| 3 | 1.6 | 1.6 | 1.5 |

Even for perfect ellipsoids, the quick estimate is up to 16% off here, because the
slices are 4.4 mm apart and edges fall between them. So slice spacing has to be
considered alongside shape. This checks the calculation, not accuracy on real
patients. Run the tests with
`pytest`.

## Results

All 300 UMD patients were read, and 295 have at least one fibroid of 0.1 mL or more.
The comparison uses fibroids seen in at least 5 slices, because in thinner ones the
slice spacing alone causes large errors.

Outlines of touching fibroids can merge into one lumpy shape. To check that this was
not the whole explanation, the test was repeated with different amounts of splitting
(`--max-bridge`):

| Splitting | Fibroids compared | Smooth ones more than 20% off | Lumpy ones more than 20% off | Correlation (95% interval) |
|---|---|---|---|---|
| None | 241 | 9% | 85% | -0.71 (-0.77 to -0.64) |
| Cautious (0.4) | 283 | 10% | 77% | -0.59 (-0.66 to -0.50) |
| Standard (0.6) | 290 | 12% | 72% | -0.53 (-0.61 to -0.44) |
| Eager (0.8) | 301 | 16% | 79% | -0.50 (-0.59 to -0.40) |

Smooth means solidity of 0.9 or more, lumpy means below 0.8. The correlation is
Spearman's, between solidity and the size of the error. Intervals come from
resampling patients. The picture at the top uses the standard setting.

- Lumpy fibroids were off by more than 20% about 5 to 10 times as often as smooth ones, at every setting.
- Part of the link did come from merged fibroids: it weakens as more are split.
- Taking only each patient's largest fibroid, if it was at least 20 mL (144 patients), 22% were more than 20% off, close to the 21% in the 2025 study.
- A solidity below 0.9 is a warning, not a verdict. With standard splitting it caught 82% of the badly estimated fibroids, but only 56% of the fibroids it flagged were badly estimated.

## Limitations

- The errors are differences from the outlined volume, not from fibroids measured after surgery.
- Solidity and the error come from the same outline, so a mistake in the outline affects both.
- This is one dataset. The 0.9 warning level has not been tested on other patients.

- It measures existing outlines. It does not find fibroids by itself.
- Results are only as good as the outlines and the voxel size stored in the file.
- Fibroids that touch are counted as one, so the count can be too low. `--split` separates them where the bridge is narrow. It goes by shape alone, so it can be wrong.
- Specks under 0.1 mL are left out of the fibroid list but stay in the total. Change this with `--min-ml`.
- Diameters are measured in the scan's own slices (side view for UMD). Radiologists may use other planes.
- For student research only, not for medical decisions.

## Next steps

- [x] Run on all 300 UMD cases
- [x] Test whether solidity predicts the error of the quick estimate
- [x] Check that the answer does not depend on how touching fibroids are split
- [ ] Have the anatomy picture checked by an expert
- [ ] Test the 0.9 warning level on scans from another hospital

## Data source

Pan H, Chen M, Bai W, et al. Large-scale uterine myoma MRI dataset covering all
FIGO types with pixel-level annotations. *Scientific Data* 11, 410 (2024).
https://doi.org/10.1038/s41597-024-03170-x
