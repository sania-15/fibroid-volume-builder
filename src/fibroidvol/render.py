"""Draw the case: an interactive 3D page and a 2D check picture."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy import ndimage
from skimage.measure import marching_cubes

from .scan import CAVITY, CYST, FIBROID, LABEL_NAMES, WALL, Case

COLOURS = {WALL: "#ff9d92", CAVITY: "#b3122e", FIBROID: "#f0d9ae", CYST: "#4fc3b0"}
OPACITY = {WALL: 0.38, CAVITY: 0.85, FIBROID: 1.0, CYST: 1.0}
BACKGROUND = "#0d1a1f"


def surface(mask: np.ndarray, spacing, smooth_mm: float = 1.5):
    """Triangle mesh of a mask in mm. Smoothing is for looks only.

    Thick slices would look like stairs, so this fills in between them using
    the distance to the edge of the mask, then finds the zero-distance surface.
    """
    box = ndimage.find_objects(mask.astype(int))[0]
    solid = np.pad(mask[box], 3)
    distance = (ndimage.distance_transform_edt(~solid, sampling=spacing)
                - ndimage.distance_transform_edt(solid, sampling=spacing))
    step = max(1.0, min(spacing))
    axes = [np.arange(0, (n - 1) * mm + 1e-6, step) / mm for n, mm in zip(solid.shape, spacing)]
    fine = ndimage.map_coordinates(distance, np.meshgrid(*axes, indexing="ij"), order=1)
    smooth = ndimage.gaussian_filter(fine, smooth_mm / step)
    if smooth.min() >= 0:  # too small to survive smoothing
        smooth = fine
    vertices, faces, _, _ = marching_cubes(smooth, 0, spacing=(step,) * 3)
    corner = np.array([s.start - 3 for s in box]) * np.asarray(spacing)
    return vertices + corner, faces


def save_3d(case: Case, path: str | Path) -> None:
    figure = go.Figure()
    # The wall is drawn around everything but the fibroids, as one clear shell.
    masks = {WALL: (case.labels > 0) & (case.labels != FIBROID)}
    if (case.labels == FIBROID).any():
        masks[WALL] = ndimage.binary_fill_holes(masks[WALL])
    masks |= {label: case.labels == label for label in (CAVITY, FIBROID, CYST)}
    for label, mask in masks.items():
        if not mask.any():
            continue
        (x, y, z), (i, j, k) = (a.T for a in surface(mask, case.spacing))
        name = "uterus" if label == WALL else LABEL_NAMES[label]
        figure.add_mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, name=name, showlegend=True,
                          color=COLOURS[label], opacity=OPACITY[label], hoverinfo="name",
                          lighting=dict(ambient=0.55, diffuse=0.75, specular=0.35,
                                        roughness=0.45, fresnel=0.3),
                          lightposition=dict(x=-2000, y=4000, z=3000))
    # A 5 cm bar replaces the axes, so the size can still be judged.
    corner = np.argwhere(case.labels > 0)
    low, high = corner.min(0) * case.spacing, corner.max(0) * case.spacing
    middle = (low[0] + high[0]) / 2
    figure.add_scatter3d(x=[middle - 25, middle + 25], y=[(low[1] + high[1]) / 2] * 2, z=[low[2] - 6] * 2,
                         mode="lines+text", text=["", "5 cm"], textposition="middle right",
                         textfont=dict(color="white", size=15), line=dict(color="white", width=5),
                         hoverinfo="skip", showlegend=False)
    hidden = dict(visible=False)
    figure.update_layout(
        title=f"{case.case_id}: drag to rotate, click a name to hide it",
        paper_bgcolor=BACKGROUND, font=dict(color="white", size=15),
        scene=dict(aspectmode="data", xaxis=hidden, yaxis=hidden, zaxis=hidden,
                   camera=dict(eye=dict(x=-0.8, y=1.6, z=0.3), center=dict(x=0, y=0, z=-0.05))),
        margin=dict(l=0, r=0, t=60, b=0), legend=dict(x=0.02, y=0.92))
    page = figure.to_html(include_plotlyjs=True)
    page = page.replace("<body>", f'<body style="margin:0;background:{BACKGROUND}">', 1)
    Path(path).write_text(page, encoding="utf-8")


def save_overlay(case: Case, path: str | Path, numbers: np.ndarray | None = None) -> None:
    """The side-view slice with the most fibroid, with and without labels.

    If the fibroids are numbered, a black line is drawn around each one.
    """
    if case.t2 is None:
        return
    target = case.labels == FIBROID
    if not target.any():
        target = case.labels > 0
    index = int(target.sum(axis=(1, 2)).argmax())
    scan, labels = case.t2[index].T, case.labels[index].T
    low, high = np.percentile(scan, (1, 99.5))
    colours = ListedColormap([COLOURS[label] for label in LABEL_NAMES])

    figure, axes = plt.subplots(1, 2, figsize=(10, 5.4), layout="constrained")
    for axis in axes:
        axis.imshow(scan, cmap="gray", vmin=low, vmax=high, origin="lower",
                    aspect=case.spacing[2] / case.spacing[1])
        axis.axis("off")
    axes[1].imshow(np.ma.masked_equal(labels, 0), cmap=colours, vmin=1, vmax=4,
                   alpha=0.7, origin="lower", interpolation="nearest",
                   aspect=case.spacing[2] / case.spacing[1])
    if numbers is not None:
        for number in np.unique(numbers[index]):
            if number:
                axes[1].contour(numbers[index].T == number, [0.5], colors="black", linewidths=0.8)
    axes[0].set_title(f"{case.case_id}, slice {index + 1} of {len(case.t2)}")
    axes[1].set_title("With labels")
    figure.legend(handles=[Patch(color=COLOURS[k], label=v) for k, v in LABEL_NAMES.items()],
                  loc="outside lower center", ncols=4, frameon=False)
    figure.savefig(path, dpi=130)
    plt.close(figure)
