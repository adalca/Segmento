"""Slices and 3D renderings of label maps, and grids of predictions.

Volumes (vx.Volume) are shown in RAS orientation, slices in radiological convention (patient's right on the
left). The 3D renderings need vtk (`pip install vtk`).
"""
from typing import Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import voxel as vx

COLORS = np.array([[0.12, 0.47, 0.71], [1.0, 0.5, 0.05], [0.17, 0.63, 0.17], [0.84, 0.15, 0.16], [0.58, 0.4, 0.74],
                   [0.09, 0.75, 0.81], [0.89, 0.47, 0.76]])


def color(label: int) -> np.ndarray:
    return COLORS[(label - 1) % len(COLORS)]


def ras(volume: vx.Volume) -> Tuple[np.ndarray, np.ndarray]:
    """(array in RAS orientation, voxel spacing (mm)) of a single-channel volume."""
    volume = volume.reorient("RAS")
    return volume.tensor[0].cpu().numpy(), volume.geometry.spacing.cpu().numpy()


def view(volume: np.ndarray, axis: int, index: int) -> np.ndarray:
    """2D slice `index` along `axis` for display: superior (or anterior, for axial slices) up, patient's right on
    the left."""
    return np.take(volume, index, axis=axis).T[::-1, ::-1]


def aspect(spacing: Sequence[float], axis: int) -> float:
    first, second = [s for a, s in enumerate(spacing) if a != axis]
    return second / first


def overlay(image: np.ndarray, label: np.ndarray, window: Tuple[float, float], alpha: float = 0.6) -> np.ndarray:
    """RGB of a grayscale slice with the labels drawn on top."""
    gray = np.clip((image - window[0]) / (window[1] - window[0]), 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    for c in np.unique(label[label != 0]):
        rgb[label == c] = (1 - alpha) * rgb[label == c] + alpha * color(int(c))
    return rgb


def foreground_slice(label: np.ndarray, axis: int) -> int:
    """The slice along `axis` with the most labelled voxels."""
    return int(np.argmax((label != 0).sum(axis=tuple(a for a in range(3) if a != axis))))


def corner_text(ax, text, dark_background=True):
    ax.text(0.03, 0.04, text, transform=ax.transAxes, fontsize=10, ha="left", va="bottom",
            color="white" if dark_background else "black",
            bbox=dict(facecolor="black" if dark_background else "white", alpha=0.6, pad=1.5, linewidth=0))


def add_legend(fig, axes, names: Dict[int, str]):
    """Legend of the label colors below `axes`, with as many columns as fit within the axes' width."""
    from matplotlib.patches import Patch
    handles = [Patch(color=color(c), label=name) for c, name in names.items()]
    renderer = fig.canvas.get_renderer()
    boxes = [ax.get_window_extent(renderer) for ax in np.ravel(axes)]
    left, right = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
    bottom = min(b.y0 for b in boxes)
    anchor = fig.transFigure.inverted().transform(((left + right) / 2, bottom))
    for ncol in range(len(handles), 0, -1):
        legend = fig.legend(handles=handles, ncol=ncol, loc="upper center", frameon=False, bbox_to_anchor=anchor)
        width = legend.get_window_extent(renderer).width
        if width <= right - left:
            return legend
        legend.remove()
    raise ValueError(f"a one-column legend ({width:.0f} px) is wider than the axes ({right - left:.0f} px)")


def grid_axes(n_rows, n_lead, n_cols, cell):
    """Axes of a grid: `n_lead` columns (image, ground truth), a narrow spacer for the row labels, then `n_cols`
    prediction columns. Returns (lead axes, prediction axes), each (n_rows, n)."""
    fig, axes = plt.subplots(n_rows, n_lead + 1 + n_cols, squeeze=False,
                             figsize=(cell * (n_lead + 0.25 + n_cols), cell * n_rows),
                             gridspec_kw=dict(wspace=0.03, hspace=0.03, width_ratios=[1] * n_lead + [0.25] + [1] * n_cols))
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
    return fig, axes[:, :n_lead], axes[:, n_lead + 1:]


def context_grid(
    volumes: Sequence[Tuple[vx.Volume, vx.Volume]],
    titles: Sequence[str],
    names: Optional[Dict[int, str]] = None,
    n_cols: int = 8,
    axis: int = 2,
    window: Tuple[float, float] = (-1000, 1500),
    cell: float = 1.6,
):
    """Grid of (image, label map) volumes, e.g. a context set, each on its slice along `axis` with the most
    labelled voxels, with its label map overlaid. `names` ({label: name}) adds a legend."""
    n_rows = -(-len(volumes) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False, figsize=(cell * n_cols, cell * n_rows + 0.3),
                             gridspec_kw=dict(wspace=0.03, hspace=0.4))
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, (image, label), title in zip(axes.ravel(), volumes, titles):
        (image, spacing), (label, _) = ras(image), ras(label)
        index = foreground_slice(label, axis)
        ax.imshow(overlay(view(image, axis, index), view(label, axis, index), window), aspect=aspect(spacing, axis),
                  interpolation="nearest")
        ax.set_title(title, fontsize=10)
    if names is not None:
        add_legend(fig, axes, names)
    return fig


def prediction_grid(
    image: vx.Volume,
    gt: vx.Volume,
    preds: Dict[Tuple, vx.Volume],
    rows: Sequence,
    cols: Sequence,
    row_name: str = "Context size",
    col_name: str = "points",
    dice: Optional[Dict[Tuple, float]] = None,
    names: Optional[Dict[int, str]] = None,
    axis: int = 2,
    index: Optional[int] = None,
    window: Tuple[float, float] = (-1000, 1500),
    cell: float = 2.2,
):
    """Grid of predictions `preds[(row, col)]` on one slice, with the image and ground truth in the first row.
    `dice[(row, col)]` is written in the corner of each prediction; `names` ({label: name}) adds a legend."""
    (image, spacing), (gt, _) = ras(image), ras(gt)
    index = foreground_slice(gt, axis) if index is None else index
    img = view(image, axis, index)
    fig, lead, axes = grid_axes(len(rows), 2, len(cols), cell)
    show = dict(aspect=aspect(spacing, axis), interpolation="nearest")
    lead[0, 0].imshow(overlay(img, np.zeros_like(img, dtype=int), window), **show)
    lead[0, 0].set_title("Image")
    lead[0, 1].imshow(overlay(img, view(gt, axis, index), window), **show)
    lead[0, 1].set_title("Ground truth")
    for i, r in enumerate(rows):
        axes[i, 0].set_ylabel(f"{row_name} {r}", fontsize=11)
        for j, c in enumerate(cols):
            ax = axes[i, j]
            ax.imshow(overlay(img, view(ras(preds[(r, c)])[0], axis, index), window), **show)
            if i == 0:
                ax.set_title(f"{c} {col_name}")
            if dice is not None:
                corner_text(ax, f"Dice {dice[(r, c)]:.1f}")
    if names is not None:
        add_legend(fig, [*lead.ravel(), *axes.ravel()], names)
    return fig


def render_3d(label: vx.Volume, bounds: Optional[np.ndarray] = None,
              azimuth: float = 35, elevation: float = 20, size: int = 400, zoom: float = 1.6) -> np.ndarray:
    """RGB rendering of the label surfaces (vtk SurfaceNets), seen from the front (anterior) turned `azimuth`
    degrees about the vertical axis and `elevation` degrees up. `bounds` ((3, 2), mm) is the box the camera frames
    (default: the whole volume), magnified by `zoom`; give several renderings the same box to compare them."""
    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkFiltersCore import vtkPolyDataNormals, vtkSurfaceNets3D
    from vtkmodules.vtkRenderingCore import (vtkActor, vtkPolyDataMapper, vtkRenderer, vtkRenderWindow,
                                             vtkWindowToImageFilter)
    import vtkmodules.vtkRenderingOpenGL2  # noqa: F401  (registers the OpenGL backend)

    label, spacing = ras(label)
    if bounds is None:
        bounds = np.stack([np.zeros(3), (np.asarray(label.shape) - 1) * spacing], axis=1)
    renderer = vtkRenderer()
    renderer.SetBackground(1, 1, 1)
    present = np.unique(label[label != 0])
    if len(present):
        padded = np.pad(label, 1)  # closes the surfaces at the volume's faces
        volume = vtkImageData()
        volume.SetDimensions(*padded.shape)
        volume.SetSpacing(*spacing)
        volume.SetOrigin(*(-spacing))
        volume.GetPointData().SetScalars(numpy_to_vtk(padded.ravel(order="F"), deep=True))  # x runs fastest
        nets = vtkSurfaceNets3D()
        nets.SetInputData(volume)
        nets.SetOutputMeshTypeToTriangles()
        for i, c in enumerate(present):
            nets.SetValue(i, float(c))
        nets.Update()
        mesh = nets.GetOutput()
        # each face separates two labels (or a label and the background): color it by the first foreground one
        a, b = vtk_to_numpy(mesh.GetCellData().GetArray("BoundaryLabels")).T
        face_label = np.where(a > 0, a, b).astype(int)
        rgb = (255 * np.stack([color(c) for c in face_label])).astype(np.uint8)
        mesh.GetCellData().SetScalars(numpy_to_vtk(rgb, deep=True))
        normals = vtkPolyDataNormals()
        normals.SetInputData(mesh)
        normals.SplittingOff()
        mapper = vtkPolyDataMapper()
        mapper.SetInputConnection(normals.GetOutputPort())
        mapper.SetScalarModeToUseCellData()
        mapper.SetColorModeToDirectScalars()
        actor = vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetSpecular(0.2)
        renderer.AddActor(actor)

    center = bounds.mean(axis=1)
    camera = renderer.GetActiveCamera()
    camera.SetFocalPoint(*center)
    camera.SetPosition(*(center + [0, 1, 0]))  # RAS: +y is anterior
    camera.SetViewUp(0, 0, 1)
    camera.Azimuth(azimuth)
    camera.Elevation(elevation)
    camera.OrthogonalizeViewUp()
    renderer.ResetCamera(*bounds.ravel())
    camera.Zoom(zoom)
    window = vtkRenderWindow()
    window.SetOffScreenRendering(1)
    window.AddRenderer(renderer)
    window.SetSize(size, size)
    window.Render()
    grab = vtkWindowToImageFilter()
    grab.SetInput(window)
    grab.Update()
    image = vtk_to_numpy(grab.GetOutput().GetPointData().GetScalars()).reshape(size, size, -1)[::-1, :, :3]
    window.Finalize()
    return image


def label_bounds(label: vx.Volume, margin: float = 5.0) -> np.ndarray:
    """(3, 2) box (mm, in the frame of `render_3d`) around the labelled voxels, `margin` mm wider on each side."""
    label, spacing = ras(label)
    idx = np.argwhere(label != 0)
    return np.stack([idx.min(0) * spacing - margin, idx.max(0) * spacing + margin], axis=1)


def render_grid(
    gt: vx.Volume,
    preds: Dict[Tuple, vx.Volume],
    rows: Sequence,
    cols: Sequence,
    row_name: str = "Context size",
    col_name: str = "points",
    dice: Optional[Dict[Tuple, float]] = None,
    names: Optional[Dict[int, str]] = None,
    azimuth: float = 35,
    elevation: float = 20,
    size: int = 400,
    cell: float = 2.2,
):
    """`prediction_grid` with 3D renderings (`render_3d`) in place of slices; the ground truth is in the first
    row. Every panel frames the same box, around the ground truth. `names` ({label: name}) adds a legend."""
    bounds = label_bounds(gt)
    render = lambda y: render_3d(y, bounds, azimuth, elevation, size)  # noqa: E731
    fig, lead, axes = grid_axes(len(rows), 1, len(cols), cell)
    lead[0, 0].imshow(render(gt))
    lead[0, 0].set_title("Ground truth")
    for i, r in enumerate(rows):
        axes[i, 0].set_ylabel(f"{row_name} {r}", fontsize=11)
        for j, c in enumerate(cols):
            ax = axes[i, j]
            ax.imshow(render(preds[(r, c)]))
            if i == 0:
                ax.set_title(f"{c} {col_name}")
            if dice is not None:
                corner_text(ax, f"Dice {dice[(r, c)]:.1f}", dark_background=False)
    if names is not None:
        add_legend(fig, [*lead.ravel(), *axes.ravel()], names)
    return fig
