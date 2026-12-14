"""Preprocessing, mapping predictions back to native resolution, connected-component filtering and Dice.

The model works on 128^3 cubes: each volume (in RAS orientation) is resampled to isotropic voxels with its longest
side 128 voxels long, normalized to [0, 1] and zero-padded to 128^3, as in training. The prediction is mapped back
to the target's native voxel grid before taking the argmax.
"""
from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import voxel as vx
from scipy import ndimage

from .memory import fit_chunk, peak_memory, slope, usable_memory

CUBE = 128
UNLABELED = -1  # context voxels that belong to no label
CT_WINDOW = (-1024, 1024)  # Hounsfield units
PERCENTILE_WINDOW = (0, 99.8)  # other modalities


@dataclass
class Cube:
    image: torch.Tensor  # (CUBE, CUBE, CUBE), intensities in [0, 1]
    valid: torch.Tensor  # (CUBE, CUBE, CUBE) bool, False on the padding
    shape: Tuple[int, int, int]  # native shape
    spacing: np.ndarray  # native voxel spacing (mm)
    cube_spacing: float  # isotropic voxel spacing of the cube (mm)
    size: np.ndarray  # shape of the resampled volume inside the cube
    offset: np.ndarray  # padding before the resampled volume, per axis


def resample(x: torch.Tensor, coords: Sequence[torch.Tensor], padding_mode="border") -> torch.Tensor:
    """Trilinear interpolation of x (C, D, H, W) at the voxel coordinates coords[a] along each axis a -> (C,
    len(coords[0]), len(coords[1]), len(coords[2])). Outside the volume: the nearest edge value ("border") or 0
    ("zeros")."""
    g = [(2 * c + 1) / n - 1 for c, n in zip(coords, x.shape[1:])]
    grid = torch.stack(torch.meshgrid(*g, indexing="ij")[::-1], dim=-1)  # grid_sample reads (W, H, D)
    return F.grid_sample(x[None], grid[None].float(), align_corners=False, padding_mode=padding_mode)[0]


def to_cube(image: np.ndarray, spacing: Sequence[float], ct: bool, device="cuda") -> Cube:
    """Clip intensities (CT: fixed HU window, otherwise percentiles), resample to isotropic voxels with the
    longest side CUBE voxels long, normalize to [0, 1] and zero-pad to CUBE^3."""
    spacing = np.asarray(spacing, dtype=np.float64)
    lo, hi = CT_WINDOW if ct else np.percentile(image, PERCENTILE_WINDOW)
    x = torch.from_numpy(np.clip(image, lo, hi).astype(np.float32)).to(device)
    cube_spacing = float((np.asarray(image.shape) * spacing).max()) / CUBE
    shape = np.minimum(np.ceil(np.asarray(image.shape) * spacing / cube_spacing).astype(int), CUBE)
    # voxel i of the resampled volume covers [i, i + 1) * cube_spacing from the native volume's first edge;
    # beyond the native volume the intensity is 0, as in the training data
    coords = [(torch.arange(n, device=device) + 0.5) * cube_spacing / s - 0.5 for n, s in zip(shape, spacing)]
    x = resample(x[None], coords, padding_mode="zeros")[0]
    x = (x - x.min()) / (x.max() - x.min())
    offset = (CUBE - shape) // 2
    pad = [p for a in (2, 1, 0) for p in (offset[a], CUBE - shape[a] - offset[a])]
    valid = F.pad(torch.ones_like(x, dtype=torch.bool), pad)
    return Cube(F.pad(x, pad), valid, image.shape, spacing, cube_spacing, shape, offset)


def label_to_cube(label: np.ndarray, cube: Cube) -> torch.Tensor:
    """A native label map on the grid of `cube`: each label's mask (background included) is resampled like the
    image and the argmax taken. Padding: background (0)."""
    device = cube.image.device
    y = torch.from_numpy(label.astype(np.int64)).to(device)
    coords = [(torch.arange(n, device=device) + 0.5) * cube.cube_spacing / s - 0.5
              for n, s in zip(cube.size, cube.spacing)]
    values = torch.unique(y)
    masks = resample((y[None] == values[:, None, None, None]).float(), coords)
    out = torch.zeros(cube.image.shape, dtype=torch.long, device=device)
    (a, b, c), (n0, n1, n2) = cube.offset, cube.size
    out[a:a + n0, b:b + n1, c:c + n2] = values[masks.argmax(dim=0)]
    return out


def partial_label_to_cube(label: np.ndarray, cube: Cube) -> torch.Tensor:
    """A native label map with unlabeled voxels (UNLABELED), e.g. scribbles, on the grid of `cube`. Each cube
    voxel takes the label that covers the most of its volume among the labelled native voxels overlapping it, and
    stays unlabeled if none overlaps it, so that thin strokes survive downsampling. Padding: background (0)."""
    device = cube.image.device
    y = torch.from_numpy(label.astype(np.int64)).to(device)
    # overlap[a][j, i]: length (mm) of cube voxel j's extent along axis a covered by native voxel i
    overlap = []
    for n_cube, n_native, s in zip(cube.size, cube.shape, cube.spacing):
        edges = torch.arange(n_cube + 1, device=device, dtype=torch.float64) * cube.cube_spacing
        native = torch.arange(n_native + 1, device=device, dtype=torch.float64) * float(s)
        lo = torch.maximum(edges[:-1, None], native[None, :-1])
        hi = torch.minimum(edges[1:, None], native[None, 1:])
        overlap.append((hi - lo).clamp(min=0).float())
    values = torch.unique(y[y != UNLABELED])
    best = torch.zeros(tuple(cube.size), device=device)
    out = torch.full(tuple(cube.size), UNLABELED, dtype=torch.long, device=device)
    for v in values:
        w = torch.einsum("ai,ijk->ajk", overlap[0], (y == v).float())
        w = torch.einsum("bj,ajk->abk", overlap[1], w)
        w = torch.einsum("ck,abk->abc", overlap[2], w)
        out[w > best] = v
        best = torch.maximum(best, w)
    full = torch.zeros(cube.image.shape, dtype=torch.long, device=device)
    (a, b, c), (n0, n1, n2) = cube.offset, cube.size
    full[a:a + n0, b:b + n1, c:c + n2] = out
    return full


def native_argmax(logits: torch.Tensor, cube: Cube) -> torch.Tensor:
    """(C, CUBE, CUBE, CUBE) logits -> argmax over C of the logits resampled (trilinear) to the native voxel grid,
    computed in slabs of native slices along the first axis, as many as fit in free GPU memory."""
    device = logits.device
    coords = [(torch.arange(n, device=device) + 0.5) * s / cube.cube_spacing - 0.5 + o
              for n, s, o in zip(cube.shape, cube.spacing, cube.offset)]

    def step(start, stop):
        return resample(logits, [coords[0][start:stop], *coords[1:]]).argmax(dim=0)

    n = len(coords[0])
    if not logits.is_cuda or n <= 8:
        return step(0, n)
    # peak memory <= the memory of one slice + the memory per slice
    slab = fit_chunk(usable_memory(device), peak_memory(lambda: step(0, 1), device),
                     slope(lambda k: step(0, k), 4, 8, device), n)
    return torch.cat([step(start, start + slab) for start in range(0, n, slab)])


def count_components(label: np.ndarray, min_voxels: int = 2) -> dict:
    """{label value: number of its 26-connected components of at least `min_voxels` voxels} (background left out)."""
    counts = {}
    for c in np.unique(label[label != 0]):
        components, n = ndimage.label(label == c, structure=np.ones((3, 3, 3)))
        counts[int(c)] = int((np.bincount(components.ravel(), minlength=n + 1)[1:] >= min_voxels).sum())
    return counts


def filter_components(pred: np.ndarray, context_labels: Sequence[np.ndarray]) -> np.ndarray:
    """Keep only the k largest 26-connected components of each label of `pred`, k = the largest number of
    components (of >= 2 voxels) the label has in one of the context label maps; the rest becomes background."""
    keep = {}
    for y in context_labels:
        for c, n in count_components(y).items():
            keep[c] = max(keep.get(c, 0), n)
    out = pred.copy()
    for c in np.unique(pred[pred != 0]):
        components, n = ndimage.label(pred == c, structure=np.ones((3, 3, 3)))
        sizes = np.bincount(components.ravel(), minlength=n + 1)[1:]
        largest = np.argsort(-sizes, kind="stable")[:keep.get(int(c), 0)] + 1
        out[(components > 0) & ~np.isin(components, largest)] = 0
    return out


def dice_score(pred: vx.Volume, gt: vx.Volume, labels: Sequence[int]) -> Dict[int, float]:
    """Dice (0-100) of each label, between two label maps on the same voxel grid."""
    if not vx.geometries_equal(pred.geometry, gt.geometry, tol=1e-4):
        raise ValueError("the prediction and the ground truth are on different voxel grids")
    p, g = pred.tensor[0].cpu().numpy(), gt.tensor[0].cpu().numpy()
    return {c: 200 * float(((p == c) & (g == c)).sum()) / max(float((p == c).sum() + (g == c).sum()), 1)
            for c in labels}
