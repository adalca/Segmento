"""In-context segmentation of 3D volumes, with the context and target features cached between predictions.

    predictor = SegmentoPredictor.from_pretrained()
    predictor.set_context(context_images, context_labels)  # vx.Volume objects or file paths
    pred = predictor.predict("target.nii.gz")               # label map (vx.Volume) on the target's voxel grid

Every volume is encoded once: `set_context` / `add_context` cache the features of each context volume and
`set_target` those of the target, so that predicting several targets with one context set, or one target with
several settings (`num_points`, `seed`, ...), only reruns what changed. `predict(target)` is `set_target(target)`
followed by `predict()`.
"""
import os
import warnings
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import numpy as np
import torch
import voxel as vx

from .inference import (CT_WINDOW, PERCENTILE_WINDOW, UNLABELED, Cube, filter_components, label_to_cube,
                        native_argmax, partial_label_to_cube, to_cube)
from .model import HF_REPO, TRAINED_NUM_POINTS, Segmento

VolumeLike = Union[vx.Volume, str, os.PathLike]
# a volume whose minimum intensity is below this looks like CT in Hounsfield units (air is about -1000 HU; other
# modalities are rarely negative)
CT_MINIMUM = -500


def load(volume: VolumeLike) -> vx.Volume:
    """A vx.Volume as is, or the volume in a file (NIfTI, MGH, NRRD, ...)."""
    return volume if isinstance(volume, vx.Volume) else vx.load_volume(volume)


@dataclass
class _Context:
    cube: Cube
    label: torch.Tensor  # (CUBE^3,) label values on the cube grid, UNLABELED for unlabeled voxels
    partial: bool  # the label map has unlabeled voxels
    features: torch.Tensor  # (CUBE^3, features)


@dataclass
class _Target:
    geometry: vx.VolumeGeometry  # the target's voxel grid, on which the prediction is returned
    cube: Cube
    features: torch.Tensor  # (CUBE^3, features)


class SegmentoPredictor:
    """Segments target volumes given a context set of (image, label map) volumes.

    model: a `Segmento` network
    ct:    intensity clipping, the same for every volume: True clips CT intensities to the HU window
           [-1024, 1024], False clips other modalities at their 0 and 99.8th percentiles, and "auto" sets it from
           the first volume given to the predictor (CT if its minimum is below -500). A warning is shown for a volume
           whose intensities do not look like the setting.
    """

    def __init__(self, model: Segmento, ct: Union[bool, str] = "auto"):
        if ct not in (True, False, "auto"):
            raise ValueError(f"ct must be True, False or 'auto', got {ct!r}")
        self.model = model
        self.device = next(model.parameters()).device
        self.ct = None if ct == "auto" else ct
        self._ct_from_first_volume = ct == "auto"
        self._contexts: List[_Context] = []
        self._target: Optional[_Target] = None

    @classmethod
    def from_pretrained(cls, repo_id: str = HF_REPO, revision: Optional[str] = None, device="cuda",
                        ct: Union[bool, str] = "auto") -> "SegmentoPredictor":
        """Weights from a Hugging Face repository, downloaded on first use (see `Segmento.from_pretrained`)."""
        return cls(Segmento.from_pretrained(repo_id, revision=revision, device=device), ct=ct)

    @classmethod
    def from_checkpoint(cls, path, device="cuda", ct: Union[bool, str] = "auto") -> "SegmentoPredictor":
        """Weights from a local .safetensors file."""
        return cls(Segmento.from_checkpoint(path, device=device), ct=ct)

    @property
    def num_contexts(self) -> int:
        return len(self._contexts)

    @torch.no_grad()
    def set_context(self, images: Sequence[VolumeLike], labels: Sequence[VolumeLike]) -> None:
        """Replace the context set with the (image, label map) pairs `images[i]`, `labels[i]`.

        Label maps are integer volumes on their image's voxel grid: 0 is background, and every label value is
        segmented in the target. Voxels marked -1 (or NaN, in a float label map) are unlabeled, e.g. outside of
        scribbles; they are never used as context points.
        """
        if len(images) != len(labels):
            raise ValueError(f"{len(images)} context images but {len(labels)} label maps")
        self.clear_context()
        for image, label in zip(images, labels):
            self.add_context(image, label)

    @torch.no_grad()
    def add_context(self, image: VolumeLike, label: VolumeLike) -> None:
        """Add one (image, label map) pair to the context set (see `set_context`)."""
        name = f"context {len(self._contexts)}"
        image, label = load(image), load(label)
        if label.num_channels != 1:
            raise ValueError(f"{name}: expected a single-channel label map (one integer label per voxel), got "
                             f"{label.num_channels} channels; for one-hot or soft channels, take the argmax")
        if not vx.geometries_equal(image.geometry, label.geometry, tol=1e-4):
            raise ValueError(f"{name}: the image and the label map are on different voxel grids: shapes "
                             f"{tuple(image.baseshape)} and {tuple(label.baseshape)}, voxel-to-world matrices\n"
                             f"{image.geometry.tensor.cpu().numpy()}\nand\n{label.geometry.tensor.cpu().numpy()}")
        cube = self._to_cube(image, f"{name} image")
        y = label_values(label.reorient("RAS").tensor[0].cpu().numpy(), name)
        partial = bool((y == UNLABELED).any())
        cube_label = partial_label_to_cube(y, cube) if partial else label_to_cube(y, cube)
        self._contexts.append(_Context(cube, cube_label.reshape(-1), partial, self.model.features(cube.image)))

    def clear_context(self) -> None:
        self._contexts = []

    @torch.no_grad()
    def set_target(self, image: VolumeLike) -> None:
        """Set the volume to segment."""
        image = load(image)
        cube = self._to_cube(image, "target")
        self._target = _Target(image.geometry, cube, self.model.features(cube.image))

    @torch.no_grad()
    def predict(
        self,
        target: Optional[VolumeLike] = None,
        num_points: Union[int, str] = TRAINED_NUM_POINTS,
        exclude_padding: bool = True,
        cc_filter: bool = True,
        seed: int = 0,
    ) -> vx.Volume:
        """Segment the target (`target`, or else the one set by `set_target`) given the context set.

        num_points:      context voxels per label (`Segmento.forward`); "all" uses every voxel
        exclude_padding: draw context points from real voxels only, not from the cube's zero padding, and assign
                         the padded target voxels background (default; False includes the padding, as in training)
        cc_filter:       keep only the k largest connected components of each predicted label, where k is the
                         largest number of components (of >= 2 voxels) that label has in any one context label map
                         (on the cube); skipped, with a warning, if a context label map has unlabeled voxels
        seed:            the draw of the context points

        Returns the label map (int32, in the context label values) on the target's voxel grid.
        """
        if not self._contexts:
            raise RuntimeError("no context set: call set_context or add_context first")
        if target is not None:
            self.set_target(target)
        if self._target is None:
            raise RuntimeError("no target: pass one to predict or call set_target first")
        target = self._target

        # label values in the context set, renumbered 0, 1, ..., C - 1 (UNLABELED stays UNLABELED)
        values = torch.unique(torch.cat([c.label[c.cube.valid.reshape(-1)] for c in self._contexts]))
        values = values[values != UNLABELED]
        values = torch.cat([values.new_zeros(1), values[values != 0]])
        lut = torch.full((int(values.max()) + 2,), UNLABELED, dtype=torch.long, device=self.device)
        lut[values + 1] = torch.arange(len(values), device=self.device)
        labels = [lut[c.label + 1] for c in self._contexts]
        if exclude_padding:
            labels = [y.masked_fill(~c.cube.valid.reshape(-1), UNLABELED) for y, c in zip(labels, self._contexts)]

        generator = torch.Generator(device=self.device).manual_seed(seed)
        logits = self.model(target.features, [c.features for c in self._contexts], labels, num_points=num_points,
                            target_valid=target.cube.valid.reshape(-1) if exclude_padding else None,
                            generator=generator)
        logits = logits.view(-1, *target.cube.image.shape)
        pred = values[native_argmax(logits, target.cube)].cpu().numpy()
        if cc_filter:
            if any(c.partial for c in self._contexts):
                warnings.warn("cc_filter skipped: it takes the number of components of each label from the context "
                              "label maps, and some of them have unlabeled voxels", stacklevel=2)
            else:
                pred = filter_components(pred, [c.label.view(c.cube.image.shape).cpu().numpy()
                                                for c in self._contexts])
        pred = vx.Volume(torch.from_numpy(pred.astype(np.int32)), target.geometry.reorient("RAS"))
        return pred.reorient(target.geometry.orientation)

    def _to_cube(self, volume: vx.Volume, name: str) -> Cube:
        if volume.num_channels != 1:
            raise ValueError(f"{name}: expected a single-channel volume, got {volume.num_channels} channels")
        ras = volume.reorient("RAS")
        image = ras.tensor[0].cpu().numpy()
        lo, hi = float(image.min()), float(image.max())
        looks_ct = lo < CT_MINIMUM
        if self.ct is None:
            self.ct = looks_ct
        elif looks_ct != self.ct:
            setting = (f"CT (HU window {CT_WINDOW})" if self.ct else
                       f"not CT ({PERCENTILE_WINDOW[0]}-{PERCENTILE_WINDOW[1]}th percentile window)")
            source = "set from the first volume" if self._ct_from_first_volume else "set by `ct`"
            warnings.warn(f"{name}: intensities range from {lo:g} to {hi:g}, which "
                          f"{'looks' if looks_ct else 'does not look'} like CT in Hounsfield units (minimum below "
                          f"{CT_MINIMUM}), but the predictor treats every volume as {setting}, {source}. Pass "
                          f"ct=True or ct=False to SegmentoPredictor to choose.", stacklevel=3)
        return to_cube(image, ras.geometry.spacing.cpu().numpy(), ct=self.ct, device=self.device)


def label_values(label: np.ndarray, name: str) -> np.ndarray:
    """An integer label map, with NaN (in a float label map) turned into UNLABELED; raises on other values that are
    not label values (non-integers, negatives other than UNLABELED)."""
    if np.issubdtype(label.dtype, np.floating):
        unlabeled = np.isnan(label)
        known = label[~unlabeled]
        if not np.all(known == np.round(known)):
            raise ValueError(f"{name}: a float label map must hold whole numbers (or NaN for unlabeled voxels)")
        label = np.where(unlabeled, UNLABELED, label)
    label = label.astype(np.int64)
    if label.min() < UNLABELED:
        raise ValueError(f"{name}: label values must be >= 0, or {UNLABELED} for unlabeled voxels; got {label.min()}")
    return label
