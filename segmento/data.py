"""NasalSeg (130 head CT scans, 5 labels; https://doi.org/10.5281/zenodo.13893419). Download it with
`data/download_nasalseg.sh`.

The splits are those of the paper: context sets are drawn from the train scans and the test scans are the
targets. The scans in `EXCLUDE` are left out, as in the paper's evaluation.
"""
from pathlib import Path

import voxel as vx

LABELS = {1: "right maxillary sinus", 2: "left maxillary sinus", 3: "right nasal cavity", 4: "left nasal cavity",
          5: "nasopharynx"}
SPLITS = {
    "train": [1, 2, 3, 6, 7, 8, 10, 15, 16, 17, 18, 21, 22, 23, 24, 25, 26, 29, 31, 33, 34, 35, 36, 38, 39, 40, 42,
              43, 44, 45, 47, 48, 49, 51, 52, 53, 54, 55, 59, 62, 66, 68, 72, 73, 75, 76, 77, 79, 80, 83, 86, 88, 89,
              91, 93, 95, 97, 100, 102, 103, 105, 107, 108, 109, 110, 111, 112, 113, 114, 117, 118, 120, 124, 125,
              126, 128, 129, 130],
    "val": [4, 9, 13, 14, 30, 50, 58, 60, 61, 63, 64, 67, 69, 71, 74, 78, 84, 87, 90, 92, 99, 104, 115, 119, 122, 123],
    "test": [5, 11, 12, 19, 20, 27, 28, 32, 37, 41, 46, 56, 57, 65, 70, 81, 82, 85, 94, 96, 98, 101, 106, 116, 121,
             127],
}
# excluded due to label quality issues
EXCLUDE = [42, 74, 81, 89, 95, 96, 100, 101, 108, 118, 129]


class NasalSeg:
    """`dataset[i]` -> dict(name, image (vx.Volume, HU), label (vx.Volume, 0 = background)), the label map on the
    image's voxel grid."""

    def __init__(self, split: str, root="data/NasalSeg"):
        self.root = Path(root)
        self.names = [f"P{i:03d}" for i in SPLITS[split] if i not in EXCLUDE]

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        image = vx.load_volume(self.root / "images" / f"{name}_img.nrrd")
        label = vx.load_volume(self.root / "labels" / f"{name}_seg.nrrd")
        # the label's own orientation is used (some label files store the slices in the opposite order, e.g.
        # P025), but not its spacing: a few label headers (e.g. P039, P105) state a wrong one
        label = label.reorient(image.geometry.orientation)
        if label.baseshape != image.baseshape:
            raise ValueError(f"{name}: image {tuple(image.baseshape)} and label {tuple(label.baseshape)} differ in "
                             "shape")
        return dict(name=name, image=image, label=vx.Volume(label.tensor, image.geometry))
