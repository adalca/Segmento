<a href=https://arxiv.org/abs/2612.18696><img src="https://img.shields.io/badge/arxiv-2612.18696-orange?logo=arxiv&logoColor=white"/></a>
<a href=https://huggingface.co/halleewong/segmento><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fhalleewong%2Fsegmento%3Fexpand%255B%255D%3DdownloadsAllTime&query=%24.downloadsAllTime&label=HF%20downloads&logo=huggingface&color=blue"/></a>
<a href=https://github.com/halleewong/Segmento/blob/main/LICENSE><img src="https://img.shields.io/badge/License-Apache%202.0-blue.svg"/></a>

# Segmento

### [Paper](https://arxiv.org/abs/2612.18696) | [Project Page](https://segmento.csail.mit.edu) | [Demo](https://segmento.csail.mit.edu/#demo) 

Official implementation of **Segmento: Flexible In-Context Segmentation of 3D Biomedical Imaging Datasets**

[Hallee E. Wong](https://halleewong.github.io/), [Etienne Chollet](https://etiennepchollet.com/), [Neel Dey](https://www.neeldey.com/), [Andrew Hoopes](https://ahoopes.github.io/), [John Guttag](https://people.csail.mit.edu/guttag/), [Adrian V. Dalca](http://www.mit.edu/~adalca/)

## Overview

**Segmento** is a 3D training-free segmentation tool that is broadly applicable to diverse biomedical image segmentation tasks. Given a *context set* of annotated examples (either with dense masks or scribbles), Segmento performs *multi-label* segmentation on new images. Segmento is flexible to variable context set sizes and numbers of labels.

<p align="center">
  <img src="https://github.com/halleewong/Segmento/blob/website/assets/teaser.png?raw=true" width="500">
</p>

## Updates

* (2026-12-13) Paper released on [arXiv](https://arxiv.org/abs/2612.18696)!

## Installation

```
git clone https://github.com/halleewong/Segmento.git
cd Segmento
pip install -e .          # or pip install -e ".[vtk]" for the 3D renderings
```

## Getting started

Download the example data ([NasalSeg](https://doi.org/10.5281/zenodo.13893419), ~210 MB) and open
`notebooks/inference.ipynb`. The pre-trained weights download from
[Hugging Face](https://huggingface.co/halleewong/segmento) on first use.

```
bash data/download_nasalseg.sh
```

To segment your own volumes:

```python
from segmento import SegmentoPredictor

predictor = SegmentoPredictor.from_pretrained(device="cuda")
predictor.set_context(["ctx1_image.nii.gz", "ctx2_image.nii.gz"], ["ctx1_label.nii.gz", "ctx2_label.nii.gz"])
pred = predictor.predict("target_image.nii.gz")
pred.save("target_pred.nii.gz")
```

**Volumes** are file paths (NIfTI, MGH, NRRD) or [voxel](https://github.com/dalcalab/voxel) `vx.Volume` objects, and
  may differ in orientation and spacing.

**Label maps** hold one integer per voxel: 0 is background, -1 is unlabeled (e.g. outside of scribbles). The
  prediction uses the same label values.

**Image pre-processing**: CT intensities are clipped to [-1024, 1024] HU; other modalities are clipped at their 0
  and 99.8th percentiles. Whether the images are CT is detected from the first volume; override with
  `from_pretrained(ct=True)` or `ct=False`.

**Options** of `predict`:

- `num_points`: context voxels sampled per label (default 2048), or `"all"`.
- `exclude_padding`: sample context voxels only from the image, not its padding (default `True`).
- `cc_filter`: keep only the k largest connected components of each predicted label  (default `True`) where k is the max components in the context set.
- `seed`: random seed for sampling context voxels (default 0).

**Methods** of `SegmentoPredictor`: each volume is encoded once when it is set or added, so only what changed is
recomputed.

- `set_context(images, labels)`: replace the context set with these (image, label map) pairs.
- `add_context(image, label)`: add one (image, label map) pair to the context set.
- `clear_context()`: empty the context set.
- `set_target(image)`: set the volume to segment.
- `predict(target)`: same as `set_target(target)` then `predict()`. With no target, `predict()` reuses the last one,
  e.g. to rerun it with other options.

## Citation

If you find our work or any of our materials useful, please cite our paper:
```
@article{wong2026segmento,
  title={Segmento: Flexible In-Context Segmentation of 3D Biomedical Imaging Datasets},
  author={Hallee E. Wong and Etienne Chollet and Neel Dey and Andrew Hoopes and John Guttag and Adrian V. Dalca},
  journal={arXiv preprint arXiv:2612.18696},
  year={2026}
}
```

## License

Code for this project is released under the [Apache 2.0 License](https://github.com/halleewong/Segmento/blob/main/LICENSE)
