# EditGC model card

Jacob Piazolo, *Benchmarking Geometric Consistency in Conditional Image Generation*,
Karlsruhe Institute of Technology in cooperation with the University of Tübingen.

[Release files](https://github.com/Jax377/EditGC/releases/tag/v0.1.0) ·
[Setup and checksums](https://github.com/Jax377/EditGC/blob/v0.1.0/docs/weights.md) ·
[Data and model terms](https://github.com/Jax377/EditGC/blob/v0.1.0/DATA_LICENSES.md)

## Intended use

EditGC compares an image with an edited version showing the same field of view.
It measures displacements of matched pixels, the area of local changes and the
movement of the whole picture. It does not evaluate prompt adherence or visual quality.

## What the release contains

- `editgc-update.npz` contains the numerical changes to the matcher, refiner features
  and refiners learned by fine-tuning RoMa v2.0.1. Each array is the difference
  between a selected moving-average tensor and its base tensor, stored in float64
  to reproduce the float32 values exactly. The selected run used seed 3 and step 9,000.
- `editgc-head.pt` contains a U-Net trained from scratch with seed 0 on maps produced
  by this matcher. The head uses forward displacements and certainty on a 560 × 560
  grid. The checkpoint records the expected matcher identifier.

The original RoMa v2 checkpoint, the frozen DINOv3 encoder, training images,
individual annotations, training logs and optimizer state are absent. Users supply
the base model. The reconstruction script verifies that the trained tensors match
the checkpoint selected for the thesis.

## Data and acknowledgements

We fine-tuned [RoMa v2](https://github.com/Parskatt/RoMaV2) with the
[DINOv3](https://github.com/facebookresearch/dinov3) encoder by Meta held fixed.
The training objective adapts the loss from [RoMa](https://github.com/Parskatt/RoMa).
We used the following sources for the matcher and scorer.

| Dataset | Role |
| --- | --- |
| Roberts et al., [Hypersim](https://github.com/apple-aiml-research/ml-hypersim), ICCV 2021, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) | Matcher and scorer |
| Murmann et al., [A Dataset of Multi-Illumination Images in the Wild](https://projects.csail.mit.edu/illumination/), ICCV 2019, CC BY | Matcher and scorer |
| Li and Snavely, [MegaDepth](https://www.cs.cornell.edu/projects/megadepth/), CVPR 2018 | Matcher |
| Yao et al., [BlendedMVS](https://github.com/YoYo000/BlendedMVS), CVPR 2020, CC BY 4.0 | Matcher |
| Zhou et al., [HoliCity: A City-Scale Data Platform for Learning Holistic 3D Structures](https://arxiv.org/abs/2008.03286) | Scorer |

ScanNet++ is used for evaluation. Neither released model component was trained on
ScanNet++ by this project.

## Use and attribution

This release is for non-commercial research. The MIT license for the repository's
software does not extend to the model files. The [HoliCity terms](https://raw.githubusercontent.com/zhou13/holicity/master/LICENSE)
require attribution and exclude commercial use of derivatives. Please cite the
HoliCity publication when using the scorer, and credit the model and data sources above.
Obtain the [base model](https://github.com/Parskatt/RoMaV2/releases/tag/v2.0.1)
from its authors. Its terms and the [DINOv3 agreement](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
apply to the upstream materials. This release conveys no rights to those materials.

## Limitations

A small median displacement on the native 640 × 640 grid can miss an object that moved.
The local scorer can miss changes when the entire frame also moves. A lack of confident
matches can make the median undefined, and an unreliable homography can leave the
whole-picture estimate undefined. The threshold in the editor comparison was calibrated
on relit photographs. Its false alarm rate can differ in other scenes.
