# Data, software and models

The [MIT license](LICENSE) covers the original software in this repository.
The source datasets, image edits, pretrained models and EditGC checkpoints are
distributed separately from the code or remain with their providers. The manifest
field `license` records the source of a pair. It does not grant permission to share it.

## Datasets

| Source | Use | Terms and attribution |
| --- | --- | --- |
| [Hypersim](https://github.com/apple-aiml-research/ml-hypersim) | Rendered scenes, intrinsics, training and evaluation | Roberts et al., ICCV 2021. Apple lists [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) for the dataset. The adapter label is `CC-BY-SA-3.0`. The camera configuration contains matrices derived from the supplied camera metadata. |
| [Multi-Illumination](https://projects.csail.mit.edu/illumination/) | Relighting, training and evaluation | Murmann et al., ICCV 2019. The dataset page specifies `CC-BY` without a version. |
| [HoliCity](https://holicity.io/) | Street scenes, scorer training and evaluation | Zhou et al. The [terms](https://raw.githubusercontent.com/zhou13/holicity/master/LICENSE) cover non-commercial use and restrict redistribution. They discuss abstract derivatives such as trained models separately. The label is `Non-commercial research`. |
| [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/) | Camera and correspondence evaluation | Yeshwanth et al., ICCV 2023. Obtain individual access under the [ScanNet++ terms](https://scannetpp.mlsg.cit.tum.de/scannetpp/static/scannetpp-terms-of-use.pdf). The label is `ScanNet++`. No images, scans or camera trajectories are included. |
| [MegaDepth](https://www.cs.cornell.edu/projects/megadepth/) | Matcher training | Li and Snavely, CVPR 2018. The project lists CC BY 4.0 for derived data such as depths and reconstructions. The original photographs have separate licenses. |
| [BlendedMVS](https://github.com/YoYo000/BlendedMVS) | Matcher training | Yao et al., CVPR 2020. The authors list CC BY 4.0. |
| AlignedImages | Optional fixed-camera adapter | `Unknown/restricted (verify)`. No redistribution clearance is assumed. |
| User images | Local examples | `user-supplied`. The user supplies the images and determines whether the intended use is permitted. |

The release corrects earlier Hypersim and Multi-Illumination labels. Original
experiment manifests may contain `CC-BY-4.0` for Hypersim and
`Research, non-commercial (verify)` for Multi-Illumination. Check the source
before reusing a historic manifest.

## Model components

We use [RoMa](https://github.com/Parskatt/RoMa) for the training loss and as a baseline.
Its [MIT notice](docs/ROMA_LICENSE.txt) applies to the upstream code in the training patches.
The training step in [geowarp_v2_lib.py](scripts/training/geowarp_v2_lib.py) adapts
the forward pass of [RoMa v2.0.1](https://github.com/Parskatt/RoMaV2/tree/v2.0.1).
The [RoMa v2 MIT notice](docs/ROMAV2_LICENSE.txt) covers that code.
We use DINOv3 by Meta as the frozen encoder. The
[DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md)
covers the DINO Materials and sets conditions for distribution and publication.

The MIT software license does not cover the separately released model files.
The [model card](docs/MODEL_CARD.md) describes the non-commercial research
release, including the HoliCity conditions on the scorer. The release provides
the learned differences and the independently trained scorer head. Obtain the
original RoMa v2 weights separately. We do not grant rights to the base model
or to third-party data. The [weight guide](docs/weights.md) explains how to
verify each file.

## Editor outputs

Each generated edit has a composite label of the form
`<provider label>|input:<source label>`. Both the input terms and the applicable
provider terms matter for a proposed use. The identifiers below record provenance.

| Label | Editor |
| --- | --- |
| `model-output-vertexai` | Google Gemini image services |
| `model-output-openai` | OpenAI image services |
| `model-output-flux2-klein` | [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) |
| `model-output-flux2-dev` | [FLUX.2 dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) |
| `model-output-qwen-image-edit` | [Qwen-Image-Edit-2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) |
| `model-output-instructpix2pix-sd15` | [InstructPix2Pix](https://huggingface.co/timbrooks/instruct-pix2pix) |
| `model-output-omnigen2` | [OmniGen2](https://huggingface.co/OmniGen2/OmniGen2) |
| `model-output-mock`, `identity-passthrough`, `synthwarp-deterministic` | Local test or control transformations |

The published tables contain aggregate results. The lighting archive contains
measurements and anonymous grouping indices for image pairs. It contains no images.
The study code includes an offline interface, without responses or a live collection endpoint.
