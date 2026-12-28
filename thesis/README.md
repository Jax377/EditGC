# Benchmarking Geometric Consistency in Conditional Image Generation

Jacob Piazolo, Master's thesis, Department of Mathematics, Karlsruhe Institute of Technology (KIT), in cooperation with the Autonomous Vision Group, University of Tübingen, 2026.

[Download the thesis (PDF)](https://github.com/Jax377/EditGC/releases/download/v0.1.0/Piazolo_Masterarbeit.pdf) · [Editor comparison](editors.csv) · [Tables](tables) · [Reproduction guide](../docs/reproduction.md)

## Citation

```bibtex
@mastersthesis{piazolo2026editgc,
  author = {Piazolo, Jacob},
  title  = {Benchmarking Geometric Consistency in Conditional Image Generation},
  school = {Karlsruhe Institute of Technology},
  year   = {2026},
  url    = {https://github.com/Jax377/EditGC/releases/download/v0.1.0/Piazolo_Masterarbeit.pdf}
}
```

## Figure credits

The repository's MIT software license does not apply to the thesis or to
third-party images. The following credits supplement the figure captions and
bibliography. The examples appear in the thesis to illustrate the inputs,
transformations and measurements. The original image collections and editor
outputs are not available as a downloadable dataset here.

| Source | Figures and use |
| --- | --- |
| Roberts et al., [Hypersim](https://github.com/apple-aiml-research/ml-hypersim), ICCV 2021 | Figures 3.2, 4.1, 4.2 and 4.5 to 4.7. Crops, resizing, changes to illumination and reflectance, camera displacement, edits and correspondence visualizations. The original renders and covered adaptations retain [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). |
| Murmann, Gharbi, Aittala and Durand, [A Dataset of Multi-Illumination Images in the Wild](https://projects.csail.mit.edu/illumination/), ICCV 2019 | Figures 3.1, 3.3, 4.1, 4.2 and 4.7. Photographs under different flash directions, cropped and resized views, edits and diagnostic maps. The authors specify CC BY on the project page. |
| Zhou et al., [HoliCity](https://holicity.io/) | Figures 4.1 to 4.4, 4.9 and 5.2. The project credits Google for the Street View panoramas and AccuCities for the CAD models. The examples use perspective crops, constructed transformations, annotations and edits. See the [HoliCity terms](https://raw.githubusercontent.com/zhou13/holicity/master/LICENSE). |
| Yeshwanth et al., [ScanNet++](https://scannetpp.mlsg.cit.tum.de/scannetpp/), ICCV 2023 | Figure 4.1, column 4. Two cropped, resized views of the same scene from undistorted DSLR images. The dataset has [separate access terms](https://scannetpp.mlsg.cit.tum.de/scannetpp/static/scannetpp-terms-of-use.pdf). |
| Li and Snavely, [MegaDepth](https://www.cs.cornell.edu/projects/megadepth/), CVPR 2018 | Figure 4.1, column 5. Cropped and resized views from scene 0015. The license for derived depth and reconstruction data does not cover the original photographs, which retain their individual rights. |
| Yao et al., [BlendedMVS](https://github.com/YoYo000/BlendedMVS), CVPR 2020 | Figure 4.1, column 6. Two views, center-cropped and resized. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). |

## Model credits

EditGC uses the [RoMa v2](https://github.com/Parskatt/RoMaV2) matcher by
Edstedt et al. with Meta's [DINOv3](https://github.com/facebookresearch/dinov3)
as its frozen encoder. The diagrams, measurements and visualizations were
prepared for the thesis.

Figures 3.1 and 3.3 show the same Nano Banana Pro edit. Figure 4.2 uses Nano
Banana Pro for all twelve examples. Figure 4.3 illustrates transformations
constructed by the benchmark. In Figure 4.4 the editors from left to right
are Nano Banana Pro, GPT Image 2.5 and FLUX.2 klein 4B. Figure 4.9 shows
a FLUX.2 klein 4B edit and its rotated copy. Figure 5.2 uses InstructPix2Pix,
OmniGen2, Qwen-Image-Edit-2509 and Nano Banana Pro, in panel order.

See the [editor terms](../docs/editor-terms.md), [model card](../docs/MODEL_CARD.md)
and [source licenses](../DATA_LICENSES.md) for additional information.
