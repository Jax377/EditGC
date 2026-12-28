# Checking the metric implementations

The comparison uses the [versions and checkpoints](../SETUP_LOG.md) recorded in
Appendix C. For a metric with a published pair score, the check compares our result
with the upstream implementation on the same pair. For a method that predicts a
property of a single image, we check the prediction first. The distance between
two predictions belongs to the benchmark.

## Preprocessing and reference choices

The [image loader](../src/gconbench/metrics/_image.py) applies the crop and resampling
boxes stored in the pair. Full-reference appearance metrics use matching image sizes.
The choices below affect comparisons even when both implementations use the same weights.

| Method | Choice checked |
| --- | --- |
| RoMa | We use indoor weights and stop after the first pass. The implementation check uses `roma_warp_consistency`, a certainty-weighted mean. The comparison with EditGC uses `roma_median_displacement`. |
| MEt3R | We load the images with the benchmark loader and pass tensors in the model's input range. Preprocessing can differ slightly between CPU and GPU. |
| Perspective Fields | The selected checkpoint is PersNet-360Cities. The package default uses a different model. |
| GeoCalib | The comparison uses a fixed seed and a warm-up run. |
| Metric3D v2 | We keep the original aspect ratio and pad the image before prediction. |
| PiDiNet | The wrapper applies the same ImageNet normalization as the upstream loader. |
| Structure distance | Full-frame patch features retain the borders that a default center crop would discard. |
| NeurVPS | The checkpoint depends on the type of scene. The resize can affect the final vanishing point estimate. |
| Depth Anything V2 | The reference is the Large model in the Hugging Face conversion. |
| SSIM and LPIPS | Both use pyiqa. The original LPIPS comparison also checked the standalone implementation. |
| DreamSim and CLIP | The comparison uses the DreamSim ensemble and CLIP ViT-B-32 with the OpenAI weights. |

Agreement with the underlying implementation does not imply that the score
responds only to geometry. The [synthetic checks](metric_audit.md) and
[results on existing metrics](../thesis/tables/results_existing_metrics.tex)
address separate questions.
