# Reproducing the Vertex AI comparison

This benchmark measures geometric consistency between a source image and its
edited version. The same source pictures and prompt groups are used across
editors within each comparison. The main editor comparison and the additional
HoliCity II experiment use separate input sets.

## Inputs and requests

The [selection record](../configs/generation/vertex_selection.csv) identifies
the original input files and the model used for each prompt. The records come
from the generation manifests. They provide no access to the photographs.
Obtain the [source datasets](../DATA_LICENSES.md) under their own terms.

| Run | Input preparation | Run configurations |
| --- | --- | --- |
| `hypersim_test` | The path encodes the scene, camera and frame. Use `frame.NNNN.color.hdf5` under the matching `scene_cam_NN_final_hdf5` directory. The [adapter](../src/gconbench/data/adapters/hypersim.py) applies [tone mapping](../src/gconbench/data/adapters/_gt_io.py) and writes `input.png`. | [Nano Banana Pro](../configs/generation/runs/hypersim_nbpro.yaml) |
| `holicity_test` | Use the listed 2019-04 perspective crops. The [selector](../scripts/select_holicity_inputs.py) uses available geometry and caps the number per panorama. | [Nano Banana Pro](../configs/generation/runs/holicity_nbpro.yaml) |
| `multilum_test` | Use the listed `dir_0_mip2.jpg` photographs from the training directory in ascending path order. | [Cloud run](../configs/generation/runs/multilum_cloud.yaml), which also defines another provider |
| `holicity_fresh_test` | The [input builder](../scripts/build_holicity_fresh_inputs.py) selects one crop per panorama using the shared split. | [Nano Banana Pro](../configs/generation/runs/holicity_fresh_nbpro.yaml) and [Nano Banana 2.1](../configs/generation/runs/holicity_fresh_nb21.yaml) |

Resolve `input_path` under `GCONBENCH_DATA_ROOT`. The file hash refers to the
source presented to the benchmark. A different PNG encoder can change this
hash even when the decoded pixels agree. For manifest inputs, use the listed
file as the input of a [canonical pair](schema.md) and store the seed rows in
`runs/<run_id>/inputs.jsonl`. The Multi-Illumination run reads its folder directly.

For each row, split `presets` on spaces. Look up each name in the
[preserving](../configs/generation/prompts/preserving.yaml) or
[changing](../configs/generation/prompts/changing.yaml) library. Each listed
combination of input, provider and preset represents one retained edit.
Different rows for the same input can refer to different model versions.
The selection file records **the model actually used**. The current provider
uses the production identifier and cannot replay a retired preview alias.

The experiment used `google-genai` 2.3.0, location `global`, one image per
input and prompt, and size `1K`. The client sends an RGB PNG and the prompt.
For `match_input_image` the
[provider](../src/gconbench/generation/providers/vertex_gemini.py) leaves the
aspect ratio unset. The provider does not pass a sampling seed to the service.
The YAML seed controls the local pipeline. Inspect the configurations before
making any live requests. Model availability and outputs can change.

## Measurement

Apply the documented [alignment](editor_alignment.md) for known service crops.
Use the [selected matcher and head](weights.md) and [score definitions](metrics.md).
Use [geowarp_editor_tables.py](../scripts/geowarp_editor_tables.py) for the main
comparison. It calibrates the displacement threshold from the held-out
Multi-Illumination relights at a 5% false alarm rate. The [Local script](../scripts/scorer_local_column.py)
reads that same threshold. Both preserve the original population checks.

The [column definitions](reproduction.md) describe missing displacements, the
guard on whole-picture motion, and the grouping of bootstrap draws. The
[reported results](../thesis/editors.csv) include unusable edits. The
[HoliCity II constructions](../src/gconbench/scorer/constructed.py) and
[paired comparison](../thesis/tools/paired_auroc.py) describe the separate
controlled modification experiment. The individual edited images, original
run sidecars and participant responses remain outside this release.
