# Experiment configuration

| File | Purpose |
| --- | --- |
| [shared_split.json](shared_split.json) | Scene assignments used across experiments |
| [training_exclusions.json](training_exclusions.json) | Scenes excluded from training |
| [hypersim_cameras.json](hypersim_cameras.json) | Camera matrices for Hypersim |
| [hypersim_pair_exclusions.json](hypersim_pair_exclusions.json) | Training pairs excluded after the depth checks |
| [multilum_drift.json](multilum_drift.json) | Movement in Multi-Illumination and its treatment |
| [scannetpp_eval_qc.json](scannetpp_eval_qc.json) | Camera checks and the `exam_final` test scenes |
| [recipes/v2_round1_current.json](recipes/v2_round1_current.json) | Matcher recipe. The final runs override `steps` to 9,000 |
| [recipes/editgc_head.json](recipes/editgc_head.json) | Recorded training parameters of the local scorer |
| [editgc_weights.json](editgc_weights.json) | File sizes, hashes and the identifier shared by both models |

The [training guide](../scripts/README.md) explains how the split files, recipes
and caches fit together. The files under [generation/runs](generation/runs) define
the editor, input source and prompt selection for each run. The two
[prompt libraries](generation/prompts) separate instructions intended to preserve
geometry from those intended to change it.

The files under `qc/` document exclusions for specific development comparisons.
The [editor overview](../thesis/editors.csv) includes unusable edits. Applying a
development mask to this comparison would change the population.
