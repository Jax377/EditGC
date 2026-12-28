# Training and evaluation

EditGC uses two models. We first fine-tune the RoMa v2 matcher. With the matcher fixed,
we compute displacement and certainty maps and train a U-Net to locate changes in geometry.
The scripts retain the name `geowarp` for the matcher and `scorer` for the U-Net and its readout.
For inference with existing checkpoints, see the [weight guide](../docs/weights.md).

## Data

Run commands from the repository root. Set `GCONBENCH_DATA_ROOT` to a directory with
the datasets below and `GCONBENCH_RUNS_ROOT` to a separate directory for outputs.
The defaults are `data/` and `runs/`. See the [terms for each source](../DATA_LICENSES.md)
and the [scene splits](../configs/README.md).

| Directory under the data root | Preparation |
| --- | --- |
| `hypersim/` | Use [download_hypersim.py](download_hypersim.py) with `--scenes-from configs/hypersim_train_tranche1.json`, then repeat for tranches 2 and 3. Each completed scene has a `.downloaded` file. |
| `multilum/` | [extract_multilum.py](extract_multilum.py) unpacks the mip2 archives into `train/` and `test/`. |
| `megadepth/` | [download_megadepth_subset.py](download_megadepth_subset.py) expects the original `prep_scene_info/` and moves it to `prep_scene_info_original/`. Use a fresh copy from a trusted source (the NumPy files load pickled objects) and pass the `md_scenes` from the matcher recipe to `--scenes`. |
| `blendedmvs/` | Unpack the low-resolution scenes with `cams/pair.txt`, images and depth maps as in [blendedmvs_pairs.py](training/blendedmvs_pairs.py). |
| `holicity/` | [extract_holicity.py](extract_holicity.py) reassembles and extracts the archives. The scorer uses the perspective crops. |

Check that the training log lists both `replay_megadepth` and `replay_bmvs` with the
shares in the recipe. A missing replay dataset can change the sampling distribution.

## Matcher

Use a separate Linux environment for training. The [training environment](cluster/requirements-cluster.lock.txt)
records the Python packages used with CUDA 13.0. Install [RoMa v2 2.0.1](https://pypi.org/project/romav2/2.0.1/#files) and the patched
[RoMa](https://github.com/Parskatt/RoMa) checkout separately. The two patches mask
pixels whose counterpart was replaced and pass the depth interpolation mode to the loss.
The trainer checks for both changes. See the [RoMa license](../docs/ROMA_LICENSE.txt).

```sh
uv venv --python 3.11 .venv-train
. .venv-train/bin/activate
uv pip install -r scripts/cluster/requirements-cluster.lock.txt
git clone https://github.com/Parskatt/RoMa.git external/clones/roma_v1
git -C external/clones/roma_v1 checkout 77f8d68803526dcddfd9b7a46bc76125bdc25f15
git -C external/clones/roma_v1 am "$PWD/scripts/training/romatch_geowarp_nomatchB.patch" \
  "$PWD/scripts/training/romatch_geowarp_loss_depth_read.patch"
uv pip install --no-deps romav2==2.0.1 -e external/clones/roma_v1
```

Set `TORCH_HOME` to the cache containing the [base weights and DINOv3 source](../docs/weights.md).
[train_geowarp_v2.py](training/train_geowarp_v2.py) checks the base checkpoint before training.
The [recipe](../configs/recipes/v2_round1_current.json) specifies 6,000 steps. The final runs
used 9,000 steps with the following override.

```sh
python scripts/training/train_geowarp_v2.py \
  --recipe configs/recipes/v2_round1_current.json --override steps=9000 \
  --run-id geowarp_v2_definitive_current_s3 --seed 3 --git-rev "$(git rev-parse HEAD)"
```

For checkpoint selection, repeat with seeds 4 and 5 and distinct run IDs.
[geowarp_probe_v2.py](geowarp_probe_v2.py) computes the development scores.
[geowarp_step_rule.py](geowarp_step_rule.py) compares the three runs with the
original RoMa v2 checkpoint. Install pandas 3.0.3 in the RoMa v2 environment to run the probe.
Use `--ref-tag v201base640r --min-step 3000 --max-step 9000` and the
original selection population described in the [reproduction guide](../docs/reproduction.md).
Pass `--runs-root` to the selection script if the probe files are outside `runs/`.

## Local scorer

Return to the [main environment](../docs/setup.md) and configure the RoMa v2 worker.
[scorer_build_cache.py](scorer_build_cache.py) takes the matcher path in `--v2-checkpoint`.
Without this argument the default matcher is RoMa v1. The scorer configuration lists
[five caches per split](../configs/recipes/editgc_head.json) in the order shown below.

| Plan | Source |
| --- | --- |
| `train`, `train_displace`, `train_mask` | `hypersim` |
| `train_real` | `multilum`, then `holicity` |

For example, the following command builds the first training cache. Adjust the checkpoint
path if you set `GCONBENCH_RUNS_ROOT`. Cache and head output paths are relative to the runs root.

```sh
python scripts/scorer_build_cache.py --plan train --source hypersim --split train \
  --v2-checkpoint runs/geowarp/geowarp_v2_definitive_current_s3/ckpt_step009000.pt \
  --out scorer/cache/train_v2ft_def3s9000_f2
```

Once the training and validation caches are available, use their paths in the saved
configuration. Choose a new output directory to keep earlier checkpoints intact.

```python
import json
from pathlib import Path

from gconbench.scorer.head import HeadConfig
from gconbench.scorer.train import TrainConfig, train

if __name__ == "__main__":
    cfg = json.loads(Path("configs/recipes/editgc_head.json").read_text())
    cfg["head"]["widths"] = tuple(cfg["head"]["widths"])
    cfg["head"] = HeadConfig(**cfg["head"])
    cfg["out"] = "scorer/reproduction_s0"
    train(TrainConfig(**cfg))
```

## Evaluation and study

[scorer_preflight.py](scorer_preflight.py) checks the matcher and head on the CPU.
[geowarp_editor_tables.py](geowarp_editor_tables.py) aggregates scores for the editor
comparison. [scorer_local_column.py](scorer_local_column.py) computes the Local
column using the saved threshold and the same population.
[editor_figure_pairs.py](editor_figure_pairs.py) records the candidates for
the examples shown in the thesis. These scripts require the original evaluation files.

[human_study_sample.py](human_study_sample.py) selects the trials and builds the study
page. By default the public template saves responses locally. The original collection
endpoint, stimuli, answer key and participant records are excluded.
[human_study_analyze.py](human_study_analyze.py) documents the analysis.
