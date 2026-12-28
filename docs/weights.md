# EditGC checkpoints

The [v0.1.0 release](https://github.com/Jax377/EditGC/releases/tag/v0.1.0)
provides a scorer head and a file of numerical updates to RoMa v2.0.1.
The base model must be obtained separately. See the [model card](MODEL_CARD.md)
and [data and model terms](../DATA_LICENSES.md) before use.

| File | Contents | Bytes |
| --- | --- | ---: |
| `editgc-update.npz` | Differences between the selected moving-average parameters and the original base, seed 3, step 9,000 | 359,729,663 |
| `editgc-head.pt` | Local U-Net trained on maps from the same matcher, seed 0 | 4,541,490 |

## Reconstruct the matcher

1. Save [editgc-update.npz](https://github.com/Jax377/EditGC/releases/download/v0.1.0/editgc-update.npz)
   and [editgc-head.pt](https://github.com/Jax377/EditGC/releases/download/v0.1.0/editgc-head.pt)
   in `weights/` at the repository root.
2. Obtain `romav2.0.1.pt` from the [upstream release](https://github.com/Parskatt/RoMaV2/releases/tag/v2.0.1)
   and place it in `external/cache/hub/checkpoints/`. If you already have this
   file, use `--base PATH` for reconstruction and point `TORCH_HOME` at its
   cache root for inference.
3. Use the locked main environment to apply the updates on the CPU.

```sh
uv sync --locked --extra dev
uv run --locked --extra dev python examples/prepare_weights.py
uv run --locked --extra dev python examples/score_pair.py --check-weights
```

The [preparation script](../examples/prepare_weights.py) verifies the inputs
against the [manifest](../configs/editgc_weights.json) before loading them.
It applies 424 updates in double precision and rounds to float32. Unchanged
buffers come from the base. The script checks the model tensors and the
serialized file before saving `weights/editgc-matcher.pt` (489,304,085 bytes).
The inference file omits the optimizer and the frozen DINOv3 encoder.
The scorer records which matcher produced its training maps. The original base
alone does not match that identifier.

## Verify the files

After reconstruction, `--check-weights` checks both files, the matcher tensor
hash and the head's matcher identifier. This check needs no base model or GPU.

For other locations, add `--weights PATH`. The benchmark CLIs use the following
variables. Relative checkpoint paths in these variables resolve under `GCONBENCH_RUNS_ROOT`.

| Variable | Value |
| --- | --- |
| `GCONBENCH_GEOWARP_V2_CKPT` | Path to `editgc-matcher.pt` |
| `GCONBENCH_GEOWARP_V2_SHA256` | `weights_sha256` in the manifest, computed over the model tensors |
| `GCONBENCH_SCORER_HEAD` | Path to `editgc-head.pt` |
| `GCONBENCH_SCORER_HEAD_SHA256` | File hash of `editgc-head.pt` in the manifest |

The matcher file hash and tensor hash serve different purposes. A training checkpoint
can carry the same model tensors as the inference file but differ in its other fields.
For a training checkpoint, configure the four variables and run
`uv run --locked --extra dev python scripts/scorer_preflight.py`.

## RoMa v2 worker

The worker needs CUDA. The commands below use a POSIX shell and the evaluation versions
in [SETUP_LOG.md](../SETUP_LOG.md). On Windows use the interpreter in `Scripts/python.exe`
instead of `bin/python`. Set `GCONBENCH_V2_PYTHON` if the location differs.

```sh
uv venv --python 3.11 external/venvs/romav2
worker=external/venvs/romav2/bin/python
uv pip install --python "$worker" torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python "$worker" einops==0.8.2 numpy==2.4.6 pillow==12.3.0 rich==15.0.0 scipy==1.17.1 tqdm==4.70.0
uv pip install --python "$worker" --no-deps romav2==2.0.1
```

The worker checks the Torch Hub cache before constructing RoMa v2. Unless `TORCH_HOME`
is set, this cache lives under `external/cache/`. Prepare both of these inputs under
that directory after reviewing the upstream terms.

1. Place the [RoMa v2.0.1 release](https://github.com/Parskatt/RoMaV2/releases/tag/v2.0.1)
   checkpoint at `hub/checkpoints/romav2.0.1.pt`. Its SHA-256 must match `base_sha256`
   in the manifest.
2. Place the source tree of [DINOv3 at revision adc2544](https://github.com/facebookresearch/dinov3/tree/adc254450203739c8149213a7a69d8d905b4fcfa)
   in `hub/facebookresearch_dinov3_adc254450203739c8149213a7a69d8d905b4fcfa/`.
   The directory must directly contain `hubconf.py`.

## Inference

Use two 8-bit RGB images showing the same field of view on the same filesystem.
The example compares the entire frames. For edits with a known service crop use
[aligned manifest rows](editor_alignment.md).

```sh
uv run --locked --extra dev python examples/score_pair.py original.png edited.png
```

The command returns median displacement and whole-picture movement in reference pixels,
local area in percent and the fraction of confident matches on the native grid.
An undefined measurement is `null`. A missing checkpoint or an unsupported device
stops inference. The [metrics guide](metrics.md) describes the two grids.
