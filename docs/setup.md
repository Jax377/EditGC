# Installation

The tests use Python 3.11. Clone the repository and keep the checkout available.
The model workers run from `scripts/` and the examples read files from `configs/`.

```sh
git clone https://github.com/Jax377/EditGC.git
cd EditGC
uv sync --locked --extra dev
uv run --locked --extra dev pytest -q
```

The default suite uses synthetic fixtures. It excludes GPU, heavy, integration and
live provider tests. Some additional tests skip when an optional library or a local
dataset is absent. The lock selects CUDA builds of PyTorch on Windows and Linux.
The download can be large even for the CPU tests. For a check without dependencies,
run `python examples/verify_lighting.py`.

```sh
uv run --locked --extra dev ruff check .
uv run --locked --extra dev ruff format --check .
uv run --locked --extra dev gconbench-eval --list
```

## Local paths

| Variable | Default from the repository root | Contents |
| --- | --- | --- |
| `GCONBENCH_DATA_ROOT` | `data/` | Source datasets and files referenced by manifests |
| `GCONBENCH_RUNS_ROOT` | `runs/` | Manifests, scores, training outputs and caches |
| `GCONBENCH_WEIGHTS_ROOT` | `weights/` | Auxiliary checkpoints and files for `score_pair.py` |
| `GCONBENCH_EXTERNAL_ROOT` | `external/` | Local clones of additional metric implementations |
| `GCONBENCH_V2_PYTHON` | Interpreter under `external/venvs/romav2/` | Separate [RoMa v2 worker](weights.md) |
| `GCONBENCH_DEVICE` | Automatic | Explicit device selection, subject to each metric's support |

## Optional dependencies

The `gen` extra adds the local editor libraries. The `cloud` extra adds clients for
OpenAI and Google. The `geom` and `scannetpp` extras add geometry libraries and
Open3D, respectively. Include the same extras in subsequent `uv run` commands.
Use separate environments for optional backbones with conflicting versions.
An exact sync removes manually installed packages outside the selected dependency set.

For cloud runs, configure `OPENAI_API_KEY` for OpenAI or Application Default Credentials
and `GCONBENCH_VERTEX_PROJECT` for Vertex AI in your local environment. A live run can
transfer images to an external provider and incur charges. The [offline example](generation.md)
needs no account.

The [environment record](../SETUP_LOG.md) lists the versions used for the thesis.
The [training guide](../scripts/README.md) covers the matcher and scorer.
