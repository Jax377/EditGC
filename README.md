# EditGC

**Benchmarking Geometric Consistency in Conditional Image Generation**

Jacob Piazolo · Master's thesis at the Karlsruhe Institute of Technology (KIT) in cooperation with the Autonomous Vision Group, University of Tübingen

[Read the thesis (PDF)](https://github.com/Jax377/EditGC/releases/download/v0.1.0/Piazolo_Masterarbeit.pdf) · [Citation and figure credits](thesis/README.md) · [Download weights](https://github.com/Jax377/EditGC/releases/tag/v0.1.0)

When an image editor changes the lighting in a room, the furniture should stay in place.
EditGC compares the original image with the edit. A fine-tuned RoMa v2 matcher estimates
where each input pixel appears in the edit. The median displacement can miss a change to
a single object, so a second network marks regions with local changes in geometry.

## Try it on a CPU

From a clone of this repository, run the following command with Python 3.11 or later.
It uses only the standard library and the [saved scores](runs/lighting-and-displacement.zip).

```sh
python examples/verify_lighting.py
```

This recomputes the comparison between lighting changes and known movements on
Multi-Illumination and HoliCity. It checks the ordering of the displacements, ties
and AUROCs, both across images and within each source.

To see how a local change differs from a shift of the entire frame, use [uv](https://docs.astral.sh/uv/)
to install the locked environment and run the [readout example](examples/readout.py).

```sh
uv sync --locked --extra dev
uv run --locked --extra dev python examples/readout.py
```

| Synthetic motion | Median displacement | Local area | Whole-picture move |
| --- | ---: | ---: | ---: |
| Move a central square | 0.00 ref-px | 6.25% | 0.00 ref-px |
| Shift the entire frame | 2.00 ref-px | 0.00% | 2.00 ref-px |

The example supplies the displacement fields and local predictions directly.
A reference pixel (ref-px) is one pixel after scaling each axis to 512 pixels.

## Score an image pair

Download the [EditGC weights](https://github.com/Jax377/EditGC/releases/tag/v0.1.0)
for non-commercial research. The release includes the local scorer head and the
updates learned by the matcher. To reconstruct the matcher on the CPU, supply the
official RoMa v2.0.1 checkpoint and follow the [weight guide](docs/weights.md).
[Image inference](examples/score_pair.py) requires CUDA and a separate RoMa v2
environment. The two examples above work without any weights.

## Results and code

| Task | Start here |
| --- | --- |
| Inspect the editor comparison | [CSV with confidence intervals](thesis/editors.csv) · [Column definitions](docs/reproduction.md) |
| Check the reported results | [Thesis tables](thesis/tables) · [Reproduction guide](docs/reproduction.md) |
| Inspect the method | [Median displacement](src/gconbench/metrics/geowarp_v2.py) · [Local scorer](src/gconbench/metrics/geometry_scorer.py) · [Readout](src/gconbench/scorer/readout.py) |
| Train the matcher and scorer | [Training scripts](scripts/README.md) · [Recipes and splits](configs/README.md) |
| Evaluate other metrics | [Metrics](docs/metrics.md) · [Implementation checks](docs/metric_fidelity.md) · [Synthetic tests](docs/metric_audit.md) |
| Prepare image pairs | [Manifest format](docs/schema.md) · [Generation](docs/generation.md) · [Frame alignment](docs/editor_alignment.md) |

The Python package is called `gconbench`. For the test suite, optional dependencies
and environment variables, see [Setup](docs/setup.md) and the [software versions](SETUP_LOG.md).

## Citation and licenses

Use [CITATION.cff](CITATION.cff) to cite this code. The original software is available
under the [MIT license](LICENSE). The [data and model notes](DATA_LICENSES.md) cover
third-party components, including RoMa and Meta's DINOv3. See also the
[editor terms](docs/editor-terms.md), [Vertex AI experiment record](docs/vertex-benchmark.md)
and [comparison model terms](docs/metric-terms.md). The thesis and its illustrations
are separate from the software license. The code archive excludes the source image
collections, individual study responses and hand-audit labels.

## Use of generative AI

I used Claude Code and Codex to write the experiment and evaluation code and to prepare
tables and figures. Claude also helped screen edits for unusable outputs. I made the final
decisions on exclusions. The thesis describes these uses in *Tools Used*.
This repository contains a release snapshot of the research code. The development
history and working notes remain private.
