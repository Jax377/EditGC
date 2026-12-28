# Reading EditGC scores

The benchmark registers the matcher and scorer separately. For a single pair,
[score_pair.py](../examples/score_pair.py) runs both and reports the distances
in reference pixels. A horizontal displacement of one reference pixel corresponds
to one five-hundred-and-twelfth of the image width. The vertical unit is defined
in the same way using the image height.

| Measurement | Source in `gconbench-eval` | Interpretation |
| --- | --- | --- |
| Median displacement, D | `geowarp_consistency`, multiply `value` by 256 | Median length of input-to-output displacements with certainty above 0.5 on the native 640 × 640 grid |
| Confident fraction | `geowarp_consistency`, `certainty_coverage` | Share of the input grid used for D |
| Local area, a | `geometry_scorer`, `value` | Percentage of the frame marked as locally changed by the scorer |
| Whole-picture move, w | `geometry_scorer`, `whole_picture_move_refpx` | Mean displacement of a homography fitted to confident matches |
| Pooled median, D′ | `geometry_scorer`, `scorer_median_refpx` | Median computed after pooling the maps to the 560 × 560 grid used by the scorer |

The [scorer](../src/gconbench/scorer/head.py) uses the forward direction for the released
configuration. Its [readout](../src/gconbench/scorer/readout.py) excludes cells from
the local count when they lack a confident match and the fitted homography maps
them out of frame. A small D alone can miss a moved object.
Conversely, an edit can shift the entire picture with little local change.

No confident input matches makes D undefined. A failed homography fit makes w undefined.
Check `skipped` and `reason` when reading a CSV. Missing or unsupported metrics must
remain distinguishable from a score of zero.

## Other metrics

Run `uv run --locked --extra dev gconbench-eval --list` for registered names.
For example, after preparing a manifest, installing the corresponding backbones
and setting the [checkpoint variables](weights.md), run

```sh
uv run --no-sync gconbench-eval --manifest runs/edits/manifest.jsonl --metrics geowarp_consistency,geometry_scorer --out runs/edits/scores.csv
```

The [environment record](../SETUP_LOG.md) gives the comparison models.
The [implementation checks](metric_fidelity.md) concern agreement with upstream
implementations. The [synthetic tests](metric_audit.md) check the response to known changes.
