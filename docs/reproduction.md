# Reproducing the comparisons

The release contains code, configurations and the tabular results. The
[table files](../thesis/tables) preserve the body of each selected LaTeX table
at the precision printed by the original generators. They are fragments for
use with the thesis, not standalone documents. The [thesis PDF and figure credits](../thesis/README.md)
are available separately. The development archive and source image collections
are excluded.

## Checks that work from a clone

Run the following commands at the repository root. They require only Python 3.11.

```sh
python examples/verify_lighting.py
python thesis/tools/export_editors.py
```

The first command verifies the hash of the [lighting archive](../runs/lighting-and-displacement.zip).
It checks the pair counts, unrounded extremes, reversals, ties, margins and AUROCs
in the two photographic experiments. For each tested step it compares moved images
with stationary controls, both across all sources and within each source. It checks
the [printed one-pixel comparison](../thesis/tables/appendix_lighting.tex) for all
three datasets. Only the aggregate one-pixel result is included for Hypersim.
The checks use saved measurements. They do not rerun inference or estimate the
confidence intervals again.

In `scores_real.csv` and `scores_street.csv`, `D` is displacement in reference pixels
and `step` is the prescribed movement in input pixels. The two `steps_*.csv` files
contain the comparisons. The release replaces source and cluster identifiers with
integer indices within each dataset. Group membership and the measured values are
unchanged. This is a reduced export of the original research archive.

The second command prints [editors.csv](../thesis/editors.csv) from the detailed
tables for [Hypersim](../thesis/tables/results_editors_hypersim.tex),
[HoliCity](../thesis/tables/results_editors_holicity.tex) and
[Multi-Illumination](../thesis/tables/results_editors_multilum.tex).
Each row describes one editor, dataset and prompt group. The separate relighting
control remains in the Multi-Illumination table. The test suite checks the CSV
against the three tables without recomputing the scores.

| Column | Definition |
| --- | --- |
| `changed_pct` | Percentage with D at or above the calibrated threshold (reported as 0.2110 ref-px) or no confident match |
| `local_pct` | Percentage of all edits with D below the threshold, at least 0.5% local area and a defined whole-picture move of at most 1 ref-px |
| `median_displacement_refpx` | Median over all edits in the group. Undefined displacements rank above every finite value |
| `_low`, `_high` | Reported interval endpoints. HoliCity uses panoramas as clusters, the other datasets use scenes |
| `undefined_count` | Number of edits without D |
| `median_lpips` | Median LPIPS for that group |

The comparison includes unusable edits. The calculation uses the unrounded
threshold set on Multi-Illumination relights. Its false alarm rate depends on
the scenes. The [Local column](../scripts/scorer_local_column.py) reports a share
of edits, whereas the scorer's raw area is a share of pixels in a single image.
An edit with D below the threshold but no reliable whole-picture estimate stays
in the denominator and counts in neither column.

## Reproducing the experiment

1. Obtain the [source datasets](../DATA_LICENSES.md) and follow the
   [preparation and training steps](../scripts/README.md). The [split files](../configs/README.md)
   fix the scene assignments and exclusions.
2. Train with `configs/recipes/v2_round1_current.json`, overriding `steps` to 9,000.
   The three runs use seeds 3, 4 and 5. The matcher used in EditGC is the seed 3
   moving average. The scorer uses seed 0. See the [weight record](weights.md).
3. Generate or supply the [image pairs](generation.md). The [Vertex AI experiment
   record](vertex-benchmark.md) specifies the source files, exact model identifiers
   and prompts associated with the retained edits. Keep the prompts, input
   population and [frame alignment](editor_alignment.md) with the scores.
   A fresh call to a hosted model cannot reconstruct an earlier response exactly.
4. Evaluate the [two readouts](metrics.md) separately from the other metrics.
   The [editor table script](../scripts/geowarp_editor_tables.py) reads saved
   predictions and checks the manifest associated with them.

### Original selection population

Checkpoint selection used the original Multi-Illumination manifest and exclusions,
sorted by pair ID. Taking every fourth usable edit from the first of 611 gives
153 IDs. The later manifest selects a different population.
The original selection record is under `runs/geowarp_v2/selection/multilum/`
in the research archive. The reference was `v201base640r` and the candidate
steps ran from 3,000 through 9,000. The original probes and the individual edits
are outside this release.

### Checks requiring separate research files

The [paired comparison](../thesis/tools/paired_auroc.py) reads three pinned
machine-generated exports under `runs/holicity_fresh_test/`. It checks their hashes,
then compares the original treatment of missing differences with the comparison
on common finite pairs. With those exports in place, run
`python thesis/tools/paired_auroc.py --data runs/holicity_fresh_test`.
The public tables include [constructed changes](../thesis/tables/results_known_answer.tex)
and [study thresholds](../thesis/tables/results_study_thresholds.tex).
Individual study responses, labels and the original evaluation runs remain private.

### Example selection for Figure 5.2

The [selection script](../scripts/editor_figure_pairs.py) considers HoliCity edits
for the Plastic prompt. After removing undefined displacements and below-threshold
cases with a whole-picture move above 1 ref-px, the first panel uses the median
among below-threshold edits with less than 0.5% local area. The next two panels
use the median and 90th percentile among edits at or above the threshold.
For the local example, two candidates were equally close to the median area.
The second was chosen because no clear local change was visible in the first.
