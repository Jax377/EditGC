"""Aggregate the editor results in Section 5.4.

What it writes, for one checkpoint (two long csv files, no table and no ranking):

* editor_cells_<tag>.csv: one row per run x subset x editor x prompt class x prompt x
  quantity x statistic. Quantities: D (ref-px), u_out and the confident share of thesis
  section 4.3 from the GeoWarp eval file, and LPIPS between input and output from the panel
  file (the check that the edit happened). Statistic: the median over the pairs of the
  cell, with a 95 % interval from a cluster bootstrap over the scenes of the input images;
  the mean of u_out as a supplementary row. A pair without D counts as larger than every
  value inside the median of D, and is counted beside it. And the share of changed edits
  (section 13): an edit counts as changed if its D is at or above the cut that 5 % of the
  held-out relights reach, or if it has no D.
* editor_pairs_<tag>.csv: for every two editors of one run, subset and prompt class, the
  difference of their medians of D and of u_out and of their shares of changed edits on
  the inputs and prompts both have, with an interval from the same bootstrap (the same
  scenes for both editors in a draw), and the ordering of the two: one editor counts as
  better only if the difference of D and the difference of the share agree in sign, each
  with an interval that excludes zero.

    .venv/Scripts/python.exe scripts/geowarp_editor_tables.py --tag <tag> \
        --weights-sha256 <sha256 of the checkpoint's weights, as in the sidecar> \
        --panel hypersim_test=<panel file> holicity_test=<panel file> \
                multilum_test=<panel file> \
        --panel-record hypersim_test=<the record of the splice of the 329 aligned cells>

Optional per call: the learned
scorer's REPORTED columns a and w, from its own file per run,

        --scorer hypersim_test=hypersim_test/_eval/eval_scorer_<tag>.csv ... \
        --scorer-head-sha256 <sha256 of the head, as in the scorer sidecar>

Each cell of the cells file then gets three more rows (a, w, the scorer's confident share)
and every row of it four more columns (SCORER_COLUMNS, "not given" for a run without a scorer
file). The comparison file gets nothing of the scorer. Without --scorer both files are
exactly those of the code before the scorer columns existed.

It reads runs/<run>/manifest.jsonl and runs/<run>/_eval/eval_geowarp_<tag>.csv of the three
runs with twelve prompts and writes into runs/geowarp/editor_tables/. It also reads the
720 held-out relights (runs/multilum_relight_test, its own _eval/eval_geowarp_<tag>.csv
with a sidecar of the same checkpoint): they give the cut of section 13. A panel file is the
file of a run that holds pyiqa_lpips for every edit, named relative to the runs root. The
script prints paths and row counts only, never a value. The two output files are written
together or not at all, and an existing one is never overwritten.

What it refuses (rule, sections 5, 6 and 9): a run with an unscored pair; an eval file
whose sidecar names another checkpoint, or that has none (unless the caller names the
checkpoint and the metric of a legacy file, which is then marked and can never be final);
a Hypersim manifest that is not the aligned one (unless the caller names the sha256 it
expects); a Hypersim panel file without the record of the splice of its aligned cells, or
with a record that does not describe the file as it stands (other scoring appends to that
file, so its date cannot show that the re-scored cells are in it; a typed hash is accepted
as a fallback, is written into the csv and can never be final);
an eval file whose sidecar does not record the manifest as it stands as the rows it was
scored on (a row changed after the scoring, or rows were appended and not scored through
the rescore script); a manifest newer than a score file (unless --allow-manifest-newer,
which is written into the csv); a manifest whose inputs, scenes, prompts or relights are not those of the rule;
two edits of one editor for one input and prompt; a list of unusable edits with an entry
that is no edit of the manifest.

The following command checks the manifests without reading scores.

    .venv/Scripts/python.exe scripts/geowarp_editor_tables.py --check-manifests

It prints counts (rows, inputs, scenes, aligned rows, older wordings) and opens no score file.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

import geowarp_manifest_record as manifest_record
from gconbench.eval.csv_rows import ERROR_PREFIX
from gconbench.eval.population import answered, file_sha256
from gconbench.scorer.evaluation import matched_cut
from gconbench.scorer.grid import REFPX
from gconbench.utils.paths import runs_root

REPO = Path(__file__).resolve().parents[1]
RULE = "campaign-5 issue 23, Editor tables: aggregation rule (fixed before the read)"

# ---- constants of the rule -----------------------------------------------------------------
# Section 1: a tuning scene of Hypersim starts with one of the DEV volumes of the checkpoint
# probe (scripts/geowarp_probe.py, DEV_VOLUMES; that module imports torch, so the tuple is
# repeated here and a test compares the two).
DEV_VOLUMES = ("ai_001_", "ai_006_", "ai_011_", "ai_016_", "ai_021_")
# Section 6: runs/hypersim_test/manifest.jsonl after the exact alignment of 2026-11-16 18:10:37
# The hash pins the manifest together with the count of aligned rows.
HYPERSIM_ALIGNED_SHA256 = "ddf36b74585cd6be24f862002d3acd8ce95222484c64409c51b00068dc96bc74"
HYPERSIM_BOXED_ROWS = 329
# The seven editors in the order of thesis/tables/materials_methods_editors.tex.
BENCHMARK_EDITORS = (
    "vertex_gemini_nano_banana_pro",
    "openai_gpt_image_2",
    "flux2_klein_4b",
    "flux2_dev_nf4",
    "qwen_image_edit_2509",
    "instructpix2pix_sd15",
    "omnigen2",
)
PROMPT_FILES = (
    "configs/generation/prompts/preserving.yaml",
    "configs/generation/prompts/changing.yaml",
)
CLASS_PREFIX = {"preserving": "pre_", "changing": "chg_"}  # section 2
REFERENCE_PROVIDER = "multilum_relight"  # section 1: the reference group, not an editor
REFERENCE_CLASS = "relight"
UNTRAINED = "untrained-2.0.1"  # the checkpoint label of the published weights in a sidecar
# The seven columns of an eval file (gconbench.eval.runner.EVAL_CSV_COLUMNS; that module
# imports the metric stack, so the tuple is repeated here and a test compares the two).
EVAL_COLUMNS = (
    "pair_id",
    "metric",
    "value",
    "skipped",
    "reason",
    "certainty_coverage",
    "certainty_coverage_ba",
)
LEGACY_FILES = {"eval_geowarp.csv": "r2", "eval_geowarp_r3.csv": "r3"}
# The scorer reports a and w alongside the main columns in
# runs/<run>/_eval/eval_scorer_<tag>.csv, holds the seven columns and two more, exactly.
SCORER_METRIC = "geometry_scorer"
SCORER_EVAL_COLUMNS = (*EVAL_COLUMNS, "whole_picture_move_refpx", "scorer_median_refpx")
SCORER_SIDECAR_KEYS = ("metric", "checkpoint", "weights_sha256", "matcher", "head", "head_sha256",
                       "tag")  # fmt: skip
# Quantities of the cells file read from the scorer file. They enter no comparison, no
# ordering and no ranking with D: the comparison file gets nothing of them.
SCORER_QUANTITIES = ("a", "w", "scorer_confident_share")
# The provenance of the scorer file in the cells file. These columns are appended to the
# header only when the call names a scorer file, so that a call without one writes both files
# exactly as before; a run of such a call without a scorer file carries NOT_GIVEN in them.
SCORER_COLUMNS = ("scorer_file", "scorer_sha256", "scorer_head_sha256", "scorer_matcher")
NOT_GIVEN = "not given"
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
# Aggregation settings.
B = 3000
BOOT_SEED = 0
LEVEL = 0.95
PERCENTILES = (2.5, 97.5)  # the two ends of the 95 % interval, as literals
MIN_PAIRS = 5  # no interval below (geowarp_epe.cluster_paired_delta)
MIN_CLUSTERS = 2
# Section 5, decision 1: inside the median of D a pair without a value counts as larger than
# every value. A constant of the rule, on purpose not an argument.
NO_VALUE_COUNTS_AS_WORST = True
# Section 3, decision 6: the check that the edit happened.
LPIPS_METRIC = "pyiqa_lpips"
# Section 13: an edit counts as changed at or above the cut that this share of the held-out
# relights reaches (matched_cut of the scorer evaluation, imported and not rewritten).
CUT_FA = 0.05
RELIGHT_RUN = "multilum_relight_test"  # the Multi-Illumination test scenes (everett)
RELIGHT_PAIRS = 720
RELIGHT_SCENES = 30
# runs/multilum_relight_test/manifest.jsonl, a fixed population
RELIGHT_MANIFEST_SHA256 = "ab3a8dd18696a83dcd830f1d0dea91a9ebf90eaa16d55ba6c3879b42373bd635"
# Decision 3: HoliCity II gets no editor table and is in no default.
DEFAULT_RUNS = ("hypersim_test", "holicity_test", "multilum_test")

CELL_COLUMNS = (
    "run", "set_label", "subset", "selection", "kind", "editor", "prompt_class", "prompt",
    "quantity", "statistic", "unit", "value", "ci_lo", "ci_hi", "value_other_convention",
    "n_pairs", "n_no_value", "n_inputs", "n_clusters", "n_expected", "complete",
    "n_old_wording", "n_aligned", "n_qc_invalid",
    "b", "seed", "level", "cluster_kind",
    "tag", "checkpoint", "weights_sha256", "matcher", "metric",
    "source_file", "source_sha256", "manifest_sha256", "qc_list_sha256", "panel_record_sha256",
    "cut_refpx", "cut_fa", "cut_n_relights", "cut_n_no_value",
    "cut_relight_share", "cut_file", "cut_sha256", "cut_manifest_sha256",
    "editors_restriction", "overrides", "legacy", "rule",
)  # fmt: skip
PAIR_COLUMNS = (
    "run", "set_label", "subset", "selection", "prompt_class", "quantity", "statistic", "unit",
    "editor_a", "editor_b", "value_a", "value_b", "delta", "ci_lo", "ci_hi", "verdict", "ordering",
    "n_common", "n_only_a", "n_only_b", "n_no_value_a", "n_no_value_b", "n_inputs", "n_clusters",
    "n_old_wording_a", "n_old_wording_b", "n_wording_differs",
    "b", "seed", "level", "cluster_kind",
    "tag", "checkpoint", "weights_sha256", "matcher", "metric",
    "source_file", "source_sha256", "manifest_sha256",
    "cut_refpx", "cut_fa", "cut_n_relights", "cut_n_no_value",
    "cut_relight_share", "cut_file", "cut_sha256", "cut_manifest_sha256",
    "editors_restriction", "overrides", "legacy", "rule",
)  # fmt: skip


class RuleError(ValueError):
    """An input violates the aggregation rule. Nothing is written."""


@dataclass(frozen=True)
class RunSpec:
    """One edit set of section 1 of the rule."""

    run: str
    label: str  # the name of the set in the thesis
    scene_kind: str  # how the scene (bootstrap cluster) follows from input.path
    subsets: tuple[str, ...]
    selection: Mapping[str, str]  # subset -> what the checkpoint selection has read of it
    expected_inputs: Mapping[str, int] | None = None  # subset -> distinct input images
    expected_scenes: Mapping[str, int] | None = None  # subset -> scenes (bootstrap clusters)
    expected_prompts: Mapping[str, int] | None = None  # prompt class -> prompts
    expected_reference: int | None = None  # pairs of the reference group
    manifest_sha256: str | None = None  # a pinned manifest (section 6)
    boxed_rows: int | None = None  # rows with output.resample_box (section 6)
    reference: bool = False  # the run holds the relight reference group
    qc_list: str | None = None  # the list of unusable edits, counted and never excluded
    # the panel file needs the record of the splice of its aligned cells (section 13): the
    # file is appended to by other scoring, so its date cannot show that the re-scored cells
    # were spliced in. A typed hash is a fallback that can never be final.
    panel_sha256_required: bool = False


RUNS: dict[str, RunSpec] = {
    "hypersim_test": RunSpec(
        run="hypersim_test",
        label="Hypersim",
        scene_kind="hypersim_scene",
        subsets=("all", "tuning_scenes", "other_scenes"),
        selection={
            "all": "edits_not_read_73_of_154_inputs_in_tuning_scenes",
            "tuning_scenes": "edits_not_read_inputs_in_tuning_scenes",
            "other_scenes": "edits_not_read_inputs_outside_tuning_scenes",
        },
        expected_inputs={"all": 154, "tuning_scenes": 73, "other_scenes": 81},
        expected_scenes={"all": 30, "tuning_scenes": 15, "other_scenes": 15},
        expected_prompts={"preserving": 6, "changing": 6},
        manifest_sha256=HYPERSIM_ALIGNED_SHA256,
        boxed_rows=HYPERSIM_BOXED_ROWS,
        panel_sha256_required=True,
    ),
    "holicity_test": RunSpec(
        run="holicity_test",
        label="HoliCity",
        scene_kind="holicity_panorama",
        subsets=("all",),
        selection={"all": "edits_not_read_crops_in_round_rule"},
        expected_inputs={"all": 150},
        expected_scenes={"all": 51},
        expected_prompts={"preserving": 6, "changing": 6},
    ),
    "multilum_test": RunSpec(
        run="multilum_test",
        label="Multi-Illumination",
        scene_kind="multilum_scene",
        subsets=("all",),
        selection={"all": "tuning_data"},
        expected_inputs={"all": 8},
        expected_scenes={"all": 8},
        expected_prompts={"preserving": 6, "changing": 6},
        expected_reference=192,
        reference=True,
        qc_list="configs/qc/multilum_test_invalid.json",
    ),
    # Known to the readers (its manifest passes the same guards), but in no default and
    # without a table: decision 3.
    "holicity_fresh_test": RunSpec(
        run="holicity_fresh_test",
        label="HoliCity II",
        scene_kind="holicity_panorama",
        subsets=("all",),
        selection={"all": "edits_not_read_scorer_test_slice"},
        expected_inputs={"all": 200},
        expected_scenes={"all": 200},
        expected_prompts={"preserving": 2, "changing": 2},
    ),
}

# ---- the scene of an input image (section 7) -----------------------------------------------
# The cluster of the bootstrap. It is derived from input.path and not from
# provenance.scene_key, which is missing on the regenerated FLUX.2 rows of multilum_test.
_SCENE_PATTERNS = {
    # hypersim/canonical/<scene>/<camera>/frame.NNNN/input.png
    "hypersim_scene": re.compile(r"^hypersim/canonical/(ai_\d{3}_\d{3})/"),
    # holicity/.../<panorama>_LD_<yaw>_<pitch>_imag.jpg: the crops of one panorama show one
    # place from one position, so the panorama is the cluster, not the crop
    "holicity_panorama": re.compile(r"^holicity/(?:.*/)?([^/]+)_LD_\d+_\d+_imag\.jpg$"),
    # multilum/<split>/<scene>/<image>
    "multilum_scene": re.compile(r"^multilum/[^/]+/([^/]+)/[^/]+$"),
}


def scene_of(scene_kind: str, input_path: str) -> str:
    """The scene of an input image, from its path relative to the data root."""
    pattern = _SCENE_PATTERNS.get(scene_kind)
    if pattern is None:
        raise RuleError(f"unknown scene kind {scene_kind!r}: no rule gives a scene")
    m = pattern.match(str(input_path).replace("\\", "/"))
    if not m:
        raise RuleError(f"input path {input_path!r} gives no scene of kind {scene_kind}")
    return m.group(1)


def class_of_prefix(preset_name: str) -> str:
    """The prompt class that the prefix of a prompt name states ('' if it states none)."""
    for cls, prefix in CLASS_PREFIX.items():
        if preset_name.startswith(prefix):
            return cls
    return ""


def _collapse(text: str) -> str:
    return " ".join(str(text).split())


def current_wordings(repo: Path = REPO) -> dict[str, str]:
    """Prompt name -> its current wording, whitespace collapsed (the prompt configs; the
    same comparison as thesis/tools/tables/materials_methods_editors.py)."""
    import yaml

    out: dict[str, str] = {}
    for rel in PROMPT_FILES:
        for p in yaml.safe_load((repo / rel).read_text(encoding="utf-8"))["presets"]:
            out[p["name"]] = _collapse(p["prompt_text"])
    return out


# ---- the population of a run (sections 1 and 2) --------------------------------------------
POPULATION_COLUMNS = (
    "pair_id",
    "kind",  # "edit" or "reference"
    "editor",
    "prompt_class",
    "prompt",
    "input_path",
    "cluster",
    "tuning",  # the input shows a Hypersim tuning scene
    "aligned",  # input.crop is set
    "boxed",  # output.resample_box is set
    "old_wording",  # the stored prompt text is not the current wording
)


def read_population(
    manifest: str | Path,
    spec: RunSpec,
    *,
    wordings: Mapping[str, str],
    editors: Sequence[str] | None = None,
) -> pd.DataFrame:
    """The pairs of a run that the rule places, one row per pair, sorted by pair id (so
    that nothing downstream depends on the row order of the manifest).

    Rows of kind ``model_edit`` are the population. Where the run has a reference group
    (``spec.reference``), its ``real_real`` relights are kept as kind "reference". Any other
    row is refused: no row is dropped silently. So is a manifest in which one editor has two
    edits of one input and prompt (the rule counts one output per input and prompt).

    ``editors`` restricts the edits to the named editors (while a generation still appends
    rows); the reference group stays. ``frame.attrs`` keeps what is counted over the whole
    manifest, before that restriction: ``inputs`` and ``scenes`` (distinct input images and
    scenes per subset), ``prompts`` (the prompts of each class), ``edit_ids``,
    ``n_reference``, ``boxed_rows``, ``boxed_without_crop``, ``boxed_ids`` (the pairs with
    an aligned output), and ``editors`` (the restriction, or None).
    """
    recs: list[dict] = []
    seen: set[str] = set()
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            pid = str(r["pair_id"])
            if pid in seen:
                raise RuleError(f"{manifest}: pair {pid} appears more than once")
            seen.add(pid)
            prov = r.get("provenance") or {}
            kind = r.get("pair_kind")
            path = str(r["input"]["path"]).replace("\\", "/")
            provider = prov.get("provider_id")
            if kind == "model_edit":
                preset = str(prov.get("preset_name") or "")
                cls = prov.get("preset_category")
                if not provider:
                    raise RuleError(f"{manifest}: pair {pid} names no editor (provider_id)")
                if cls not in CLASS_PREFIX or class_of_prefix(preset) != cls:
                    raise RuleError(
                        f"{manifest}: pair {pid} has prompt class {cls!r} and prompt "
                        f"{preset!r}; the prompt class must be one of {sorted(CLASS_PREFIX)} "
                        "and agree with the prefix of the prompt name"
                    )
                if preset not in wordings:
                    raise RuleError(
                        f"{manifest}: pair {pid} has the prompt {preset}, which has no "
                        f"current wording in {', '.join(PROMPT_FILES)}"
                    )
                rec = {
                    "kind": "edit",
                    "editor": str(provider),
                    "prompt_class": cls,
                    "prompt": preset,
                    "old_wording": _collapse(prov.get("prompt_text") or "") != wordings[preset],
                }
            elif kind == "real_real" and spec.reference and provider == REFERENCE_PROVIDER:
                rec = {
                    "kind": "reference",
                    "editor": REFERENCE_PROVIDER,
                    "prompt_class": REFERENCE_CLASS,
                    "prompt": str(prov.get("preset_name") or REFERENCE_CLASS),
                    "old_wording": False,
                }
            else:
                raise RuleError(
                    f"{manifest}: pair {pid} has kind {kind!r} (provider {provider!r}), which "
                    f"the rule does not place in the run {spec.run}"
                )
            cluster = scene_of(spec.scene_kind, path)
            rec.update(
                pair_id=pid,
                input_path=path,
                cluster=cluster,
                tuning=spec.scene_kind == "hypersim_scene" and cluster.startswith(DEV_VOLUMES),
                aligned=r["input"].get("crop") is not None,
                boxed=(r.get("output") or {}).get("resample_box") is not None,
            )
            recs.append(rec)
    if not recs:
        raise RuleError(f"{manifest}: no pairs")
    frame = pd.DataFrame(recs, columns=list(POPULATION_COLUMNS))
    for col in ("tuning", "aligned", "boxed", "old_wording"):
        frame[col] = frame[col].astype(bool)
    edits = frame[frame["kind"] == "edit"]
    twice = edits[edits.duplicated(["editor", "input_path", "prompt"], keep=False)]
    if len(twice):
        raise RuleError(
            f"{manifest}: more than one edit of one editor for one input and prompt "
            f"({len(twice)} rows; first pairs: {sorted(twice['pair_id'])[:3]})"
        )
    prompts = {
        cls: sorted(set(edits.loc[edits["prompt_class"] == cls, "prompt"])) for cls in CLASS_PREFIX
    }
    inputs = {
        "all": int(edits["input_path"].nunique()),
        "tuning_scenes": int(edits.loc[edits["tuning"], "input_path"].nunique()),
        "other_scenes": int(edits.loc[~edits["tuning"], "input_path"].nunique()),
    }
    scenes = {
        "all": int(edits["cluster"].nunique()),
        "tuning_scenes": int(edits.loc[edits["tuning"], "cluster"].nunique()),
        "other_scenes": int(edits.loc[~edits["tuning"], "cluster"].nunique()),
    }
    edit_ids = frozenset(edits["pair_id"])
    n_reference = int((frame["kind"] == "reference").sum())
    boxed_rows = int(frame["boxed"].sum())
    boxed_without_crop = sorted(frame.loc[frame["boxed"] & ~frame["aligned"], "pair_id"])
    boxed_ids = sorted(frame.loc[frame["boxed"], "pair_id"])
    restriction: tuple[str, ...] | None = None
    if editors is not None:
        restriction = tuple(editors)
        if len(set(restriction)) != len(restriction) or not restriction:
            raise RuleError(f"the editor restriction {list(restriction)} is empty or repeats one")
        unknown = [e for e in restriction if e not in set(edits["editor"])]
        if unknown:
            raise RuleError(f"{manifest}: no edit of the editor(s) {unknown} in the run {spec.run}")
        frame = frame[(frame["kind"] == "reference") | frame["editor"].isin(restriction)]
    frame = frame.sort_values("pair_id", kind="stable").reset_index(drop=True)
    frame.attrs.update(
        inputs=inputs,
        scenes=scenes,
        prompts=prompts,
        edit_ids=edit_ids,
        n_reference=n_reference,
        boxed_rows=boxed_rows,
        boxed_without_crop=boxed_without_crop,
        boxed_ids=boxed_ids,
        editors=restriction,
        n_inputs_run=inputs["all"],
    )
    return frame


def subset_mask(pop: pd.DataFrame, subset: str) -> pd.Series:
    """Rows of a population that belong to a subset of section 1."""
    if subset == "all":
        return pd.Series(True, index=pop.index)
    if subset == "tuning_scenes":
        return pop["tuning"]
    if subset == "other_scenes":
        return ~pop["tuning"]
    raise RuleError(f"unknown subset {subset!r}")


def check_inputs(pop: pd.DataFrame, spec: RunSpec) -> None:
    """Section 1: the input images and scenes per subset, the prompts per class and the
    pairs of the reference group are the recorded ones. Counted over the whole manifest."""
    wrong: list[str] = []

    def compare(what: str, expected: Mapping[str, int] | None, have: Mapping[str, int]) -> None:
        for key, n in (expected or {}).items():
            if have.get(key) != n:
                wrong.append(f"{what} {key}: {have.get(key)} instead of {n}")

    compare("inputs", spec.expected_inputs, pop.attrs["inputs"])
    compare("scenes", spec.expected_scenes, pop.attrs["scenes"])
    compare("prompts", spec.expected_prompts, {c: len(v) for c, v in pop.attrs["prompts"].items()})
    if spec.expected_reference is not None and pop.attrs["n_reference"] != spec.expected_reference:
        wrong.append(
            f"reference pairs: {pop.attrs['n_reference']} instead of {spec.expected_reference}"
        )
    if wrong:
        raise RuleError(
            f"{spec.run}: the manifest is not the set of the rule ({'; '.join(wrong)}). The "
            "rule fixes the sets and the Hypersim split; a changed set needs a changed rule"
        )


def check_alignment(
    manifest: str | Path,
    pop: pd.DataFrame,
    spec: RunSpec,
    *,
    expect_sha256: str | None = None,
    expect_boxed_rows: int | None = None,
) -> str:
    """Section 6: the manifest is the aligned one. Returns its sha256.

    A pinned manifest (Hypersim) must have the recorded hash. "Unless told otherwise" is the
    caller naming the hash it expects (``expect_sha256``), which must then be the file's:
    there is no switch that accepts any manifest. The number of rows with
    ``output.resample_box`` is checked where the run pins it, and such a row needs
    ``input.crop`` in every run.

    The pinned state of the Hypersim manifest (329 aligned rows) is final as of 2026-11-16,
    but the file changes once the edits of another editor are appended. Then the caller
    names the new hash, and, should the number of aligned outputs ever change, that number
    as well (``expect_boxed_rows``, only together with the hash). Both refusals name the
    two options with the values of the file as it is.
    """
    sha = file_sha256(manifest)
    n_boxed = pop.attrs["boxed_rows"]
    if expect_boxed_rows is not None and expect_sha256 is None:
        raise RuleError(
            f"{spec.run}: the number of aligned outputs can be named only together with the "
            "sha256 of the manifest"
        )
    want_boxed = expect_boxed_rows if expect_boxed_rows is not None else spec.boxed_rows
    boxed_differs = want_boxed is not None and n_boxed != want_boxed
    how = (
        "After documenting the manifest change in the evaluation record (edits "
        "appended, aligned rows changed), pass --hypersim-manifest-sha256 "
        f"{sha}" + (f" --hypersim-aligned-rows {n_boxed}" if boxed_differs else "")
    )
    without_crop = pop.attrs["boxed_without_crop"]
    if without_crop:
        raise RuleError(
            f"{manifest}: {len(without_crop)} row(s) carry output.resample_box without "
            f"input.crop (first: {without_crop[:3]}); the exact alignment sets both"
        )
    want = expect_sha256 if expect_sha256 is not None else spec.manifest_sha256
    if want is not None and sha != want:
        raise RuleError(
            f"{manifest}: sha256 {sha} is not the expected {want}. For {spec.run} the rule "
            f"pins the manifest of the alignment. {how}"
        )
    if boxed_differs:
        raise RuleError(
            f"{manifest}: {n_boxed} rows carry output.resample_box, expected are {want_boxed} "
            f"aligned edits for {spec.run}. {how}"
        )
    return sha


def ids_sha256(pair_ids: Sequence[str]) -> str:
    """The digest of a set of pair ids as the record of a splice writes it: sha256 of the
    sorted ids joined by a line feed."""
    return hashlib.sha256("\n".join(sorted(pair_ids)).encode("utf-8")).hexdigest()


def check_panel_record(
    record: str | Path,
    spec: RunSpec,
    *,
    manifest: str | Path,
    panel_csv: str | Path,
    panel_sha256: str,
    aligned_ids: Sequence[str],
) -> str:
    """Section 13: the record of the splice covers the panel file as it stands. Returns the
    sha256 of the record.

    The editor track re-scores the aligned edits and splices them into the panel file; its
    record (runs/vt/vt-editors-3/write_splice_record.py, record_version 1) says what the
    file held afterwards. Required here: the record is for this run and this file, its
    ``sha256_after`` is the file as it stands (any later append changes it), it shows
    ``pyiqa_lpips`` spliced for all its ids, and those ids are exactly the pairs with an
    aligned output in the manifest (count and digest).
    """
    d = json.loads(Path(record).read_text(encoding="utf-8-sig"))
    try:
        rel = Path(panel_csv).resolve().relative_to(Path(manifest).resolve().parent).as_posix()
    except ValueError:
        rel = Path(panel_csv).as_posix()
    n = len(aligned_ids)
    lp = (d.get("metrics") or {}).get(LPIPS_METRIC) or {}
    checks = [
        (d.get("record_version") == 1, f"record_version is {d.get('record_version')!r}, not 1"),
        (d.get("run") == spec.run, f"it is for the run {d.get('run')!r}, not {spec.run}"),
        (
            str(d.get("file", "")).replace("\\", "/") == rel,
            f"it is for the file {d.get('file')!r}, not {rel}",
        ),
        (
            d.get("sha256_after") == panel_sha256,
            f"sha256_after {d.get('sha256_after')} is not the file as it stands ({panel_sha256}): "
            "the file changed after the record was written",
        ),
        (
            d.get("n_ids") == n,
            f"it covers {d.get('n_ids')} ids, the manifest has {n} aligned outputs",
        ),
        (
            lp.get("ids_spliced") == n and lp.get("n_ids") == n,
            f"{LPIPS_METRIC} is spliced for {lp.get('ids_spliced')} of {lp.get('n_ids')} ids, "
            f"needed are all {n}",
        ),
        (
            d.get("ids_sha256") == ids_sha256(aligned_ids),
            "its ids are not the pairs with an aligned output in the manifest (ids_sha256)",
        ),
    ]
    problems = [text for ok, text in checks if not ok]
    if problems:
        raise RuleError(
            f"{record}: the record of the splice does not cover the panel file of {spec.run}: "
            + "; ".join(problems)
        )
    return file_sha256(record)


def check_scored_manifest(eval_csv: str | Path, manifest: str | Path, *, legacy: bool) -> None:
    """Section 6: the eval file was scored on the manifest as it stands.

    The rescore script records in the sidecar which manifest rows a file was scored on, at
    the start and at every resume, and refuses a resume after a row changed (see
    scripts/geowarp_manifest_record.py). Required here: the last entry is the whole current
    manifest. So neither a manifest row that changed after the scoring nor rows that were
    appended and not yet scored through the rescore script get past this point. A legacy
    file has no sidecar and no record; it is marked and can never be final.
    """
    if legacy:
        return
    try:
        manifest_record.require_current(sidecar_path(eval_csv), manifest)
    except manifest_record.ManifestRecordError as exc:
        raise RuleError(str(exc)) from exc


def check_panel_manifest_record(panel_csv: str | Path, manifest: str | Path) -> str | None:
    """Section 13, point 15: the manifest record beside a panel file, if there is one. Returns
    the sha256 of the record, or None when the file has none.

    A panel metric scored again for a whole run after its manifest is final, into a fresh
    file, needs no splice: its record (scripts/geowarp_manifest_record.py, ``--new-for``)
    says which manifest rows the file was scored on. Required: the record is for this file
    and its last entry is the whole manifest as it stands. A record that exists and does not
    hold is a refusal in every run, also where no record is needed.
    """
    rec = manifest_record.record_path_for(panel_csv)
    if not rec.is_file():
        return None
    named = json.loads(rec.read_text(encoding="utf-8-sig")).get("file")
    if named != Path(panel_csv).name:
        raise RuleError(
            f"{rec}: the record is for the file {named!r}, not for {Path(panel_csv).name}"
        )
    try:
        manifest_record.require_current(rec, manifest)
    except manifest_record.ManifestRecordError as exc:
        raise RuleError(str(exc)) from exc
    return file_sha256(rec)


def check_not_stale(manifest: str | Path, eval_csv: str | Path, *, allow: bool = False) -> bool:
    """Section 6: a manifest that was written after the eval file is refused. Returns
    whether the override was used (it goes into a column of the csv). The check does not see
    a file that was resumed after a manifest change."""
    if Path(manifest).stat().st_mtime <= Path(eval_csv).stat().st_mtime:
        return False
    if allow:
        return True
    raise RuleError(
        f"{manifest} is newer than {eval_csv}: the manifest changed after the scoring. Score "
        "the run again into a fresh file, or override this check explicitly"
    )


# ---- which checkpoint wrote an eval file (section 9) ---------------------------------------
@dataclass(frozen=True)
class Checkpoint:
    tag: str
    checkpoint: str
    weights_sha256: str  # '' for the published weights and for a legacy file
    matcher: str
    metric: str  # the metric name of the file's rows
    legacy: bool  # no sidecar: named by the caller; never final


def sidecar_path(eval_csv: str | Path) -> Path:
    return Path(str(eval_csv) + ".ckpt.json")


def resolve_checkpoint(
    eval_csv: str | Path,
    *,
    expect_tag: str | None = None,
    expect_sha256: str | None = None,
    legacy_checkpoint: str | None = None,
    legacy_metric: str | None = None,
) -> Checkpoint:
    """The checkpoint of an eval file, from its sidecar.

    The caller names the tag and the weights sha256 it expects (``UNTRAINED`` for the
    published weights, whose sidecar has an empty hash). A file without a sidecar is
    refused unless the caller names its checkpoint and the metric name of its rows; the
    result is then marked legacy.
    """
    eval_csv = Path(eval_csv)
    side = sidecar_path(eval_csv)
    if side.is_file():
        if legacy_checkpoint or legacy_metric:
            raise RuleError(
                f"{eval_csv} has a sidecar ({side.name}); a legacy checkpoint name contradicts it"
            )
        d = json.loads(side.read_text(encoding="utf-8-sig"))  # PowerShell 5.1 writes a BOM
        missing = [k for k in ("metric", "checkpoint", "weights_sha256", "tag") if k not in d]
        if missing:
            raise RuleError(f"{side}: the sidecar lacks {missing}")
        empty = [k for k in ("metric", "checkpoint", "tag") if not str(d[k] or "").strip()]
        if empty:
            raise RuleError(f"{side}: the sidecar has an empty {empty}")
        if expect_tag is None or expect_sha256 is None:
            raise RuleError(f"{eval_csv}: name the tag and the weights sha256 you expect")
        if d["tag"] != expect_tag:
            raise RuleError(f"{side}: the sidecar names the tag {d['tag']!r}, not {expect_tag!r}")
        if expect_sha256 == UNTRAINED:
            ok = d["checkpoint"] == UNTRAINED and not d["weights_sha256"]
        else:
            ok = d["checkpoint"] != UNTRAINED and d["weights_sha256"] == expect_sha256
        if not ok:
            raise RuleError(
                f"{side}: the sidecar names the checkpoint {d['checkpoint']!r} with weights "
                f"sha256 {d['weights_sha256']!r}; expected weights {expect_sha256!r}"
            )
        return Checkpoint(
            tag=str(d["tag"]),
            checkpoint=str(d["checkpoint"]),
            weights_sha256=str(d["weights_sha256"]),
            matcher=str(d.get("matcher", "")),
            metric=str(d["metric"]),
            legacy=False,
        )
    if not legacy_checkpoint:
        known = LEGACY_FILES.get(eval_csv.name)
        hint = f" ({eval_csv.name} is the {known} file)" if known else ""
        raise RuleError(
            f"{eval_csv} has no sidecar {side.name}: its rows cannot be attributed to a "
            f"checkpoint{hint}. Only a caller that names the checkpoint explicitly may read it"
        )
    if not legacy_metric:
        raise RuleError(f"{eval_csv}: a legacy file needs the metric name of its rows as well")
    return Checkpoint(
        tag=legacy_checkpoint,
        checkpoint=legacy_checkpoint,
        weights_sha256="",
        matcher="",
        metric=legacy_metric,
        legacy=True,
    )


def require_one_checkpoint(checkpoints: Mapping[str, Checkpoint]) -> Checkpoint:
    """Section 9: every run of one csv comes from one checkpoint."""
    distinct = {(c.tag, c.checkpoint, c.weights_sha256, c.matcher, c.metric, c.legacy) for c in checkpoints.values()}  # fmt: skip
    if len(distinct) != 1:
        text = "; ".join(f"{r}: {c.tag} / {c.checkpoint} / {c.weights_sha256}" for r, c in checkpoints.items())  # fmt: skip
        raise RuleError(f"the runs do not come from one checkpoint ({text})")
    return next(iter(checkpoints.values()))


# ---- the numbers per pair (sections 3 and 5) -----------------------------------------------
def _last_value_rows(
    df: pd.DataFrame, population: Sequence[str], what: str
) -> tuple[pd.DataFrame, int]:
    """The LAST row per pair (file order) of the population pairs, in population order, and
    the number of pairs of the file outside the population. Refuses unless that last row is
    a value row for every population pair: no row, an exception row and a skip all mean the
    pair is not scored, which is not the same as a pair without a value."""
    last = df.drop_duplicates("pair_id", keep="last").set_index("pair_id")
    pop = [str(p) for p in population]
    if len(set(pop)) != len(pop):
        raise RuleError("the population holds a pair id more than once")
    outside = int((~last.index.isin(set(pop))).sum())
    have = last.reindex(pop)
    no_row = have["metric"].isna()
    rows = have[~no_row]
    skipped = rows["skipped"].astype(str).str.lower().isin(["true", "1"])
    exceptions = ~answered(rows)
    n_open = int(no_row.sum()) + int(skipped.sum())
    if n_open:
        first = [*have.index[no_row], *rows.index[skipped]][:3]
        raise RuleError(
            f"{what}: {n_open} of {len(pop)} pairs of the population are not scored "
            f"(no row {int(no_row.sum())}, exception rows {int(exceptions.sum())}, skips "
            f"{int((skipped & ~exceptions).sum())}; first: {first}). Finish the scoring first"
        )
    return have, outside


def _numbers(have: pd.DataFrame, column: str, what: str) -> np.ndarray:
    try:
        return pd.to_numeric(have[column], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise RuleError(
            f"{what}: the column {column} holds something that is no number ({exc})"
        ) from exc


def read_scores(eval_csv: str | Path, metric: str, population: Sequence[str]) -> pd.DataFrame:
    """D, u_out and the confident share of every population pair, indexed by pair id in the
    order of ``population``.

    The LAST row per pair counts (file order). Refused: a file without the two share
    columns, a row under another metric name, a population pair that is not scored, and a
    value row that breaks the relations of section 3.

    Columns: ``d_refpx`` (NaN where the pair has no value: no pixel of the input is
    confident), ``has_value``, ``u_out``, ``confident_share``. ``attrs["outside_population"]``
    counts the pairs of the file that are not in the population.
    """
    df = pd.read_csv(eval_csv, dtype={"pair_id": str, "metric": str, "reason": str})
    lacking = [c for c in EVAL_COLUMNS if c not in df.columns]
    if lacking:
        raise RuleError(
            f"{eval_csv}: the columns {lacking} are missing; without both shares "
            "(certainty_coverage, certainty_coverage_ba) the file cannot give u_out"
        )
    others = sorted(set(df["metric"].astype(str)) - {metric})
    if others:
        raise RuleError(
            f"{eval_csv}: rows under the metric name(s) {others}; the file's checkpoint "
            f"writes {metric!r} only"
        )
    have, outside = _last_value_rows(df, population, str(eval_csv))
    pop = list(have.index)
    v = _numbers(have, "value", str(eval_csv))
    cov = _numbers(have, "certainty_coverage", str(eval_csv))
    cov_ba = _numbers(have, "certainty_coverage_ba", str(eval_csv))
    with np.errstate(invalid="ignore"):
        shares_ok = (cov >= 0) & (cov <= 1) & (cov_ba >= 0) & (cov_ba <= 1)  # False for NaN
        has_value = np.isfinite(v)
        value_ok = np.where(np.isnan(v), cov == 0, has_value & (v >= 0) & (cov > 0))
    bad = ~(shares_ok & value_ok)
    if bad.any():
        ids = [p for p, b in zip(pop, bad, strict=True) if b]
        raise RuleError(
            f"{eval_csv}: {len(ids)} value row(s) break the relations of the readout (a "
            "share outside [0, 1] or missing, a negative or infinite value, a value without "
            f"a confident pixel or the reverse); first: {ids[:3]}"
        )
    out = pd.DataFrame(
        {
            "d_refpx": v * REFPX,
            "has_value": has_value,
            "u_out": 1.0 - cov_ba,
            "confident_share": cov,
        },
        index=pd.Index(pop, name="pair_id"),
    )
    out.attrs["outside_population"] = outside
    return out


def read_metric_values(panel_csv: str | Path, metric: str, population: Sequence[str]) -> pd.Series:
    """One metric of a panel file (section 3: LPIPS, the check that the edit happened) for
    every population pair, indexed by pair id in the order of ``population``.

    A panel file holds many metrics; only the rows of ``metric`` are read. The LAST row per
    pair counts. Refused: a file without a row of the metric, a population pair that is not
    scored, and a value that is not a finite number of at least 0.
    """
    df = pd.read_csv(panel_csv, dtype={"pair_id": str, "metric": str, "reason": str})
    lacking = [c for c in ("pair_id", "metric", "value", "skipped") if c not in df.columns]
    if lacking:
        raise RuleError(f"{panel_csv}: the columns {lacking} are missing")
    rows = df[df["metric"] == metric]
    if rows.empty:
        raise RuleError(f"{panel_csv}: no row of the metric {metric}")
    have, outside = _last_value_rows(rows, population, f"{panel_csv} ({metric})")
    v = _numbers(have, "value", str(panel_csv))
    with np.errstate(invalid="ignore"):
        bad = ~(np.isfinite(v) & (v >= 0))
    if bad.any():
        ids = [p for p, b in zip(have.index, bad, strict=True) if b]
        raise RuleError(
            f"{panel_csv}: {len(ids)} value row(s) of {metric} are not a finite number of at "
            f"least 0; first: {ids[:3]}"
        )
    out = pd.Series(v, index=pd.Index(list(have.index), name="pair_id"), name=metric)
    out.attrs["outside_population"] = outside
    return out


def read_qc_list(path: str | Path, run: str) -> set[str]:
    """The pair ids on a list of unusable edits (section 6: counted, never excluded)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("run_id") != run:
        raise RuleError(f"{path}: the list is for the run {d.get('run_id')!r}, not for {run}")
    return {str(k) for k in d["cells"]}


# ---- the learned scorer's file (comments of 2026-11-20 and 2026-11-20 14:00) ---------------
@dataclass(frozen=True)
class Scorer:
    """The learned scorer's file of one run and what its sidecar names."""

    file: Path
    checkpoint: str  # as the scorer sidecar spells it; never compared with the GeoWarp sidecar's
    weights_sha256: str
    matcher: str
    head: str
    head_sha256: str
    tag: str


def resolve_scorer(
    scorer_csv: str | Path,
    *,
    expect_tag: str,
    expect_weights_sha256: str,
    expect_head_sha256: str,
    matcher: str = "",
) -> Scorer:
    """The head and the matcher of a scorer file, from its sidecar.

    Required: the sidecar exists and holds every field, none of them empty; its metric is
    geometry_scorer; its tag is the tag of the call; its weights sha256 is the one the caller
    names for the GeoWarp files; its head sha256 is the one the caller names; and where the
    GeoWarp sidecar names a matcher (``matcher``), its matcher is that one. The two checkpoint
    strings are never compared: the scorer sidecar spells the checkpoint relative to the runs
    root, the GeoWarp sidecar of the same checkpoint absolute. The identity is the weights.
    """
    scorer_csv = Path(scorer_csv)
    if not SHA256_HEX.fullmatch(str(expect_head_sha256 or "")):
        raise RuleError(
            f"the head sha256 of the call is {expect_head_sha256!r}; it must be 64 lowercase "
            "hex characters"
        )
    if expect_weights_sha256 == UNTRAINED:
        raise RuleError(
            "the learned scorer on the published weights: no rule covers it. Its columns are "
            "written for the fine-tuned checkpoint of the GeoWarp files only"
        )
    side = sidecar_path(scorer_csv)
    if not side.is_file():
        raise RuleError(
            f"{scorer_csv} has no sidecar {side.name}: its rows cannot be attributed to a head "
            "and a checkpoint"
        )
    d = json.loads(side.read_text(encoding="utf-8-sig"))  # PowerShell 5.1 writes a BOM
    missing = [k for k in SCORER_SIDECAR_KEYS if k not in d]
    if missing:
        raise RuleError(f"{side}: the sidecar lacks {missing}")
    empty = [k for k in SCORER_SIDECAR_KEYS if not str(d[k] or "").strip()]
    if empty:
        raise RuleError(f"{side}: the sidecar has an empty {empty}")
    checks = [
        (d["metric"] == SCORER_METRIC, f"it names the metric {d['metric']!r}, not {SCORER_METRIC}"),
        (d["tag"] == expect_tag, f"it names the tag {d['tag']!r}, not {expect_tag!r}"),
        (
            d["weights_sha256"] == expect_weights_sha256,
            f"it names the weights sha256 {d['weights_sha256']!r}, expected "
            f"{expect_weights_sha256!r}",
        ),
        (
            d["head_sha256"] == expect_head_sha256,
            f"it names the head sha256 {d['head_sha256']!r}, expected {expect_head_sha256!r}",
        ),
        (
            not matcher or d["matcher"] == matcher,
            f"it names the matcher {d['matcher']!r}, the GeoWarp files {matcher!r}",
        ),
    ]
    problems = [text for ok, text in checks if not ok]
    if problems:
        raise RuleError(f"{side}: the scorer file is not of this call: " + "; ".join(problems))
    return Scorer(
        file=scorer_csv,
        checkpoint=str(d["checkpoint"]),
        weights_sha256=str(d["weights_sha256"]),
        matcher=str(d["matcher"]),
        head=str(d["head"]),
        head_sha256=str(d["head_sha256"]),
        tag=str(d["tag"]),
    )


def require_one_scorer(scorers: Mapping[str, Scorer]) -> None:
    """Every run of one csv reads one head on one matcher. A head path is compared with its
    separators made the same; the checkpoint strings are not compared (see resolve_scorer)."""
    distinct = {
        (s.head.replace("\\", "/"), s.head_sha256, s.weights_sha256, s.matcher, s.tag)
        for s in scorers.values()
    }
    if len(distinct) > 1:
        text = "; ".join(
            f"{r}: head {s.head} ({s.head_sha256}), weights {s.weights_sha256}, matcher "
            f"{s.matcher}, tag {s.tag}"
            for r, s in scorers.items()
        )
        raise RuleError(f"the scorer files do not come from one head on one matcher ({text})")


def read_scorer_values(scorer_csv: str | Path, population: Sequence[str]) -> pd.DataFrame:
    """a, w and the scorer's confident share of every population pair, indexed by pair id in
    the order of ``population``.

    The LAST row per pair counts (file order). Refused: a file whose header is not the one
    of a scorer file, a row under another metric name, a population pair whose last row is
    not a value row (no row, a skip, an error reason), and a value row that breaks the
    definitions of the comment of 2026-11-20 14:00: a not finite in [0, 100], a confident
    share outside [0, 1], a w that is neither NaN nor a finite number of at least 0, a w
    without a confident cell, and a certainty_coverage_ba that is not NaN.

    Columns: ``a_pct`` (percent of the frame), ``scorer_confident_share``, ``w_refpx`` (NaN
    where the pair has no w), ``has_w``. ``attrs["outside_population"]`` counts the pairs of
    the file that are not in the population.
    """
    df = pd.read_csv(scorer_csv, dtype={"pair_id": str, "metric": str, "reason": str})
    if tuple(df.columns) != SCORER_EVAL_COLUMNS:
        raise RuleError(
            f"{scorer_csv}: the header is {list(df.columns)}, not the header of a scorer file "
            f"{list(SCORER_EVAL_COLUMNS)}"
        )
    others = sorted(set(df["metric"].astype(str)) - {SCORER_METRIC})
    if others:
        raise RuleError(
            f"{scorer_csv}: rows under the metric name(s) {others}; a scorer file holds "
            f"{SCORER_METRIC!r} only"
        )
    have, outside = _last_value_rows(df, population, str(scorer_csv))
    # an error reason is no value, also on a row that is not marked skipped: the scorer
    # writes an infrastructure failure as an error row, never as a value
    errors = have["reason"].fillna("").astype(str).str.startswith(ERROR_PREFIX)
    if errors.any():
        raise RuleError(
            f"{scorer_csv}: {int(errors.sum())} of {len(have)} pairs of the population are not "
            f"scored (an error reason on their last row; first: {list(have.index[errors][:3])}). "
            "Finish the scoring first"
        )
    pop = list(have.index)
    a = _numbers(have, "value", str(scorer_csv))
    cov = _numbers(have, "certainty_coverage", str(scorer_csv))
    cov_ba = _numbers(have, "certainty_coverage_ba", str(scorer_csv))
    w = _numbers(have, "whole_picture_move_refpx", str(scorer_csv))
    with np.errstate(invalid="ignore"):
        has_w = np.isfinite(w)
        ok = (
            np.isfinite(a) & (a >= 0) & (a <= 100)
            & (cov >= 0) & (cov <= 1)
            & (np.isnan(w) | (has_w & (w >= 0) & (cov > 0)))
            & np.isnan(cov_ba)
        )  # fmt: skip
    if not ok.all():
        ids = [p for p, good in zip(pop, ok, strict=True) if not good]
        raise RuleError(
            f"{scorer_csv}: {len(ids)} value row(s) break the definitions of the scorer file (a "
            "outside [0, 100] or not finite, a confident share outside [0, 1] or missing, a w "
            "that is negative or infinite or has no confident cell, a certainty_coverage_ba "
            f"that is not NaN); first: {ids[:3]}"
        )
    out = pd.DataFrame(
        {
            "a_pct": a,
            "scorer_confident_share": cov,
            "w_refpx": np.where(has_w, w, np.nan),
            "has_w": has_w,
        },
        index=pd.Index(pop, name="pair_id"),
    )
    out.attrs["outside_population"] = outside
    return out


# ---- the cut of the held-out relights (section 13) -----------------------------------------
@dataclass(frozen=True)
class Cut:
    """The cut at or above which an edit counts as changed, and where it comes from."""

    refpx: float
    fa: float  # the share of the held-out relights that may lie at or above the cut
    n_relights: int  # relights with a D
    n_no_value: int  # relights without a D: at or above every cut, they use up budget
    # the share of ALL held-out relights that count as changed under the rule for edits (at
    # or above the cut, or no D): the false-alarm level of that rule. It never exceeds the
    # budget, because matched_cut counts a relight without D as a false alarm at every cut
    # (one rule for a pair without a value).
    relight_share: float
    file: str
    sha256: str
    manifest_sha256: str


def relight_cut(
    manifest: str | Path,
    eval_csv: str | Path,
    metric: str,
    *,
    expected_pairs: int | None = None,
    expected_scenes: int | None = None,
    allow_manifest_newer: bool = False,
    root: Path | None = None,
    log: list[str] | None = None,
    legacy: bool = False,
    pinned_sha256: str | None = None,
    expect_sha256: str | None = None,
) -> tuple[Cut, list[str]]:
    """The cut of section 13 and the overrides that were used to read it.

    ``matched_cut(D of the held-out relights, CUT_FA)``: the smallest D among the relights
    for which at most 5 % of them lie at or above it, in ref-px. The relights are scored
    through the same metric and checkpoint as the edits and read under the same guards:
    every pair of the manifest is a ``real_real`` pair and is scored, the pairs and scenes
    are the recorded ones (720 in 30, unless the caller says otherwise), and the manifest is
    not newer than the eval file. A relight without D counts as at or above every cut (a
    pair without a value is larger than every value, section 5), so it uses up budget and
    is counted beside the cut. If the relights without D alone exceed the budget, no cut
    keeps it: refused.
    """
    ids, manifest_sha, overrides = read_relight_population(
        manifest,
        expected_pairs=expected_pairs,
        expected_scenes=expected_scenes,
        pinned_sha256=pinned_sha256,
        expect_sha256=expect_sha256,
    )
    if check_not_stale(manifest, eval_csv, allow=allow_manifest_newer):
        overrides.append(f"manifest_newer_than:{_posix(eval_csv, root)}")
    check_scored_manifest(eval_csv, manifest, legacy=legacy)
    scores = read_scores(eval_csv, metric, ids)
    d = scores["d_refpx"].to_numpy(dtype=float)  # NaN where a relight has no D
    n_used = int(scores["has_value"].sum())
    if n_used == 0:
        raise RuleError(f"{eval_csv}: no relight has a value, so there is no cut")
    refpx = float(matched_cut(d, CUT_FA))
    if math.isnan(refpx):
        raise RuleError(
            f"{eval_csv}: {len(ids) - n_used} of {len(ids)} relights have no value, more than "
            f"the budget of {CUT_FA:.0%} allows, so there is no cut"
        )
    with np.errstate(invalid="ignore"):
        changed = (~scores["has_value"].to_numpy(dtype=bool)) | (d >= refpx)
    if log is not None and scores.attrs["outside_population"]:
        log.append(
            f"{_posix(eval_csv, root)}: {scores.attrs['outside_population']} pairs are not in "
            "the population (ignored)"
        )
    cut = Cut(
        refpx=refpx,
        fa=CUT_FA,
        n_relights=n_used,
        n_no_value=len(ids) - n_used,
        relight_share=float(changed.mean()),
        file=_posix(eval_csv, root),
        sha256=file_sha256(eval_csv),
        manifest_sha256=manifest_sha,
    )
    return cut, overrides


def read_relight_population(
    manifest: str | Path,
    *,
    expected_pairs: int | None = None,
    expected_scenes: int | None = None,
    pinned_sha256: str | None = None,
    expect_sha256: str | None = None,
) -> tuple[list[str], str, list[str]]:
    """(pair ids, sha256 of the manifest, overrides) of the held-out relights. Refused:
    another row than a real_real pair, other counts than the recorded ones, and a manifest
    that is not the pinned one (``pinned_sha256``) unless the caller names the hash it
    expects (``expect_sha256``), which is then written into the csv as an override."""
    manifest_sha = file_sha256(manifest)
    want = expect_sha256 if expect_sha256 is not None else pinned_sha256
    if want is not None and manifest_sha != want:
        raise RuleError(
            f"{manifest}: sha256 {manifest_sha} is not the expected {want}. The held-out relights "
            "are a fixed population. If the manifest changed for a "
            "reason documented in the evaluation record, pass --relight-manifest-sha256 "
            f"{manifest_sha}"
        )
    expected_pairs = RELIGHT_PAIRS if expected_pairs is None else expected_pairs
    expected_scenes = RELIGHT_SCENES if expected_scenes is None else expected_scenes
    ids: list[str] = []
    scenes: set[str] = set()
    scene_of_pair: dict[str, str] = {}
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("pair_kind") != "real_real":
                raise RuleError(
                    f"{manifest}: pair {r['pair_id']} has kind {r.get('pair_kind')!r}; the "
                    "held-out relights are real_real pairs only"
                )
            ids.append(str(r["pair_id"]))
            scene = scene_of("multilum_scene", str(r["input"]["path"]))
            scenes.add(scene)
            scene_of_pair[str(r["pair_id"])] = scene
    if len(set(ids)) != len(ids):
        raise RuleError(f"{manifest}: a pair appears more than once")
    if (len(ids), len(scenes)) != (expected_pairs, expected_scenes):
        raise RuleError(
            f"{manifest}: {len(ids)} pairs in {len(scenes)} scenes; the held-out relights of "
            f"the rule are {expected_pairs} pairs in {expected_scenes} scenes"
        )
    per_scene = Counter(scene_of_pair.values())
    if expected_pairs % expected_scenes == 0 and set(per_scene.values()) != {
        expected_pairs // expected_scenes
    }:
        raise RuleError(
            f"{manifest}: the scenes do not hold {expected_pairs // expected_scenes} pairs each "
            f"(between {min(per_scene.values())} and {max(per_scene.values())})"
        )
    overrides = []
    if expect_sha256 is not None and expect_sha256 != pinned_sha256:
        overrides.append(f"relight_manifest_sha256_named:{RELIGHT_RUN}")
    return ids, manifest_sha, overrides


# ---- the statistic and its interval (sections 4, 5 and 7) ----------------------------------
def editor_order(editors: Sequence[str]) -> list[str]:
    """The fixed order of Table 3.2 for the seven editors, then any other editor by name.
    No table or file of this rule sorts editors by a value."""
    have = set(editors)
    first = [e for e in BENCHMARK_EDITORS if e in have]
    return first + sorted(have - set(first))


def _median(a: np.ndarray) -> float:
    return float(np.median(a)) if a.size else math.nan


def _mean(a: np.ndarray) -> float:
    return float(np.mean(a)) if a.size else math.nan


def _median_valued(a: np.ndarray) -> float:
    """The median over the pairs with a value only (an array of D holds +inf for a pair
    without one)."""
    return _median(a[np.isfinite(a)])


# Section 5: the convention of the rule, and the other one as the diagnostic column.
_D_STATISTIC, _D_OTHER = (
    (_median, _median_valued) if NO_VALUE_COUNTS_AS_WORST else (_median_valued, _median)
)


def cluster_groups(clusters: Sequence[str]) -> list[np.ndarray]:
    """The row positions of every cluster, clusters in sorted id order (so that a draw does
    not depend on the order in which the clusters first appear)."""
    cl = np.asarray(clusters, dtype=str)
    return [np.flatnonzero(cl == c) for c in np.unique(cl)]


def bootstrap_indices(groups: Sequence[np.ndarray], b: int, seed: int) -> Iterator[np.ndarray]:
    """``b`` cluster draws from a fresh ``default_rng(seed)``: as many clusters as there are,
    with replacement, each bringing ALL its rows. A cluster is never split."""
    rng = np.random.default_rng(seed)
    k = len(groups)
    for _ in range(b):
        yield np.concatenate([groups[j] for j in rng.integers(0, k, size=k)])


def percentile_ext(draws: np.ndarray, q: float) -> float:
    """``numpy.percentile`` (linear between two neighbouring draws) for draws that may be
    +inf or -inf ("beyond every value", section 5). Between a value and "beyond every
    value" the result is beyond every value; exactly on a draw it is that draw; between
    -inf and +inf it is undefined (NaN)."""
    x = np.sort(np.asarray(draws, dtype=float))
    pos = q / 100.0 * (len(x) - 1)
    i = math.floor(pos)
    frac = pos - i
    lo = float(x[i])
    if frac == 0 or i + 1 >= len(x):
        return lo
    hi = float(x[i + 1])
    if math.isfinite(lo) and math.isfinite(hi):
        return lo + frac * (hi - lo)
    if lo == hi:
        return lo
    if math.isinf(lo) and math.isinf(hi):
        return math.nan
    return lo if math.isinf(lo) else hi


def interval_of(draws: np.ndarray) -> tuple[float, float]:
    """The ends of the interval of section 7 (percentiles 2.5 and 97.5 for 95 %). An
    undefined draw (NaN) leaves no interval. An end can lie beyond every value."""
    draws = np.asarray(draws, dtype=float)
    if draws.size == 0 or np.isnan(draws).any():
        return math.nan, math.nan
    q_lo, q_hi = PERCENTILES
    if np.isfinite(draws).all():
        lo, hi = np.percentile(draws, [q_lo, q_hi])
        return float(lo), float(hi)
    return percentile_ext(draws, q_lo), percentile_ext(draws, q_hi)


Statistic = Callable[[np.ndarray], float]


def cell_statistics(
    arrays: Mapping[str, tuple[np.ndarray, Statistic]], clusters: Sequence[str], b: int, seed: int
) -> dict[str, tuple[float, float, float]]:
    """(value, lower end, upper end) of every statistic of one cell.

    ``arrays``: name -> (the per-pair numbers, the statistic over them), all aligned with
    ``clusters``. One generator seeded ``seed`` serves the cell: every statistic sees the
    draws that a fresh ``default_rng(seed)`` of its own would give it, since a draw depends
    on the clusters only. No interval with fewer than MIN_PAIRS pairs or MIN_CLUSTERS
    clusters.
    """
    n = len(clusters)
    values = {k: fn(a) for k, (a, fn) in arrays.items()}
    groups = cluster_groups(clusters) if n else []
    if n < MIN_PAIRS or len(groups) < MIN_CLUSTERS:
        return {k: (v, math.nan, math.nan) for k, v in values.items()}
    draws = {k: np.empty(b) for k in arrays}
    for j, idx in enumerate(bootstrap_indices(groups, b, seed)):
        for k, (a, fn) in arrays.items():
            draws[k][j] = fn(a[idx])
    return {k: (values[k], *interval_of(draws[k])) for k in arrays}


def paired_statistics(
    a: np.ndarray,
    b_: np.ndarray,
    clusters: Sequence[str],
    b: int,
    seed: int,
    fn: Statistic | None = None,
) -> tuple[float, float, float, float, float, str]:
    """(statistic of a, of b, b minus a, lower end, upper end, verdict) of section 8.

    ``a`` and ``b_`` hold the numbers of two editors on the same inputs and prompts, aligned
    with ``clusters``; ``fn`` is the statistic (the median unless given; the mean for the
    share of changed edits). Every draw takes the same scenes for both. A draw in which one
    median lies beyond every value gives a difference beyond every value on that side; a
    draw in which both do is undefined and leaves no interval.
    """
    fn = _median if fn is None else fn
    va, vb = fn(a), fn(b_)
    if not (math.isfinite(va) and math.isfinite(vb)):
        return va, vb, math.nan, math.nan, math.nan, "no value"
    delta = vb - va
    groups = cluster_groups(clusters)
    if len(clusters) < MIN_PAIRS or len(groups) < MIN_CLUSTERS:
        return va, vb, delta, math.nan, math.nan, "no value"
    draws = np.empty(b)
    with np.errstate(invalid="ignore"):  # inf - inf is the undefined draw
        for j, idx in enumerate(bootstrap_indices(groups, b, seed)):
            draws[j] = fn(b_[idx]) - fn(a[idx])
    lo, hi = interval_of(draws)
    if math.isnan(lo) or math.isnan(hi):
        return va, vb, delta, math.nan, math.nan, "no value"
    return va, vb, delta, lo, hi, ("different" if lo > 0 or hi < 0 else "not different")


def _side(row: Mapping) -> int:
    """+1 if the second editor is above the first with an interval that excludes zero, -1 if
    it is below, 0 otherwise (no difference, no value, or a point value on the other side of
    its own interval)."""
    if row["verdict"] != "different":
        return 0
    if row["ci_lo"] > 0 and row["delta"] > 0:
        return 1
    if row["ci_hi"] < 0 and row["delta"] < 0:
        return -1
    return 0


def ordering_verdict(d_row: Mapping, share_row: Mapping) -> str:
    """The ordering of two editors (rule, the paragraph on the main statistic): a claim that
    one changes geometry less than the other needs BOTH paired differences, of the
    medians of D and of the shares of changed edits, to agree in sign with intervals that
    exclude zero. The cut of the share comes from indoor photographs with a fixed camera and
    is applied to renders and outdoor crops, so the share alone does not carry an ordering.
    Lower is better for both, so a second editor above the first means the first is better."""
    sides = {_side(d_row), _side(share_row)}
    if sides == {1}:
        return "first better"
    if sides == {-1}:
        return "second better"
    return "no ordering"


# ---- the two tables of one run -------------------------------------------------------------
def _posix(path: str | Path, root: Path | None) -> str:
    p = Path(path).resolve()
    if root is not None:
        try:
            return p.relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return p.as_posix()


def run_tables(
    spec: RunSpec,
    *,
    manifest: str | Path,
    eval_csv: str | Path,
    panel_csv: str | Path,
    checkpoint: Checkpoint,
    wordings: Mapping[str, str],
    cut: Cut,
    b: int | None = None,
    seed: int = BOOT_SEED,
    editors: Sequence[str] | None = None,
    expect_manifest_sha256: str | None = None,
    expect_boxed_rows: int | None = None,
    allow_manifest_newer: bool = False,
    qc_list: str | Path | None = None,
    expect_panel_sha256: str | None = None,
    panel_record: str | Path | None = None,
    root: Path | None = None,
    log: list[str] | None = None,
    scorer: Scorer | None = None,
) -> tuple[list[dict], list[dict]]:
    """The rows of the cells file and of the comparison file for one run.

    Every guard of the rule runs before a number is computed. ``root``: file names are
    written relative to it (the runs root). ``log``: receives count lines (pairs of a score
    file that are not in the manifest), never a value.

    In the comparison file ``value_a`` and ``value_b`` are the medians on the inputs and
    prompts both editors have. For an editor that does not cover the set they differ from
    the median of its cell in the cells file, which runs over all its pairs.

    ``scorer``: the learned scorer's file of the run (resolve_scorer). With it every cell
    gets three more rows (a, w and the scorer's confident share, REPORTED only) and every
    cell row the columns SCORER_COLUMNS; the comparison rows get nothing of it. Without it
    the rows are exactly those of a call that knows no scorer.
    """
    b = B if b is None else b
    pop = read_population(manifest, spec, wordings=wordings, editors=editors)
    check_inputs(pop, spec)
    manifest_sha = check_alignment(
        manifest,
        pop,
        spec,
        expect_sha256=expect_manifest_sha256,
        expect_boxed_rows=expect_boxed_rows,
    )
    overrides: list[str] = []
    if expect_manifest_sha256 is not None and expect_manifest_sha256 != spec.manifest_sha256:
        overrides.append(f"manifest_sha256_named:{spec.run}")
    if expect_boxed_rows is not None and expect_boxed_rows != spec.boxed_rows:
        overrides.append(f"aligned_rows_named:{spec.run}={expect_boxed_rows}")
    for f in (eval_csv, panel_csv):
        if check_not_stale(manifest, f, allow=allow_manifest_newer):
            overrides.append(f"manifest_newer_than:{_posix(f, root)}")
    # the scorer file is a score file of the run as well (section 6)
    if scorer is not None and check_not_stale(manifest, scorer.file, allow=allow_manifest_newer):
        overrides.append(f"manifest_newer_than:{_posix(scorer.file, root)}")
    panel_sha = file_sha256(panel_csv)
    # The record of the splice is needed where the run says so and wherever the manifest holds
    # aligned outputs: their panel cells were scored again and spliced in, and the date of a
    # file that other scoring appends to cannot show it. (Multi-Illumination gets there once
    # its 87 cells move to the exact alignment.)
    needs_record = spec.panel_sha256_required or bool(pop.attrs["boxed_ids"])
    # EITHER the record of the splice OR a panel file scored fresh on the manifest as it
    # stands, with its manifest record beside it (section 13, point 15).
    fresh_record_sha = check_panel_manifest_record(panel_csv, manifest)
    gates: list[str] = []
    if panel_record is not None:
        gates.append(
            check_panel_record(
                panel_record,
                spec,
                manifest=manifest,
                panel_csv=panel_csv,
                panel_sha256=panel_sha,
                aligned_ids=pop.attrs["boxed_ids"],
            )
        )
    if fresh_record_sha is not None:
        gates.append(f"manifest_record:{fresh_record_sha}")
    panel_record_sha = ";".join(gates) if gates else ("" if needs_record else "not needed")
    if expect_panel_sha256 is not None and panel_sha != expect_panel_sha256:
        raise RuleError(
            f"{panel_csv}: sha256 {panel_sha} is not the expected {expect_panel_sha256}"
        )
    if needs_record and not gates:
        if expect_panel_sha256 is None:
            raise RuleError(
                f"{spec.run}: the panel file {panel_csv} needs the record of the splice of its "
                f"aligned cells (--panel-record {spec.run}=<json>), or it has to be a file scored "
                "fresh on the manifest as it stands, with its manifest record beside it "
                "(scripts/geowarp_manifest_record.py --start --new-for). Other scoring appends "
                "to a panel file, so its date cannot show that the re-scored cells are in it"
            )
        # a hash typed by the caller has no source: accepted for a look, never for a result
        overrides.append(f"panel_sha256_typed:{spec.run}")
        if log is not None:
            log.append(
                "WARNING: the hash of the panel file was typed and not taken from the record "
                "of the splice; this csv can never be final"
            )
    meta = dict(pop.attrs)  # a join does not keep attrs
    qc_ids = read_qc_list(qc_list, spec.run) if qc_list is not None else None
    if qc_ids is not None:
        strangers = sorted(qc_ids - meta["edit_ids"])
        if strangers:
            raise RuleError(
                f"{qc_list}: {len(strangers)} entries are no edit of the manifest of {spec.run} "
                f"(first: {strangers[:3]}); the list does not belong to this manifest"
            )

    edits = pop[pop["kind"] == "edit"]
    check_scored_manifest(eval_csv, manifest, legacy=checkpoint.legacy)
    scores = read_scores(eval_csv, checkpoint.metric, list(pop["pair_id"]))
    lpips = read_metric_values(panel_csv, LPIPS_METRIC, list(edits["pair_id"]))
    if log is not None:
        for f, n in ((eval_csv, scores.attrs["outside_population"]),
                     (panel_csv, lpips.attrs["outside_population"])):  # fmt: skip
            if n:
                log.append(f"{_posix(f, root)}: {n} pairs are not in the population (ignored)")
    if scorer is not None:
        # the same guards as for the GeoWarp file: the manifest rows it was scored on, and a
        # value row as the last row of every pair of the population
        check_scored_manifest(scorer.file, manifest, legacy=False)
        scorer_values = read_scorer_values(scorer.file, list(pop["pair_id"]))
        if log is not None:
            n = scorer_values.attrs["outside_population"]
            log.append(
                f"{_posix(scorer.file, root)}: {len(scorer_values)} pairs of the learned scorer "
                "read" + (f", {n} pairs are not in the population (ignored)" if n else "")
            )
    pop = pop.join(scores, on="pair_id")
    pop["d_worst"] = np.where(pop["has_value"], pop["d_refpx"], np.inf)
    if scorer is not None:
        pop = pop.join(scorer_values, on="pair_id")
        pop["has_w"] = pop["has_w"].astype(bool)
        # comment of 2026-11-20 14:00: a pair without w counts as larger than every value
        # inside the median of w, as a pair without D does inside the median of D (section 5)
        pop["w_worst"] = np.where(pop["has_w"], pop["w_refpx"], np.inf)
    # section 13: changed = D at or above the cut (the comparison of matched_cut), or no D
    with np.errstate(invalid="ignore"):
        at_or_above = pop["d_refpx"].to_numpy(dtype=float) >= cut.refpx
    pop["changed"] = (~pop["has_value"].to_numpy(dtype=bool)) | at_or_above
    pop["lpips"] = pop["pair_id"].map(lpips)
    edits = pop[pop["kind"] == "edit"]

    eval_src = (_posix(eval_csv, root), file_sha256(eval_csv))
    panel_src = (_posix(panel_csv, root), panel_sha)
    scorer_src = None if scorer is None else (_posix(scorer.file, root), file_sha256(scorer.file))
    # in every row of the cells file, and only when the run has a scorer file
    scorer_prov = (
        {}
        if scorer is None
        else {
            "scorer_file": scorer_src[0],
            "scorer_sha256": scorer_src[1],
            "scorer_head_sha256": scorer.head_sha256,
            "scorer_matcher": scorer.matcher,
        }
    )
    common = {
        "run": spec.run,
        "set_label": spec.label,
        "b": b,
        "seed": seed,
        "level": LEVEL,
        "cluster_kind": spec.scene_kind,
        "tag": checkpoint.tag,
        "checkpoint": checkpoint.checkpoint,
        "weights_sha256": checkpoint.weights_sha256,
        "matcher": checkpoint.matcher,
        "metric": checkpoint.metric,
        "manifest_sha256": manifest_sha,
        "cut_refpx": cut.refpx,
        "cut_fa": cut.fa,
        "cut_n_relights": cut.n_relights,
        "cut_n_no_value": cut.n_no_value,
        "cut_relight_share": cut.relight_share,
        "cut_file": cut.file,
        "cut_sha256": cut.sha256,
        "cut_manifest_sha256": cut.manifest_sha256,
        "editors_restriction": " ".join(meta["editors"] or ()),
        "overrides": ";".join(overrides),
        "legacy": checkpoint.legacy,
        "rule": RULE,
    }

    def cell_rows(sub: pd.DataFrame, head: dict, n_expected, *, with_lpips: bool) -> list[dict]:
        """The rows of one cell: ``sub`` holds its pairs, sorted by pair id."""
        arrays: dict[str, tuple[np.ndarray, Statistic]] = {
            "D median": (sub["d_worst"].to_numpy(dtype=float), _D_STATISTIC),
            "share_changed share": (sub["changed"].to_numpy(dtype=float), _mean),
            "u_out median": (sub["u_out"].to_numpy(dtype=float), _median),
            "u_out mean": (sub["u_out"].to_numpy(dtype=float), _mean),
            "confident_share median": (sub["confident_share"].to_numpy(dtype=float), _median),
        }
        if with_lpips:
            arrays["lpips median"] = (sub["lpips"].to_numpy(dtype=float), _median)
        if scorer is not None:
            # the REPORTED columns of the learned scorer, after every other row of the cell:
            # a always has a value (the ordinary median, interval as for u_out); w with the
            # convention of D; the scorer's confident share, which stands beside a
            arrays["a median"] = (sub["a_pct"].to_numpy(dtype=float), _median)
            arrays["w median"] = (sub["w_worst"].to_numpy(dtype=float), _D_STATISTIC)
            arrays["scorer_confident_share median"] = (
                sub["scorer_confident_share"].to_numpy(dtype=float),
                _median,
            )
        stats = cell_statistics(arrays, sub["cluster"].to_numpy(), b, seed)
        counts = {
            "n_pairs": len(sub),
            "n_inputs": int(sub["input_path"].nunique()),
            "n_clusters": int(sub["cluster"].nunique()),
            "n_expected": n_expected,
            "complete": "" if n_expected == "" else len(sub) == n_expected,
            "n_old_wording": int(sub["old_wording"].sum()),
            "n_aligned": int(sub["aligned"].sum()),
            "n_qc_invalid": "" if qc_ids is None else int(sub["pair_id"].isin(qc_ids).sum()),
            "qc_list_sha256": "" if qc_list is None else file_sha256(qc_list),
            "panel_record_sha256": panel_record_sha,
        }
        units = {"D": "ref-px", "share_changed": "share", "u_out": "share",
                 "confident_share": "share", "lpips": "lpips",
                 "a": "percent", "w": "ref-px", "scorer_confident_share": "share"}  # fmt: skip
        # the quantities with pairs without a value (section 5; for w the comment of
        # 2026-11-20 14:00): the column that says which pairs have one
        has_a_value = {"D": "has_value", "w": "has_w"}
        out = []
        for name, (value, lo, hi) in stats.items():
            quantity, statistic = name.split(" ")
            flag = has_a_value.get(quantity)
            if quantity == "lpips":
                src = panel_src
            elif quantity in SCORER_QUANTITIES:
                src = scorer_src
            else:
                src = eval_src
            out.append(
                {
                    **common,
                    **head,
                    **counts,
                    **scorer_prov,
                    "quantity": quantity,
                    "statistic": statistic,
                    "unit": units[quantity],
                    "value": value,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "value_other_convention": _D_OTHER(arrays[name][0]) if flag else "",
                    "n_no_value": int((~sub[flag]).sum()) if flag else 0,
                    "source_file": src[0],
                    "source_sha256": src[1],
                }
            )
        return out

    cells: list[dict] = []
    pairs: list[dict] = []
    order = editor_order(sorted(set(edits["editor"])))
    classes = [c for c in CLASS_PREFIX if meta["prompts"][c]]
    for subset in spec.subsets:
        in_subset = edits[subset_mask(edits, subset)]
        where = {"subset": subset, "selection": spec.selection[subset]}
        n_inputs = meta["inputs"][subset]
        for editor in order:
            of_editor = in_subset[in_subset["editor"] == editor]
            for cls in classes:
                of_class = of_editor[of_editor["prompt_class"] == cls]
                prompts = meta["prompts"][cls]
                for prompt in ("all", *prompts):
                    sub = of_class if prompt == "all" else of_class[of_class["prompt"] == prompt]
                    head = {**where, "kind": "edit", "editor": editor, "prompt_class": cls, "prompt": prompt}  # fmt: skip
                    n_expected = n_inputs * (len(prompts) if prompt == "all" else 1)
                    cells += cell_rows(sub, head, n_expected, with_lpips=True)
        for cls in classes:
            pairs += _comparison_rows(
                in_subset[in_subset["prompt_class"] == cls], order, {**common, **where, "prompt_class": cls},
                eval_src, b, seed,
            )  # fmt: skip
    if spec.reference:
        ref = pop[pop["kind"] == "reference"]
        head = {"subset": "all", "selection": spec.selection["all"], "kind": "reference",
                "editor": REFERENCE_PROVIDER, "prompt_class": REFERENCE_CLASS, "prompt": "all"}  # fmt: skip
        cells += cell_rows(ref, head, "", with_lpips=False)
    return cells, pairs


def _comparison_rows(
    cell: pd.DataFrame,
    order: Sequence[str],
    head: dict,
    eval_src: tuple[str, str],
    b: int,
    seed: int,
) -> list[dict]:
    """Section 8 for the edits of one run, subset and prompt class: every two editors, on
    the (input image, prompt) combinations both have, for D, for u_out and for the share
    of changed edits (section 13)."""
    by_editor = {
        e: sub.set_index(["input_path", "prompt"]).sort_index()
        for e, sub in cell.groupby("editor", sort=False)
    }
    out = []
    for ed_a, ed_b in combinations([e for e in order if e in by_editor], 2):
        fa, fb = by_editor[ed_a], by_editor[ed_b]
        both = fa.index.intersection(fb.index).sort_values()
        a, b_ = fa.reindex(both).reset_index(), fb.reindex(both).reset_index()
        clusters = a["cluster"].to_numpy()
        counts = {
            "editor_a": ed_a,
            "editor_b": ed_b,
            "n_common": len(both),
            "n_only_a": len(fa) - len(both),
            "n_only_b": len(fb) - len(both),
            "n_inputs": int(a["input_path"].nunique()) if len(both) else 0,
            "n_clusters": int(a["cluster"].nunique()) if len(both) else 0,
            # Two editors are paired on the NAME of a prompt. Where an edit carries an older
            # wording of it (section 6), the two did not get the same instruction: counted
            # here, so that a comparison is not quoted without seeing it.
            "n_old_wording_a": int(a["old_wording"].sum()),
            "n_old_wording_b": int(b_["old_wording"].sum()),
            "n_wording_differs": int(
                (
                    a["old_wording"].to_numpy(dtype=bool) != b_["old_wording"].to_numpy(dtype=bool)
                ).sum()
            ),
            "source_file": eval_src[0],
            "source_sha256": eval_src[1],
        }
        for quantity, column, unit, fn, statistic in (
            ("D", "d_worst", "ref-px", _D_STATISTIC, "difference of medians"),
            ("u_out", "u_out", "share", _median, "difference of medians"),
            ("share_changed", "changed", "share", _mean, "difference of shares"),
        ):
            xa, xb = a[column].to_numpy(dtype=float), b_[column].to_numpy(dtype=float)
            va, vb, delta, lo, hi, verdict = paired_statistics(xa, xb, clusters, b, seed, fn)
            is_d = quantity == "D"
            out.append(
                {
                    **head,
                    **counts,
                    "quantity": quantity,
                    "statistic": statistic,
                    "unit": unit,
                    "value_a": va,
                    "value_b": vb,
                    "delta": delta,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "verdict": verdict,
                    "n_no_value_a": int((~a["has_value"]).sum()) if is_d else "",
                    "n_no_value_b": int((~b_["has_value"]).sum()) if is_d else "",
                }
            )
        # one ordering per pair of editors, from the difference of D and of the share
        mine = {r["quantity"]: r for r in out[-3:]}
        ordering = ordering_verdict(mine["D"], mine["share_changed"])
        for r in out[-3:]:
            r["ordering"] = ordering
    return out


def check_rows(name: str, rows: Sequence[Mapping], columns: Sequence[str]) -> None:
    for r in rows:
        if set(r) != set(columns):
            raise RuleError(
                f"{name}: a row has other columns than the file ({set(r) ^ set(columns)})"
            )


def write_csv(path: Path, rows: Sequence[Mapping], columns: Sequence[str]) -> None:
    """A csv with LF line ends and full float precision ('inf' and 'nan' as Python writes
    them); a row must hold exactly the columns."""
    check_rows(path.name, rows, columns)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(columns), lineterminator="\n")
        w.writeheader()
        for r in rows:
            # repr(float(v)): a numpy float would otherwise be written as 'np.float64(...)'
            w.writerow({k: (repr(float(v)) if isinstance(v, float) else v) for k, v in r.items()})


# ---- the manifest check (opens no score file) ----------------------------------------------
def manifest_report(
    run: str, *, expect_sha256: str | None = None, expect_boxed_rows: int | None = None
) -> list[str]:
    """The guards on one real manifest, as text lines. Counts only."""
    spec = RUNS[run]
    manifest = runs_root() / run / "manifest.jsonl"
    pop = read_population(manifest, spec, wordings=current_wordings())
    check_inputs(pop, spec)
    sha = check_alignment(
        manifest, pop, spec, expect_sha256=expect_sha256, expect_boxed_rows=expect_boxed_rows
    )
    edits = pop[pop["kind"] == "edit"]
    lines = [
        f"{run} ({spec.label}): {len(pop)} pairs, {len(edits)} edits, "
        f"{len(pop) - len(edits)} reference pairs; manifest sha256 {sha}",
        f"  inputs {pop.attrs['inputs']}; scenes (clusters) {edits['cluster'].nunique()}; "
        f"aligned inputs {int(pop['aligned'].sum())}; aligned outputs {pop.attrs['boxed_rows']}",
    ]
    prompts = Counter(edits["prompt_class"])
    lines.append(f"  edits per prompt class {dict(sorted(prompts.items()))}")
    n_prompts = edits["prompt"].nunique()
    for editor in editor_order(sorted(set(edits["editor"]))):
        sub = edits[edits["editor"] == editor]
        expected = pop.attrs["inputs"]["all"] * n_prompts
        state = "complete" if len(sub) == expected else f"INCOMPLETE, {expected} expected"
        lines.append(
            f"  {editor}: {len(sub)} edits ({state}), {sub['input_path'].nunique()} inputs, "
            f"older wording {int(sub['old_wording'].sum())}"
        )
    if spec.reference:
        ref = pop[pop["kind"] == "reference"]
        lines.append(f"  reference group: {len(ref)} relights in {ref['cluster'].nunique()} scenes")
    if spec.qc_list:
        ids = read_qc_list(REPO / spec.qc_list, run)
        lines.append(
            f"  list of unusable edits: {len(ids)} entries, {int(edits['pair_id'].isin(ids).sum())} "
            "of them edits of the manifest (counted, never excluded)"
        )
    return lines


def _parse_per_run(items: Sequence[str], option: str) -> dict[str, str]:
    out = {}
    for item in items:
        run, sep, value = item.partition("=")
        if not sep or not value or run not in RUNS:
            raise RuleError(f"{option} takes RUN=VALUE with a known run, got {item!r}")
        out[run] = value
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Raises RuleError on a refusal (the command line turns it into exit code 1)."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--check-manifests", action="store_true",
                    help="run the manifest guards on the real runs (counts only, no score file)")  # fmt: skip
    ap.add_argument("--runs", nargs="+", choices=list(RUNS),
                    help=f"default: {' '.join(DEFAULT_RUNS)}")  # fmt: skip
    ap.add_argument("--tag", help="the tag of the eval files, as in their sidecar")
    ap.add_argument("--weights-sha256",
                    help=f"the weights sha256 the sidecar must name ({UNTRAINED} for the published weights)")  # fmt: skip
    ap.add_argument("--file", help="eval file name under runs/<run>/_eval/ (default eval_geowarp_<tag>.csv)")  # fmt: skip
    ap.add_argument("--panel", nargs="+", default=[], metavar="RUN=PATH",
                    help="the panel file of each run (holds pyiqa_lpips), relative to the runs root")  # fmt: skip
    ap.add_argument("--panel-record", nargs="+", default=[], metavar="RUN=JSON",
                    help="the record of the splice of the aligned cells into a panel file "
                         "(needed for hypersim_test), relative to the runs root")  # fmt: skip
    ap.add_argument("--panel-sha256", nargs="+", default=[], metavar="RUN=SHA256",
                    help="the sha256 you expect of a panel file. For hypersim_test without a "
                         "record it is a fallback: the csv is marked and can never be final")  # fmt: skip
    ap.add_argument("--out-dir", help="default: <runs root>/geowarp/editor_tables")
    ap.add_argument("--editors", nargs="+",
                    help="restrict the edits to these editors (while a generation still appends "
                         "rows); the list is written into every row")  # fmt: skip
    ap.add_argument("--hypersim-manifest-sha256",
                    help="the sha256 you expect of runs/hypersim_test/manifest.jsonl, if it is "
                         "no longer the one of the alignment (rule, section 6)")  # fmt: skip
    ap.add_argument("--hypersim-aligned-rows", type=int,
                    help="the number of rows with output.resample_box you expect there, if it is "
                         "no longer 329; only together with --hypersim-manifest-sha256")  # fmt: skip
    ap.add_argument("--relight-manifest-sha256",
                    help="the sha256 you expect of runs/multilum_relight_test/manifest.jsonl, if "
                         "it is no longer the pinned one (rule, section 13)")  # fmt: skip
    ap.add_argument("--allow-manifest-newer", nargs="+", default=[], metavar="RUN",
                    choices=[*RUNS, RELIGHT_RUN],
                    help="accept a manifest that is newer than a score file of this run; "
                         "written into every row")  # fmt: skip
    ap.add_argument("--legacy-checkpoint",
                    help="the checkpoint of an eval file without a sidecar; its rows are marked "
                         "legacy and can never be final")  # fmt: skip
    ap.add_argument("--legacy-metric", help="the metric name of the rows of such a file")
    ap.add_argument("--scorer", nargs="+", default=[], metavar="RUN=PATH",
                    help="the learned scorer's file of a run (eval_scorer_<tag>.csv with its "
                         "sidecar), relative to the runs root. Its numbers a and w become "
                         "REPORTED rows of the cells file; the comparison file gets nothing")  # fmt: skip
    ap.add_argument("--scorer-head-sha256",
                    help="the sha256 of the scorer head every --scorer sidecar must name; "
                         "needed as soon as --scorer is given")  # fmt: skip
    a = ap.parse_args(argv)

    if a.check_manifests:
        status = 0
        for run in a.runs or list(RUNS):
            hs = run == "hypersim_test"
            try:
                report = manifest_report(
                    run,
                    expect_sha256=a.hypersim_manifest_sha256 if hs else None,
                    expect_boxed_rows=a.hypersim_aligned_rows if hs else None,
                )
                print("\n".join(report))
            except (RuleError, FileNotFoundError) as exc:
                print(f"{run}: REFUSED: {exc}")
                status = 1
        # the held-out relights of the cut: their manifest only
        try:
            relights = runs_root() / RELIGHT_RUN / "manifest.jsonl"
            ids, sha, _ = read_relight_population(
                relights,
                pinned_sha256=RELIGHT_MANIFEST_SHA256,
                expect_sha256=a.relight_manifest_sha256,
            )
            print(
                f"{RELIGHT_RUN}: {len(ids)} pairs in {RELIGHT_SCENES} scenes; manifest sha256 {sha}"
            )
        except (RuleError, FileNotFoundError) as exc:
            print(f"{RELIGHT_RUN}: REFUSED: {exc}")
            status = 1
        return status

    runs = list(a.runs or DEFAULT_RUNS)
    legacy = bool(a.legacy_checkpoint or a.legacy_metric)
    if legacy:
        if a.tag or a.weights_sha256 or not a.file:
            raise RuleError(
                "a legacy file is named with --file, --legacy-checkpoint and --legacy-metric, "
                "without --tag and --weights-sha256"
            )
        tag = a.legacy_checkpoint or ""
    else:
        if not a.tag or not a.weights_sha256:
            raise RuleError("name the checkpoint: --tag and --weights-sha256 (as in the sidecar)")
        tag = a.tag
    if not re.fullmatch(r"[A-Za-z0-9._-]+", tag):
        raise RuleError(f"the tag {tag!r} may hold letters, digits, '.', '_' and '-' only")
    panels = _parse_per_run(a.panel, "--panel")
    panel_shas = _parse_per_run(a.panel_sha256, "--panel-sha256")
    panel_records = {
        run: (Path(path) if Path(path).is_absolute() else runs_root() / path)
        for run, path in _parse_per_run(a.panel_record, "--panel-record").items()
    }
    for run, path in panel_records.items():
        if not path.is_file():
            raise RuleError(f"{path}: the record of the splice for {run} was not found")
    lacking = [r for r in runs if r not in panels]
    if lacking:
        raise RuleError(f"no panel file named for {lacking} (--panel RUN=PATH)")
    # the learned scorer's file: optional per call, and per run of the call
    scorer_paths = _parse_per_run(a.scorer, "--scorer")
    if scorer_paths and not a.scorer_head_sha256:
        raise RuleError(
            "--scorer needs --scorer-head-sha256, the sha256 of the head its sidecar names"
        )
    if a.scorer_head_sha256 and not scorer_paths:
        raise RuleError("--scorer-head-sha256 without --scorer: name the scorer file of a run (--scorer RUN=PATH)")  # fmt: skip
    if scorer_paths:
        if not SHA256_HEX.fullmatch(a.scorer_head_sha256):
            raise RuleError("--scorer-head-sha256 must be 64 lowercase hex characters")
        if legacy:
            raise RuleError(
                "a legacy call (an eval file without a sidecar) takes no --scorer: no rule "
                "pairs the learned scorer with a checkpoint that a sidecar does not name"
            )
        not_written = [r for r in scorer_paths if r not in runs]
        if not_written:
            raise RuleError(
                f"--scorer names {not_written}, which this call does not write (runs: {runs})"
            )

    root = runs_root()
    out_dir = Path(a.out_dir) if a.out_dir else root / "geowarp" / "editor_tables"
    out_cells, out_pairs = out_dir / f"editor_cells_{tag}.csv", out_dir / f"editor_pairs_{tag}.csv"
    for out in (out_cells, out_pairs):
        if out.exists():
            raise RuleError(f"{out} exists; a result is never overwritten (name another --out-dir)")

    files = {}
    for run in runs:
        eval_csv = root / run / "_eval" / (a.file or f"eval_geowarp_{tag}.csv")
        panel_csv = Path(panels[run])
        panel_csv = panel_csv if panel_csv.is_absolute() else root / panel_csv
        for f in (root / run / "manifest.jsonl", eval_csv, panel_csv):
            if not f.is_file():
                raise RuleError(f"{f}: file not found")
        files[run] = (eval_csv, panel_csv)
    scorer_files = {}
    for run, path in scorer_paths.items():
        scorer_csv = Path(path) if Path(path).is_absolute() else root / path
        if not scorer_csv.is_file():
            raise RuleError(f"{scorer_csv}: the scorer file of {run} was not found")
        scorer_files[run] = scorer_csv
    # the held-out relights of section 13: the same file name, the same checkpoint
    relight_manifest = root / RELIGHT_RUN / "manifest.jsonl"
    relight_csv = root / RELIGHT_RUN / "_eval" / (a.file or f"eval_geowarp_{tag}.csv")
    for f in (relight_manifest, relight_csv):
        if not f.is_file():
            raise RuleError(
                f"{f}: file not found. The cut of section 13 needs the held-out relights "
                f"({RELIGHT_RUN}) scored with the checkpoint of the edits"
            )
    checkpoints = {
        run: resolve_checkpoint(
            path,
            expect_tag=a.tag,
            expect_sha256=a.weights_sha256,
            legacy_checkpoint=a.legacy_checkpoint,
            legacy_metric=a.legacy_metric,
        )
        for run, path in [*((r, files[r][0]) for r in runs), (RELIGHT_RUN, relight_csv)]
    }
    checkpoint = require_one_checkpoint(checkpoints)
    # the scorer's matcher is the matcher of the GeoWarp files: the same weights, and the
    # same matcher string where the GeoWarp sidecar names one
    scorers = {
        run: resolve_scorer(
            path,
            expect_tag=a.tag,
            expect_weights_sha256=a.weights_sha256,
            expect_head_sha256=a.scorer_head_sha256,
            matcher=checkpoint.matcher,
        )
        for run, path in scorer_files.items()
    }
    if scorers:
        require_one_scorer(scorers)
    relight_log: list[str] = []
    cut, cut_overrides = relight_cut(
        relight_manifest,
        relight_csv,
        checkpoint.metric,
        allow_manifest_newer=RELIGHT_RUN in a.allow_manifest_newer,
        root=root,
        log=relight_log,
        legacy=checkpoint.legacy,
        pinned_sha256=RELIGHT_MANIFEST_SHA256,
        expect_sha256=a.relight_manifest_sha256,
    )
    # counts only: the cut itself is a score and goes into the csv, not onto the terminal
    print(f"{RELIGHT_RUN}: {cut.n_relights + cut.n_no_value} held-out relights read for the cut")
    for line in relight_log:
        print(f"  {line}")

    wordings = current_wordings()
    cells: list[dict] = []
    pairs: list[dict] = []
    for run in runs:
        spec = RUNS[run]
        log: list[str] = []
        c, p = run_tables(
            spec,
            manifest=root / run / "manifest.jsonl",
            eval_csv=files[run][0],
            panel_csv=files[run][1],
            checkpoint=checkpoint,
            wordings=wordings,
            cut=cut,
            b=B,
            editors=a.editors,
            expect_manifest_sha256=a.hypersim_manifest_sha256 if run == "hypersim_test" else None,
            expect_boxed_rows=a.hypersim_aligned_rows if run == "hypersim_test" else None,
            allow_manifest_newer=run in a.allow_manifest_newer,
            qc_list=REPO / spec.qc_list if spec.qc_list else None,
            expect_panel_sha256=panel_shas.get(run),
            panel_record=panel_records.get(run),
            root=root,
            log=log,
            scorer=scorers.get(run),
        )
        if cut_overrides:  # an override on the relight file concerns every row
            for row in (*c, *p):
                row["overrides"] = ";".join(filter(None, [row["overrides"], *cut_overrides]))
        cells += c
        pairs += p
        # counts only: no value of a score file is printed
        print(f"{run}: {len(c)} cell rows, {len(p)} comparison rows")
        for line in log:
            print(f"  {line}")
    # The provenance of the scorer file is appended to the header of the cells file only when
    # the call names one; a run of that call without a scorer file says NOT_GIVEN there.
    cell_columns = CELL_COLUMNS
    if scorers:
        cell_columns = (*CELL_COLUMNS, *SCORER_COLUMNS)
        for row in cells:
            for k in SCORER_COLUMNS:
                row.setdefault(k, NOT_GIVEN)
    # both files or none: checked first, written beside their place, then moved
    check_rows(out_cells.name, cells, cell_columns)
    check_rows(out_pairs.name, pairs, PAIR_COLUMNS)
    parts = [(out_cells, cells, cell_columns), (out_pairs, pairs, PAIR_COLUMNS)]
    try:
        for out, rows, columns in parts:
            write_csv(out.with_name(out.name + ".part"), rows, columns)
        for out, _, _ in parts:
            out.with_name(out.name + ".part").rename(out)
    except BaseException:
        for out, _, _ in parts:
            out.with_name(out.name + ".part").unlink(missing_ok=True)
            out.unlink(missing_ok=True)
        raise
    print(f"wrote {out_cells} ({len(cells)} rows)")
    print(f"wrote {out_pairs} ({len(pairs)} rows)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except RuleError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        sys.exit(1)
