"""Compute the Local column in the editor comparison from stored scores.

An edit counts as changed if the median displacement D is missing or reaches
the table threshold. Below that threshold, it counts as local if the
whole-picture movement w is defined and at most 1 ref-px and the local area
a covers at least 0.5% of the frame. Edits without a usable w remain in the
denominator. The local share is the fraction of all pairs in each table cell.

This script uses the editor populations and cluster bootstrap from
geowarp_editor_tables.py. It checks the input hashes, reads the threshold
from the saved editor cells and compares the changed shares, intervals and
pair counts with those cells. Counts of w must agree with the record from
scorer_whole_picture_ranges.py. The decisions must also agree when reading
the CSV values with float() and with pandas.

With --held-out-relights, process only the Multi-Illumination control pairs.
Use the 19 views in configs/multilum_everett_groups.json as bootstrap clusters
for the 30 scenes. The default mode leaves this control set unopened.

The command requires the original manifests, evaluation files, sidecars
and saved editor cells under the runs root. It writes one CSV and one JSON
record under geowarp/editor_tables/added_local/ and refuses existing outputs.
The terminal reports counts of unread edits and output paths only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geowarp_editor_tables as tables
import scorer_whole_picture_ranges as ranges
from gconbench.eval.population import file_sha256
from gconbench.scorer.floors import FA_AREA_PCT
from gconbench.utils import paths

GUARD_W = ranges.EDGES[0]  # ref-px: an edit is read where w is at most this (inclusive)
CLASSES = ranges.CLASSES
# Preserve the original rule identifier in the CSV and JSON records.
RULE = "campaign-5 issue 23, comments of 2026-12-03 15:23 and 15:25"
QUANTITY = "share_local"
RELIGHT_KIND = "held_out_relights"
RELIGHT_LABEL = "Multi-Illumination held-out relights"
RELIGHT_SELECTION = "held_out_relights_of_the_cut"
RELIGHT_SCENE_KIND = "multilum_scene"  # the scene as read_relight_population derives it
# Scenes photographed from the same or a nearby camera position form one view.
RELIGHT_GROUPS = Path(__file__).resolve().parents[1] / "configs" / "multilum_everett_groups.json"
RELIGHT_CLUSTER_KIND = "multilum_view"
CELL_KEY = ("run", "subset", "kind", "editor", "prompt_class", "prompt")
ID_COLUMNS = ("pair_id", "metric", "skipped", "reason")
CELLS_NEEDED = (
    *CELL_KEY, "quantity", "value", "ci_lo", "ci_hi", "n_pairs", "b", "seed", "tag",
    "source_sha256", "manifest_sha256", "scorer_sha256", "editors_restriction", "cut_refpx",
    "cut_sha256", "cut_manifest_sha256", "cut_relight_share", "cut_n_relights", "cut_n_no_value",
)  # fmt: skip
COLUMNS = (
    "run", "set_label", "subset", "selection", "kind", "editor", "prompt_class", "prompt",
    "quantity", "statistic", "unit", "value", "ci_lo", "ci_hi", "n_pairs", "n_local",
    "n_inputs", "n_clusters", "b", "seed", "level", "cluster_kind", "tag", "weights_sha256",
    "cut_refpx", "cut_a_pct", "guard_w_refpx", "eval_file", "eval_sha256", "scorer_file",
    "scorer_sha256", "scorer_head_sha256", "manifest_sha256", "cells_file", "cells_sha256",
    "rule",
)  # fmt: skip


# ---- the definition -------------------------------------------------------------------------
def flags(d_refpx, has_value, a_pct, w_refpx, has_w, cut: float) -> dict[str, np.ndarray]:
    """Partition edits into changed and four disjoint groups below the threshold."""
    d = np.asarray(d_refpx, dtype=float)
    a = np.asarray(a_pct, dtype=float)
    w = np.asarray(w_refpx, dtype=float)
    has_value = np.asarray(has_value, dtype=bool)
    has_w = np.asarray(has_w, dtype=bool)
    with np.errstate(invalid="ignore"):
        changed = (~has_value) | (d >= cut)
        read = has_w & (w <= GUARD_W)
        w_above = has_w & (w > GUARD_W)
        flagged = a >= FA_AREA_PCT
    below = ~changed
    return {
        "changed": changed,
        "local": below & read & flagged,
        "read_not_flagged": below & read & ~flagged,
        "not_read_w_above": below & w_above,
        "not_read_no_w": below & ~has_w,
    }


def counts(f: Mapping[str, np.ndarray], mask: np.ndarray) -> dict:
    """The counts of one group of pairs; refuses unless they partition it."""
    n = {k: int((f[k] & mask).sum()) for k in f}
    out = {
        "n_changed": n["changed"],
        "n_below_cut": int((~f["changed"] & mask).sum()),
        "n_local": n["local"],
        "n_not_read_w_above": n["not_read_w_above"],
        "n_not_read_no_w": n["not_read_no_w"],
    }
    parts = n["local"] + n["read_not_flagged"] + n["not_read_w_above"] + n["not_read_no_w"]
    if out["n_changed"] + out["n_below_cut"] != int(mask.sum()) or parts != out["n_below_cut"]:
        raise tables.RuleError("the flags do not partition the pairs (a bug of this script)")
    return out


# ---- the second parser ----------------------------------------------------------------------
def read_text_floats(path: str | Path, column: str, population: Sequence[str]) -> np.ndarray:
    """One column of a score file for every population pair, in population order, read as
    text and converted with float() (the parser of pandas may round the last digit). The
    LAST row per pair counts, as in the writer's readers. An empty cell is NaN."""
    df = pd.read_csv(path, usecols=[*ID_COLUMNS, column], dtype=str, keep_default_na=False)
    have, _ = tables._last_value_rows(df, population, str(path))
    out = np.empty(len(have), dtype=float)
    for i, (pid, text) in enumerate(zip(have.index, have[column], strict=True)):
        s = str(text).strip()
        try:
            out[i] = float(s) if s else math.nan
        except ValueError as exc:
            raise tables.RuleError(f"{path}: {column} of {pid} is no number for float()") from exc
    return out


def _decisions(d: np.ndarray, a: np.ndarray, w: np.ndarray, cut: float) -> dict[str, np.ndarray]:
    with np.errstate(invalid="ignore"):
        return {
            "D defined": np.isfinite(d),
            "D at or above the cut": d >= cut,
            "w defined": np.isfinite(w),
            "w at most the guard": w <= GUARD_W,
            "a at or above its cut": a >= FA_AREA_PCT,
        }


def check_parsers(
    pair_ids: Sequence[str],
    writer: tuple[np.ndarray, np.ndarray, np.ndarray],
    text: tuple[np.ndarray, np.ndarray, np.ndarray],
    cut: float,
    what: str,
) -> None:
    """D, a and w as the writer parsed them and as float() parses them (each a triple
    d_refpx, a_pct, w_refpx) give the same decisions for every pair."""
    mine, other = _decisions(*writer, cut), _decisions(*text, cut)
    for name in mine:
        differ = mine[name] != other[name]
        if differ.any():
            ids = [p for p, x in zip(pair_ids, differ, strict=True) if x]
            raise tables.RuleError(
                f"{what}: the two parsers (pandas, float()) disagree on '{name}' for {len(ids)} "
                f"pair(s) (first: {ids[:3]}); a value would move across a cut"
            )


# ---- the cells file of the final tables -----------------------------------------------------
def read_cells(cells_csv: str | Path) -> pd.DataFrame:
    cells = pd.read_csv(cells_csv, dtype=str, keep_default_na=False)
    lacking = [c for c in CELLS_NEEDED if c not in cells.columns]
    if lacking:
        raise tables.RuleError(
            f"{cells_csv}: the columns {lacking} are missing; the cells file of the final tables "
            "is written with the scorer files of the runs"
        )
    return cells


def _single(rows: pd.DataFrame, column: str, what: str) -> str:
    values = sorted(set(rows[column]))
    if len(values) != 1:
        raise tables.RuleError(f"{what}: {len(values)} values of {column}, one is needed")
    return values[0]


def _number(text: str, column: str, what: str, kind=float):
    try:
        return kind(text)
    except ValueError as exc:
        raise tables.RuleError(f"{what}: {column} is no number") from exc


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or a == b


def table_cut(rows: pd.DataFrame, what: str) -> float:
    """The cut of the tables, as float() reads it, and the bootstrap of the rule."""
    if (
        _number(_single(rows, "b", what), "b", what, int) != tables.B
        or _number(_single(rows, "seed", what), "seed", what, int) != tables.BOOT_SEED
    ):
        raise tables.RuleError(
            f"{what}: the tables were written with another bootstrap than B {tables.B}, seed "
            f"{tables.BOOT_SEED}"
        )
    cut = _number(_single(rows, "cut_refpx", what), "cut_refpx", what)
    if not math.isfinite(cut):
        raise tables.RuleError(f"{what}: cut_refpx is not a finite number")
    return cut


def cross_check(
    cells: pd.DataFrame, run: str, mine: Mapping[tuple, tuple[float, float, float, int]], what: str
) -> None:
    """The share of changed edits of every cell equals the row of the cells file: value,
    both ends of the interval (exactly, NaN equal to NaN) and n_pairs, and the cells are
    the same in both."""
    rows = cells[(cells["run"] == run) & (cells["quantity"] == "share_changed")]
    theirs: dict[tuple, dict] = {}
    for r in rows.to_dict("records"):
        key = tuple(r[k] for k in CELL_KEY)
        if key in theirs:
            raise tables.RuleError(f"{what}: the cell {key} has two rows of share_changed")
        theirs[key] = r
    if set(theirs) != set(mine):
        raise tables.RuleError(
            f"{what}: the cells of share_changed are not the cells of this script (only in the "
            f"cells file: {sorted(set(theirs) - set(mine))[:3]}; only here: "
            f"{sorted(set(mine) - set(theirs))[:3]})"
        )
    for key, (value, lo, hi, n) in mine.items():
        r = theirs[key]
        wrong = [
            column
            for column, got in (("value", value), ("ci_lo", lo), ("ci_hi", hi))
            if not _same(_number(r[column], column, what), got)
        ]
        if _number(r["n_pairs"], "n_pairs", what, int) != n:
            wrong.append("n_pairs")
        if wrong:
            raise tables.RuleError(
                f"{what}: share_changed of the cell {dict(zip(CELL_KEY, key, strict=True))} "
                f"differs from the cells file in {wrong}: the D, the cut, the population or "
                "the draws are not those of the tables"
            )


# ---- the record of the ranges of w ----------------------------------------------------------
def check_record_header(record: Mapping, path: Path, tag: str, weights: str, head: str) -> None:
    for key, want in (("tag", tag), ("weights_sha256", weights), ("head_sha256_of_the_file", head)):
        if record.get(key) != want:
            raise tables.RuleError(
                f"{path}: the record of the ranges of w names the {key} {record.get(key)!r}, "
                f"not {want!r}"
            )


def check_ranges(record: Mapping, path: Path, spec: tables.RunSpec, edits: pd.DataFrame) -> None:
    """Per subset and prompt class, over ALL edits of the run: the edits with w at most the
    guard, above it and without w, and the edits, equal the record of the ranges of w."""
    got = (record.get("runs") or {}).get(spec.run)
    if got is None:
        raise tables.RuleError(f"{path}: no record of the ranges of w for the run {spec.run}")
    cells = {(c.get("subset"), c.get("prompt_class")): c for c in got.get("cells", [])}
    w = edits["w_refpx"].to_numpy(dtype=float)
    has_w = edits["has_w"].to_numpy(dtype=bool)
    with np.errstate(invalid="ignore"):
        read, above = has_w & (w <= GUARD_W), has_w & (w > GUARD_W)
    for subset in spec.subsets:
        in_subset = tables.subset_mask(edits, subset).to_numpy(dtype=bool)
        for cls in CLASSES:
            m = in_subset & (
                np.ones(len(edits), dtype=bool) if cls == "all"
                else (edits["prompt_class"] == cls).to_numpy(dtype=bool))  # fmt: skip
            mine = {"n_edits": int(m.sum()), "up_to_1": int((m & read).sum()),
                    "above_1": int((m & above).sum()), "no_w": int((m & ~has_w).sum())}  # fmt: skip
            c = cells.get((subset, cls))
            try:
                theirs = {"n_edits": c["n_edits"], "up_to_1": c["n_up_to_1"],
                          "above_1": c["n_1_to_3"] + c["n_above_3"], "no_w": c["n_no_w"]}  # fmt: skip
            except (KeyError, TypeError) as exc:
                raise tables.RuleError(
                    f"{path}: the record of the ranges of w has no complete cell {spec.run}, "
                    f"{subset}, {cls}"
                ) from exc
            if mine != theirs:
                raise tables.RuleError(
                    f"{path}: the counts of w of {spec.run}, {subset}, {cls} differ from the "
                    f"record of the ranges of w in {[k for k in mine if mine[k] != theirs[k]]}"
                )


# ---- one run --------------------------------------------------------------------------------
def cells_of(
    pop: pd.DataFrame, meta: Mapping, spec: tables.RunSpec
) -> list[tuple[dict, pd.DataFrame]]:
    """The cells for which run_tables writes rows, in its order, each with its pairs in the
    order of run_tables (sorted by pair id): every subset, editor (editor_order), prompt
    class, prompt "all" and every prompt of the class; then the reference group."""
    edits = pop[pop["kind"] == "edit"]
    order = tables.editor_order(sorted(set(edits["editor"])))
    classes = [c for c in tables.CLASS_PREFIX if meta["prompts"][c]]
    out = []
    for subset in spec.subsets:
        in_subset = edits[tables.subset_mask(edits, subset)]
        where = {"subset": subset, "selection": spec.selection[subset]}
        for editor in order:
            of_editor = in_subset[in_subset["editor"] == editor]
            for cls in classes:
                of_class = of_editor[of_editor["prompt_class"] == cls]
                for prompt in ("all", *meta["prompts"][cls]):
                    sub = of_class if prompt == "all" else of_class[of_class["prompt"] == prompt]
                    head = {**where, "kind": "edit", "editor": editor, "prompt_class": cls,
                            "prompt": prompt}  # fmt: skip
                    out.append((head, sub))
    if spec.reference:
        head = {"subset": "all", "selection": spec.selection["all"], "kind": "reference",
                "editor": tables.REFERENCE_PROVIDER, "prompt_class": tables.REFERENCE_CLASS,
                "prompt": "all"}  # fmt: skip
        out.append((head, pop[pop["kind"] == "reference"]))
    return out


def statistics(sub: pd.DataFrame) -> dict[str, tuple[float, float, float]]:
    """share_local and share_changed of one cell, with the writer's statistic and draws."""
    return tables.cell_statistics(
        {
            QUANTITY: (sub["local"].to_numpy(dtype=float), tables._mean),
            "share_changed": (sub["changed"].to_numpy(dtype=float), tables._mean),
        },
        sub["cluster"].to_numpy(),
        tables.B,
        tables.BOOT_SEED,
    )


def row_of(
    head: Mapping, sub: pd.DataFrame, stat: tuple[float, float, float], prov: Mapping
) -> dict:
    value, lo, hi = stat
    return {
        **prov,
        **head,
        "quantity": QUANTITY,
        "statistic": "share",
        "unit": "share",
        "value": value,
        "ci_lo": lo,
        "ci_hi": hi,
        "n_pairs": len(sub),
        "n_local": int(sub["local"].sum()),
        "n_inputs": int(sub["input_path"].nunique()),
        "n_clusters": int(sub["cluster"].nunique()),
    }


def provenance(*, run, label, cluster_kind, tag, weights, cut, eval_csv, scorer, manifest_sha,
               cells_csv) -> dict:  # fmt: skip
    ev, sc, ce = ranges._named(eval_csv), ranges._named(scorer.file), ranges._named(cells_csv)
    return {
        "run": run, "set_label": label, "b": tables.B, "seed": tables.BOOT_SEED,
        "level": tables.LEVEL, "cluster_kind": cluster_kind, "tag": tag, "weights_sha256": weights,
        "cut_refpx": cut, "cut_a_pct": FA_AREA_PCT, "guard_w_refpx": GUARD_W,
        "eval_file": ev["path"], "eval_sha256": ev["sha256"], "scorer_file": sc["path"],
        "scorer_sha256": sc["sha256"], "scorer_head_sha256": scorer.head_sha256,
        "manifest_sha256": manifest_sha, "cells_file": ce["path"], "cells_sha256": ce["sha256"],
        "rule": RULE,
    }  # fmt: skip


def inputs_of(manifest: Path, eval_csv: Path, scorer_csv: Path) -> dict:
    return {
        "manifest": ranges._named(manifest),
        "eval_file": ranges._named(eval_csv),
        "eval_sidecar": ranges._named(tables.sidecar_path(eval_csv)),
        "scorer_file": ranges._named(scorer_csv),
        "scorer_sidecar": ranges._named(tables.sidecar_path(scorer_csv)),
    }


def resolve(eval_csv: Path, scorer_csv: Path, tag: str, weights: str, head: str):
    """The checkpoint of the D file and the head of the scorer file, as the writer checks
    them (the scorer's matcher is the matcher of the D file)."""
    checkpoint = tables.resolve_checkpoint(eval_csv, expect_tag=tag, expect_sha256=weights)
    scorer = tables.resolve_scorer(
        scorer_csv, expect_tag=tag, expect_weights_sha256=weights, expect_head_sha256=head,
        matcher=checkpoint.matcher,
    )  # fmt: skip
    return checkpoint, scorer


def per_pair(frame: pd.DataFrame, eval_csv: Path, scorer_csv: Path, cut: float, what: str):
    """The flags of every pair of ``frame`` (joined with the writer's readers), after the
    check that float() gives the same decisions as the writer's parser."""
    ids = list(frame["pair_id"])
    text = (
        read_text_floats(eval_csv, "value", ids) * tables.REFPX,  # as read_scores: value * REFPX
        read_text_floats(scorer_csv, "value", ids),
        read_text_floats(scorer_csv, ranges.W_COLUMN, ids),
    )
    writer = tuple(frame[c].to_numpy(dtype=float) for c in ("d_refpx", "a_pct", "w_refpx"))
    check_parsers(ids, writer, text, cut, what)
    return flags(frame["d_refpx"], frame["has_value"], frame["a_pct"], frame["w_refpx"],
                 frame["has_w"], cut)  # fmt: skip


def run_local(
    spec: tables.RunSpec,
    *,
    tag: str,
    weights_sha256: str,
    head_sha256: str,
    wordings: Mapping[str, str],
    cells_csv: Path,
    cells: pd.DataFrame,
    record: Mapping,
    record_path: Path,
) -> tuple[list[dict], dict, float]:
    """The rows of one run, its block of the json record, and its cut."""
    run, root = spec.run, paths.runs_root()
    manifest = root / run / "manifest.jsonl"
    eval_csv = root / run / "_eval" / f"eval_geowarp_{tag}.csv"
    scorer_csv = root / run / "_eval" / f"eval_scorer_{tag}.csv"
    for f in (manifest, eval_csv, scorer_csv):
        if not f.is_file():
            raise tables.RuleError(f"{f}: file not found")
    # 1. the population and the guards of the writer, and the files of the tables
    pop = tables.read_population(manifest, spec, wordings=wordings)
    tables.check_inputs(pop, spec)
    checkpoint, scorer = resolve(eval_csv, scorer_csv, tag, weights_sha256, head_sha256)
    tables.check_scored_manifest(eval_csv, manifest, legacy=checkpoint.legacy)
    tables.check_scored_manifest(scorer_csv, manifest, legacy=False)
    ranges.require_files_of_the_tables(cells_csv, run, tag, manifest, scorer_csv)
    what = f"{cells_csv} (run {run})"
    rows_of_run = cells[cells["run"] == run]
    if _single(rows_of_run[rows_of_run["quantity"] == "D"], "source_sha256", what) != file_sha256(
        eval_csv
    ):
        raise tables.RuleError(
            f"{eval_csv} is not the D file the tables in {cells_csv} were written from "
            "(source_sha256 of its D rows)"
        )
    # 3. the cut of the tables, not recomputed
    cut = table_cut(rows_of_run, what)
    # 2. D, a and w by the writer's readers, joined as run_tables joins them
    meta = dict(pop.attrs)  # a join does not keep attrs
    ids = list(pop["pair_id"])
    pop = pop.join(tables.read_scores(eval_csv, checkpoint.metric, ids), on="pair_id")
    pop = pop.join(tables.read_scorer_values(scorer_csv, ids), on="pair_id")
    pop["has_w"] = pop["has_w"].astype(bool)
    # 4. and 5. the second parser, then the flags
    for k, v in per_pair(pop, eval_csv, scorer_csv, cut, what).items():
        pop[k] = v
    edits = pop[pop["kind"] == "edit"]
    # 8. the counts of w against the record of the ranges (counts only, before any share)
    check_ranges(record, record_path, spec, edits)
    # 6. and 7. the cells, and the cross-check of the share of changed edits
    prov = provenance(
        run=run, label=spec.label, cluster_kind=spec.scene_kind, tag=tag,
        weights=checkpoint.weights_sha256, cut=cut, eval_csv=eval_csv, scorer=scorer,
        manifest_sha=file_sha256(manifest), cells_csv=cells_csv,
    )  # fmt: skip
    rows, changed = [], {}
    for head, sub in cells_of(pop, meta, spec):
        stats = statistics(sub)
        changed[tuple(({"run": run, **head})[k] for k in CELL_KEY)] = (*stats["share_changed"], len(sub))  # fmt: skip
        rows.append(row_of(head, sub, stats[QUANTITY], prov))
    cross_check(cells, run, changed, what)
    f = {k: edits[k].to_numpy(dtype=bool) for k in
         ("changed", "local", "read_not_flagged", "not_read_w_above", "not_read_no_w")}  # fmt: skip
    pooled = []
    for subset in spec.subsets:
        in_subset = tables.subset_mask(edits, subset).to_numpy(dtype=bool)
        for cls in CLASSES:
            m = in_subset & (
                np.ones(len(edits), dtype=bool) if cls == "all"
                else (edits["prompt_class"] == cls).to_numpy(dtype=bool))  # fmt: skip
            pooled.append({"subset": subset, "prompt_class": cls, "n_edits": int(m.sum()),
                           **counts(f, m)})  # fmt: skip
    block = {"label": spec.label, "inputs": inputs_of(manifest, eval_csv, scorer_csv),
             "cells": pooled}  # fmt: skip
    return rows, block, cut


def build(
    runs: Sequence[str],
    *,
    tag: str,
    weights_sha256: str,
    head_sha256: str,
    cells_csv: Path,
    record_path: Path,
) -> tuple[list[dict], dict, list[str]]:
    if len(set(runs)) != len(runs):
        raise tables.RuleError(f"a run is named twice in {list(runs)}")
    for run in runs:
        if run not in tables.RUNS:
            raise tables.RuleError(f"unknown run {run!r}: no rule places it")
    for f in (cells_csv, record_path):
        if not Path(f).is_file():
            raise tables.RuleError(f"{f}: file not found")
    record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    check_record_header(record, Path(record_path), tag, weights_sha256, head_sha256)
    cells = read_cells(cells_csv)
    wordings = tables.current_wordings()
    rows: list[dict] = []
    per_run: dict[str, dict] = {}
    cuts: set[float] = set()
    for run in runs:
        r, block, cut = run_local(
            tables.RUNS[run], tag=tag, weights_sha256=weights_sha256, head_sha256=head_sha256,
            wordings=wordings, cells_csv=Path(cells_csv), cells=cells, record=record,
            record_path=Path(record_path),
        )  # fmt: skip
        rows += r
        per_run[run] = block
        cuts.add(cut)
    if len(cuts) != 1:
        raise tables.RuleError(
            f"{cells_csv}: the runs hold {len(cuts)} cuts; one cut holds for all sets"
        )
    rec = {
        "what": "the column Local of the editor tables: per run, subset and prompt class, the "
        "edits pooled over the editors (one row per cell with its interval is in the csv)",
        "note": (
            "local: not changed (D defined and below the cut), w defined and at most "
            "guard_w_refpx, a at or above cut_a_pct; not read: not changed and w above "
            "guard_w_refpx or not defined; edits only, no reference group, never per editor"
        ),
        "cut_refpx": cuts.pop(),
        "cut_a_pct": FA_AREA_PCT,
        "guard_w_refpx": GUARD_W,
        "tag": tag,
        "weights_sha256": weights_sha256,
        "head_sha256": head_sha256,
        "runs": per_run,
        "cells_file": ranges._named(cells_csv),
        "ranges_record": ranges._named(record_path),
        "rule": RULE,
        "written_by": "scripts/scorer_local_column.py",
    }
    lines = [
        f"{run} {c['subset']} {c['prompt_class']}: {c['n_edits']} edits; below the cut and not "
        f"read: w above the guard {c['n_not_read_w_above']}, no w {c['n_not_read_no_w']}"
        for run, block in per_run.items()
        for c in block["cells"]
    ]
    return rows, rec, lines


# ---- the held-out relights ------------------------------------------------------------------
def relight_scenes(manifest: Path) -> dict[str, tuple[str, str]]:
    """pair id -> (scene, input path) of the held-out relights. read_relight_population
    checks the scenes but returns the pair ids only."""
    out = {}
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                path = str(r["input"]["path"]).replace("\\", "/")
                out[str(r["pair_id"])] = (tables.scene_of(RELIGHT_SCENE_KIND, path), path)
    return out


def relight_views(groups_file: Path, scenes: set[str]) -> dict[str, str]:
    """scene -> its view group in the grouping file; every relight scene must have one."""
    if not Path(groups_file).is_file():
        raise tables.RuleError(f"{groups_file}: file not found")
    data = json.loads(Path(groups_file).read_text(encoding="utf-8"))
    views = {s: str(v["view"]) for s, v in data["scenes"].items()}
    missing = sorted(scenes - set(views))
    if missing:
        raise tables.RuleError(
            f"{groups_file}: no view for the relight scene(s) {', '.join(missing)}"
        )
    n = data.get("n_view_groups")
    if n is not None and n != len(set(views.values())):
        raise tables.RuleError(
            f"{groups_file}: n_view_groups {n}, but its scenes name {len(set(views.values()))} views"
        )
    return {s: views[s] for s in scenes}


def _repo_named(path: Path) -> dict:
    """Path (relative to the repository where it lies inside) and sha256 of a config file."""
    p = Path(path).resolve()
    try:
        name = p.relative_to(Path(__file__).resolve().parents[1]).as_posix()
    except ValueError:
        name = p.name
    return {"path": name, "sha256": file_sha256(p)}


def build_relights(
    *, tag: str, weights_sha256: str, head_sha256: str, cells_csv: Path
) -> tuple[list[dict], dict, list[str]]:
    """Pool all held-out relights and bootstrap over the views in RELIGHT_GROUPS."""
    run_dir = paths.runs_root() / tables.RELIGHT_RUN
    manifest = run_dir / "manifest.jsonl"
    eval_csv = run_dir / "_eval" / f"eval_geowarp_{tag}.csv"
    scorer_csv = run_dir / "_eval" / f"eval_scorer_{tag}.csv"
    for f in (cells_csv, manifest, eval_csv, scorer_csv):
        if not Path(f).is_file():
            raise tables.RuleError(f"{f}: file not found")
    cells = read_cells(cells_csv)
    what = str(cells_csv)
    if _single(cells, "tag", what) != tag:
        raise tables.RuleError(
            f"{cells_csv}: the tag is {_single(cells, 'tag', what)!r}, not {tag!r}"
        )
    cut = table_cut(cells, what)
    checkpoint, scorer = resolve(eval_csv, scorer_csv, tag, weights_sha256, head_sha256)
    ids, manifest_sha, _ = tables.read_relight_population(
        manifest, pinned_sha256=tables.RELIGHT_MANIFEST_SHA256
    )
    if manifest_sha != _single(cells, "cut_manifest_sha256", what):
        raise tables.RuleError(
            f"{manifest} is not the relight manifest of the cut (cut_manifest_sha256 of {cells_csv})"
        )
    if file_sha256(eval_csv) != _single(cells, "cut_sha256", what):
        raise tables.RuleError(
            f"{eval_csv} is not the D file of the cut of the tables (cut_sha256 of {cells_csv})"
        )
    tables.check_scored_manifest(eval_csv, manifest, legacy=checkpoint.legacy)
    tables.check_scored_manifest(scorer_csv, manifest, legacy=False)
    scenes = relight_scenes(manifest)
    ids = sorted(ids)
    views = relight_views(RELIGHT_GROUPS, {scenes[p][0] for p in ids})
    frame = pd.DataFrame({
        "pair_id": ids,
        "cluster": [views[scenes[p][0]] for p in ids],
        "input_path": [scenes[p][1] for p in ids],
    })  # fmt: skip
    frame = frame.join(tables.read_scores(eval_csv, checkpoint.metric, ids), on="pair_id")
    frame = frame.join(tables.read_scorer_values(scorer_csv, ids), on="pair_id")
    frame["has_w"] = frame["has_w"].astype(bool)
    f = per_pair(frame, eval_csv, scorer_csv, cut, what)
    for k, v in f.items():
        frame[k] = v
    n_cut = _number(_single(cells, "cut_n_relights", what), "cut_n_relights", what, int)
    n_cut += _number(_single(cells, "cut_n_no_value", what), "cut_n_no_value", what, int)
    if len(ids) != n_cut:
        raise tables.RuleError(
            f"{what}: {len(ids)} relights, the cut was read on cut_n_relights + cut_n_no_value "
            f"= {n_cut}"
        )
    want = _number(_single(cells, "cut_relight_share", what), "cut_relight_share", what)
    if not _same(float(f["changed"].mean()), want):
        raise tables.RuleError(
            f"{what}: the share of changed relights differs from cut_relight_share; the D or "
            "the cut are not those of the tables"
        )
    stats = statistics(frame)
    head = {"subset": "all", "selection": RELIGHT_SELECTION, "kind": RELIGHT_KIND, "editor": "",
            "prompt_class": tables.REFERENCE_CLASS, "prompt": "all"}  # fmt: skip
    prov = provenance(
        run=tables.RELIGHT_RUN, label=RELIGHT_LABEL, cluster_kind=RELIGHT_CLUSTER_KIND, tag=tag,
        weights=checkpoint.weights_sha256, cut=cut, eval_csv=eval_csv, scorer=scorer,
        manifest_sha=manifest_sha, cells_csv=cells_csv,
    )  # fmt: skip
    rows = [row_of(head, frame, stats[QUANTITY], prov)]
    n = {"n_relights": len(ids), **counts(f, np.ones(len(ids), dtype=bool))}
    rec = {
        "what": "the level of the column Local on the held-out relights: all of them in one "
        "cell, the bootstrap over their views (groups_file; issue 23, comment of 2026-12-05; the "
        "row with its interval is in the csv)",
        "note": (
            "local: not changed (D defined and below the cut), w defined and at most "
            "guard_w_refpx, a at or above cut_a_pct; not read: not changed and w above "
            "guard_w_refpx or not defined; from the stored scores, nothing scored again"
        ),
        "cut_refpx": cut,
        "cut_a_pct": FA_AREA_PCT,
        "guard_w_refpx": GUARD_W,
        "tag": tag,
        "weights_sha256": weights_sha256,
        "head_sha256": head_sha256,
        "inputs": {
            **inputs_of(manifest, eval_csv, scorer_csv),
            "groups_file": _repo_named(RELIGHT_GROUPS),
        },
        "cells_file": ranges._named(cells_csv),
        **n,
        "rule": RULE,
        "written_by": "scripts/scorer_local_column.py",
    }
    lines = [
        f"{tables.RELIGHT_RUN}: {n['n_relights']} relights; below the cut and not read: w above "
        f"the guard {n['n_not_read_w_above']}, no w {n['n_not_read_no_w']}"
    ]
    return rows, rec, lines


# ---- the files and the command line ---------------------------------------------------------
def write_outputs(csv_path: Path, json_path: Path, rows: Sequence[Mapping], rec: Mapping) -> None:
    """The csv, then the json that names its sha256; both or none."""
    tables.check_rows(csv_path.name, rows, COLUMNS)
    parts = [p.with_name(p.name + ".part") for p in (csv_path, json_path)]
    written: list[Path] = []
    try:
        tables.write_csv(parts[0], rows, COLUMNS)
        parts[0].rename(csv_path)
        written.append(csv_path)
        rec = {**rec, "csv_file": ranges._named(csv_path)}
        parts[1].write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
        parts[1].rename(json_path)
    except BaseException:
        for p in (*parts, *written):
            p.unlink(missing_ok=True)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    root = paths.runs_root()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", default=None,
                    help=f"default: {' '.join(tables.DEFAULT_RUNS)}")  # fmt: skip
    ap.add_argument("--tag", required=True)
    ap.add_argument("--expect-weights-sha256", required=True)
    ap.add_argument("--expect-head-sha256", required=True)
    ap.add_argument("--cells", default=None, help="the cells file of the final editor tables")
    ap.add_argument("--ranges-record", default=None, help="the record of the ranges of w")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--held-out-relights", action="store_true",
                    help="ONLY the level on the held-out relights (multilum_relight_test)")  # fmt: skip
    args = ap.parse_args(argv)
    tables_dir = root / "geowarp" / "editor_tables"
    cells = Path(args.cells or tables_dir / "final" / f"editor_cells_{args.tag}.csv")
    out_dir = Path(args.out_dir or tables_dir / "added_local")
    stem = f"local_relights_{args.tag}" if args.held_out_relights else f"local_{args.tag}"
    outs = (out_dir / f"{stem}.csv", out_dir / f"{stem}.json")
    for out in outs:
        if out.exists():
            print(f"refused: {out} exists (a record is written once)")
            return 1
    weights, head = args.expect_weights_sha256, args.expect_head_sha256
    try:
        if args.held_out_relights:
            if args.runs is not None or args.ranges_record is not None:
                raise tables.RuleError(
                    "--held-out-relights reads the held-out relights only; it takes no --runs "
                    "and no --ranges-record"
                )
            rows, rec, lines = build_relights(
                tag=args.tag, weights_sha256=weights, head_sha256=head, cells_csv=cells
            )
        else:
            record = Path(
                args.ranges_record
                or tables_dir
                / "added_whole_picture_ranges"
                / f"whole_picture_ranges_{args.tag}.json"
            )
            rows, rec, lines = build(
                list(args.runs or tables.DEFAULT_RUNS), tag=args.tag, weights_sha256=weights,
                head_sha256=head, cells_csv=cells, record_path=record,
            )  # fmt: skip
        write_outputs(*outs, rows, rec)
    except (tables.RuleError, FileNotFoundError) as exc:
        print(f"refused: {exc}")
        return 1
    for line in lines:  # counts only: no share, never per editor
        print(line)
    for out in outs:
        print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
