"""How many edits of the editor sets carry a whole-picture move, by the size of w. CPU only.

On development data the local area a of the shipped head finds 70 % of the constructed local
violations where the edit itself carries a whole-picture move w of up to 1 ref-px, 19 % between
1 and 3 ref-px and 1 of 707 above 3 ref-px. This script answers one question beside that
finding: how many edits of each editor set lie in each of those ranges of w?

What it reads and what it never reads:

* ONE number per edit, the column ``whole_picture_move_refpx`` of the scorer file of the run
  (runs/<run>/_eval/eval_scorer_<tag>.csv). w is fitted to the matcher's displacement field
  and does not depend on the head. A pair without w (no confident cell) is counted as "no w".
* The column ``value`` (the local area a) is NEVER loaded, so the script cannot relate a to
  w. A breakdown of a by w on the editor sets is a different question and is not answered here.
* The count is per run, subset and prompt class and NEVER per editor: a count per editor
  would order the editors by a number of the scorer.

The population and its guards are those of scripts/geowarp_editor_tables.py (the model edits
of the manifest, the last row per pair, every pair scored, the sidecar names the head and
the weights of the call, the file was scored on the manifest as it stands). In addition the
manifest and the scorer file of every run must be the files the final editor tables were
written from: their sha256 is compared with the cells file of those tables.

    .venv/Scripts/python.exe scripts/scorer_whole_picture_ranges.py --tag def_s3
        --expect-weights-sha256 <sha256 of the weights> --expect-head-sha256 <sha256 of the head>

Output: one json (default runs/geowarp/editor_tables/added_whole_picture_ranges/
whole_picture_ranges_<tag>.json, never overwritten) with the counts and shares per run, subset
and prompt class and the sha256 of every input. The denominator of every share is all edits
of the cell. A value exactly on an edge belongs to the lower range; ``n_on_an_edge`` says how
many edits that concerns.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geowarp_editor_tables as tables
from gconbench.eval.csv_rows import ERROR_PREFIX
from gconbench.eval.population import file_sha256
from gconbench.utils import paths

EDGES = (1.0, 3.0)  # ref-px: the ranges of the development finding
RANGES = ("no_w", "up_to_1", "1_to_3", "above_3")
CLASSES = ("all", "preserving", "changing")
W_COLUMN = "whole_picture_move_refpx"
W_COLUMNS = ("pair_id", "metric", "skipped", "reason", W_COLUMN)  # all that is ever loaded
DEFAULT_RUNS = ("hypersim_test", "holicity_test", "multilum_test")
CELLS_COLUMNS = ("run", "tag", "manifest_sha256", "scorer_sha256", "editors_restriction")


def read_w(scorer_csv: str | Path, population: Sequence[str]) -> np.ndarray:
    """w in ref-px of every population pair, in the order of ``population``; NaN where the
    pair has no w. The LAST row per pair counts (file order). Only W_COLUMNS are loaded.

    Refused: a file whose header is not the one of a scorer file, a row under another metric
    name, a population pair whose last row is not a value row (no row, a skip, an error
    reason), and a w that is neither NaN nor a finite number of at least 0.
    """
    with open(scorer_csv, newline="", encoding="utf-8") as fh:
        header = tuple(next(csv.reader(fh), ()))
    if header != tables.SCORER_EVAL_COLUMNS:
        raise tables.RuleError(
            f"{scorer_csv}: the header is {list(header)}, not the header of a scorer file "
            f"{list(tables.SCORER_EVAL_COLUMNS)}"
        )
    df = pd.read_csv(scorer_csv, usecols=list(W_COLUMNS), dtype=str, keep_default_na=False)
    others = sorted(set(df["metric"]) - {tables.SCORER_METRIC})
    if others:
        raise tables.RuleError(
            f"{scorer_csv}: rows under the metric name(s) {others}; a scorer file holds "
            f"{tables.SCORER_METRIC!r} only"
        )
    have, _ = tables._last_value_rows(df, population, str(scorer_csv))
    errors = have["reason"].astype(str).str.startswith(ERROR_PREFIX)
    if errors.any():
        raise tables.RuleError(
            f"{scorer_csv}: {int(errors.sum())} of {len(have)} pairs of the population are not "
            f"scored (an error reason on their last row; first: {list(have.index[errors][:3])}). "
            "Finish the scoring first"
        )
    w = np.empty(len(have), dtype=float)
    bad: list[str] = []
    for i, (pid, text) in enumerate(zip(have.index, have[W_COLUMN], strict=True)):
        try:  # float(), not the parser of pandas: that one rounds the last digits
            w[i] = float(text) if str(text).strip() else np.nan
        except ValueError:
            w[i] = np.nan
            bad.append(pid)
            continue
        if not (np.isnan(w[i]) or (np.isfinite(w[i]) and w[i] >= 0)):
            bad.append(pid)
    if bad:
        raise tables.RuleError(
            f"{scorer_csv}: {len(bad)} value row(s) hold a w that is neither missing nor a "
            f"finite number of at least 0; first: {bad[:3]}"
        )
    return w


def count(w: np.ndarray) -> dict:
    """Counts and shares of the four ranges over the edits of one cell."""
    lo, hi = EDGES
    w = np.asarray(w, dtype=float)
    n = int(w.size)
    with np.errstate(invalid="ignore"):
        masks = {
            "no_w": np.isnan(w),
            "up_to_1": w <= lo,
            "1_to_3": (w > lo) & (w <= hi),
            "above_3": w > hi,
        }
        on_edge = int(((w == lo) | (w == hi)).sum())
    counts = {name: int(masks[name].sum()) for name in RANGES}
    if sum(counts.values()) != n:
        raise tables.RuleError(f"the ranges do not partition the {n} edits ({counts})")
    out: dict = {"n_edits": n}
    out.update({f"n_{name}": counts[name] for name in RANGES})
    out.update({f"share_{name}": (counts[name] / n if n else float("nan")) for name in RANGES})
    out["n_on_an_edge"] = on_edge
    return out


def require_files_of_the_tables(
    cells_csv: str | Path, run: str, tag: str, manifest: str | Path, scorer_csv: str | Path
) -> None:
    """The manifest and the scorer file are the ones the editor tables were written from: the
    cells file of those tables names both by their sha256 on every row of the run."""
    df = pd.read_csv(cells_csv, usecols=list(CELLS_COLUMNS), dtype=str, keep_default_na=False)
    rows = df[df["run"] == run]
    if rows.empty:
        raise tables.RuleError(f"{cells_csv}: no row of the run {run}")

    def single(column: str) -> str:
        values = sorted(set(rows[column]))
        if len(values) != 1:
            raise tables.RuleError(
                f"{cells_csv}: the run {run} has {len(values)} values of {column}"
            )
        return values[0]

    if single("tag") != tag:
        raise tables.RuleError(
            f"{cells_csv}: the tag of the run {run} is {single('tag')!r}, not {tag!r}"
        )
    if single("editors_restriction"):
        raise tables.RuleError(
            f"{cells_csv}: the tables of the run {run} were restricted to the editors "
            f"{single('editors_restriction')!r}; this count takes every edit of the manifest"
        )
    if single("manifest_sha256") != file_sha256(manifest):
        raise tables.RuleError(
            f"{manifest} is not the manifest the tables in {cells_csv} were written from"
        )
    if single("scorer_sha256") != file_sha256(scorer_csv):
        raise tables.RuleError(
            f"{scorer_csv} is not the scorer file the tables in {cells_csv} were written from"
        )


def _named(path: str | Path) -> dict:
    p = Path(path).resolve()
    try:
        name = "runs/" + p.relative_to(paths.runs_root().resolve()).as_posix()
    except ValueError:
        name = p.name
    return {"path": name, "sha256": file_sha256(p)}


def run_record(
    spec: tables.RunSpec,
    manifest: str | Path,
    scorer_csv: str | Path,
    *,
    tag: str,
    weights_sha256: str,
    head_sha256: str,
    wordings: Mapping[str, str],
    cells_csv: str | Path,
) -> dict:
    """The counts of one run, per subset and prompt class. Refuses on every guard above."""
    pop = tables.read_population(manifest, spec, wordings=wordings)
    tables.check_inputs(pop, spec)
    scorer = tables.resolve_scorer(
        scorer_csv, expect_tag=tag, expect_weights_sha256=weights_sha256,
        expect_head_sha256=head_sha256,
    )  # fmt: skip
    tables.check_scored_manifest(scorer_csv, manifest, legacy=False)
    require_files_of_the_tables(cells_csv, spec.run, tag, manifest, scorer_csv)
    edits = pop[pop["kind"] == "edit"].reset_index(drop=True)
    w = read_w(scorer_csv, list(edits["pair_id"]))
    cells = []
    for subset in spec.subsets:
        in_subset = tables.subset_mask(edits, subset).to_numpy(dtype=bool)
        for cls in CLASSES:
            in_class = np.ones(len(edits), dtype=bool) if cls == "all" else (
                edits["prompt_class"] == cls).to_numpy(dtype=bool)  # fmt: skip
            cells.append({"subset": subset, "prompt_class": cls, **count(w[in_subset & in_class])})
    return {
        "label": spec.label,
        "n_editors": int(edits["editor"].nunique()),
        "matcher": scorer.matcher,
        "cells": cells,
        "inputs": {
            "manifest": _named(manifest),
            "scorer_file": _named(scorer_csv),
            "scorer_sidecar": _named(tables.sidecar_path(scorer_csv)),
        },
    }


def build(
    runs: Sequence[str], *, tag: str, weights_sha256: str, head_sha256: str, cells_csv: str | Path
) -> dict:
    root = paths.runs_root()
    wordings = tables.current_wordings()
    per_run = {}
    for run in runs:
        if run not in tables.RUNS:
            raise tables.RuleError(f"unknown run {run!r}: no rule places it")
        per_run[run] = run_record(
            tables.RUNS[run],
            root / run / "manifest.jsonl",
            root / run / "_eval" / f"eval_scorer_{tag}.csv",
            tag=tag, weights_sha256=weights_sha256, head_sha256=head_sha256,
            wordings=wordings, cells_csv=cells_csv,
        )  # fmt: skip
    return {
        "what": "edits by the size of their whole-picture move w, per run, subset and prompt class",
        "note": (
            "added reading beside the editor tables; reads w only, never the local area a; "
            "never per editor; no interval; the denominator of a share is all edits of the "
            "cell; a value on an edge belongs to the lower range"
        ),
        "edges_refpx": list(EDGES),
        "ranges": list(RANGES),
        "tag": tag,
        "weights_sha256": weights_sha256,
        "head_sha256_of_the_file": head_sha256,
        "runs": per_run,
        "cells_file": _named(cells_csv),
        "written_by": "scripts/scorer_whole_picture_ranges.py",
    }


def main(argv: Sequence[str] | None = None) -> int:
    runs = paths.runs_root()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", default=list(DEFAULT_RUNS))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--expect-weights-sha256", required=True)
    ap.add_argument("--expect-head-sha256", required=True)
    ap.add_argument("--cells", default=None, help="the cells file of the final editor tables")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    tables_dir = runs / "geowarp" / "editor_tables"
    cells = Path(args.cells or tables_dir / "final" / f"editor_cells_{args.tag}.csv")
    out = Path(
        args.out
        or tables_dir / "added_whole_picture_ranges" / f"whole_picture_ranges_{args.tag}.json"
    )
    if out.exists():
        print(f"refused: {out} exists (a record is written once)")
        return 1
    try:
        rec = build(
            args.runs, tag=args.tag, weights_sha256=args.expect_weights_sha256,
            head_sha256=args.expect_head_sha256, cells_csv=cells,
        )  # fmt: skip
    except (tables.RuleError, FileNotFoundError) as exc:
        print(f"refused: {exc}")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    for run, r in rec["runs"].items():
        for c in r["cells"]:
            print(
                f"{run} {c['subset']} {c['prompt_class']}: {c['n_edits']} edits; "
                + "; ".join(
                    f"{name} {c[f'n_{name}']} ({100 * c[f'share_{name}']:.1f} %)" for name in RANGES
                )
                + f"; on an edge {c['n_on_an_edge']}"
            )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
