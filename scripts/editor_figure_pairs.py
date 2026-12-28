"""The pairs of the figure of real edits in thesis section 5.4, picked by a rule. CPU only.

The selection rule was fixed before inspecting the candidate pairs.

* Population: the edits of ONE edit set under ONE geometry-preserving prompt, every editor
  pooled (``RULE``: the HoliCity edit set and the prompt that asks for a new material on
  every surface). An edit without D (no confident pixel) has no reading to print: it is
  counted and belongs to no group.
* Readings per edit, read exactly as the editor tables read them
  (scripts/geowarp_editor_tables.py): D, the median displacement in ref-px, and u_out from
  the GeoWarp eval file; the local area a in percent of the frame and the whole-picture move
  w in ref-px from the scorer file. The cut of D is the cut of the final editor tables (read
  from their cells file); a counts as flagged at or above ``A_CUT_PCT``.
* Four slots. Each has a group and a target; the candidates are the edits of the group in
  the order of their distance to the target, ties to the smaller pair id (distances that
  agree to nine decimals are a tie: the two middle members of an even group always are).
    A  D below the cut and a below 0.5 %; target: the group's median of D.
    B  D at or above the cut (every edit that counts as changed); target: the group's
       median of D.
    C  the group of B; target: the group's 90th percentile of D.
    D  D below the cut, w up to 1 ref-px and a at or above 0.5 %; target: the group's
       median of a. (Up to 1 ref-px is the range in which a was reliable on development data.)
* The first candidate of an earlier slot is not listed in a later one. A group that is empty
  under the one prompt is filled from all preserving prompts of the set by the same rule,
  and the record says so.
* The record lists the first ``N_CANDIDATES`` candidates per slot. The panel shows the first
  candidate that is usable as a picture; for slot D, the first on which a local change is
  visible (the scorer's reading is not the truth; a content-only false alarm is possible).
  The caption says how many candidates were passed over.
* Slot D, and slot A through its bound on a, read the head named in ``RULE``. After a switch
  of the scorer the pick is made again by the same rule, under new pins and a new tag.

The script prints counts only; the pair ids are in the record.

    .venv/Scripts/python.exe scripts/editor_figure_pairs.py

Output: one json (default runs/geowarp/editor_tables/figure_pairs/
figure_pairs_<tag>_r<RECORD_VERSION>.json, never overwritten). Per candidate: pair id, editor,
prompt, the four readings, LPIPS between input and output (from the panel file of the final
tables; it is printed beside the readings and picks nothing), the input and the output file
with input.crop and output.resample_box. A panel shows both images as every
metric reads them: gconbench.metrics._image.load_rgb_uint8 applies the crop and the box.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geowarp_editor_tables as tables
import scorer_whole_picture_ranges as ranges
from gconbench.eval.population import file_sha256
from gconbench.utils import paths


@dataclass(frozen=True)
class Rule:
    """The pins of one pick: the set, the prompt, and the files the readings come from."""

    run: str
    prompt: str
    tag: str
    weights_sha256: str
    head_sha256: str
    scorer_file_sha256: str


RULE = Rule(
    run="holicity_test",
    prompt="pre_material_plastic",
    tag="def_s3",
    weights_sha256="7742c1f5684e895ab912af3782e609fabed3c4a4e6e32af02611870226b7f2f2",
    head_sha256="f561be9115896e42514d5e13c722238308d78035eeaab701a49e17650202dde8",
    scorer_file_sha256="9f46f5feab103091a6efbbbae540def74c867f8697e93dfc30c212bf794eaf18",
)
A_CUT_PCT = 0.5  # percent of the frame; a counts as flagged at or above (scorer/floors.py)
W_STILL_REFPX = 1.0  # slot D: w up to this
N_CANDIDATES = 12
TIE_DECIMALS = 9  # two distances (ref-px or percent) that agree this far are a tie
# r1 (2026-12-02 04:17, figure_pairs_def_s3.json): the pick. r2: the same pick, and beside the
# four readings LPIPS between input and output per candidate and its median over the
# population (the editor tables' check that the edit happened; it picks nothing).
RECORD_VERSION = 2
# slot -> (the reading of the target, the quantile of the group that is the target)
SLOTS = {"A": ("d_refpx", 0.5), "B": ("d_refpx", 0.5), "C": ("d_refpx", 0.9), "D": ("a_pct", 0.5)}
PRESERVING = "preserving"
OF_THE_PROMPT = "the prompt of the rule"
OF_THE_CLASS = "all preserving prompts"
D_CELLS_COLUMNS = ("run", "quantity", "source_sha256", "cut_refpx")


def order_by_distance(
    pair_ids: Sequence[str], values: np.ndarray, target: float
) -> list[tuple[str, float]]:
    """(pair id, distance to the target), nearest first, ties to the smaller pair id.

    Distances that agree to ``TIE_DECIMALS`` decimals are a tie. The median of a group with
    an even number of members is the midpoint of its two middle members, so those two are
    always equally near; which of them the last bits of the floats favour depends on how the
    file was parsed and must not decide the order.
    """
    dist = np.abs(np.asarray(values, dtype=float) - float(target))
    return sorted(((str(p), float(x)) for p, x in zip(pair_ids, dist, strict=True)),
                  key=lambda t: (round(t[1], TIE_DECIMALS), t[0]))  # fmt: skip


def group_masks(frame: pd.DataFrame, cut: float) -> dict[str, np.ndarray]:
    """The group of every slot over the rows of ``frame`` (see THE RULE)."""
    has_d = frame["has_value"].to_numpy(dtype=bool)
    has_w = frame["has_w"].to_numpy(dtype=bool)
    d = frame["d_refpx"].to_numpy(dtype=float)
    a = frame["a_pct"].to_numpy(dtype=float)
    w = frame["w_refpx"].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        below = has_d & (d < cut)
        changed = has_d & (d >= cut)
        return {
            "A": below & (a < A_CUT_PCT),
            "B": changed,
            "C": changed,
            "D": below & has_w & (w <= W_STILL_REFPX) & (a >= A_CUT_PCT),
        }


def rows_of_the_tables(
    cells_csv: str | Path, run: str, quantity: str, source: str | Path, what: str
) -> pd.DataFrame:
    """The rows of one quantity of the run in the cells file of the final editor tables.
    Refused unless they name ``source`` (``what`` says which file it is) by its sha256 as
    their one source file."""
    df = pd.read_csv(cells_csv, usecols=list(D_CELLS_COLUMNS), dtype=str, keep_default_na=False)
    rows = df[(df["run"] == run) & (df["quantity"] == quantity)]
    if rows.empty:
        raise tables.RuleError(f"{cells_csv}: no row of the quantity {quantity} of the run {run}")
    sources = sorted(set(rows["source_sha256"]))
    if len(sources) != 1:
        raise tables.RuleError(
            f"{cells_csv}: the rows of {quantity} of the run {run} name {len(sources)} source files"
        )
    if sources[0] != file_sha256(source):
        raise tables.RuleError(
            f"{source} is not the {what} the tables in {cells_csv} were written from"
        )
    return rows


def cut_of_the_tables(cells_csv: str | Path, run: str, eval_csv: str | Path) -> float:
    """The cut of D of the final editor tables, from the rows of the quantity D of the run.
    Refused unless those rows name the GeoWarp eval file at hand by its sha256."""
    rows = rows_of_the_tables(cells_csv, run, "D", eval_csv, "GeoWarp file")
    cuts = sorted(set(rows["cut_refpx"]))
    if len(cuts) != 1:
        raise tables.RuleError(f"{cells_csv}: the rows of D of the run {run} name {len(cuts)} cuts")
    cut = float(cuts[0])
    if not (np.isfinite(cut) and cut > 0):
        raise tables.RuleError(f"{cells_csv}: the cut of the run {run} is {cuts[0]!r}")
    return cut


def _manifest_rows(manifest: str | Path) -> dict[str, dict]:
    rows = {}
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                rows[str(r["pair_id"])] = r
    return rows


def _candidate(rank: int, row: pd.Series, distance: float, manifest_row: Mapping) -> dict:
    inp, out = manifest_row["input"], manifest_row.get("output") or {}
    return {
        "rank": rank,
        "pair_id": row["pair_id"],
        "editor": row["editor"],
        "prompt": row["prompt"],
        "d_refpx": float(row["d_refpx"]),
        "u_out": float(row["u_out"]),
        "a_pct": float(row["a_pct"]),
        "w_refpx": float(row["w_refpx"]) if bool(row["has_w"]) else None,
        "lpips": float(row["lpips"]),
        "distance": distance,
        "input": {"path": str(inp["path"]).replace("\\", "/"), "crop": inp.get("crop")},
        "output": {
            "path": str(out.get("path", "")).replace("\\", "/"),
            "resample_box": out.get("resample_box"),
        },
    }


def _named(path: str | Path) -> dict:
    p = Path(path).resolve()
    try:
        name = "runs/" + p.relative_to(paths.runs_root().resolve()).as_posix()
    except ValueError:
        name = p.name
    return {"path": name, "sha256": file_sha256(p)}


def build(
    rule: Rule,
    *,
    spec: tables.RunSpec,
    manifest: str | Path,
    eval_csv: str | Path,
    scorer_csv: str | Path,
    panel_csv: str | Path,
    cells_csv: str | Path,
    wordings: Mapping[str, str],
    n_candidates: int = N_CANDIDATES,
) -> dict:
    """The record of the pick. Refuses unless every file is the one the rule and the final
    editor tables name."""
    if tables.class_of_prefix(rule.prompt) != PRESERVING:
        raise tables.RuleError(f"the prompt of the rule, {rule.prompt!r}, is no preserving prompt")
    pop = tables.read_population(manifest, spec, wordings=wordings)
    tables.check_inputs(pop, spec)
    ck = tables.resolve_checkpoint(eval_csv, expect_tag=rule.tag, expect_sha256=rule.weights_sha256)
    scorer = tables.resolve_scorer(
        scorer_csv, expect_tag=rule.tag, expect_weights_sha256=rule.weights_sha256,
        expect_head_sha256=rule.head_sha256, matcher=ck.matcher,
    )  # fmt: skip
    if file_sha256(scorer_csv) != rule.scorer_file_sha256:
        raise tables.RuleError(f"{scorer_csv} is not the scorer file pinned in the rule")
    tables.check_scored_manifest(eval_csv, manifest, legacy=False)
    tables.check_scored_manifest(scorer_csv, manifest, legacy=False)
    ranges.require_files_of_the_tables(cells_csv, spec.run, rule.tag, manifest, scorer_csv)
    cut = cut_of_the_tables(cells_csv, spec.run, eval_csv)
    rows_of_the_tables(cells_csv, spec.run, "lpips", panel_csv, "panel file")
    tables.check_panel_manifest_record(panel_csv, manifest)

    edits = pop[pop["kind"] == "edit"].reset_index(drop=True)
    pair_ids = list(edits["pair_id"])
    scores = tables.read_scores(eval_csv, ck.metric, pair_ids)
    local = tables.read_scorer_values(scorer_csv, pair_ids)
    frame = edits[["pair_id", "editor", "prompt_class", "prompt"]].copy()
    for col in ("d_refpx", "has_value", "u_out"):
        frame[col] = scores[col].to_numpy()
    for col in ("a_pct", "w_refpx", "has_w"):
        frame[col] = local[col].to_numpy()
    # LPIPS between input and output, the tables' check that the edit happened: printed
    # beside the four readings, never used to pick
    frame["lpips"] = tables.read_metric_values(panel_csv, tables.LPIPS_METRIC, pair_ids).to_numpy()

    populations = {
        OF_THE_PROMPT: frame[frame["prompt"] == rule.prompt].reset_index(drop=True),
        OF_THE_CLASS: frame[frame["prompt_class"] == PRESERVING].reset_index(drop=True),
    }
    of_prompt = populations[OF_THE_PROMPT]
    if of_prompt.empty:
        raise tables.RuleError(f"{manifest}: no edit under the prompt {rule.prompt!r}")
    masks = {name: group_masks(sub, cut) for name, sub in populations.items()}
    manifest_rows = _manifest_rows(manifest)

    slots: dict[str, dict] = {}
    taken: set[str] = set()
    for slot, (reading, q) in SLOTS.items():
        name = OF_THE_PROMPT if masks[OF_THE_PROMPT][slot].any() else OF_THE_CLASS
        sub = populations[name]
        group = sub[masks[name][slot]]
        target = float(np.quantile(group[reading].to_numpy(dtype=float), q)) if len(group) else None
        ordered = (
            order_by_distance(list(group["pair_id"]), group[reading].to_numpy(dtype=float), target)
            if len(group)
            else []
        )
        by_id = group.set_index("pair_id", drop=False)
        listed = [(p, dist) for p, dist in ordered if p not in taken][:n_candidates]
        slots[slot] = {
            "population": name,
            "n_population": len(sub),
            "n_group": len(group),
            "reading": reading,
            "quantile": q,
            "target": target,
            "candidates": [
                _candidate(i + 1, by_id.loc[p], dist, manifest_rows[p])
                for i, (p, dist) in enumerate(listed)
            ],
        }
        if listed:
            taken.add(listed[0][0])
    return {
        "what": "candidate pairs for the figure of real edits in thesis section 5.4, by rule",
        "note": (
            "picked by the rule in the docstring of scripts/editor_figure_pairs.py; candidates "
            "in the order of the distance to the target, ties to the smaller pair id; the "
            "first candidate of an earlier slot is not listed in a later one."
        ),
        "rule": {
            **dataclasses.asdict(rule),
            "a_cut_pct": A_CUT_PCT,
            "w_still_refpx": W_STILL_REFPX,
            "slots": {k: {"reading": r, "quantile": q} for k, (r, q) in SLOTS.items()},
            "n_candidates": n_candidates,
        },
        "cut_refpx": cut,
        "a_cut_pct": A_CUT_PCT,
        "population": {
            "n_edits": len(of_prompt),
            "n_without_D": int((~of_prompt["has_value"].to_numpy(dtype=bool)).sum()),
            "prompt": rule.prompt,
            "lpips_median": float(np.median(of_prompt["lpips"].to_numpy(dtype=float))),
        },
        "matcher": scorer.matcher,
        "slots": slots,
        "inputs": {
            "manifest": _named(manifest),
            "eval_file": _named(eval_csv),
            "eval_sidecar": _named(tables.sidecar_path(eval_csv)),
            "scorer_file": _named(scorer_csv),
            "scorer_sidecar": _named(tables.sidecar_path(scorer_csv)),
            "panel_file": _named(panel_csv),
            "cells_file": _named(cells_csv),
        },
        "record_version": RECORD_VERSION,
        "written_by": "scripts/editor_figure_pairs.py",
    }


def main(argv: Sequence[str] | None = None) -> int:
    runs = paths.runs_root()
    rule = RULE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cells", default=None, help="the cells file of the final editor tables")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    tables_dir = runs / "geowarp" / "editor_tables"
    cells = Path(args.cells or tables_dir / "final" / f"editor_cells_{rule.tag}.csv")
    name = f"figure_pairs_{rule.tag}_r{RECORD_VERSION}.json"
    out = Path(args.out or tables_dir / "figure_pairs" / name)
    if out.exists():
        print(f"refused: {out} exists (a record is written once)")
        return 1
    try:
        if rule.run not in tables.RUNS:
            raise tables.RuleError(f"unknown run {rule.run!r}: no rule places it")
        rec = build(
            rule,
            spec=tables.RUNS[rule.run],
            manifest=runs / rule.run / "manifest.jsonl",
            eval_csv=runs / rule.run / "_eval" / f"eval_geowarp_{rule.tag}.csv",
            scorer_csv=runs / rule.run / "_eval" / f"eval_scorer_{rule.tag}.csv",
            panel_csv=runs / rule.run / "_eval" / "eval.csv",
            cells_csv=cells,
            wordings=tables.current_wordings(),
        )
    except (tables.RuleError, FileNotFoundError) as exc:
        print(f"refused: {exc}")
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    p = rec["population"]
    print(f"population: {p['n_edits']} edits under {p['prompt']}, {p['n_without_D']} without D")
    for slot, s in rec["slots"].items():
        print(
            f"slot {slot}: group of {s['n_group']} in {s['population']} "
            f"({s['n_population']} edits), {len(s['candidates'])} candidates listed"
        )
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
