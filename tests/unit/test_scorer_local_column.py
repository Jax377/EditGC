"""Check the Local column on synthetic manifests and scores.

The editor table writer and the whole-picture range script produce their
records from the same temporary fixtures. This tests the cross-checks
without loading an image, checkpoint or evaluation archive.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts"))

import test_geowarp_editor_tables as tw  # noqa: E402
import test_geowarp_editor_tables_scorer as ts  # noqa: E402

import geowarp_editor_tables as et  # noqa: E402
import scorer_local_column as lc  # noqa: E402
import scorer_whole_picture_ranges as wr  # noqa: E402
from gconbench.scorer import floors  # noqa: E402

NAN = float("nan")
C1, C2 = tw.C1, tw.C2  # C1 is a tuning scene of Hypersim, C2 is not
PRE, CHG = tw.PRE, tw.CHG
# The cut of the toy relights (tw.TWENTY, 0.2 ... 4.0 ref-px): 4.0 ref-px.
# Labels, set by hand: L local, C changed, NA below the cut and w above the guard, NN below the
# cut without w, R below the cut, read and not flagged.
# (editor, prompt, scene, frame, D in ref-px or None, a in percent, w in ref-px or None, label)
HS = [
    ("ed_a", PRE, C1, 0, 1.0, 0.5, 1.0, "L"),  # a and w exactly on their edges
    ("ed_a", PRE, C1, 1, 4.0, 50.0, 0.1, "C"),  # D exactly at the cut
    ("ed_a", PRE, C1, 2, 2.0, 100.0, 1.0000001, "NA"),  # w just above the guard
    ("ed_a", PRE, C1, 3, 2.0, 100.0, None, "NN"),  # no w
    ("ed_a", PRE, C2, 0, None, 100.0, 0.1, "C"),  # no D: changed, never local
    ("ed_a", PRE, C2, 1, 3.0, 0.49, 0.2, "R"),  # a just below its cut
    ("ed_a", CHG, C1, 0, 0.5, 2.0, 0.3, "L"),
    ("ed_a", CHG, C1, 1, 6.0, 0.0, 0.0, "C"),
    ("ed_a", CHG, C1, 2, 3.9, 0.6, 0.9, "L"),
    ("ed_a", CHG, C1, 3, 1.0, 0.0, 0.4, "R"),
    ("ed_a", CHG, C2, 0, 1.5, 5.0, 0.5, "L"),
    ("ed_a", CHG, C2, 1, 12.0, 7.0, None, "C"),
    ("ed_b", PRE, C1, 0, 0.3, 0.0, 0.1, "R"),
    ("ed_b", PRE, C1, 1, 0.4, 0.0, 0.1, "R"),
    ("ed_b", PRE, C1, 2, 5.0, 1.0, 2.0, "C"),
    ("ed_b", PRE, C1, 3, 0.2, 3.0, 0.8, "L"),
    ("ed_b", PRE, C2, 0, 1.0, 0.7, 1.0, "L"),
    ("ed_b", PRE, C2, 1, 1.0, 0.0, 4.0, "NA"),
    ("ed_b", CHG, C1, 0, 7.0, 0.0, 0.1, "C"),
    ("ed_b", CHG, C1, 1, 7.0, 0.0, 0.1, "C"),
    ("ed_b", CHG, C1, 2, 7.0, 0.0, 0.1, "C"),
    ("ed_b", CHG, C1, 3, 7.0, 0.0, 0.1, "C"),
    ("ed_b", CHG, C2, 0, 2.0, 9.0, None, "NN"),
    ("ed_b", CHG, C2, 1, 2.5, 0.9, 0.05, "L"),
]
# Multi-Illumination: one editor, two scenes, and the reference group of six tuning relights.
ML = [
    ("ed_a", PRE, "sceneA", 1.0, 1.0, 0.5, "L"),
    ("ed_a", CHG, "sceneA", 8.0, 0.0, 0.1, "C"),
    ("ed_a", PRE, "sceneB", 2.0, 0.2, 0.5, "R"),
    ("ed_a", CHG, "sceneB", 3.0, 4.0, None, "NN"),
]
REF = [  # (scene, view, D, a, w, label)
    ("sceneA", 1, 1.0, 0.8, 0.3, "L"),
    ("sceneA", 2, 2.0, 0.1, 0.1, "R"),
    ("sceneA", 3, 5.0, 0.1, 0.1, "C"),
    ("sceneB", 1, 0.5, 2.0, 1.0, "L"),
    ("sceneB", 2, 3.0, 60.0, 2.0, "NA"),
    ("sceneB", 3, 4.5, 0.0, 0.1, "C"),
]
# The twenty held-out relights of the cut (tw.TWENTY), by index: (a, w); all others (0.1, 0.1).
# Index 19 has D 4.0, at the cut: the only changed relight.
RELIGHT_SC = {0: (0.5, 1.0), 1: (100.0, 1.5), 2: (100.0, None), 3: (0.6, 0.2), 19: (50.0, 0.1)}
# The views of the four toy relight scenes (tw.write_relights: everett_room0 to 3), in the form
# of configs/multilum_everett_groups.json: rooms 0 and 1 show one view, so 3 views.
TOY_VIEWS = {"everett_room0": "everett_room0", "everett_room1": "everett_room0",
             "everett_room2": "everett_room2", "everett_room3": "everett_room3"}  # fmt: skip
RUNS = ("hypersim_test", "multilum_test")


# ---- fixtures -------------------------------------------------------------------------------
def hs_entries() -> list[dict]:
    return [
        dict(tw.entry(ed, tw.hs(scene, f), d, preset=p), a=a, w=w)
        for ed, p, scene, f, d, a, w, _ in HS
    ]


def ml_entries() -> list[dict]:
    return [dict(tw.entry(ed, tw.ml(scene, 0), d, preset=p), a=a, w=w) for ed, p, scene, d, a, w, _ in ML]  # fmt: skip


def write_groups(path: Path, views: dict[str, str]) -> Path:
    """A grouping file of the form of configs/multilum_everett_groups.json."""
    groups: dict[str, list[str]] = {}
    for scene, view in views.items():
        groups.setdefault(view, []).append(scene)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "n_scenes": len(views), "n_view_groups": len(groups), "view_groups": groups,
        "scenes": {s: {"room": "r", "tripod": s, "view": v} for s, v in views.items()},
    }), encoding="utf-8", newline="\n")  # fmt: skip
    return path


def pin(monkeypatch, root: Path, hs_manifest: Path, relight_manifest: Path) -> None:
    """The pins and counts of the real runs set to those of the toy runs."""
    monkeypatch.setattr(et, "RELIGHT_PAIRS", 20)
    monkeypatch.setattr(et, "RELIGHT_SCENES", 4)
    monkeypatch.setattr(et, "RELIGHT_MANIFEST_SHA256", et.file_sha256(relight_manifest))
    hs = dataclasses.replace(
        et.RUNS["hypersim_test"],
        expected_inputs={"all": 6, "tuning_scenes": 4, "other_scenes": 2},
        expected_scenes={"all": 2, "tuning_scenes": 1, "other_scenes": 1},
        expected_prompts={"preserving": 1, "changing": 1},
        manifest_sha256=et.file_sha256(hs_manifest),
        boxed_rows=0,
        panel_sha256_required=False,
    )
    ml = dataclasses.replace(
        et.RUNS["multilum_test"],
        expected_inputs={"all": 2},
        expected_scenes={"all": 2},
        expected_prompts={"preserving": 1, "changing": 1},
        expected_reference=len(REF),
        qc_list=None,
    )
    monkeypatch.setitem(et.RUNS, "hypersim_test", hs)
    monkeypatch.setitem(et.RUNS, "multilum_test", ml)
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(root))
    monkeypatch.setattr(et, "current_wordings", lambda: tw.WORDS)
    monkeypatch.setattr(et, "B", 200)  # the 3000 of the rule are pinned in the writer's tests


def write_tables(root: Path, out: Path) -> Path:
    """The real writer, with the scorer files of both runs: returns its cells file."""
    assert et.main([
        "--tag", "s3", "--weights-sha256", tw.SHA, "--runs", *RUNS,
        "--panel", "hypersim_test=hypersim_test/_eval/eval.csv",
        "multilum_test=multilum_test/_eval/eval.csv",
        "--scorer", "hypersim_test=hypersim_test/_eval/eval_scorer_s3.csv",
        "multilum_test=multilum_test/_eval/eval_scorer_s3.csv",
        "--scorer-head-sha256", ts.HEAD_SHA, "--out-dir", str(out),
    ]) == 0  # fmt: skip
    return out / "editor_cells_s3.csv"


def write_ranges(cells: Path, out: Path) -> Path:
    """The real record of the ranges of w."""
    assert wr.main([
        "--runs", *RUNS, "--tag", "s3", "--expect-weights-sha256", tw.SHA,
        "--expect-head-sha256", ts.HEAD_SHA, "--cells", str(cells), "--out", str(out),
    ]) == 0  # fmt: skip
    return out


def make_world(tmp_path: Path, monkeypatch) -> dict:
    """A runs root with the two toy runs under their real names, the held-out relights with
    their scorer file, the cells file of the real writer at its default place and the record
    of the ranges of w at its default place."""
    root = tmp_path / "runs"
    hs = tw.write_run(root, hs_entries(), run="hypersim_test")
    hs["scorer"] = ts.add_scorer(root, "hypersim_test", ts.scorer_rows_for(hs_entries()), hs["manifest"])  # fmt: skip
    relights = [(tw.ml(scene, view), d, 0.0) for scene, view, d, _, _, _ in REF]
    ml = tw.write_run(root, ml_entries(), relights=relights, run="multilum_test")
    rows = ts.scorer_rows_for(ml_entries())
    rows += [ts.srow(f"r{j:04d}", a=a, w=w) for j, (_, _, _, a, w, _) in enumerate(REF)]
    ml["scorer"] = ts.add_scorer(root, "multilum_test", rows, ml["manifest"])
    rel = tw.write_relights(root, tw.TWENTY)
    rel_rows = [ts.srow(f"h{j:04d}", a=RELIGHT_SC.get(j, (0.1, 0.1))[0],
                        w=RELIGHT_SC.get(j, (0.1, 0.1))[1]) for j in range(20)]  # fmt: skip
    rel["scorer"] = ts.add_scorer(root, et.RELIGHT_RUN, rel_rows, rel["manifest"])
    rel["groups"] = write_groups(tmp_path / "configs" / "multilum_everett_groups.json", TOY_VIEWS)
    monkeypatch.setattr(lc, "RELIGHT_GROUPS", rel["groups"])
    pin(monkeypatch, root, hs["manifest"], rel["manifest"])
    tables_dir = root / "geowarp" / "editor_tables"
    cells = write_tables(root, tables_dir / "final")
    ranges = write_ranges(
        cells, tables_dir / "added_whole_picture_ranges" / "whole_picture_ranges_s3.json"
    )
    return dict(root=root, hs=hs, ml=ml, rel=rel, cells=cells, ranges=ranges,
                out=tables_dir / "added_local")  # fmt: skip


@pytest.fixture
def world(tmp_path, monkeypatch):
    return make_world(tmp_path, monkeypatch)


def args(*extra: str, runs=RUNS) -> list[str]:
    return ["--runs", *runs, "--tag", "s3", "--expect-weights-sha256", tw.SHA,
            "--expect-head-sha256", ts.HEAD_SHA, *extra]  # fmt: skip


RELIGHT_ARGS = ["--held-out-relights", "--tag", "s3", "--expect-weights-sha256", tw.SHA,
                "--expect-head-sha256", ts.HEAD_SHA]  # fmt: skip


def read_rows(path: Path) -> list[dict]:
    return tw.read_rows(path)


def edit_cells(path: Path, change) -> None:
    """Rewrite the cells file with ``change(row)`` applied to every row."""
    with path.open(encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh)
        cols, rows = rd.fieldnames, list(rd)
    for r in rows:
        change(r)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def refused(capsys, argv: list[str], match: str) -> None:
    assert lc.main(argv) == 1
    out = capsys.readouterr().out
    assert "refused" in out and re.search(match, out), out


def class_of(prompt: str) -> str:
    return et.class_of_prefix(prompt)


# ---- the definition -------------------------------------------------------------------------
def test_local_thresholds_rule_and_csv_schema():
    assert lc.GUARD_W == wr.EDGES[0] == 1.0
    assert lc.FA_AREA_PCT is floors.FA_AREA_PCT and lc.FA_AREA_PCT == 0.5
    assert lc.RULE == "campaign-5 issue 23, comments of 2026-12-03 15:23 and 15:25"
    assert lc.COLUMNS == (
        "run", "set_label", "subset", "selection", "kind", "editor", "prompt_class", "prompt",
        "quantity", "statistic", "unit", "value", "ci_lo", "ci_hi", "n_pairs", "n_local",
        "n_inputs", "n_clusters", "b", "seed", "level", "cluster_kind", "tag", "weights_sha256",
        "cut_refpx", "cut_a_pct", "guard_w_refpx", "eval_file", "eval_sha256", "scorer_file",
        "scorer_sha256", "scorer_head_sha256", "manifest_sha256", "cells_file", "cells_sha256",
        "rule",
    )  # fmt: skip


def test_inclusive_thresholds_and_missing_scores():
    cut = 4.0
    #      at cut  edges   w above   no w   no D   a below   w zero
    d = np.array([4.0, 1.0, 2.0, 2.0, NAN, 3.0, 3.99])
    has_d = np.isfinite(d)
    a = np.array([100.0, 0.5, 100.0, 100.0, 100.0, 0.49, 0.5])
    w = np.array([0.1, 1.0, 1.0000001, NAN, 0.1, 0.2, 0.0])
    f = lc.flags(d, has_d, a, w, np.isfinite(w), cut)
    assert list(f["changed"]) == [True, False, False, False, True, False, False]
    assert list(f["local"]) == [False, True, False, False, False, False, True]
    assert list(f["not_read_w_above"]) == [False, False, True, False, False, False, False]
    assert list(f["not_read_no_w"]) == [False, False, False, True, False, False, False]
    assert not (f["local"] & f["changed"]).any()
    assert not (f["local"] & (f["not_read_w_above"] | f["not_read_no_w"])).any()


# ---- the cells ------------------------------------------------------------------------------
def test_a_cell_computed_by_hand(world):
    assert lc.main(args()) == 0
    rows = read_rows(world["out"] / "local_s3.csv")
    assert list(rows[0]) == list(lc.COLUMNS)
    # 3 subsets x 2 editors x 2 classes x (all + 1 prompt), then 2 x (all + 1 prompt) + reference
    assert len(rows) == 24 + 5
    key = dict(run="hypersim_test", subset="all", kind="edit", editor="ed_a",
               prompt_class="preserving", prompt="all")  # fmt: skip
    r = tw.one(rows, **key)
    # ed_a, preserving: L C NA NN C R -> one local of six, two changed, disjoint
    assert float(r["value"]) == 1 / 6
    assert (r["n_local"], r["n_pairs"], r["n_inputs"], r["n_clusters"]) == ("1", "6", "6", "2")
    assert (r["quantity"], r["statistic"], r["unit"]) == ("share_local", "share", "share")
    assert (r["set_label"], r["selection"], r["cluster_kind"]) == (
        "Hypersim", "edits_not_read_73_of_154_inputs_in_tuning_scenes", "hypersim_scene")  # fmt: skip
    assert (r["cut_refpx"], r["cut_a_pct"], r["guard_w_refpx"]) == ("4.0", "0.5", "1.0")
    assert (r["b"], r["seed"], r["level"], r["tag"]) == ("200", "0", "0.95", "s3")
    assert r["eval_sha256"] == et.file_sha256(world["hs"]["eval_csv"])
    assert r["scorer_sha256"] == et.file_sha256(world["hs"]["scorer"])
    assert r["manifest_sha256"] == et.file_sha256(world["hs"]["manifest"])
    assert r["cells_sha256"] == et.file_sha256(world["cells"])
    assert r["eval_file"] == "runs/hypersim_test/_eval/eval_geowarp_s3.csv"
    assert r["cells_file"] == "runs/geowarp/editor_tables/final/editor_cells_s3.csv"
    assert (r["scorer_head_sha256"], r["weights_sha256"], r["rule"]) == (
        ts.HEAD_SHA,
        tw.SHA,
        lc.RULE,
    )
    changed = tw.one(read_rows(world["cells"]), quantity="share_changed", **key)
    assert float(changed["value"]) == 2 / 6
    # ed_a, changing: L C L R L C -> three of six
    r = tw.one(rows, **dict(key, prompt_class="changing"))
    assert (float(r["value"]), r["n_local"]) == (0.5, "3")
    # the single prompt of a class is the class
    p = tw.one(rows, **dict(key, prompt=PRE))
    assert (p["value"], p["ci_lo"], p["ci_hi"]) == (
        tw.one(rows, **key)["value"], tw.one(rows, **key)["ci_lo"], tw.one(rows, **key)["ci_hi"])  # fmt: skip


def test_the_interval_is_the_cluster_bootstrap_of_the_rule(world):
    """An independent recomputation: a fresh default_rng(0), the clusters sorted, as many
    clusters drawn as the cell has, each with all its pairs, percentiles 2.5 and 97.5."""
    assert lc.main(args()) == 0
    r = tw.one(read_rows(world["out"] / "local_s3.csv"), run="hypersim_test", subset="all",
               editor="ed_a", prompt_class="preserving", prompt="all")  # fmt: skip
    cell = [h for h in HS if h[0] == "ed_a" and h[1] == PRE]  # pair-id order is HS order
    local = np.array([h[7] == "L" for h in cell], dtype=float)
    clusters = np.array([h[2] for h in cell])
    groups = [np.flatnonzero(clusters == c) for c in sorted(set(clusters))]
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(int(r["b"])):
        pick = rng.integers(0, len(groups), size=len(groups))
        draws.append(local[np.concatenate([groups[j] for j in pick])].mean())
    lo, hi = np.percentile(draws, [2.5, 97.5])
    assert (float(r["ci_lo"]), float(r["ci_hi"])) == (float(lo), float(hi))
    assert lo < hi  # the draws differ: (C1, C1) 2/8, (C1, C2) 1/6, (C2, C2) 0


def test_the_reference_group_gets_its_row(world):
    assert lc.main(args()) == 0
    r = tw.one(read_rows(world["out"] / "local_s3.csv"), run="multilum_test", kind="reference")
    assert (r["subset"], r["editor"], r["prompt_class"], r["prompt"]) == (
        "all", et.REFERENCE_PROVIDER, et.REFERENCE_CLASS, "all")  # fmt: skip
    assert (float(r["value"]), r["n_local"], r["n_pairs"], r["n_clusters"]) == (
        2 / 6,
        "2",
        "6",
        "2",
    )
    assert (r["set_label"], r["selection"], r["cluster_kind"]) == (
        "Multi-Illumination", "tuning_data", "multilum_scene")  # fmt: skip
    # the edits of the run: L C R NN
    e = tw.one(read_rows(world["out"] / "local_s3.csv"), run="multilum_test", kind="edit",
               prompt_class="preserving", prompt="all")  # fmt: skip
    assert (float(e["value"]), e["n_local"]) == (0.5, "1")


def test_the_record_counts_per_run_subset_and_class(world):
    assert lc.main(args()) == 0
    rec = json.loads((world["out"] / "local_s3.json").read_text(encoding="utf-8"))
    assert (rec["cut_refpx"], rec["cut_a_pct"], rec["guard_w_refpx"]) == (4.0, 0.5, 1.0)
    assert (rec["tag"], rec["weights_sha256"], rec["head_sha256"]) == ("s3", tw.SHA, ts.HEAD_SHA)
    assert rec["csv_file"]["sha256"] == et.file_sha256(world["out"] / "local_s3.csv")
    assert rec["cells_file"]["sha256"] == et.file_sha256(world["cells"])
    assert rec["ranges_record"]["sha256"] == et.file_sha256(world["ranges"])
    inputs = rec["runs"]["hypersim_test"]["inputs"]
    assert inputs["scorer_sidecar"]["sha256"] == et.file_sha256(et.sidecar_path(world["hs"]["scorer"]))  # fmt: skip
    assert inputs["eval_file"]["sha256"] == et.file_sha256(world["hs"]["eval_csv"])
    # hand count of the pooled Hypersim edits (all, all): 7 L, 9 C, 2 NA, 2 NN, 4 R
    got = tw.one(rec["runs"]["hypersim_test"]["cells"], subset="all", prompt_class="all")
    assert {k: got[k] for k in got if k.startswith("n_")} == dict(
        n_edits=24, n_changed=9, n_below_cut=15, n_local=7, n_not_read_w_above=2,
        n_not_read_no_w=2)  # fmt: skip
    for subset in ("all", "tuning_scenes", "other_scenes"):
        for cls in ("all", "preserving", "changing"):
            sel = [h for h in HS if (subset == "all" or (subset == "tuning_scenes") == (h[2] == C1))
                   and (cls == "all" or class_of(h[1]) == cls)]  # fmt: skip
            n = Counter(h[7] for h in sel)
            got = tw.one(rec["runs"]["hypersim_test"]["cells"], subset=subset, prompt_class=cls)
            assert (got["n_edits"], got["n_changed"], got["n_local"], got["n_not_read_w_above"],
                    got["n_not_read_no_w"]) == (len(sel), n["C"], n["L"], n["NA"], n["NN"])  # fmt: skip
            assert got["n_below_cut"] == len(sel) - n["C"]
    got = tw.one(rec["runs"]["multilum_test"]["cells"], subset="all", prompt_class="all")
    assert (got["n_edits"], got["n_local"], got["n_not_read_no_w"]) == (4, 1, 1)  # no relight
    text = json.dumps(rec)
    assert "ed_a" not in text and "ed_b" not in text and "share" not in text


def test_the_files_are_written_once_with_lf(world, capsys):
    assert lc.main(args()) == 0
    raw = (world["out"] / "local_s3.csv").read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    assert b"\r" not in (world["out"] / "local_s3.json").read_bytes()
    refused(capsys, args(), "exists")
    assert (world["out"] / "local_s3.csv").read_bytes() == raw


@pytest.mark.parametrize("name", ["local_s3.csv", "local_s3.json"])
def test_an_existing_output_is_never_overwritten(world, capsys, name):
    world["out"].mkdir(parents=True)
    (world["out"] / name).write_text("x", encoding="utf-8")
    refused(capsys, args(), "exists")
    assert (world["out"] / name).read_text(encoding="utf-8") == "x"
    assert sorted(p.name for p in world["out"].iterdir()) == [name]


# ---- the cross-checks -----------------------------------------------------------------------
def test_an_altered_share_of_changed_edits_in_the_cells_file_is_refused(world, capsys):
    def change(r):
        if (r["run"], r["subset"], r["editor"], r["prompt_class"], r["prompt"], r["quantity"]) == (
                "hypersim_test", "tuning_scenes", "ed_b", "changing", "all", "share_changed"):  # fmt: skip
            assert r["value"] == "1.0"
            r["value"] = "0.75"

    edit_cells(world["cells"], change)
    refused(capsys, args(), "share_changed")
    assert not world["out"].exists()


def test_an_altered_cut_in_the_cells_file_is_refused(world, capsys):
    def change(r):
        r["cut_refpx"] = "3.5"  # D 3.9 of ed_a would count as changed

    edit_cells(world["cells"], change)
    refused(capsys, args(), "share_changed")


def test_two_cuts_in_the_rows_of_one_run_are_refused(world, capsys):
    def change(r):
        if r["run"] == "hypersim_test" and r["quantity"] == "u_out":
            r["cut_refpx"] = "4.5"

    edit_cells(world["cells"], change)
    refused(capsys, args(), "cut_refpx")


def test_a_decision_that_differs_between_the_two_parsers_is_refused(world, capsys, monkeypatch):
    """The writer's reader sees a just below 0.5 for the first edit, float() sees 0.5."""
    original = et.read_scorer_values

    def nudged(path, population):
        out = original(path, population)
        if "hypersim_test" in str(path):
            out.loc["p0000", "a_pct"] = np.nextafter(0.5, 0.0)
        return out

    monkeypatch.setattr(et, "read_scorer_values", nudged)
    refused(capsys, args(), "parser.*p0000")
    assert not world["out"].exists()


def test_a_d_file_that_is_not_the_one_of_the_cells_file_is_refused(world, capsys):
    ev = world["hs"]["eval_csv"]
    lines = ev.read_text(encoding="utf-8").splitlines(keepends=True)
    ev.write_text("".join([*lines, lines[-1]]), encoding="utf-8")  # the same last row again
    refused(capsys, args(), "D file")


def bump(run: str, i: int, key: str):
    """One count of the record of the ranges one higher."""

    def change(rec: dict) -> None:
        rec["runs"][run]["cells"][i][key] += 1

    return change


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (bump("hypersim_test", 4, "n_no_w"), "ranges"),
        (bump("multilum_test", 0, "n_up_to_1"), "ranges"),
        (bump("hypersim_test", 0, "n_above_3"), "ranges"),
        (bump("hypersim_test", 8, "n_edits"), "ranges"),
        (lambda rec: rec.update(tag="s9"), "tag"),
        (lambda rec: rec.update(weights_sha256="b" * 64), "weights"),
        (lambda rec: rec.update(head_sha256_of_the_file="6" * 64), "head"),
        (lambda rec: rec["runs"].pop("multilum_test"), "multilum_test"),
    ],
)
def test_a_record_of_the_ranges_that_disagrees_is_refused(world, capsys, change, match):
    rec = json.loads(world["ranges"].read_text(encoding="utf-8"))
    change(rec)
    world["ranges"].write_text(json.dumps(rec), encoding="utf-8")
    refused(capsys, args(), match)


def test_another_tag_is_refused(world, capsys):
    argv = args("--cells", str(world["cells"]), "--ranges-record", str(world["ranges"]))
    argv[argv.index("s3")] = "s9"
    refused(capsys, argv, "tag")


def test_the_csv_does_not_depend_on_the_row_order_of_the_inputs(world, tmp_path, monkeypatch):
    """Byte for byte, except the sha256 and the place of the files that were shuffled."""
    assert lc.main(args()) == 0
    a = (world["out"] / "local_s3.csv").read_bytes()
    names = {}
    shuffle = random.Random(7)
    for run in ("hs", "ml"):
        files = world[run]
        for key in ("manifest", "eval_csv", "scorer"):
            names[et.file_sha256(files[key]).encode()] = f"<{run}-{key}>".encode()
            text = files[key].read_text(encoding="utf-8").splitlines(keepends=True)
            head, body = ([], text) if key == "manifest" else (text[:1], text[1:])
            shuffle.shuffle(body)
            files[key].write_text("".join(head + body), encoding="utf-8")
        for key in ("eval_csv", "scorer"):
            tw.scored_on(files[key], files["manifest"])
        os.utime(files["manifest"], (1_000_000, 1_000_000))
        names[et.file_sha256(files["manifest"]).encode()] = f"<{run}-manifest>".encode()
        for key in ("eval_csv", "scorer"):
            names[et.file_sha256(files[key]).encode()] = f"<{run}-{key}>".encode()
    pin(monkeypatch, world["root"], world["hs"]["manifest"], world["rel"]["manifest"])
    tables_dir = world["root"] / "geowarp" / "editor_tables"
    cells_b = write_tables(world["root"], tables_dir / "final_b")
    ranges_b = write_ranges(cells_b, tmp_path / "ranges_b.json")
    names[et.file_sha256(world["cells"]).encode()] = b"<cells>"
    names[et.file_sha256(cells_b).encode()] = b"<cells>"
    out_b = tmp_path / "out_b"
    assert lc.main(args("--cells", str(cells_b), "--ranges-record", str(ranges_b),
                        "--out-dir", str(out_b))) == 0  # fmt: skip
    b = (out_b / "local_s3.csv").read_bytes().replace(b"/final_b/", b"/final/")
    for sha, name in names.items():
        a, b = a.replace(sha, name), b.replace(sha, name)
    assert a == b and len(a) > 3000


def test_the_terminal_holds_counts_and_names_only(world, capsys):
    capsys.readouterr()
    assert lc.main(args()) == 0
    lines = capsys.readouterr().out.splitlines()
    wrote = [Path(line[len("wrote ") :]).resolve() for line in lines if line.startswith("wrote ")]
    body = [line for line in lines if not line.startswith("wrote ")]
    assert wrote == [(world["out"] / name).resolve() for name in ("local_s3.csv", "local_s3.json")]
    assert len(body) == 9 + 3  # Hypersim 3 subsets x 3 classes, Multi-Illumination 3 classes
    assert (
        "hypersim_test all all: 24 edits; below the cut and not read: w above the guard 2, no w 2"
        in body
    )
    for line in body:
        assert "share" not in line and not re.search(r"\.\d", line), line
        assert "ed_a" not in line and "ed_b" not in line and "local" not in line, line


# ---- the held-out relights ------------------------------------------------------------------
def test_without_the_switch_nothing_of_the_relight_run_is_opened(world):
    shutil.rmtree(world["root"] / et.RELIGHT_RUN)
    assert lc.main(args()) == 0
    assert sorted(p.name for p in world["out"].iterdir()) == ["local_s3.csv", "local_s3.json"]


def test_the_held_out_relights_with_the_switch(world, capsys):
    capsys.readouterr()
    assert lc.main(RELIGHT_ARGS) == 0
    assert sorted(p.name for p in world["out"].iterdir()) == [
        "local_relights_s3.csv", "local_relights_s3.json"]  # fmt: skip
    rows = read_rows(world["out"] / "local_relights_s3.csv")
    assert len(rows) == 1 and list(rows[0]) == list(lc.COLUMNS)
    r = rows[0]
    assert (r["run"], r["kind"], r["editor"], r["prompt_class"], r["prompt"], r["subset"]) == (
        et.RELIGHT_RUN, "held_out_relights", "", "relight", "all", "all")  # fmt: skip
    # relights 0 and 3 are local; 1 is not read (w above), 2 is not read (no w), 19 changed
    # the bootstrap runs over the 3 views of the grouping file, not over the 4 scenes
    assert (float(r["value"]), r["n_local"], r["n_pairs"], r["n_clusters"]) == (0.1, "2", "20", "3")
    assert r["cluster_kind"] == lc.RELIGHT_CLUSTER_KIND == "multilum_view"
    assert r["eval_sha256"] == et.file_sha256(world["rel"]["eval_csv"])
    assert r["scorer_sha256"] == et.file_sha256(world["rel"]["scorer"])
    assert r["manifest_sha256"] == et.file_sha256(world["rel"]["manifest"])
    rec = json.loads((world["out"] / "local_relights_s3.json").read_text(encoding="utf-8"))
    assert {k: rec[k] for k in rec if k.startswith("n_")} == dict(
        n_relights=20, n_changed=1, n_below_cut=19, n_local=2, n_not_read_w_above=1,
        n_not_read_no_w=1)  # fmt: skip
    assert rec["csv_file"]["sha256"] == et.file_sha256(world["out"] / "local_relights_s3.csv")
    assert rec["inputs"]["groups_file"]["sha256"] == et.file_sha256(world["rel"]["groups"])
    assert "views" in rec["what"] and "scenes" not in rec["what"]
    # the share of changed relights is the one of the cells file
    cells = read_rows(world["cells"])
    assert {c["cut_relight_share"] for c in cells} == {"0.05"}
    lines = capsys.readouterr().out.splitlines()
    body = [line for line in lines if not line.startswith("wrote ")]
    assert body == [f"{et.RELIGHT_RUN}: 20 relights; below the cut and not read: w above the guard 1, no w 1"]  # fmt: skip
    for line in lines:
        assert "share" not in line and not re.search(r"\.\d", line)


def test_a_share_of_changed_relights_that_differs_from_the_cells_file_is_refused(world, capsys):
    def change(r):
        r["cut_relight_share"] = "0.1"

    edit_cells(world["cells"], change)
    refused(capsys, RELIGHT_ARGS, "cut_relight_share")
    assert not world["out"].exists()


def test_a_relight_d_file_that_is_not_the_one_of_the_cut_is_refused(world, capsys):
    def change(r):
        r["cut_sha256"] = "e" * 64

    edit_cells(world["cells"], change)
    refused(capsys, RELIGHT_ARGS, "cut_sha256")


def test_the_relight_mode_takes_no_runs(world, capsys):
    refused(capsys, [*RELIGHT_ARGS, "--runs", "hypersim_test"], "--runs")


def test_the_relight_interval_is_the_bootstrap_over_the_views(world):
    """Same draws as the writer (cell_statistics, B, seed), with the view of each relight's
    scene as its cluster: rooms 0 and 1 are drawn together."""
    assert lc.main(RELIGHT_ARGS) == 0
    r = read_rows(world["out"] / "local_relights_s3.csv")[0]
    scenes = lc.relight_scenes(world["rel"]["manifest"])
    ids = sorted(scenes)
    local = np.array([1.0 if int(p[1:]) in (0, 3) else 0.0 for p in ids])
    views = [TOY_VIEWS[scenes[p][0]] for p in ids]
    want = et.cell_statistics({lc.QUANTITY: (local, et._mean)}, views, et.B, et.BOOT_SEED)
    assert (float(r["ci_lo"]), float(r["ci_hi"])) == pytest.approx(want[lc.QUANTITY][1:], abs=1e-12)
    assert int(r["n_clusters"]) == len(set(views)) == 3  # scenes would give 4


def test_a_relight_scene_without_a_view_is_refused(world, capsys):
    write_groups(
        world["rel"]["groups"], {k: v for k, v in TOY_VIEWS.items() if k != "everett_room3"}
    )
    refused(capsys, RELIGHT_ARGS, "everett_room3")
    assert not world["out"].exists()
