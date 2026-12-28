"""Check the local area and whole-picture movement columns on synthetic editor scores."""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts"))

import test_geowarp_editor_tables as tw  # noqa: E402

import geowarp_editor_tables as et  # noqa: E402

SM = "geometry_scorer"
SC_COLS = (*tw.COLS, "whole_picture_move_refpx", "scorer_median_refpx")
HEAD = "scorer/final_toy_s0/head.pt"
HEAD_SHA = "5" * 64
MATCHER = "romav2_ft_s3"  # the matcher of tw.sidecar for the tag s3
NAN = float("nan")
INF = float("inf")
C1, C2, C3 = tw.C1, tw.C2, tw.C3
PRE, CHG = tw.PRE, tw.CHG
SCORER_QUANTITIES = {"a", "w", "scorer_confident_share"}


# fixtures
def srow(pid, a=1.0, cov=0.9, w=0.5, med=0.4, *, metric=SM, cov_ba=NAN, skipped=False,
         reason=""):  # fmt: skip
    """One row of a scorer file: value = a (percent of the frame), certainty_coverage = the
    A->B confident share of the scorer's maps, certainty_coverage_ba NaN by design, w and
    the 560 median as the two extra columns. ``w=None`` is a pair without w."""
    return (pid, metric, a, skipped, reason, cov, cov_ba, NAN if w is None else w, med)


def write_scorer(path: Path, rows: list[tuple], cols=SC_COLS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        w.writerows(rows)
    return path


def scorer_sidecar(csv_path: Path, *, drop=(), **change) -> Path:
    """Write a scorer sidecar with a UTF-8 BOM and a relative checkpoint path."""
    d = {"metric": SM, "checkpoint": "geowarp/run/ckpt_step006000.pt", "weights_sha256": tw.SHA,
         "matcher": MATCHER, "head": HEAD, "head_sha256": HEAD_SHA, "tag": "s3"}  # fmt: skip
    d.update(change)
    for k in drop:
        d.pop(k)
    p = Path(str(csv_path) + ".ckpt.json")
    p.write_text(json.dumps(d), encoding="utf-8-sig")
    return p


def scorer_rows_for(entries: list[dict], n_relights: int = 0) -> list[tuple]:
    """One value row per pair of tw.write_run, in its pair ids. An entry may hold ``a``,
    ``w`` (None = no w) and ``sc`` (the scorer's confident share)."""
    rows = [srow(f"p{i:04d}", a=e.get("a", 1.0 + 0.1 * i), cov=e.get("sc", 0.9),
                 w=e.get("w", 0.5)) for i, e in enumerate(entries)]  # fmt: skip
    rows += [srow(f"r{j:04d}", a=0.2, cov=0.95, w=0.1) for j in range(n_relights)]
    return rows


def add_scorer(root: Path, run: str, rows: list[tuple], manifest: Path, **change) -> Path:
    """A scorer file of a run with its sidecar, scored on the manifest as it stands."""
    path = write_scorer(root / run / "_eval" / "eval_scorer_s3.csv", rows)
    scorer_sidecar(path, **change)
    tw.scored_on(path, manifest)
    return path


def resolved(path: Path, **kw) -> et.Scorer:
    want = dict(expect_tag="s3", expect_weights_sha256=tw.SHA, expect_head_sha256=HEAD_SHA,
                matcher=MATCHER)  # fmt: skip
    want.update(kw)
    return et.resolve_scorer(path, **want)


def tables(root: Path, entries: list[dict], sp=None, *, b=300, relights=(), rows=None, **kw):
    files = tw.write_run(root, entries, relights=relights)
    rows = scorer_rows_for(entries, len(relights)) if rows is None else rows
    path = add_scorer(root, "toy", rows, files["manifest"])
    sp = sp or tw.spec(**tw.HS_SPEC)
    kw.setdefault("cut", tw.CUT)
    return et.run_tables(sp, **files, checkpoint=tw.CK, wordings=tw.WORDS, b=b,
                         scorer=resolved(path), **kw)  # fmt: skip


def scorer_entries(editor="ed_a"):
    """Six pairs in two scenes, C1 with four inputs and C2 with two. A draw holds (C1, C1),
    (C1, C2) or (C2, C2), with shares of a quarter, a half and a quarter, so both ends of
    every interval are known. Two pairs have no w, one of them in each scene."""
    es = tw.base_entries(editor)
    for e, a, w, sc in zip(es, [0.5, 1.0, 1.5, 2.0, 20.0, 30.0], [0.1, 0.2, None, 0.4, None, 5.0],
                           [0.9, 0.8, 0.0, 0.7, 0.05, 0.6], strict=True):  # fmt: skip
        e.update(a=a, w=w, sc=sc)
    return es


KEY = dict(subset="all", editor="ed_a", prompt_class="preserving", prompt="all")


# the command line on a toy runs root
def make_toy(tmp_path: Path, monkeypatch) -> dict:
    """The runs root of tw.toy_root (a toy run under the real name hypersim_test, the pins of
    the real run set to those of the toy, the held-out relights of the cut), built here
    because a fixture of another test module is not used across modules."""
    root = tmp_path / "runs"
    es = tw.base_entries("ed_a") + tw.base_entries("ed_b", shift=1.0)
    es += [tw.entry(e, tw.hs(c, i), 6.0, preset=CHG) for e in ("ed_a", "ed_b")
           for c, n in ((C1, 4), (C2, 2)) for i in range(n)]  # fmt: skip
    files = tw.write_run(root, es, run="hypersim_test")
    files["relights"] = tw.write_relights(root, tw.TWENTY)
    monkeypatch.setattr(et, "RELIGHT_PAIRS", 20)
    monkeypatch.setattr(et, "RELIGHT_SCENES", 4)
    monkeypatch.setattr(
        et, "RELIGHT_MANIFEST_SHA256", et.file_sha256(files["relights"]["manifest"])
    )
    toy = dataclasses.replace(
        et.RUNS["hypersim_test"],
        expected_inputs={"all": 6, "tuning_scenes": 4, "other_scenes": 2},
        expected_scenes={"all": 2, "tuning_scenes": 1, "other_scenes": 1},
        expected_prompts={"preserving": 1, "changing": 1},
        manifest_sha256=et.file_sha256(files["manifest"]),
        boxed_rows=0,
        panel_sha256_required=False,
    )
    monkeypatch.setitem(et.RUNS, "hypersim_test", toy)
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(root))
    monkeypatch.setattr(et, "current_wordings", lambda: tw.WORDS)
    monkeypatch.setattr(et, "B", 200)
    return dict(root=root, files=files, entries=es, spec=toy)


@pytest.fixture
def toy(tmp_path, monkeypatch):
    return make_toy(tmp_path, monkeypatch)


@pytest.fixture
def scored_toy(toy):
    """The toy run with its scorer file (every pair a value row)."""
    path = add_scorer(toy["root"], "hypersim_test", scorer_rows_for(toy["entries"]),
                      toy["files"]["manifest"])  # fmt: skip
    return dict(toy, scorer=path)


SCORER_ARGS = ("--scorer", "hypersim_test=hypersim_test/_eval/eval_scorer_s3.csv",
               "--scorer-head-sha256", HEAD_SHA)  # fmt: skip


def read_rows(path: Path) -> list[dict]:
    return tw.read_rows(path)


def normalised_sha256(path: Path, toy: dict) -> str:
    """sha256 of an output file with the sha256 of every input file replaced by a name. A
    manifest written by Path.write_text has other line ends on Windows than elsewhere, so
    the input hashes differ by platform; everything else of the output does not."""
    files, rel = toy["files"], toy["files"]["relights"]
    data = path.read_bytes()
    for name, f in (("manifest", files["manifest"]), ("eval", files["eval_csv"]),
                    ("panel", files["panel_csv"]), ("relight_eval", rel["eval_csv"]),
                    ("relight_manifest", rel["manifest"])):  # fmt: skip
        data = data.replace(et.file_sha256(f).encode(), f"<{name}>".encode())
    return hashlib.sha256(data).hexdigest()


# The two files of the toy call without --scorer, written by the writer BEFORE the scorer
# columns were built (scripts/geowarp_editor_tables.py at fee0901), input hashes replaced.
GOLDEN = {
    "editor_cells_s3.csv": "5178e8f9b5d0aad61745a4d28d3ceda907f2db9c6dcef88a108e3a36c8faf73c",
    "editor_pairs_s3.csv": "83b16a0fc5529514e828be9178738de33941a6721571535c67fc8406b8569c40",
}


def test_without_a_scorer_the_two_files_are_those_of_the_code_before_it(toy, tmp_path):
    out = tmp_path / "out"
    assert et.main(tw.argv(out)) == 0
    got = {name: normalised_sha256(out / name, toy) for name in GOLDEN}
    assert got == GOLDEN
    # the header is the one existing readers and tests pin
    assert list(read_rows(out / "editor_cells_s3.csv")[0]) == list(et.CELL_COLUMNS)


# the constants of the rule
def test_the_constants_are_those_of_the_comment_of_2026_11_20():
    assert et.SCORER_METRIC == "geometry_scorer"
    assert et.SCORER_EVAL_COLUMNS == SC_COLS  # the header of the scorer file, exactly
    assert et.SCORER_EVAL_COLUMNS[: len(et.EVAL_COLUMNS)] == et.EVAL_COLUMNS
    # provenance columns, appended to the cells file only when a scorer file is given
    assert et.SCORER_COLUMNS == ("scorer_file", "scorer_sha256", "scorer_head_sha256",
                                 "scorer_matcher")  # fmt: skip
    assert not set(et.SCORER_COLUMNS) & set(et.CELL_COLUMNS)
    assert et.NOT_GIVEN == "not given"


# the numbers of a cell
def test_known_answer_cell_of_a_and_w(tmp_path):
    cells, _ = tables(tmp_path, scorer_entries(), b=3000)
    a = tw.one(cells, quantity="a", **KEY)
    assert (a["statistic"], a["unit"]) == ("median", "percent")
    # a always has a value: the ordinary median over all six pairs, interval as for u_out
    assert (a["value"], a["ci_lo"], a["ci_hi"]) == (1.75, 1.25, 25.0)
    assert (a["n_pairs"], a["n_no_value"], a["value_other_convention"]) == (6, 0, "")
    w = tw.one(cells, quantity="w", **KEY)
    assert (w["statistic"], w["unit"]) == ("median", "ref-px")
    # a pair without w counts as larger than every value: the middle of 0.1, 0.2, 0.4, 5.0
    # and two "larger than every value" is 2.7; C1 twice gives 0.3, C2 twice none
    assert w["value"] == pytest.approx(2.7) and w["ci_lo"] == pytest.approx(0.3)
    assert w["ci_hi"] == INF
    assert (w["n_pairs"], w["n_no_value"]) == (6, 2)
    # the other convention (the pairs with a value only) is a diagnostic without interval
    assert w["value_other_convention"] == pytest.approx(0.3)
    c = tw.one(cells, quantity="scorer_confident_share", **KEY)
    assert (c["statistic"], c["unit"]) == ("median", "share")
    assert (c["value"], c["ci_lo"], c["ci_hi"]) == pytest.approx((0.65, 0.325, 0.75))
    # the GeoWarp quantities are those of the cell without a scorer
    d = tw.one(cells, quantity="D", **KEY)
    assert (d["value"], d["ci_lo"], d["ci_hi"]) == (3.5, 2.5, 11.0)
    # provenance: the scorer file, its sha256, the head sha256 and the sidecar's matcher in
    # every row of the cells file; the scorer rows name the scorer file as their source
    sc_file = tmp_path / "toy" / "_eval" / "eval_scorer_s3.csv"
    for r in cells:
        assert r["scorer_file"] == et._posix(sc_file, None)
        assert r["scorer_sha256"] == et.file_sha256(sc_file)
        assert (r["scorer_head_sha256"], r["scorer_matcher"]) == (HEAD_SHA, MATCHER)
    for q in SCORER_QUANTITIES:
        row = tw.one(cells, quantity=q, **KEY)
        assert row["source_file"] == et._posix(sc_file, None)
        assert row["source_sha256"] == et.file_sha256(sc_file)
    assert d["source_file"].endswith("eval_geowarp_s3.csv")
    # every cell of the grid has the three rows, the single prompts and the subsets as well
    got = sorted((r["quantity"], r["statistic"]) for r in cells
                 if all(r[k] == v for k, v in KEY.items()))  # fmt: skip
    assert got == [("D", "median"), ("a", "median"), ("confident_share", "median"),
                   ("lpips", "median"), ("scorer_confident_share", "median"),
                   ("share_changed", "share"), ("u_out", "mean"), ("u_out", "median"),
                   ("w", "median")]  # fmt: skip
    cells_of = {(r["subset"], r["prompt_class"], r["prompt"]) for r in cells}
    for where in cells_of:
        qs = {
            r["quantity"] for r in cells if (r["subset"], r["prompt_class"], r["prompt"]) == where
        }
        assert qs >= SCORER_QUANTITIES, where


def test_a_cell_whose_median_of_w_falls_on_pairs_without_w_has_none(tmp_path):
    places = ((C1, 0), (C1, 1), (C2, 0), (C2, 1), (C3, 0))
    es = [tw.entry("ed_a", tw.hs(c, i), 1.0) for c, i in places]
    for e, w in zip(es, [0.3, None, None, None, 0.2], strict=True):
        e["w"] = w
    cells, _ = tables(tmp_path, es)
    w = tw.one(cells, quantity="w", **KEY)
    assert w["value"] == INF and w["value_other_convention"] == pytest.approx(0.25)
    assert (w["n_pairs"], w["n_no_value"]) == (5, 3)
    assert w["ci_hi"] == INF
    # exactly half without w: the two middle pairs are a value and none
    half = [tw.entry("ed_a", tw.hs(C1, 0), 1.0), tw.entry("ed_a", tw.hs(C1, 1), 1.0)]
    half[0]["w"], half[1]["w"] = 0.1, None
    cells, _ = tables(tmp_path / "half", half)
    assert tw.one(cells, quantity="w", **KEY)["value"] == INF


def test_the_interval_of_a_and_w_follows_the_draws_of_a_generator_seeded_zero(tmp_path):
    """As the test of the other quantities in the writer's test file: seven scenes of uneven
    size, every end recomputed draw by draw with a fresh default_rng(0)."""
    rng = random.Random(5)
    scenes = ["ai_041_002", "ai_001_002", "ai_036_001", "ai_006_003", "ai_046_001",
              "ai_011_001", "ai_026_002"]  # fmt: skip
    es = []
    for scene, size in zip(scenes, [5, 1, 3, 2, 6, 4, 2], strict=True):
        for i in range(size):
            e = tw.entry("ed_a", tw.hs(scene, i), round(rng.uniform(0.1, 9.0), 3))
            e.update(a=round(rng.uniform(0.0, 40.0), 3), sc=round(rng.random(), 3),
                     w=None if rng.random() < 0.1 else round(rng.uniform(0.0, 30.0), 3))  # fmt: skip
            es.append(e)
    b = 500
    cells, _ = tables(tmp_path, es, tw.spec(), b=b)
    order = sorted(range(len(es)), key=lambda i: es[i]["path"].split("/")[2])
    cluster = [es[i]["path"].split("/")[2] for i in order]
    ids = sorted(set(cluster))
    members = [[j for j, c in enumerate(cluster) if c == s] for s in ids]

    def ends(numbers, statistic):
        gen = np.random.default_rng(0)
        draws = []
        for _ in range(b):
            picked = [j for k in gen.integers(0, len(ids), size=len(ids)) for j in members[k]]
            draws.append(statistic([numbers[j] for j in picked]))
        return np.percentile(draws, [2.5, 97.5])

    for quantity, numbers in (
        ("a", [es[i]["a"] for i in order]),
        ("w", [INF if es[i]["w"] is None else es[i]["w"] for i in order]),
        ("scorer_confident_share", [es[i]["sc"] for i in order]),
    ):
        row = tw.one(cells, quantity=quantity, **KEY)
        lo, hi = ends(numbers, np.median)
        assert (row["ci_lo"], row["ci_hi"]) == pytest.approx((lo, hi), rel=1e-12), quantity
        assert row["value"] == pytest.approx(float(np.median(numbers)))
        assert row["n_clusters"] == 7 and row["b"] == b


def test_the_reference_group_gets_a_and_w(tmp_path):
    es = [tw.entry("ed_a", tw.ml("14n_office1"), 1), tw.entry("ed_a", tw.ml("14n_office10"), 3)]
    rel = [(tw.ml(s, k), 0.2 * k, 0.01 * k) for s in ("14n_office1", "14n_office10")
           for k in (1, 2, 3)]  # fmt: skip
    sp = tw.spec("multilum_scene", reference=True, selection={"all": "tuning_data"})
    rows = scorer_rows_for(es) + [srow(f"r{j:04d}", a=0.1 * (j + 1), cov=0.9,
                                       w=None if j == 0 else 0.05 * j) for j in range(6)]  # fmt: skip
    cells, pairs = tables(tmp_path, es, sp, relights=rel, rows=rows)
    ref = [r for r in cells if r["kind"] == "reference"]
    assert {r["quantity"] for r in ref} >= SCORER_QUANTITIES
    assert "lpips" not in {r["quantity"] for r in ref}
    a = tw.one(ref, quantity="a")
    assert a["value"] == pytest.approx(0.35) and (a["n_pairs"], a["n_clusters"]) == (6, 2)
    w = tw.one(ref, quantity="w")
    # 0.05 ... 0.25 and one pair without w: the middle of six is (0.15 + 0.2) / 2
    assert (w["n_no_value"], w["value"]) == (1, pytest.approx(0.175))
    assert pairs == []


def test_a_cell_without_a_pair_gets_its_scorer_rows_without_a_value(tmp_path):
    """Section 12, point 6, as for every other quantity: an editor without an edit in a cell
    of the grid still has the rows of that cell, with no value."""
    es = [*scorer_entries(), tw.entry("ed_a", tw.hs(C1, 0), 5, preset=CHG)]
    cells, _ = tables(tmp_path, es)
    empty = dict(KEY, subset="other_scenes", prompt_class="changing")
    for q in SCORER_QUANTITIES:
        r = tw.one(cells, quantity=q, **empty)
        assert r["n_pairs"] == 0 and pd.isna(r["value"]) and pd.isna(r["ci_lo"])
        assert r["n_no_value"] == 0


# the comparison file gets nothing for a or w
def test_the_comparison_file_gets_nothing_of_the_scorer(tmp_path):
    es = scorer_entries("ed_a") + [dict(e, editor="ed_b") for e in scorer_entries("ed_a")]
    _, pairs = tables(tmp_path, es)
    files = tw.write_run(tmp_path / "plain", es)
    _, plain = et.run_tables(tw.spec(**tw.HS_SPEC), **files, checkpoint=tw.CK, wordings=tw.WORDS,
                             b=300, cut=tw.CUT)  # fmt: skip
    assert {p["quantity"] for p in pairs} == {"D", "u_out", "share_changed"}
    assert all(set(p) == set(et.PAIR_COLUMNS) for p in pairs)
    drop = {"source_file", "source_sha256", "manifest_sha256"}
    strip = [{k: v for k, v in p.items() if k not in drop} for p in pairs]
    assert strip == [{k: v for k, v in p.items() if k not in drop} for p in plain]


# the scorer file
def test_the_last_row_per_pair_counts_and_pairs_outside_are_counted(tmp_path):
    f = write_scorer(tmp_path / "s.csv", [
        srow("p1", a=50.0, cov=0.2, w=3.0),
        srow("p2", a=NAN, cov=NAN, w=NAN, skipped=True, reason="error: RuntimeError: x"),
        srow("p1", a=0.0, cov=0.0, w=None),  # the later row of p1: a 0, no confident cell, no w
        srow("p2", a=100.0, cov=1.0, w=0.0),  # retried after the exception; both ends allowed
        srow("p9"),  # not in the population
    ])  # fmt: skip
    s = et.read_scorer_values(f, ["p2", "p1"])
    assert list(s.index) == ["p2", "p1"]
    assert list(s["a_pct"]) == [100.0, 0.0]
    assert list(s["scorer_confident_share"]) == [1.0, 0.0]
    assert s.loc["p2", "w_refpx"] == 0.0 and bool(s.loc["p2", "has_w"])
    assert pd.isna(s.loc["p1", "w_refpx"]) and not bool(s.loc["p1", "has_w"])
    assert s.attrs["outside_population"] == 1


SKIP = dict(a=NAN, skipped=True)


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ([srow("p1")], "not scored"),  # no row of p2
        ([srow("p1"), srow("p2", **SKIP, reason="device cpu unsupported")], "not scored"),
        ([srow("p1"), srow("p2", **SKIP, reason="error: RuntimeError: x")], "not scored"),
        # an error reason on a row that is not marked skipped is no value row either
        ([srow("p1"), srow("p2", a=NAN, reason="error: GeometryScorerUnavailableError")],
         "not scored"),
        ([srow("p1"), srow("p2"), srow("p2", **SKIP, reason="error: x")], "not scored"),
        ([srow("p1"), srow("p2", a=100.5)], "p2"),  # a outside [0, 100]
        ([srow("p1"), srow("p2", a=-0.1)], "p2"),
        ([srow("p1"), srow("p2", a=NAN)], "p2"),  # a NaN on a value row
        ([srow("p1"), srow("p2", a=INF)], "p2"),
        ([srow("p1"), srow("p2", cov=1.2)], "p2"),  # a share outside [0, 1]
        ([srow("p1"), srow("p2", cov=-0.1)], "p2"),
        ([srow("p1"), srow("p2", cov=NAN)], "p2"),
        ([srow("p1"), srow("p2", w=-0.5)], "p2"),  # w negative
        ([srow("p1"), srow("p2", w=INF)], "p2"),  # w infinite
        ([srow("p1"), srow("p2", cov=0.0, w=0.4)], "p2"),  # a w without a confident cell
        ([srow("p1"), srow("p2", cov_ba=0.5)], "p2"),  # certainty_coverage_ba is NaN by design
        ([srow("p1"), srow("p2", metric="geowarp_consistency")], "geowarp_consistency"),
    ],
)  # fmt: skip
def test_a_scorer_file_that_breaks_the_rule_is_refused(tmp_path, rows, match):
    f = write_scorer(tmp_path / "s.csv", rows)
    with pytest.raises(et.RuleError, match=match):
        et.read_scorer_values(f, ["p1", "p2"])


@pytest.mark.parametrize(
    "cols",
    [
        tw.COLS,  # the seven columns of a GeoWarp file
        SC_COLS[:-1],  # without scorer_median_refpx
        (*SC_COLS, "another"),
        (*tw.COLS, "scorer_median_refpx", "whole_picture_move_refpx"),  # another order
    ],
)
def test_a_scorer_file_needs_its_header_exactly(tmp_path, cols):
    row = (*srow("p1"), 0.0)[: len(cols)]
    f = write_scorer(tmp_path / "s.csv", [row], cols=cols)
    with pytest.raises(et.RuleError, match="header"):
        et.read_scorer_values(f, ["p1"])


# the sidecar of the scorer file
def test_the_sidecar_names_the_head_and_the_weights(tmp_path):
    f = write_scorer(tmp_path / "eval_scorer_s3.csv", [srow("p1")])
    scorer_sidecar(f)
    s = resolved(f)
    assert (s.head, s.head_sha256, s.weights_sha256, s.matcher, s.tag) == (
        HEAD, HEAD_SHA, tw.SHA, MATCHER, "s3")  # fmt: skip
    assert s.file == f
    # where the GeoWarp sidecar names no matcher, only the weights identify the matcher
    assert resolved(f, matcher="").matcher == MATCHER


@pytest.mark.parametrize(
    ("change", "kw", "match"),
    [
        (dict(metric="geowarp_consistency"), {}, "geometry_scorer"),
        (dict(tag="s4"), {}, "tag"),
        (dict(weights_sha256="b" * 64), {}, "weights"),
        (dict(head_sha256="6" * 64), {}, "head"),
        (dict(matcher="romav2_ft_other"), {}, "matcher"),
        (dict(head=""), {}, "empty"),
        (dict(matcher=" "), {"matcher": ""}, "empty"),
        (dict(drop=("head_sha256",)), {}, "lacks"),
        (dict(drop=("weights_sha256",)), {}, "lacks"),
        ({}, dict(expect_head_sha256="5" * 63), "64"),  # the expected head hash is malformed
        # the published weights: no rule covers a scorer on them
        (dict(weights_sha256="", checkpoint=et.UNTRAINED), dict(expect_weights_sha256=et.UNTRAINED),
         "published weights"),
        # the checkpoint string is not compared with the GeoWarp sidecar's; it cannot be empty
        (dict(checkpoint=""), {}, "empty"),
    ],
)  # fmt: skip
def test_a_sidecar_that_names_another_setup_is_refused(tmp_path, change, kw, match):
    f = write_scorer(tmp_path / "eval_scorer_s3.csv", [srow("p1")])
    scorer_sidecar(f, **change)
    with pytest.raises(et.RuleError, match=match):
        resolved(f, **kw)


def test_a_scorer_file_without_a_sidecar_is_refused(tmp_path):
    f = write_scorer(tmp_path / "eval_scorer_s3.csv", [srow("p1")])
    with pytest.raises(et.RuleError, match="sidecar"):
        resolved(f)


def test_the_checkpoint_strings_of_the_two_sidecars_are_not_compared(tmp_path):
    """The scorer sidecar spells the checkpoint relative to the runs root, the GeoWarp
    sidecar of the same checkpoint absolute: the identity is the weights sha256."""
    f = write_scorer(tmp_path / "eval_scorer_s3.csv", [srow("p1")])
    scorer_sidecar(f, checkpoint=str(tmp_path / "elsewhere" / "ckpt_step009000.pt"))
    assert resolved(f).weights_sha256 == tw.SHA


def test_two_runs_must_name_one_head_and_one_matcher(tmp_path):
    base = et.Scorer(file=tmp_path / "a.csv", checkpoint="geowarp/run/ckpt.pt",
                     weights_sha256=tw.SHA, matcher=MATCHER, head=HEAD, head_sha256=HEAD_SHA,
                     tag="s3")  # fmt: skip
    et.require_one_scorer({"a": base, "b": dataclasses.replace(base, file=tmp_path / "b.csv")})
    # a head path spelled with backslashes is the same head
    same = dataclasses.replace(base, head=HEAD.replace("/", "\\"))
    et.require_one_scorer({"a": base, "b": same})
    for change in (dict(head="scorer/other/head.pt"), dict(head_sha256="6" * 64),
                   dict(weights_sha256="b" * 64), dict(matcher="other"), dict(tag="s4")):  # fmt: skip
        with pytest.raises(et.RuleError, match="one head"):
            et.require_one_scorer({"a": base, "b": dataclasses.replace(base, **change)})


def test_the_scorer_file_is_read_only_as_scored_on_the_manifest(tmp_path):
    es = scorer_entries()
    files = tw.write_run(tmp_path, es)
    path = add_scorer(tmp_path, "toy", scorer_rows_for(es), files["manifest"])
    kw = dict(checkpoint=tw.CK, wordings=tw.WORDS, b=50, cut=tw.CUT)
    et.run_tables(tw.spec(), **files, scorer=resolved(path), **kw)
    # a sidecar without a record of the manifest rows
    scorer_sidecar(path)
    with pytest.raises(et.RuleError, match="no record"):
        et.run_tables(tw.spec(), **files, scorer=resolved(path), **kw)
    # a row of the manifest changed after the scoring (an edit generated again)
    tw.scored_on(path, files["manifest"])
    rows = [json.loads(ln) for ln in files["manifest"].read_text(encoding="utf-8").splitlines()]
    rows[2]["output"]["path"] = "out/regenerated.png"
    tw.write_manifest(files["manifest"], rows)
    tw.scored_on(files["eval_csv"], files["manifest"])  # the GeoWarp file was scored again
    for f in (files["eval_csv"], files["panel_csv"], path):
        os.utime(f, None)  # the date check passes: only the record shows the changed row
    with pytest.raises(et.RuleError, match="score the run again"):
        et.run_tables(tw.spec(), **files, scorer=resolved(path), **kw)


def test_a_manifest_newer_than_the_scorer_file_needs_the_override(tmp_path):
    es = scorer_entries()
    files = tw.write_run(tmp_path, es)
    path = add_scorer(tmp_path, "toy", scorer_rows_for(es), files["manifest"])
    os.utime(path, (1_000_000, 1_000_000))
    kw = dict(checkpoint=tw.CK, wordings=tw.WORDS, b=50, cut=tw.CUT)
    with pytest.raises(et.RuleError, match="newer"):
        et.run_tables(tw.spec(), **files, scorer=resolved(path), **kw)
    cells, _ = et.run_tables(tw.spec(), **files, scorer=resolved(path),
                             allow_manifest_newer=True, root=tmp_path, **kw)  # fmt: skip
    assert {r["overrides"] for r in cells} == {"manifest_newer_than:toy/_eval/eval_scorer_s3.csv"}


# the command line
def test_with_a_scorer_no_existing_column_moves_and_no_existing_row_changes(scored_toy, tmp_path):
    plain, with_scorer = tmp_path / "plain", tmp_path / "with"
    assert et.main(tw.argv(plain)) == 0
    assert et.main(tw.argv(with_scorer, *SCORER_ARGS)) == 0
    # the comparison file is the same file, byte for byte
    name = "editor_pairs_s3.csv"
    assert (with_scorer / name).read_bytes() == (plain / name).read_bytes()
    # the cells file: the four provenance columns are appended at the end of the header ...
    old = read_rows(plain / "editor_cells_s3.csv")
    new = read_rows(with_scorer / "editor_cells_s3.csv")
    assert list(new[0]) == [*et.CELL_COLUMNS, *et.SCORER_COLUMNS]
    # ... and without them and without the rows of a, w and the scorer's confident share the
    # file holds the rows of the call without a scorer, in their order
    kept = [{k: r[k] for k in et.CELL_COLUMNS} for r in new
            if r["quantity"] not in SCORER_QUANTITIES]  # fmt: skip
    assert kept == old
    assert len(new) == len(old) + 3 * len(old) // 6  # three rows more per cell of six
    sc = scored_toy["scorer"]
    prov = {(r["scorer_file"], r["scorer_sha256"], r["scorer_head_sha256"], r["scorer_matcher"])
            for r in new}  # fmt: skip
    assert prov == {("hypersim_test/_eval/eval_scorer_s3.csv", et.file_sha256(sc), HEAD_SHA,
                     MATCHER)}  # fmt: skip


def test_the_options_of_the_scorer_are_checked(scored_toy, tmp_path):
    out = tmp_path / "out"
    sc = SCORER_ARGS[1]
    with pytest.raises(et.RuleError, match="--scorer-head-sha256"):
        et.main(tw.argv(out, "--scorer", sc))
    with pytest.raises(et.RuleError, match="--scorer"):
        et.main(tw.argv(out, "--scorer-head-sha256", HEAD_SHA))
    with pytest.raises(et.RuleError, match="64"):
        et.main(tw.argv(out, "--scorer", sc, "--scorer-head-sha256", HEAD_SHA[:-1] + "F"))
    with pytest.raises(et.RuleError, match="head"):
        et.main(tw.argv(out, "--scorer", sc, "--scorer-head-sha256", "6" * 64))
    # a scorer file for a run that is not written
    with pytest.raises(et.RuleError, match="holicity_test"):
        et.main(tw.argv(out, "--scorer", sc, "holicity_test=holicity_test/_eval/eval_scorer_s3.csv",
                        "--scorer-head-sha256", HEAD_SHA))  # fmt: skip
    with pytest.raises(et.RuleError, match="not found"):
        et.main(tw.argv(out, "--scorer", "hypersim_test=hypersim_test/_eval/nowhere.csv",
                        "--scorer-head-sha256", HEAD_SHA))  # fmt: skip
    with pytest.raises(et.RuleError, match="RUN=VALUE"):
        et.main(tw.argv(out, "--scorer", "hypersim_test", "--scorer-head-sha256", HEAD_SHA))
    assert not out.exists()  # a refusal writes nothing


def test_a_legacy_call_takes_no_scorer(scored_toy, tmp_path):
    out = tmp_path / "out"
    ev = scored_toy["files"]["eval_csv"]
    ev.with_name("eval_geowarp_r3.csv").write_bytes(ev.read_bytes())
    rel = scored_toy["files"]["relights"]["eval_csv"]
    rel.with_name("eval_geowarp_r3.csv").write_bytes(rel.read_bytes())
    with pytest.raises(et.RuleError, match="legacy"):
        et.main(["--legacy-checkpoint", "r3_s2000", "--legacy-metric", tw.M,
                 "--runs", "hypersim_test", "--panel", "hypersim_test=hypersim_test/_eval/eval.csv",
                 "--out-dir", str(out), "--file", "eval_geowarp_r3.csv", *SCORER_ARGS])  # fmt: skip


def test_the_matcher_of_the_scorer_is_the_matcher_of_the_geowarp_files(scored_toy, tmp_path):
    scorer_sidecar(scored_toy["scorer"], matcher="romav2_ft_another")
    tw.scored_on(scored_toy["scorer"], scored_toy["files"]["manifest"])
    with pytest.raises(et.RuleError, match="matcher"):
        et.main(tw.argv(tmp_path / "out", *SCORER_ARGS))
    # the weights of the call are the weights of the scorer's sidecar
    scorer_sidecar(scored_toy["scorer"], weights_sha256="b" * 64)
    tw.scored_on(scored_toy["scorer"], scored_toy["files"]["manifest"])
    with pytest.raises(et.RuleError, match="weights"):
        et.main(tw.argv(tmp_path / "out", *SCORER_ARGS))
    assert not (tmp_path / "out").exists()


def add_holicity(root: Path, monkeypatch) -> tuple[list[dict], dict]:
    """A second toy run under the real name holicity_test: two editors, two panoramas with
    two crops each, one prompt per class."""
    hc = [tw.entry(e, tw.hc(p, y), 1.0 + k, preset=pr) for k, e in enumerate(("ed_a", "ed_b"))
          for p in ("panoA", "panoB") for y in (133, 327) for pr in (PRE, CHG)]  # fmt: skip
    files = tw.write_run(root, hc, run="holicity_test")
    monkeypatch.setitem(et.RUNS, "holicity_test", dataclasses.replace(
        et.RUNS["holicity_test"], expected_inputs={"all": 4}, expected_scenes={"all": 2},
        expected_prompts={"preserving": 1, "changing": 1}))  # fmt: skip
    return hc, files


def two_runs(out: Path, *extra: str) -> list[str]:
    return ["--tag", "s3", "--weights-sha256", tw.SHA, "--runs", "hypersim_test", "holicity_test",
            "--panel", "hypersim_test=hypersim_test/_eval/eval.csv",
            "holicity_test=holicity_test/_eval/eval.csv", "--out-dir", str(out), *extra]  # fmt: skip


def test_a_run_without_a_scorer_file_says_not_given(scored_toy, tmp_path, monkeypatch):
    """Two runs, a scorer file for one of them: the rows of the other carry the provenance
    columns with 'not given' and no scorer rows."""
    add_holicity(scored_toy["root"], monkeypatch)
    out = tmp_path / "out"
    assert et.main(two_runs(out, *SCORER_ARGS)) == 0
    cells = read_rows(out / "editor_cells_s3.csv")
    hold = [r for r in cells if r["run"] == "holicity_test"]
    assert hold and not {r["quantity"] for r in hold} & SCORER_QUANTITIES
    assert {tuple(r[k] for k in et.SCORER_COLUMNS) for r in hold} == {(et.NOT_GIVEN,) * 4}
    hyp = [r for r in cells if r["run"] == "hypersim_test"]
    assert {r["scorer_head_sha256"] for r in hyp} == {HEAD_SHA}


def test_two_scorer_files_with_different_heads_are_refused(scored_toy, tmp_path, monkeypatch):
    root = scored_toy["root"]
    hc, files = add_holicity(root, monkeypatch)
    add_scorer(root, "holicity_test", scorer_rows_for(hc), files["manifest"],
               head="scorer/other/head.pt")  # fmt: skip
    args = two_runs(tmp_path / "out", "--scorer", SCORER_ARGS[1],
                    "holicity_test=holicity_test/_eval/eval_scorer_s3.csv",
                    "--scorer-head-sha256", HEAD_SHA)  # fmt: skip
    with pytest.raises(et.RuleError, match="one head"):
        et.main(args)


def test_the_command_with_a_scorer_prints_counts_and_names_only(scored_toy, tmp_path, capsys):
    """Blindness: no value of the scorer file reaches the terminal."""
    rows = scorer_rows_for(scored_toy["entries"])
    rows[0] = srow("p0000", a=12.345678, cov=0.876543, w=7.654321)
    rows.append(srow("p9999", a=98.7654))  # not in the population
    write_scorer(scored_toy["scorer"], rows)
    tw.scored_on(scored_toy["scorer"], scored_toy["files"]["manifest"])
    assert et.main(tw.argv(tmp_path / "out", *SCORER_ARGS)) == 0
    text = capsys.readouterr().out
    for number in ("12.34", "0.8765", "7.654", "98.76"):
        assert number not in text
    assert "hypersim_test: 216 cell rows, 18 comparison rows" in text
    assert ("  hypersim_test/_eval/eval_scorer_s3.csv: 24 pairs of the learned scorer read, "
            "1 pairs are not in the population (ignored)") in text  # fmt: skip
