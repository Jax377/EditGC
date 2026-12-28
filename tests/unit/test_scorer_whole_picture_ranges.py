"""Check counts of whole-picture movements by range on synthetic rows."""

from __future__ import annotations

import csv
import json
import sys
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
import scorer_whole_picture_ranges as wr  # noqa: E402

NAN = float("nan")
# tw.toy_rows(): two editors x (two inputs of a tuning scene, one of another scene) x
# (one preserving, one changing prompt) = twelve edits. Their invented w in ref-px:
W = {
    "ed_a-t0-pre": 0.2,  # up to 1
    "ed_a-t0-chg": 1.0,  # exactly on the lower edge: up to 1
    "ed_a-t1-pre": 1.0000001,  # 1 to 3
    "ed_a-t1-chg": 3.0,  # exactly on the upper edge: 1 to 3
    "ed_a-o0-pre": 3.0000001,  # above 3
    "ed_a-o0-chg": None,  # no w
    "ed_b-t0-pre": 0.0,  # up to 1
    "ed_b-t0-chg": 47.5,  # above 3
    "ed_b-t1-pre": 2.5,  # 1 to 3
    "ed_b-t1-chg": 12.0,  # above 3
    "ed_b-o0-pre": None,  # no w
    "ed_b-o0-chg": 0.9,  # up to 1
}
CELL_COLS = ("run", "tag", "manifest_sha256", "scorer_sha256", "editors_restriction")


def toy_spec() -> et.RunSpec:
    return tw.spec(
        run="toy",
        **tw.HS_SPEC,
        expected_inputs={"all": 3, "tuning_scenes": 2, "other_scenes": 1},
        expected_scenes={"all": 2, "tuning_scenes": 1, "other_scenes": 1},
        expected_prompts={"preserving": 1, "changing": 1},
    )


def write_cells(path: Path, rows: list[tuple]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CELL_COLS)
        w.writerows(rows)
    return path


def make(tmp_path: Path, *, rows=None, a="1.5") -> dict:
    """A toy run: manifest, scorer file with its sidecar and manifest record, and the cells
    file of "final tables" that names both files by their sha256."""
    root = tmp_path / "runs"
    manifest = tw.write_manifest(root / "toy" / "manifest.jsonl", tw.toy_rows())
    if rows is None:
        rows = [ts.srow(pid, a=a, w=w) for pid, w in W.items()]
    scorer = ts.write_scorer(root / "toy" / "_eval" / "eval_scorer_s3.csv", rows)
    ts.scorer_sidecar(scorer)
    tw.scored_on(scorer, manifest)
    cells = write_cells(
        root / "tables" / "editor_cells_s3.csv",
        [("toy", "s3", et.file_sha256(manifest), et.file_sha256(scorer), "")] * 2
        + [("other_run", "s3", "0" * 64, "1" * 64, "")],
    )
    return dict(root=root, manifest=manifest, scorer=scorer, cells=cells)


def record(f: dict, **kw) -> dict:
    want = dict(tag="s3", weights_sha256=tw.SHA, head_sha256=ts.HEAD_SHA, wordings=tw.WORDS,
                cells_csv=f["cells"])  # fmt: skip
    want.update(kw)
    return wr.run_record(toy_spec(), f["manifest"], f["scorer"], **want)


def cell(rec: dict, subset: str, cls: str) -> dict:
    return tw.one(rec["cells"], subset=subset, prompt_class=cls)


# the count
def test_count_puts_an_edge_into_the_lower_range():
    c = wr.count(np.array([0.0, 1.0, 1.5, 3.0, 3.5, NAN, 100.0]))
    assert (c["n_edits"], c["n_no_w"], c["n_up_to_1"], c["n_1_to_3"], c["n_above_3"]) == (
        7, 1, 2, 2, 2)  # fmt: skip
    assert c["n_on_an_edge"] == 2
    assert c["share_above_3"] == pytest.approx(2 / 7)
    assert sum(c[f"share_{r}"] for r in wr.RANGES) == pytest.approx(1.0)


def test_known_answer_per_subset_and_prompt_class(tmp_path):
    rec = record(make(tmp_path))
    want = {  # (n_edits, no w, up to 1, 1 to 3, above 3)
        ("all", "all"): (12, 2, 4, 3, 3),
        ("all", "preserving"): (6, 1, 2, 2, 1),
        ("all", "changing"): (6, 1, 2, 1, 2),
        ("tuning_scenes", "all"): (8, 0, 3, 3, 2),
        ("tuning_scenes", "preserving"): (4, 0, 2, 2, 0),
        ("tuning_scenes", "changing"): (4, 0, 1, 1, 2),
        ("other_scenes", "all"): (4, 2, 1, 0, 1),
        ("other_scenes", "preserving"): (2, 1, 0, 0, 1),
        ("other_scenes", "changing"): (2, 1, 1, 0, 0),
    }
    assert {(c["subset"], c["prompt_class"]) for c in rec["cells"]} == set(want)
    for (subset, cls), n in want.items():
        c = cell(rec, subset, cls)
        got = (c["n_edits"], c["n_no_w"], c["n_up_to_1"], c["n_1_to_3"], c["n_above_3"])
        assert got == n, (subset, cls)
        assert c["share_above_3"] == pytest.approx(n[4] / n[0])
    assert cell(rec, "all", "all")["n_on_an_edge"] == 2
    assert rec["n_editors"] == 2


def test_the_local_area_is_never_loaded(tmp_path):
    """The column ``value`` holds text no reader of a could parse; the count is unchanged."""
    f = make(tmp_path, a="NOT A NUMBER")
    with pytest.raises(et.RuleError):
        et.read_scorer_values(f["scorer"], list(W))  # the tables' reader of a refuses it
    assert cell(record(f), "all", "all")["n_above_3"] == 3
    assert "value" not in wr.W_COLUMNS


def test_the_record_names_no_editor(tmp_path):
    text = json.dumps(record(make(tmp_path)))
    assert "ed_a" not in text and "ed_b" not in text and 'editor"' not in text


def test_the_last_row_per_pair_counts(tmp_path):
    rows = [ts.srow("ed_a-t0-pre", w=50.0)] + [ts.srow(pid, w=w) for pid, w in W.items()]
    assert cell(record(make(tmp_path, rows=rows)), "all", "all")["n_above_3"] == 3
    rows = [ts.srow(pid, w=w) for pid, w in W.items()] + [ts.srow("ed_a-t0-pre", w=50.0)]
    assert cell(record(make(tmp_path / "b", rows=rows)), "all", "all")["n_above_3"] == 4


def test_w_follows_the_population_not_the_file_order(tmp_path):
    rows = [ts.srow(pid, w=w) for pid, w in reversed(list(W.items()))]
    rec = record(make(tmp_path, rows=rows))
    c = cell(rec, "other_scenes", "preserving")
    assert (c["n_no_w"], c["n_above_3"]) == (1, 1)


# refusals
@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda r: r[:-1], "not scored"),  # a pair without a row
        (lambda r: [*r[:-1], ts.srow("ed_b-o0-chg", skipped=True, reason="device")], "not scored"),
        (lambda r: [*r[:-1], ts.srow("ed_b-o0-chg", reason="error: RuntimeError")], "not scored"),
        (lambda r: [*r[:-1], ts.srow("ed_b-o0-chg", w=-0.1)], "ed_b-o0-chg"),
        (lambda r: [*r[:-1], ts.srow("ed_b-o0-chg", w=float("inf"))], "ed_b-o0-chg"),
        (lambda r: [*r[:-1], ts.srow("ed_b-o0-chg", metric="geowarp_consistency")], "metric"),
    ],
)
def test_a_file_that_is_not_a_complete_scorer_file_is_refused(tmp_path, change, match):
    rows = change([ts.srow(pid, w=w) for pid, w in W.items()])
    with pytest.raises(et.RuleError, match=match):
        record(make(tmp_path, rows=rows))


def test_a_file_without_the_scorer_header_is_refused(tmp_path):
    f = make(tmp_path)
    tw.write_eval(f["scorer"], [tw.value(pid) for pid in W])  # a GeoWarp file under the name
    with pytest.raises(et.RuleError, match="header"):
        wr.read_w(f["scorer"], list(W))


@pytest.mark.parametrize(
    "kw",
    [dict(tag="other"), dict(weights_sha256="b" * 64), dict(head_sha256="6" * 64)],
)
def test_a_scorer_file_of_another_call_is_refused(tmp_path, kw):
    with pytest.raises(et.RuleError, match="scorer file is not of this call"):
        record(make(tmp_path), **kw)


def test_a_manifest_changed_after_the_scoring_is_refused(tmp_path):
    f = make(tmp_path)
    rows = tw.toy_rows()
    rows[0]["output"]["path"] = "out/changed.png"
    tw.write_manifest(f["manifest"], rows)
    with pytest.raises(et.RuleError):
        record(f)


@pytest.mark.parametrize(
    ("row", "match"),
    [
        (("toy", "s3", "f" * 64, None, ""), "manifest"),
        (("toy", "s3", None, "f" * 64, ""), "scorer file"),
        (("toy", "s3", None, None, "ed_a"), "restricted"),
        (("toy", "s9", None, None, ""), "tag"),
    ],
)
def test_files_that_are_not_those_of_the_final_tables_are_refused(tmp_path, row, match):
    f = make(tmp_path)
    run, tag, man, sc, restriction = row
    man = man or et.file_sha256(f["manifest"])
    sc = sc or et.file_sha256(f["scorer"])
    write_cells(f["cells"], [(run, tag, man, sc, restriction)])
    with pytest.raises(et.RuleError, match=match):
        record(f)


def test_a_cells_file_without_the_run_is_refused(tmp_path):
    f = make(tmp_path)
    write_cells(f["cells"], [("other_run", "s3", "0" * 64, "1" * 64, "")])
    with pytest.raises(et.RuleError, match="no row of the run"):
        record(f)


# the command line
def test_main_writes_one_record_and_never_overwrites(tmp_path, monkeypatch, capsys):
    f = make(tmp_path)
    monkeypatch.setitem(et.RUNS, "toy", toy_spec())
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(f["root"]))
    monkeypatch.setattr(et, "current_wordings", lambda: tw.WORDS)
    out = tmp_path / "out" / "ranges.json"
    args = ["--runs", "toy", "--tag", "s3", "--expect-weights-sha256", tw.SHA,
            "--expect-head-sha256", ts.HEAD_SHA, "--cells", str(f["cells"]), "--out", str(out)]  # fmt: skip
    assert wr.main(args) == 0
    raw = out.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    rec = json.loads(raw)
    assert rec["edges_refpx"] == [1.0, 3.0]
    assert rec["runs"]["toy"]["inputs"]["scorer_file"]["sha256"] == et.file_sha256(f["scorer"])
    assert rec["runs"]["toy"]["inputs"]["manifest"]["path"] == "runs/toy/manifest.jsonl"
    assert tw.one(rec["runs"]["toy"]["cells"], subset="all", prompt_class="all")["n_edits"] == 12
    assert "ed_a" not in capsys.readouterr().out
    assert wr.main(args) == 1  # the record exists
    assert out.read_bytes() == raw
    assert "refused" in capsys.readouterr().out


def test_main_refuses_without_writing(tmp_path, monkeypatch, capsys):
    f = make(tmp_path)
    monkeypatch.setitem(et.RUNS, "toy", toy_spec())
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(f["root"]))
    monkeypatch.setattr(et, "current_wordings", lambda: tw.WORDS)
    out = tmp_path / "out" / "ranges.json"
    args = ["--runs", "toy", "--tag", "s3", "--expect-weights-sha256", tw.SHA,
            "--expect-head-sha256", "6" * 64, "--cells", str(f["cells"]), "--out", str(out)]  # fmt: skip
    assert wr.main(args) == 1
    assert not out.exists()
    assert "refused" in capsys.readouterr().out
