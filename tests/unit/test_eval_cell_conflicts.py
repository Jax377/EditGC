"""The eval-file reader reports cells that two files hold with different values.

``failure_analysis._read_eval_rows`` reads a run's eval CSVs in sorted NAME order and
keeps the last row of a duplicated (pair, metric). A file therefore wins by its name,
not by its date. On multilum_test this let ``eval_relight.csv`` (June 22) override the
re-scored ``eval.csv`` (October 20) on 64 of 192 controls, so two metrics read a control
column with two definitions in it, and nothing said so. The reader keeps its
rule (a later file wins) but must say, per metric, how many cells were decided by it
and which file won. It warns; it never refuses (hypersim_ladder_v2 relies on its newer
``eval_refix.csv`` overriding ``eval.csv``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from gconbench.eval.failure_analysis import load_run, panel

SCENE = "multilum/train/a"
N_CTRL = 8
N_EDIT = 6


def _run(tmp: Path) -> Path:
    run = tmp / "runs" / "fixture"
    run.mkdir(parents=True)
    manifest, rows = [], []
    for k in range(N_CTRL):
        pid = f"c{k:02d}"
        manifest.append(
            {
                "pair_id": pid,
                "pair_kind": "real_real",
                "input": {"path": f"{SCENE}/dir_0.jpg"},
                "output": {"path": f"{SCENE}/dir_{k + 1}.jpg"},
                "provenance": {"scene_key": SCENE},
            }
        )
        rows += [
            (pid, "pyiqa_lpips", 0.1 + 0.02 * k),
            (pid, "pidinet_edge_consistency", 0.2 + 0.01 * k),
        ]
    for j in range(N_EDIT):
        pid = f"e{j:02d}"
        manifest.append(
            {
                "pair_id": pid,
                "pair_kind": "model_edit",
                "input": {"path": f"{SCENE}/dir_0.jpg"},
                "output": {"path": f"gen/{j}.png"},
                "provenance": {"scene_key": SCENE, "preset_category": "changing"},
            }
        )
        rows += [(pid, "pyiqa_lpips", 0.4), (pid, "pidinet_edge_consistency", 0.5 + 0.01 * j)]
    with open(run / "manifest.jsonl", "w", encoding="utf-8") as f:
        for m in manifest:
            f.write(json.dumps(m) + "\n")
    _csv(run / "eval.csv", rows)
    return run


def _csv(path: Path, rows: list[tuple], skipped: bool = False) -> None:
    pd.DataFrame(rows, columns=["pair_id", "metric", "value"]).assign(
        skipped=skipped, reason="error: boom" if skipped else ""
    ).to_csv(path, index=False)


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    return _run(tmp_path)


def test_a_file_that_sorts_last_and_disagrees_is_reported_with_its_name(
    run_dir: Path, capsys
) -> None:
    # An older side file, as eval_relight.csv: the same 3 control cells with OTHER values,
    # and 2 cells with the SAME values (a duplicate is not a conflict).
    _csv(
        run_dir / "eval_relight.csv",
        [
            ("c00", "pidinet_edge_consistency", 9.0),
            ("c01", "pidinet_edge_consistency", 9.0),
            ("c02", "pidinet_edge_consistency", 9.0),
            ("c03", "pyiqa_lpips", 0.1 + 0.02 * 3),
            ("c04", "pyiqa_lpips", 0.1 + 0.02 * 4),
        ],
    )
    run = load_run(run_dir)
    assert run.conflicts == {"pidinet_edge_consistency": {"eval_relight.csv": 3}}
    err = capsys.readouterr().err
    assert "different values" in err
    assert "pidinet_edge_consistency 3 (eval_relight.csv wins)" in err
    assert "pyiqa_lpips" not in err.split("different values", 1)[1]
    # The rule itself is unchanged: the file that sorts last still supplies the cell.
    c = run.cells.set_index(["pair_id", "metric"])["value"]
    assert c[("c00", "pidinet_edge_consistency")] == 9.0


def test_identical_duplicates_are_not_conflicts(run_dir: Path, capsys) -> None:
    ev = pd.read_csv(run_dir / "eval.csv")
    ev.to_csv(run_dir / "eval_copy.csv", index=False)
    assert load_run(run_dir).conflicts == {}
    assert "different values" not in capsys.readouterr().err


def test_a_single_file_run_reports_nothing(run_dir: Path, capsys) -> None:
    assert load_run(run_dir).conflicts == {}
    assert "different values" not in capsys.readouterr().err


def test_a_skipped_row_against_a_value_is_a_conflict(run_dir: Path) -> None:
    # A later file says the metric raised on a pair an earlier file scored. The later
    # row wins as a whole (the cell is gone), and that decision is reported.
    _csv(run_dir / "eval_z.csv", [("e00", "pidinet_edge_consistency", float("nan"))], skipped=True)
    run = load_run(run_dir)
    assert run.conflicts == {"pidinet_edge_consistency": {"eval_z.csv": 1}}
    assert not (
        (run.cells["pair_id"] == "e00") & (run.cells["metric"] == "pidinet_edge_consistency")
    ).any()


def test_a_retry_inside_one_file_is_not_a_conflict(run_dir: Path, capsys) -> None:
    # The incremental runner appends a retry to the same file: an error row, then the
    # value. One file holding both is the runner's own record, not two files disagreeing.
    ev = pd.read_csv(run_dir / "eval.csv")
    err = pd.DataFrame(
        [
            {
                "pair_id": "e01",
                "metric": "pidinet_edge_consistency",
                "value": float("nan"),
                "skipped": True,
                "reason": "error: boom",
            }
        ]
    )
    retry = ev[(ev["pair_id"] == "e01") & (ev["metric"] == "pidinet_edge_consistency")]
    pd.concat([ev, err, retry]).to_csv(run_dir / "eval.csv", index=False)
    run = load_run(run_dir)
    assert run.conflicts == {}
    assert "different values" not in capsys.readouterr().err
    # The file's last row (the retry's value) is the cell, as before.
    c = run.cells.set_index(["pair_id", "metric"])["value"]
    assert c[("e01", "pidinet_edge_consistency")] == retry["value"].iloc[0]


def test_a_second_file_is_compared_with_the_first_files_last_row(run_dir: Path) -> None:
    # eval.csv ends its e02 rows on 0.75 after an earlier 0.1; a second file also says
    # 0.75: the files agree, whatever eval.csv held before its last row.
    ev = pd.read_csv(run_dir / "eval.csv")
    early = ev[(ev["pair_id"] == "e02") & (ev["metric"] == "pidinet_edge_consistency")].assign(
        value=0.1
    )
    last = ev[(ev["pair_id"] == "e02") & (ev["metric"] == "pidinet_edge_consistency")].assign(
        value=0.75
    )
    rest = ev[~((ev["pair_id"] == "e02") & (ev["metric"] == "pidinet_edge_consistency"))]
    pd.concat([rest, early, last]).to_csv(run_dir / "eval.csv", index=False)
    _csv(run_dir / "eval_side.csv", [("e02", "pidinet_edge_consistency", 0.75)])
    assert load_run(run_dir).conflicts == {}


def test_a_file_in_a_subfolder_is_named_by_its_relative_path(run_dir: Path) -> None:
    (run_dir / "_eval").mkdir()
    _csv(run_dir / "_eval" / "eval_retest.csv", [("c00", "pidinet_edge_consistency", 7.0)])
    run = load_run(run_dir, eval_globs=("eval*.csv", "_eval/eval_retest.csv"))
    assert run.conflicts == {"pidinet_edge_consistency": {"_eval/eval_retest.csv": 1}}


def test_conflicts_warn_but_never_stop_the_panel(run_dir: Path) -> None:
    _csv(run_dir / "eval_relight.csv", [("c00", "pidinet_edge_consistency", 9.0)])
    p = panel(load_run(run_dir)).set_index("metric")
    assert p.loc["pidinet_edge_consistency", "n_control"] == N_CTRL
