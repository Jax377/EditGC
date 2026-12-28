"""Map two regenerated Multi-Illumination edits to their original development IDs.

Scoring uses the replacement files. Cached maps and threshold sweeps still
need the original identifiers, so the join preserves the original keys."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import geowarp_sens_common as common

TAG = "probe_tag"


def _setup(tmp_path, monkeypatch, probe_ids, manifest_rows, id_map):
    (tmp_path / "geowarp").mkdir()
    (tmp_path / "geowarp" / f"probe_scores_{TAG}.csv").write_text(
        "pair_id,x\n" + "".join(f"{i},0\n" for i in probe_ids), encoding="utf-8"
    )
    monkeypatch.setattr(common, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(
        common,
        "rows_from_manifest",
        lambda path, run: [dict(r) for r in manifest_rows.get(run, [])],
    )
    map_file = tmp_path / "dev_id_map.json"
    map_file.write_text(json.dumps({"map": id_map}), encoding="utf-8")
    monkeypatch.setattr(common, "DEV_ID_MAP", map_file)


def test_a_list_whose_ids_all_exist_is_read_exactly_as_before(tmp_path, monkeypatch):
    rows = {
        "multilum_test": [{"pair_id": "a", "img": "A"}, {"pair_id": "b", "img": "B"}],
        "hypersim_ladder_v2": [{"pair_id": "c", "img": "C"}],
    }
    # the map names an id that exists: it must not be touched
    _setup(tmp_path, monkeypatch, ["c", "a", "b"], rows, {"a": "b"})
    got = common.dev_tasks_from_probe(TAG)
    assert got == [
        {"pair_id": "c", "img": "C"},
        {"pair_id": "a", "img": "A"},
        {"pair_id": "b", "img": "B"},
    ]


def test_a_regenerated_cell_is_read_under_its_list_id(tmp_path, monkeypatch):
    rows = {"multilum_test": [{"pair_id": "new1", "img": "N"}, {"pair_id": "b", "img": "B"}]}
    _setup(tmp_path, monkeypatch, ["old1", "b"], rows, {"old1": "new1"})
    got = common.dev_tasks_from_probe(TAG)
    assert [t["pair_id"] for t in got] == ["old1", "b"]  # the keys of the frozen list
    assert got[0]["img"] == "N"  # the regenerated cell's row
    assert got[0]["manifest_pair_id"] == "new1"
    assert "manifest_pair_id" not in got[1]


def test_a_missing_id_without_a_map_entry_still_raises(tmp_path, monkeypatch):
    rows = {"multilum_test": [{"pair_id": "b", "img": "B"}]}
    _setup(tmp_path, monkeypatch, ["gone", "b"], rows, {})
    with pytest.raises(KeyError, match="1 probe pair ids not in the manifests"):
        common.dev_tasks_from_probe(TAG)


def test_a_map_entry_whose_target_is_missing_still_raises(tmp_path, monkeypatch):
    rows = {"multilum_test": [{"pair_id": "b", "img": "B"}]}
    _setup(tmp_path, monkeypatch, ["old1", "b"], rows, {"old1": "nowhere"})
    with pytest.raises(KeyError, match="1 probe pair ids not in the manifests"):
        common.dev_tasks_from_probe(TAG)


def test_without_a_map_file_nothing_is_mapped(tmp_path, monkeypatch):
    rows = {"multilum_test": [{"pair_id": "a", "img": "A"}]}
    _setup(tmp_path, monkeypatch, ["a"], rows, {})
    monkeypatch.setattr(common, "DEV_ID_MAP", tmp_path / "absent.json")
    assert common.dev_tasks_from_probe(TAG) == [{"pair_id": "a", "img": "A"}]


def test_the_committed_map_holds_exactly_the_two_cells_of_task_e():
    path = common.REPO / "configs" / "qc" / "multilum_test_dev_id_map.json"
    assert json.loads(path.read_text(encoding="utf-8"))["map"] == {
        "46226602edee62d2": "6eb3a39dfaa48838",
        "de30de973f1d50c6": "a6eeb8b521e461cc",
    }
