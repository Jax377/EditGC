"""Run the public examples without private data, weights, or network access."""

import io
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]


def test_known_fields():
    example = runpy.run_path(str(ROOT / "examples/readout.py"))["example"]
    local = example(local=True)
    full = example(local=False)
    assert local.local_area_pct == pytest.approx(6.25)
    assert local.median_refpx == 0
    assert local.whole_picture_move_refpx == pytest.approx(0, abs=1e-8)
    assert full.local_area_pct == 0
    assert full.median_refpx == pytest.approx(2)
    assert full.whole_picture_move_refpx == pytest.approx(2)


def test_same_image_and_edited_copy(tmp_path, monkeypatch):
    make_pair = runpy.run_path(str(ROOT / "examples/score_pair.py"))["make_pair"]
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    first = tmp_path / "input.png"
    other = tmp_path / "output" / "edited.png"
    other.parent.mkdir()
    Image.new("RGB", (37, 19), "red").save(first)
    Image.new("RGB", (37, 19), "blue").save(other)
    pair = make_pair(first, other)
    assert pair.input.path == "input.png"
    assert pair.output.path == "output/edited.png"
    assert pair.input.sha256 != pair.output.sha256
    assert set(pair.geometry.model_dump().values()) == {None}
    assert pair.license == "user-supplied"
    assert make_pair(first, first).pair_id != pair.pair_id


def test_reject_incomplete_weights(tmp_path):
    select = runpy.run_path(str(ROOT / "examples/score_pair.py"))["select_weights"]
    with pytest.raises(FileNotFoundError):
        select(tmp_path)
    for filename in ("editgc-matcher.pt", "editgc-head.pt"):
        (tmp_path / filename).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="differs"):
        select(tmp_path)


def test_score_units_and_undefined_values(monkeypatch):
    score = runpy.run_path(str(ROOT / "examples/score_pair.py"))["score"]
    events = []

    def fixture(name, value, diagnostic):
        class Metric:
            def __init__(self, device):
                events.append(name)

            def __call__(self, pair):
                return SimpleNamespace(value=value, diagnostic=diagnostic, skipped=False)

            def close(self):
                events.append("close")

        return Metric

    monkeypatch.setitem(score.__globals__, "resolve_device", lambda: "cuda")
    monkeypatch.setitem(
        score.__globals__,
        "GeoWarpV2Consistency",
        fixture("D", 1 / 256, {"certainty_coverage": 0.8}),
    )
    monkeypatch.setitem(
        score.__globals__,
        "GeometryScorer",
        fixture("area", 3.5, {"whole_picture_move_refpx": float("nan")}),
    )
    result = score(None)
    assert events == ["D", "close", "area", "close"]
    assert json.loads(json.dumps(result, allow_nan=False)) == {
        "median_refpx": 1.0,
        "local_area_pct": 3.5,
        "confident_fraction": 0.8,
        "whole_picture_move_refpx": None,
    }


def test_machine_readable_editor_tables():
    export = runpy.run_path(str(ROOT / "thesis/tools/export_editors.py"))["export"]
    stream = io.StringIO()
    export(stream)
    assert stream.getvalue() == (ROOT / "thesis/editors.csv").read_text(encoding="utf-8")
    assert len(stream.getvalue().splitlines()) == 1 + 3 * 2 * 7
