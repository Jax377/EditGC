"""Check the evaluation CSV schema and the confident fraction of input pixels.

Both writers preserve the coverage reported by RoMa and GeoWarp. A saturated
prediction is represented by a NaN value and skipped=False.
"""

from __future__ import annotations

import csv
import math
from types import SimpleNamespace

from loguru import logger

from gconbench.data.manifest import write_manifest
from gconbench.eval import incremental
from gconbench.eval.runner import EVAL_CSV_COLUMNS, _evaluate_one, certainty_coverage_of
from gconbench.metrics.base import MetricResult
from gconbench.schema import CanonicalPair, Geometry, ImageRef

_SHA = "a" * 64
# Not representable in fewer digits: a formatted/rounded write would fail round-trip.
_COV = 0.123456789012345


def _img(path: str) -> ImageRef:
    return ImageRef(path=path, sha256=_SHA, height=4, width=4, channels=3, colorspace="sRGB")


def _pair(i: int) -> CanonicalPair:
    return CanonicalPair(
        pair_id=f"p{i}",
        source_id="s",
        source_version="v1",
        pair_kind="model_edit",
        input=_img(f"in/{i}.png"),
        output=_img(f"out/{i}.png"),
        geometry=Geometry(),
        license="X",
        provenance={},
    )


class _Covered:
    """A geowarp-shaped metric: value + certainty_coverage in the diagnostic."""

    name = "covered"
    requires = frozenset()
    supported_devices = None

    def __init__(self, device: str | None = None) -> None:
        pass

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        return MetricResult(
            name=self.name, value=0.25, diagnostic={"certainty_coverage": _COV, "saturated": False}
        )


class _Saturated(_Covered):
    """The collapsed-match regime: NaN value, skipped=False, coverage 0.0."""

    name = "saturated"

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        return MetricResult(
            name=self.name,
            value=float("nan"),
            diagnostic={"certainty_coverage": 0.0, "saturated": True},
        )


class _Plain(_Covered):
    """A metric with no diagnostic at all (most of the panel)."""

    name = "plain"

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        return MetricResult(name=self.name, value=0.5)


class _Boom(_Covered):
    name = "boom"

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        raise RuntimeError("backbone exploded")


_FAKES = {c.name: c for c in (_Covered, _Saturated, _Plain, _Boom)}


def _patch_registry(monkeypatch) -> None:
    monkeypatch.setattr(incremental, "load_all", lambda: None)
    monkeypatch.setattr(incremental.registry, "get", lambda name: _FAKES[name])


def _read(out) -> list[dict[str, str]]:
    with open(out, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# the contract itself


def test_column_contract_is_pinned() -> None:
    assert EVAL_CSV_COLUMNS == (
        "pair_id",
        "metric",
        "value",
        "skipped",
        "reason",
        "certainty_coverage",
        "certainty_coverage_ba",
    )
    assert "saturated" not in EVAL_CSV_COLUMNS


def test_certainty_coverage_of_extracts_or_nan() -> None:
    assert certainty_coverage_of(_Covered()(_pair(0))) == _COV
    assert math.isnan(certainty_coverage_of(_Plain()(_pair(0))))
    # Test doubles without a diagnostic attribute, and junk diagnostics, read as NaN.
    assert math.isnan(certainty_coverage_of(SimpleNamespace(value=1.0)))
    assert math.isnan(certainty_coverage_of(SimpleNamespace(diagnostic="not a dict")))
    assert math.isnan(
        certainty_coverage_of(SimpleNamespace(diagnostic={"certainty_coverage": "x"}))
    )


# incremental writer


def test_incremental_header_is_the_contract_and_coverage_round_trips(tmp_path, monkeypatch):
    _patch_registry(monkeypatch)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(0)])
    out = tmp_path / "eval.csv"

    incremental.run_incremental(
        manifest, ["covered", "saturated", "plain", "boom"], out, device="cpu"
    )

    with open(out, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f))
    assert header == list(EVAL_CSV_COLUMNS)

    rows = {r["metric"]: r for r in _read(out)}
    # Full precision: the text round-trips to the exact float the metric emitted.
    assert float(rows["covered"]["certainty_coverage"]) == _COV
    assert rows["covered"]["value"] == "0.25"
    # Saturated = NaN value with skipped=False and coverage 0.0; no extra column.
    assert rows["saturated"]["value"] == "nan"
    assert rows["saturated"]["skipped"] == "False"
    assert float(rows["saturated"]["certainty_coverage"]) == 0.0
    # No diagnostic -> NaN coverage, value untouched.
    assert rows["plain"]["value"] == "0.5"
    assert math.isnan(float(rows["plain"]["certainty_coverage"]))
    # Error branch keeps the row shape.
    assert rows["boom"]["skipped"] == "True"
    assert "RuntimeError" in rows["boom"]["reason"]
    assert math.isnan(float(rows["boom"]["certainty_coverage"]))
    assert all(len(r) == len(EVAL_CSV_COLUMNS) for r in rows.values())


def test_incremental_resume_of_legacy_five_column_file_keeps_its_shape(tmp_path, monkeypatch):
    """The shipped tables (all written before 2026-09-14) have five columns.
    Appending six-field rows to them would make every pandas reader fail with
    'expected 5 fields'. Resume keeps the file's own shape and warns."""
    _patch_registry(monkeypatch)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(0), _pair(1)])
    out = tmp_path / "eval.csv"
    out.write_text("pair_id,metric,value,skipped,reason\np0,covered,0.1,False,\n", encoding="utf-8")

    warnings: list[str] = []
    sink = logger.add(lambda m: warnings.append(m.record["message"]), level="WARNING")
    try:
        stats = incremental.run_incremental(manifest, ["covered"], out, device="cpu")
    finally:
        logger.remove(sink)

    assert stats == {"written": 1, "remaining_before": 1}
    assert any("legacy eval CSV" in w for w in warnings)
    with open(out, newline="", encoding="utf-8") as f:
        raw = list(csv.reader(f))
    assert raw[0] == ["pair_id", "metric", "value", "skipped", "reason"]
    assert all(len(r) == 5 for r in raw)  # no ragged rows
    assert [r["pair_id"] for r in _read(out)] == ["p0", "p1"]


def test_incremental_refuses_a_non_eval_csv(tmp_path, monkeypatch):
    _patch_registry(monkeypatch)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(0)])
    out = tmp_path / "scores.csv"
    out.write_text("pair_id,value_refpx,coverage\n", encoding="utf-8")
    try:
        incremental.run_incremental(manifest, ["covered"], out, device="cpu")
    except ValueError as exc:
        assert "not an eval CSV" in str(exc)
    else:
        raise AssertionError("appended eval rows to a side-car with a different schema")


# buffered runner (gconbench-eval without --incremental)


def test_runner_rows_carry_coverage_in_every_branch() -> None:
    ok = _evaluate_one(_pair(0), _Covered(), device="cpu")
    assert ok["certainty_coverage"] == _COV
    assert set(EVAL_CSV_COLUMNS) <= set(ok)

    sat = _evaluate_one(_pair(0), _Saturated(), device="cpu")
    assert math.isnan(sat["value"]) and sat["skipped"] is False
    assert sat["certainty_coverage"] == 0.0

    plain = _evaluate_one(_pair(0), _Plain(), device="cpu")
    assert math.isnan(plain["certainty_coverage"])

    err = _evaluate_one(_pair(0), _Boom(), device="cpu")
    assert err["skipped"] and math.isnan(err["certainty_coverage"])

    class _CudaOnly(_Covered):
        supported_devices = frozenset({"cuda"})

    dev = _evaluate_one(_pair(0), _CudaOnly(), device="cpu")
    assert dev["skipped"] and math.isnan(dev["certainty_coverage"])

    class _NeedsDepth(_Covered):
        requires = frozenset({"depth_gt"})

    gt = _evaluate_one(_pair(0), _NeedsDepth(), device="cpu")
    assert gt["skipped"] and math.isnan(gt["certainty_coverage"])

    # One shape across all branches, so a DataFrame of rows has one column set.
    keys = {frozenset(r) for r in (ok, sat, plain, err, dev, gt)}
    assert len(keys) == 1
