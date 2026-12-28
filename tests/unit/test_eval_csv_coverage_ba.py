"""Keep reverse coverage at full precision in the evaluation CSV.

The share of output pixels without a confident match is one minus the reverse
coverage. Both CSV writers record coverage, including on a resumed run. A legacy
six-column CSV keeps its original header."""

from __future__ import annotations

import csv
import math
from types import SimpleNamespace

import pytest
from loguru import logger

from gconbench.data.manifest import write_manifest
from gconbench.eval import incremental
from gconbench.eval.runner import (
    EVAL_CSV_COLUMNS,
    _evaluate_one,
    certainty_coverage_ba_of,
)
from gconbench.metrics.base import MetricResult
from gconbench.schema import CanonicalPair, Geometry, ImageRef

_SHA = "a" * 64
_COV = 0.123456789012345
_COV_BA = 0.987654321098765


def _pair(i: int) -> CanonicalPair:
    img = ImageRef(path=f"x/{i}.png", sha256=_SHA, height=4, width=4, channels=3, colorspace="sRGB")
    return CanonicalPair(
        pair_id=f"p{i}",
        source_id="s",
        source_version="v1",
        pair_kind="model_edit",
        input=img,
        output=img,
        geometry=Geometry(),
        license="X",
        provenance={},
    )


class _Pair:
    """A geowarp-shaped metric emitting both coverages."""

    name = "pairmetric"
    requires = frozenset()
    supported_devices = None

    def __init__(self, device: str | None = None) -> None:
        pass

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        return MetricResult(
            name=self.name,
            value=0.25,
            diagnostic={"certainty_coverage": _COV, "certainty_coverage_ba": _COV_BA},
        )


class _OnlyAB(_Pair):
    """roma_warp-shaped: A->B coverage only."""

    name = "onlyab"

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        return MetricResult(name=self.name, value=0.5, diagnostic={"certainty_coverage": _COV})


_FAKES = {c.name: c for c in (_Pair, _OnlyAB)}


def _patch_registry(monkeypatch) -> None:
    monkeypatch.setattr(incremental, "load_all", lambda: None)
    monkeypatch.setattr(incremental.registry, "get", lambda name: _FAKES[name])


def test_contract_ends_with_the_ba_column() -> None:
    assert EVAL_CSV_COLUMNS[-2:] == ("certainty_coverage", "certainty_coverage_ba")


def test_certainty_coverage_ba_of_extracts_or_nan() -> None:
    assert certainty_coverage_ba_of(_Pair()(_pair(0))) == _COV_BA
    assert math.isnan(certainty_coverage_ba_of(_OnlyAB()(_pair(0))))
    assert math.isnan(certainty_coverage_ba_of(SimpleNamespace(value=1.0)))
    assert math.isnan(
        certainty_coverage_ba_of(SimpleNamespace(diagnostic={"certainty_coverage_ba": "x"}))
    )


def test_incremental_round_trips_both_coverages(tmp_path, monkeypatch):
    _patch_registry(monkeypatch)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(0)])
    out = tmp_path / "eval.csv"
    incremental.run_incremental(manifest, ["pairmetric", "onlyab"], out, device="cpu")
    with open(out, newline="", encoding="utf-8") as f:
        rows = {r["metric"]: r for r in csv.DictReader(f)}
    assert float(rows["pairmetric"]["certainty_coverage"]) == _COV
    assert float(rows["pairmetric"]["certainty_coverage_ba"]) == _COV_BA
    assert float(rows["onlyab"]["certainty_coverage"]) == _COV
    assert math.isnan(float(rows["onlyab"]["certainty_coverage_ba"]))


def test_incremental_resume_of_six_column_file_keeps_its_shape(tmp_path, monkeypatch):
    """Files written 2026-09-14 to 2026-10-13 have six columns; appending seven-field
    rows would break every pandas reader. Resume keeps the file's shape and warns."""
    _patch_registry(monkeypatch)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(0), _pair(1)])
    out = tmp_path / "eval.csv"
    out.write_text(
        "pair_id,metric,value,skipped,reason,certainty_coverage\np0,pairmetric,0.1,False,,0.5\n",
        encoding="utf-8",
    )
    warnings: list[str] = []
    sink = logger.add(lambda m: warnings.append(m.record["message"]), level="WARNING")
    try:
        incremental.run_incremental(manifest, ["pairmetric"], out, device="cpu")
    finally:
        logger.remove(sink)
    assert any("certainty_coverage_ba" in w for w in warnings)
    with open(out, newline="", encoding="utf-8") as f:
        raw = list(csv.reader(f))
    assert all(len(r) == 6 for r in raw)
    assert float(raw[-1][5]) == _COV


def test_runner_rows_carry_the_ba_column_in_every_branch() -> None:
    ok = _evaluate_one(_pair(0), _Pair(), device="cpu")
    assert ok["certainty_coverage_ba"] == _COV_BA
    ab = _evaluate_one(_pair(0), _OnlyAB(), device="cpu")
    assert math.isnan(ab["certainty_coverage_ba"])

    class _CudaOnly(_Pair):
        supported_devices = frozenset({"cuda"})

    dev = _evaluate_one(_pair(0), _CudaOnly(), device="cpu")
    assert dev["skipped"] and math.isnan(dev["certainty_coverage_ba"])
    assert {frozenset(r) for r in (ok, ab, dev)} == {frozenset(ok)}
    assert set(EVAL_CSV_COLUMNS) <= set(ok)


def test_geowarp_reverse_coverage_reads_the_right_half() -> None:
    torch = pytest.importorskip("torch")
    from gconbench.metrics.geowarp import median_confident_readout, reverse_coverage

    h, w = 4, 4
    cert = torch.zeros(1, h, 2 * w)
    cert[0, :, :w] = 0.9  # A->B fully confident
    cert[0, :2, w:] = 0.9  # B->A: half the rows confident
    cert[0, 2:, w:] = 0.5  # exactly at the cut counts as a hole (certainty <= 0.5)
    warp = torch.zeros(1, h, 2 * w, 4)
    _med, cov_ab = median_confident_readout(warp, cert)
    assert cov_ab == 1.0
    assert reverse_coverage(cert) == 0.5
