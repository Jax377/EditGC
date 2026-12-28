"""Preserve metric-specific diagnostic columns in the evaluation CSV.

The metrics determine the header on the first write. When resuming, reject any
change to the set of columns before writing another row."""

from __future__ import annotations

import csv
import math

import pytest

from gconbench.data.manifest import write_manifest
from gconbench.eval import incremental
from gconbench.eval.runner import (
    EVAL_CSV_COLUMNS,
    _evaluate_one,
    declared_extra_columns,
    eval_csv_columns,
)
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils.torch_state import IsolatedMetric

# The exact header line of a seven-column eval file, as every file since 2026-10-14 has it.
SEVEN_COLUMN_HEADER = "pair_id,metric,value,skipped,reason,certainty_coverage,certainty_coverage_ba"
SCORER_EXTRAS = ("whole_picture_move_refpx", "scorer_median_refpx")
_W = 3.141592653589793
_D = 0.123456789012345


def _pair(i: int) -> CanonicalPair:
    img = ImageRef(
        path=f"x/{i}.png", sha256="a" * 64, height=4, width=4, channels=3, colorspace="sRGB"
    )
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


class _Plain:
    """A metric of the panel: no extra columns."""

    name = "plain"
    requires = frozenset()
    supported_devices = None

    def __init__(self, device: str | None = None) -> None:
        pass

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        return MetricResult(name=self.name, value=0.5, diagnostic={"certainty_coverage": 0.25})


class _Scorer(_Plain):
    """Scorer-shaped: two extra columns; pair p1 has no whole-picture move (NaN)."""

    name = "scorerlike"
    extra_csv_columns = SCORER_EXTRAS

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        w = float("nan") if pair.pair_id == "p1" else _W
        return MetricResult(
            name=self.name,
            value=1.5,
            diagnostic={
                "certainty_coverage": 0.75,
                "whole_picture_move_refpx": w,
                "scorer_median_refpx": _D,
            },
        )


class _ScorerBoom(_Scorer):
    name = "scorerboom"

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        raise RuntimeError("worker died")


class _ScorerCuda(_Scorer):
    """The device gate of a CUDA-only metric, as the metric itself returns it."""

    name = "scorercuda"
    supported_devices = frozenset({"cuda"})

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        return skip_if_unsupported_device(self.name, "cpu", self.supported_devices)


class _ScorerNeedsDepth(_Scorer):
    name = "scorerdepth"
    requires = frozenset({"depth_gt"})


_FAKES = {c.name: c for c in (_Plain, _Scorer, _ScorerBoom, _ScorerCuda, _ScorerNeedsDepth)}


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr(incremental, "load_all", lambda: None)
    monkeypatch.setattr(incremental.registry, "get", lambda name: _FAKES[name])


def _manifest(tmp_path, n: int = 2):
    m = tmp_path / "m.jsonl"
    write_manifest(m, [_pair(i) for i in range(n)])
    return m


def _lines(path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _raw(path) -> list[list[str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.reader(f))


def _rows(path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# the declaration


def test_the_seven_column_contract_is_unchanged():
    assert ",".join(EVAL_CSV_COLUMNS) == SEVEN_COLUMN_HEADER


def test_a_metric_declares_extra_columns_and_the_harness_passes_them_on():
    assert declared_extra_columns(_Plain) == ()
    assert declared_extra_columns(_Plain()) == ()
    assert declared_extra_columns(_Scorer) == SCORER_EXTRAS
    assert declared_extra_columns(IsolatedMetric(_Scorer())) == SCORER_EXTRAS
    assert declared_extra_columns(IsolatedMetric(_Plain())) == ()
    assert eval_csv_columns([_Plain]) == EVAL_CSV_COLUMNS
    assert eval_csv_columns([]) == EVAL_CSV_COLUMNS
    assert eval_csv_columns([_Plain, _Scorer]) == (*EVAL_CSV_COLUMNS, *SCORER_EXTRAS)
    assert eval_csv_columns([_Scorer, _ScorerBoom]) == (*EVAL_CSV_COLUMNS, *SCORER_EXTRAS)


@pytest.mark.parametrize(
    "bad",
    [
        ("certainty_coverage",),  # a base column
        ("per_region",),  # a key of the buffered runner's rows
        ("w", "w"),  # twice
        ("",),
        "whole_picture_move_refpx",  # a bare string, not a tuple of names
    ],
)
def test_a_bad_declaration_is_refused(bad):
    class _Bad(_Plain):
        extra_csv_columns = bad

    with pytest.raises(ValueError, match="extra_csv_columns"):
        declared_extra_columns(_Bad)


# new files


def test_a_new_file_without_such_a_metric_has_exactly_the_seven_column_header(tmp_path, fakes):
    out = tmp_path / "eval.csv"
    incremental.run_incremental(_manifest(tmp_path), ["plain"], out, device="cpu")
    lines = _lines(out)
    assert lines[0] == SEVEN_COLUMN_HEADER
    assert all(len(r) == 7 for r in _raw(out))


def test_a_new_file_started_with_such_a_metric_carries_them_after_the_seven(tmp_path, fakes):
    out = tmp_path / "eval_scorer_x.csv"
    incremental.run_incremental(_manifest(tmp_path), ["scorerlike"], out, device="cpu")
    assert _lines(out)[0] == SEVEN_COLUMN_HEADER + ",whole_picture_move_refpx,scorer_median_refpx"
    raw = _raw(out)
    assert all(len(r) == 9 for r in raw)
    rows = {r["pair_id"]: r for r in _rows(out)}
    # full precision, as the coverage columns
    assert float(rows["p0"]["whole_picture_move_refpx"]) == _W
    assert float(rows["p0"]["scorer_median_refpx"]) == _D
    assert float(rows["p0"]["value"]) == 1.5 and rows["p0"]["skipped"] == "False"
    # a value without a whole-picture move: value row, the column NaN, never an error row
    assert rows["p1"]["skipped"] == "False" and rows["p1"]["reason"] == ""
    assert math.isnan(float(rows["p1"]["whole_picture_move_refpx"]))
    assert float(rows["p1"]["scorer_median_refpx"]) == _D


def test_a_mixed_new_file_gives_the_other_metric_nan_in_the_extra_columns(tmp_path, fakes):
    out = tmp_path / "eval_mixed.csv"
    incremental.run_incremental(_manifest(tmp_path, 1), ["plain", "scorerlike"], out, device="cpu")
    assert _raw(out)[0] == [*EVAL_CSV_COLUMNS, *SCORER_EXTRAS]
    rows = {r["metric"]: r for r in _rows(out)}
    assert math.isnan(float(rows["plain"]["whole_picture_move_refpx"]))
    assert math.isnan(float(rows["plain"]["scorer_median_refpx"]))
    assert float(rows["scorerlike"]["whole_picture_move_refpx"]) == _W


def test_extra_columns_are_nan_on_error_skip_and_missing_gt_rows(tmp_path, fakes):
    m = _manifest(tmp_path, 1)
    for name in ("scorerboom", "scorercuda", "scorerdepth"):
        out = tmp_path / f"eval_{name}.csv"
        incremental.run_incremental(m, [name], out, device="cpu")
        raw = _raw(out)
        assert raw[0] == [*EVAL_CSV_COLUMNS, *SCORER_EXTRAS]
        (row,) = _rows(out)
        assert row["skipped"] == "True", name
        assert math.isnan(float(row["whole_picture_move_refpx"])), name
        assert math.isnan(float(row["scorer_median_refpx"])), name
    (boom,) = _rows(tmp_path / "eval_scorerboom.csv")
    assert boom["reason"].startswith("error: RuntimeError: worker died")
    (gt,) = _rows(tmp_path / "eval_scorerdepth.csv")
    assert gt["reason"].startswith("missing GT")


# resumed files


def test_a_resumed_seven_column_file_keeps_its_exact_header_and_shape(tmp_path, fakes):
    out = tmp_path / "eval.csv"
    first = f"{SEVEN_COLUMN_HEADER}\np0,plain,0.5,False,,0.25,nan\n"
    out.write_text(first, encoding="utf-8")
    incremental.run_incremental(_manifest(tmp_path), ["plain"], out, device="cpu")
    text = out.read_text(encoding="utf-8")
    assert text.startswith(first)  # nothing before the appended row changed
    assert _lines(out)[0] == SEVEN_COLUMN_HEADER
    assert [len(r) for r in _raw(out)] == [7, 7, 7]


def test_a_resumed_file_with_extra_columns_keeps_its_shape(tmp_path, fakes):
    out = tmp_path / "eval_scorer_x.csv"
    m = _manifest(tmp_path, 1)
    incremental.run_incremental(m, ["scorerlike"], out, device="cpu")
    write_manifest(m, [_pair(0), _pair(1)])  # an appended pair
    stats = incremental.run_incremental(m, ["scorerlike"], out, device="cpu")
    assert stats == {"written": 1, "remaining_before": 1}
    assert _raw(out)[0] == [*EVAL_CSV_COLUMNS, *SCORER_EXTRAS]
    assert [len(r) for r in _raw(out)] == [9, 9, 9]


def test_a_metric_with_extra_columns_is_refused_on_a_file_started_without_them(tmp_path, fakes):
    out = tmp_path / "eval.csv"
    before = f"{SEVEN_COLUMN_HEADER}\np0,plain,0.5,False,,0.25,nan\n"
    out.write_text(before, encoding="utf-8")
    with pytest.raises(ValueError, match="started without"):
        incremental.run_incremental(_manifest(tmp_path), ["scorerlike"], out, device="cpu")
    assert out.read_text(encoding="utf-8") == before  # nothing written
    attempts = out.with_suffix(".csv.attempts")
    assert not attempts.exists() or attempts.read_text(encoding="utf-8") == ""


def test_a_file_with_extra_columns_is_refused_to_a_call_that_does_not_declare_them(tmp_path, fakes):
    out = tmp_path / "eval_scorer_x.csv"
    m = _manifest(tmp_path, 1)
    incremental.run_incremental(m, ["scorerlike"], out, device="cpu")
    before = out.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="not an eval CSV"):
        incremental.run_incremental(m, ["plain"], out, device="cpu")
    assert out.read_text(encoding="utf-8") == before


# the buffered runner (gconbench-eval without --incremental)


def test_buffered_rows_carry_the_extra_columns_of_their_metric_only():
    plain = _evaluate_one(_pair(0), _Plain(), device="cpu")
    # the key set of a row of a metric without extra columns is the one of before
    assert set(plain) == {*EVAL_CSV_COLUMNS, "per_region"}

    ok = _evaluate_one(_pair(0), IsolatedMetric(_Scorer()), device="cpu")
    assert ok["whole_picture_move_refpx"] == _W and ok["scorer_median_refpx"] == _D
    nan_w = _evaluate_one(_pair(1), IsolatedMetric(_Scorer()), device="cpu")
    assert nan_w["skipped"] is False and math.isnan(nan_w["whole_picture_move_refpx"])
    err = _evaluate_one(_pair(0), IsolatedMetric(_ScorerBoom()), device="cpu")
    dev = _evaluate_one(_pair(0), IsolatedMetric(_ScorerCuda()), device="cpu")
    gt = _evaluate_one(_pair(0), IsolatedMetric(_ScorerNeedsDepth()), device="cpu")
    for row in (err, dev, gt):
        assert row["skipped"] is True
        assert all(math.isnan(row[c]) for c in SCORER_EXTRAS)
    # one shape across every branch of one metric
    assert {frozenset(r) for r in (ok, nan_w, err, dev, gt)} == {
        frozenset({*EVAL_CSV_COLUMNS, "per_region", *SCORER_EXTRAS})
    }
