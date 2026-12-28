"""Crash-resilient incremental eval (gconbench.eval.incremental)."""

from __future__ import annotations

import csv
from types import SimpleNamespace
from typing import ClassVar

from gconbench.data.manifest import write_manifest
from gconbench.eval import incremental
from gconbench.schema import CanonicalPair, Geometry, ImageRef

_SHA = "a" * 64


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


class _FakeMetric:
    requires: ClassVar[frozenset[str]] = frozenset()  # the runner reads it

    def __init__(self, device: str | None = None) -> None:
        pass

    def __call__(self, pair: CanonicalPair) -> SimpleNamespace:
        return SimpleNamespace(value=0.5, skipped=False, skip_reason=None)


def _patch_registry(monkeypatch) -> None:
    monkeypatch.setattr(incremental, "load_all", lambda: None)
    monkeypatch.setattr(incremental.registry, "get", lambda name: _FakeMetric)


def test_run_incremental_writes_every_cell(tmp_path, monkeypatch) -> None:
    _patch_registry(monkeypatch)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(i) for i in range(3)])
    out = tmp_path / "eval.csv"

    stats = incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    assert stats == {"written": 3, "remaining_before": 3}

    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert [r["pair_id"] for r in rows] == ["p0", "p1", "p2"]
    assert all(r["metric"] == "fake" and r["value"] == "0.5" for r in rows)
    # The attempts sidecar exists and recorded each cell before the call.
    assert out.with_suffix(out.suffix + ".attempts").exists()


def test_run_incremental_resumes_done_cells(tmp_path, monkeypatch) -> None:
    _patch_registry(monkeypatch)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(i) for i in range(3)])
    out = tmp_path / "eval.csv"

    incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    # Second run: every cell already in the CSV -> nothing remaining, nothing written.
    stats = incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    assert stats == {"written": 0, "remaining_before": 0}
    assert len(list(csv.DictReader(out.open(encoding="utf-8")))) == 3


# Resume rule. A metric EXCEPTION is written as a row
# with skipped=True and reason "error: ...". That pair was never scored, so a resume must
# retry it. A deliberate skip (the metric says the pair is out of its scope) is an
# answer and must not be retried. A native crash leaves an attempt without a row and
# stays poison, also when it happens during the retry of an exception cell.


class _Scripted:
    """A metric whose answer per pair is scripted per call: a float, 'skip' or an
    Exception instance. Calls are recorded on the class."""

    requires: ClassVar[frozenset[str]] = frozenset()
    plan: ClassVar[dict[str, list]] = {}
    calls: ClassVar[list[str]] = []

    def __init__(self, device: str | None = None) -> None:
        pass

    def __call__(self, pair: CanonicalPair) -> SimpleNamespace:
        type(self).calls.append(pair.pair_id)
        steps = type(self).plan.get(pair.pair_id, [0.5])
        step = steps.pop(0) if len(steps) > 1 else steps[0]
        if isinstance(step, Exception):
            raise step
        if step == "skip":
            return SimpleNamespace(value=float("nan"), skipped=True, skip_reason="no gt depth")
        return SimpleNamespace(value=step, skipped=False, skip_reason=None)


def _scripted(monkeypatch, tmp_path, plan):
    _Scripted.plan = {k: list(v) for k, v in plan.items()}
    _Scripted.calls = []
    monkeypatch.setattr(incremental, "load_all", lambda: None)
    monkeypatch.setattr(incremental.registry, "get", lambda name: _Scripted)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(i) for i in range(3)])
    return manifest, tmp_path / "eval.csv"


def _rows(out):
    return list(csv.DictReader(out.open(encoding="utf-8")))


def test_exception_row_is_retried_on_resume_and_then_counts_as_done(tmp_path, monkeypatch) -> None:
    oom = RuntimeError("CUDA out of memory, tried to allocate 2 GiB")
    manifest, out = _scripted(monkeypatch, tmp_path, {"p1": [oom, 0.7]})

    stats = incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    assert stats == {"written": 3, "remaining_before": 3}
    p1 = [r for r in _rows(out) if r["pair_id"] == "p1"]
    assert len(p1) == 1 and p1[0]["skipped"] == "True" and p1[0]["reason"].startswith("error: ")

    _Scripted.calls = []
    stats = incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    assert stats == {"written": 1, "remaining_before": 1}  # only the cell that raised
    assert _Scripted.calls == ["p1"]
    p1 = [r for r in _rows(out) if r["pair_id"] == "p1"]
    assert [r["skipped"] for r in p1] == ["True", "False"]  # the LAST row of a cell is the cell
    assert p1[-1]["value"] == "0.7"

    stats = incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    assert stats == {"written": 0, "remaining_before": 0}


def test_deliberate_skip_is_an_answer_and_is_not_retried(tmp_path, monkeypatch) -> None:
    manifest, out = _scripted(monkeypatch, tmp_path, {"p1": ["skip"]})
    incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    p1 = [r for r in _rows(out) if r["pair_id"] == "p1"]
    assert p1[0]["skipped"] == "True" and p1[0]["reason"] == "no gt depth"

    _Scripted.calls = []
    stats = incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    assert stats == {"written": 0, "remaining_before": 0}
    assert _Scripted.calls == []


def test_exception_that_persists_is_retried_every_resume_and_never_done(
    tmp_path, monkeypatch
) -> None:
    manifest, out = _scripted(monkeypatch, tmp_path, {"p1": [ValueError("bad image")]})
    incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    for _ in range(2):
        stats = incremental.run_incremental(manifest, ["fake"], out, device="cpu")
        assert stats == {"written": 1, "remaining_before": 1}
    p1 = [r for r in _rows(out) if r["pair_id"] == "p1"]
    assert len(p1) == 3 and all(r["reason"].startswith("error: ValueError") for r in p1)


def test_native_crash_cell_stays_poison(tmp_path, monkeypatch) -> None:
    """An attempt without a row: the process died inside the metric. Skipped after one
    crash, as before, so the run keeps making forward progress."""
    manifest, out = _scripted(monkeypatch, tmp_path, {})
    out.with_suffix(out.suffix + ".attempts").write_text("p1\tfake\n", encoding="utf-8")
    stats = incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    assert stats == {"written": 2, "remaining_before": 2}
    assert _Scripted.calls == ["p0", "p2"]


def test_exception_cell_whose_retry_crashed_natively_becomes_poison(tmp_path, monkeypatch) -> None:
    """One exception row but two attempts: the retry never wrote a row. Retrying again
    would crash the process again on every resume."""
    manifest, out = _scripted(monkeypatch, tmp_path, {"p1": [RuntimeError("x"), 0.7]})
    incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    att = out.with_suffix(out.suffix + ".attempts")
    att.write_text(att.read_text(encoding="utf-8") + "p1\tfake\n", encoding="utf-8")

    _Scripted.calls = []
    stats = incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    assert stats == {"written": 0, "remaining_before": 0}
    assert _Scripted.calls == []


def test_exception_rows_carry_the_shared_prefix(tmp_path, monkeypatch) -> None:
    """Runner and readers take the prefix from gconbench.eval.csv_rows (no pandas here:
    importing it after torch crashes this process natively on Windows)."""
    from gconbench.eval import csv_rows

    assert incremental.ERROR_PREFIX is csv_rows.ERROR_PREFIX
    manifest, out = _scripted(monkeypatch, tmp_path, {"p1": [RuntimeError("boom")]})
    incremental.run_incremental(manifest, ["fake"], out, device="cpu")
    reasons = {r["pair_id"]: r["reason"] for r in _rows(out)}
    assert reasons["p1"].startswith(csv_rows.ERROR_PREFIX + " RuntimeError: boom")
    assert reasons["p0"] == "" and reasons["p2"] == ""


# requires. A metric that needs ground
# truth, on a pair without it, is skipped BEFORE the metric runs, with the reason the
# stock runner gives. Before the fix the incremental path called the metric, which
# raised AttributeError on the missing field; the cell became an exception row and was
# called again on every resume.


class _NeedsDepth:
    """Reads ``geometry.depth_gt`` the way the vs-GT metrics do; records its calls."""

    name: ClassVar[str] = "needs_depth"
    requires: ClassVar[frozenset[str]] = frozenset({"depth_gt"})
    supported_devices: ClassVar[frozenset[str] | None] = None
    calls: ClassVar[list[str]] = []

    def __init__(self, device: str | None = None) -> None:
        pass

    def __call__(self, pair: CanonicalPair) -> SimpleNamespace:
        type(self).calls.append(pair.pair_id)
        _ = pair.geometry.depth_gt.path  # AttributeError when the pair has no depth
        return SimpleNamespace(value=0.25, skipped=False, skip_reason=None)


def _pair_with_depth(i: int) -> CanonicalPair:
    from gconbench.schema import ArrayRef

    depth = ArrayRef(path=f"gt/{i}.npy", sha256=_SHA, shape=(4, 4), dtype="float32", unit="meters")
    return _pair(i).model_copy(update={"geometry": Geometry(depth_gt=depth)})


def test_pair_without_required_gt_is_skipped_like_the_stock_runner_and_not_retried(
    tmp_path, monkeypatch
) -> None:
    from gconbench.eval.runner import _evaluate_one

    _NeedsDepth.calls = []
    monkeypatch.setattr(incremental, "load_all", lambda: None)
    monkeypatch.setattr(incremental.registry, "get", lambda name: _NeedsDepth)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(0), _pair_with_depth(1), _pair(2)])
    out = tmp_path / "eval.csv"

    stats = incremental.run_incremental(manifest, ["needs_depth"], out, device="cpu")
    assert stats == {"written": 3, "remaining_before": 3}
    assert _NeedsDepth.calls == ["p1"]  # the metric never sees a pair without its GT

    rows = {r["pair_id"]: r for r in _rows(out)}
    assert len(_rows(out)) == 3
    # The reason is the stock runner's, taken from the stock runner (no typed copy).
    stock = _evaluate_one(_pair(0), _NeedsDepth(), device="cpu")
    assert stock["reason"] == "missing GT: ['depth_gt']"
    for pid in ("p0", "p2"):
        assert rows[pid]["skipped"] == "True"
        assert rows[pid]["reason"] == stock["reason"]
        assert rows[pid]["value"] == "nan"
        assert not incremental._is_exception_row(rows[pid])
    assert rows["p1"]["skipped"] == "False" and rows["p1"]["value"] == "0.25"

    # A skip for missing GT is an answer: a resume runs nothing and writes nothing.
    _NeedsDepth.calls = []
    stats = incremental.run_incremental(manifest, ["needs_depth"], out, device="cpu")
    assert stats == {"written": 0, "remaining_before": 0}
    assert _NeedsDepth.calls == []
    assert len(_rows(out)) == 3
    # No attempt is recorded for a cell the metric was never called on.
    attempts = out.with_suffix(out.suffix + ".attempts").read_text(encoding="utf-8")
    assert attempts.splitlines() == ["p1\tneeds_depth"]


def test_unknown_requirement_is_refused_by_the_incremental_path_too(tmp_path, monkeypatch) -> None:
    """Same check as the stock runner: a mistyped requirement raises, it does not read
    as missing GT on every pair."""
    import pytest

    class _Typo(_NeedsDepth):
        requires: ClassVar[frozenset[str]] = frozenset({"depth"})  # should be depth_gt

    monkeypatch.setattr(incremental, "load_all", lambda: None)
    monkeypatch.setattr(incremental.registry, "get", lambda name: _Typo)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(0)])
    with pytest.raises(ValueError, match="unknown geometry field"):
        incremental.run_incremental(manifest, ["typo"], tmp_path / "eval.csv", device="cpu")
