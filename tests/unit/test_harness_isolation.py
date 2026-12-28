"""Both evaluation runners must restore torch defaults after a metric enables TF32."""

from __future__ import annotations

from dataclasses import replace
from typing import ClassVar

from gconbench.data.manifest import write_manifest
from gconbench.eval import incremental
from gconbench.eval.runner import evaluate
from gconbench.metrics.base import MetricResult
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils import torch_state as ts

_TF32_ON = replace(ts.DEFAULTS, matmul_precision="high")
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


class _Leaker:
    """Declares TF32 on (like met3r) and, like its backbone, also sets it at load."""

    name = "leaker"
    requires: frozenset[str] = frozenset()
    supported_devices = None
    torch_globals = _TF32_ON
    seen: ClassVar[list[ts.TorchGlobals]] = []

    def __init__(self, device: str | None = None) -> None:
        pass

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        ts.apply(_TF32_ON)
        _Leaker.seen.append(ts.capture())
        return MetricResult(name=self.name, value=1.0)


class _Plain:
    name = "plain"
    requires: frozenset[str] = frozenset()
    supported_devices = None
    seen: ClassVar[list[ts.TorchGlobals]] = []

    def __init__(self, device: str | None = None) -> None:
        pass

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        _Plain.seen.append(ts.capture())
        return MetricResult(name=self.name, value=2.0)


def _reset() -> None:
    _Leaker.seen.clear()
    _Plain.seen.clear()
    ts.apply(ts.DEFAULTS)


def test_evaluate_isolates_metrics_from_each_other(tmp_path) -> None:
    _reset()
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(i) for i in range(2)])

    rows = evaluate(manifest, [_Leaker(), _Plain()], device="cpu")

    assert [(r["metric"], r["value"]) for r in rows] == [
        ("leaker", 1.0),
        ("plain", 2.0),
        ("leaker", 1.0),
        ("plain", 2.0),
    ]
    assert _Leaker.seen == [_TF32_ON, _TF32_ON]
    assert _Plain.seen == [ts.DEFAULTS, ts.DEFAULTS]  # pair 2 is not contaminated by pair 1
    assert ts.capture() == ts.DEFAULTS


def test_run_incremental_isolates_metrics_from_each_other(tmp_path, monkeypatch) -> None:
    _reset()
    fakes = {"leaker": _Leaker, "plain": _Plain}
    monkeypatch.setattr(incremental, "load_all", lambda: None)
    monkeypatch.setattr(incremental.registry, "get", lambda name: fakes[name])
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair(i) for i in range(2)])

    stats = incremental.run_incremental(
        manifest, ["leaker", "plain"], tmp_path / "e.csv", device="cpu"
    )

    assert stats == {"written": 4, "remaining_before": 4}
    assert _Leaker.seen == [_TF32_ON, _TF32_ON]
    assert _Plain.seen == [ts.DEFAULTS, ts.DEFAULTS]
    assert ts.capture() == ts.DEFAULTS


def test_fake_metrics_satisfy_the_runner_contract() -> None:
    # The fakes stand in for real metrics; keep them honest about the protocol
    # the runner reads (name, requires, supported_devices, __call__).
    from gconbench.metrics.base import Metric

    _reset()
    for cls in (_Leaker, _Plain):
        m = cls(device="cpu")
        assert isinstance(m, Metric)
        assert isinstance(m(_pair(0)), MetricResult)
    _reset()
