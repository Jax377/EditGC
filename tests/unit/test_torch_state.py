"""Apply each metric's declared torch flags and restore the caller's settings."""

from __future__ import annotations

import logging
from dataclasses import replace

import pytest
import torch

from gconbench.utils import torch_state as ts

# What met3r's MASt3R import does at module scope (croco.py:13), and what pyiqa
# does on create_metric: the two real mutators in the panel.
_TF32_ON = replace(ts.DEFAULTS, matmul_precision="high")
_DETERMINISTIC = replace(ts.DEFAULTS, cudnn_deterministic=True)


class _Backbone:
    """A metric whose backbone may set global flags the first time it is called."""

    name = "fake_backbone"
    requires: frozenset[str] = frozenset()
    supported_devices = None

    def __init__(
        self,
        *,
        sets: ts.TorchGlobals | None = None,
        declares: ts.TorchGlobals | None = None,
        raises: bool = False,
    ) -> None:
        self.sets = sets
        if declares is not None:
            self.torch_globals = declares
        self.raises = raises
        self.seen: list[ts.TorchGlobals] = []  # flags in effect during each call
        self.loaded = False

    def __call__(self, pair):
        if self.sets is not None and not self.loaded:
            ts.apply(self.sets)  # the import-time side effect
            self.loaded = True
        self.seen.append(ts.capture())
        if self.raises:
            raise RuntimeError("backbone failed")
        return "result"


def test_capture_apply_round_trip() -> None:
    before = ts.capture()
    ts.apply(_TF32_ON)
    assert ts.capture() == _TF32_ON
    assert torch.backends.cuda.matmul.allow_tf32 is True  # "high" is TF32 on
    ts.apply(before)
    assert ts.capture() == before
    assert torch.backends.cuda.matmul.allow_tf32 is (before.matmul_precision != "highest")


def test_isolated_restores_the_caller_even_on_error() -> None:
    ts.apply(_TF32_ON)
    with pytest.raises(RuntimeError), ts.isolated():
        assert ts.capture() == ts.DEFAULTS
        raise RuntimeError("inside")
    assert ts.capture() == _TF32_ON


def test_declared_flags_apply_on_every_call_and_never_leak() -> None:
    ts.apply(ts.DEFAULTS)
    met3r_like = ts.IsolatedMetric(_Backbone(sets=_TF32_ON, declares=_TF32_ON))
    pyiqa_like = ts.IsolatedMetric(_Backbone(sets=_DETERMINISTIC, declares=_DETERMINISTIC))
    plain = ts.IsolatedMetric(_Backbone())

    # Interleaved like a pair-major runner: each metric sees its own flags only.
    for pair in ("p1", "p2", "p3"):
        assert met3r_like(pair) == "result"
        assert plain(pair) == "result"
        assert pyiqa_like(pair) == "result"
    assert met3r_like.metric.seen == [_TF32_ON] * 3
    assert pyiqa_like.metric.seen == [_DETERMINISTIC] * 3
    assert plain.metric.seen == [ts.DEFAULTS] * 3

    # A second wrapper around a declared metric gets the same flags even though
    # the backbone's import-time flip already happened (the case a capture
    # heuristic gets wrong).
    again = ts.IsolatedMetric(_Backbone(declares=_TF32_ON))
    again("p1")
    assert again.metric.seen == [_TF32_ON]

    # And the process is left as the harness found it.
    assert ts.capture() == ts.DEFAULTS


def test_undeclared_mutation_warns_once_and_does_not_leak(caplog: pytest.LogCaptureFixture) -> None:
    ts.apply(ts.DEFAULTS)
    sneaky = ts.IsolatedMetric(_Backbone(sets=_TF32_ON))
    plain = ts.IsolatedMetric(_Backbone())
    with caplog.at_level(logging.WARNING, logger="gconbench.utils.torch_state"):
        sneaky("p1")
        plain("p1")
        sneaky("p2")
    warnings = [r for r in caplog.records if "without declaring" in r.getMessage()]
    assert len(warnings) == 1 and "fake_backbone" in warnings[0].getMessage()
    assert plain.metric.seen == [ts.DEFAULTS]
    assert ts.capture() == ts.DEFAULTS


def test_isolated_metric_restores_a_non_default_caller_state_even_on_error() -> None:
    """The harness does not own the process: whatever the caller had set (a
    training script, a notebook) is back after the metric returns or raises."""
    ts.apply(_DETERMINISTIC)
    ok = ts.IsolatedMetric(_Backbone(declares=_TF32_ON))
    ok("p1")
    assert ok.metric.seen == [_TF32_ON]
    assert ts.capture() == _DETERMINISTIC

    failing = ts.IsolatedMetric(_Backbone(sets=_TF32_ON, raises=True))
    with pytest.raises(RuntimeError, match="backbone failed"):
        failing("p1")
    assert ts.capture() == _DETERMINISTIC


def test_isolated_metric_exposes_the_protocol_fields() -> None:
    from gconbench.metrics.base import Metric

    inner = _Backbone()
    m = ts.IsolatedMetric(inner)
    assert (m.name, m.requires, m.supported_devices) == (
        inner.name,
        inner.requires,
        inner.supported_devices,
    )
    assert m.metric is inner
    assert m.state == ts.DEFAULTS
    assert isinstance(m, Metric)
