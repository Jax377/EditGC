"""Process-global torch numerics flags, and scoring each metric under the flags it was validated at.

Some backbones flip torch's global numerics flags when they load: MEt3R's MASt3R
import sets matmul TF32 on at module scope (``croco.py:13``), pyiqa sets
``cudnn.deterministic`` when a metric is created. In a shared process every
metric scored afterwards inherited those flags, which is how the shipped
``hypersim_ladder_v2`` RoMa column came out as a TF32 scoring (Audit D,
``docs/metric_fidelity.md`` 5e/5g).

The contract, in one place:

* The validated state of a metric is the one a solo ``gconbench-eval --metrics
  <name>`` process produces. For most metrics that is torch's defaults
  (:data:`DEFAULTS`). A metric whose backbone establishes something else
  declares it as a class attribute ``torch_globals`` (met3r, pyiqa), so the fact
  is greppable in the metric's own file rather than hidden in runtime order.
* Both eval runners wrap every metric in :class:`IsolatedMetric`, which applies
  the metric's declared flags around every call and restores the caller's
  flags afterwards. No metric defends itself, and the harness does not own the
  process either.
* If a backbone changes the flags during a call without a declaration, the
  wrapper warns once. That is the drift detector for the next backbone.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:  # annotations only: utils must not import the metrics layer at runtime
    from gconbench.metrics.base import Metric, MetricResult
    from gconbench.schema import CanonicalPair

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class TorchGlobals:
    """The global numerics flags Audit D scanned backbones for (``flag_mutators.py``).

    ``matmul_precision`` is torch's single switch for matmul TF32: ``"highest"``
    is TF32 off, ``"high"`` and ``"medium"`` are TF32 on.
    """

    matmul_precision: str
    cudnn_tf32: bool
    cudnn_deterministic: bool
    cudnn_benchmark: bool


# torch's own defaults (verified on 2.5.1; the stock values since 1.12).
DEFAULTS = TorchGlobals(
    matmul_precision="highest",
    cudnn_tf32=True,
    cudnn_deterministic=False,
    cudnn_benchmark=False,
)


def capture() -> TorchGlobals:
    return TorchGlobals(
        matmul_precision=torch.get_float32_matmul_precision(),
        cudnn_tf32=torch.backends.cudnn.allow_tf32,
        cudnn_deterministic=torch.backends.cudnn.deterministic,
        cudnn_benchmark=torch.backends.cudnn.benchmark,
    )


def apply(state: TorchGlobals) -> None:
    torch.set_float32_matmul_precision(state.matmul_precision)
    torch.backends.cudnn.allow_tf32 = state.cudnn_tf32
    torch.backends.cudnn.deterministic = state.cudnn_deterministic
    torch.backends.cudnn.benchmark = state.cudnn_benchmark


@contextmanager
def isolated(state: TorchGlobals = DEFAULTS) -> Iterator[None]:
    """Run the block under ``state`` and restore the caller's flags afterwards."""
    outer = capture()
    apply(state)
    try:
        yield
    finally:
        apply(outer)


def declared_globals(metric: object) -> TorchGlobals:
    """The flags a metric was validated at: its ``torch_globals`` or torch's defaults."""
    return getattr(metric, "torch_globals", DEFAULTS)


class IsolatedMetric:
    """Score a metric under its declared flags, whatever ran earlier in the process."""

    def __init__(self, metric: Metric) -> None:
        self.metric = metric
        self.state = declared_globals(metric)
        self._checked = False

    @property
    def name(self) -> str:
        return self.metric.name

    @property
    def requires(self) -> frozenset[str]:
        return self.metric.requires

    @property
    def supported_devices(self) -> frozenset[str] | None:
        return self.metric.supported_devices

    @property
    def extra_csv_columns(self) -> tuple[str, ...]:
        """The metric's own eval CSV columns (gconbench.eval.runner.declared_extra_columns)."""
        return getattr(self.metric, "extra_csv_columns", ())

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        with isolated(self.state):
            try:
                return self.metric(pair)
            finally:
                if not self._checked:
                    self._checked = True
                    left = capture()
                    if left != self.state:
                        _log.warning(
                            "%s changed torch's global flags while scoring (%s -> %s) without "
                            "declaring them; add a `torch_globals` class attribute so every call "
                            "runs under the flags this backbone expects (gconbench.utils.torch_state)",
                            self.metric.name,
                            self.state,
                            left,
                        )


__all__ = [
    "DEFAULTS",
    "IsolatedMetric",
    "TorchGlobals",
    "apply",
    "capture",
    "declared_globals",
    "isolated",
]
