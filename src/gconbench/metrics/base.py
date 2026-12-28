"""Metric protocol and result type.

Every metric implements ``__call__(pair: CanonicalPair) -> MetricResult``.
Metrics declare ``requires`` so the runner can skip a pair that lacks the
required ground truth, and ``supported_devices`` so the runner can skip on
hardware that lacks the necessary backbone.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from gconbench.schema import CanonicalPair
from gconbench.utils.device import is_supported

_log = logging.getLogger(__name__)


@dataclass
class MetricResult:
    """Outcome of one metric on one pair."""

    name: str
    value: float
    per_region: dict[str, float] | None = None
    diagnostic: dict[str, Any] | None = None
    skipped: bool = False
    skip_reason: str | None = None


def skip_if_unsupported_device(
    name: str, device: str, supported: frozenset[str] | set[str] | None
) -> MetricResult | None:
    """Return a skipped ``MetricResult`` (with a warning) on an unsupported device.

    Implements the "skip with a warning, no silent fallback" rule: a
    metric whose backbone lacks support for ``device`` must not quietly run on
    CPU instead. Returns ``None`` when the device is supported and the caller
    should proceed.
    """
    if is_supported(device, supported):
        return None
    reason = (
        f"device {device!r} not supported by {name!r}; "
        f"supported={sorted(supported) if supported else 'all'}. Skipping (no silent fallback)."
    )
    _log.warning(reason)
    return MetricResult(name=name, value=float("nan"), skipped=True, skip_reason=reason)


# Geometry fields a metric may ask for.
GeometryRequirement = (
    str  # one of: "depth_gt", "normals_gt", "perspective_field_gt", "camera", "mask_fg"
)


@runtime_checkable
class Metric(Protocol):
    """Protocol implemented by every metric."""

    name: str
    requires: frozenset[GeometryRequirement]
    supported_devices: frozenset[str] | None  # None means all devices

    def __call__(self, pair: CanonicalPair) -> MetricResult: ...
