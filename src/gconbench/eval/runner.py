"""Evaluation runner: ``(metrics, manifest) -> results``.

The runner is generic: it runs a list of metric instances over a manifest and
records one row per ``(pair, metric)``. A skipped row records *why* (device
unsupported, missing GT) so the result table is honest about coverage.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from loguru import logger

from gconbench.data.manifest import read_manifest
from gconbench.metrics.base import Metric, MetricResult
from gconbench.schema import CanonicalPair
from gconbench.utils.device import is_supported, resolve_device
from gconbench.utils.torch_state import IsolatedMetric

# Both runners and the CLI share this CSV layout (docs/schema.md).
# For dense correspondence metrics, compare floors at matched coverage.
# Coverage is the confident fraction in each direction. A saturated GeoWarp
# pair has zero coverage, a NaN value and skipped=False. Metrics without
# coverage and skipped rows use NaN in the coverage columns.
EVAL_CSV_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "metric",
    "value",
    "skipped",
    "reason",
    "certainty_coverage",
    "certainty_coverage_ba",
)

# A metric can extend a new file via extra_csv_columns. Resuming a file
# preserves its columns and rejects metrics whose diagnostics would be lost.
_ROW_KEYS = ("per_region",)  # a key of the buffered runner's rows, not a diagnostic


def declared_extra_columns(metric: Any) -> tuple[str, ...]:
    """The extra columns a metric class or instance declares (``extra_csv_columns``), in
    order; () for a metric that declares none. A bad declaration raises ValueError."""
    extra = getattr(metric, "extra_csv_columns", ())
    name = getattr(metric, "name", type(metric).__name__)
    if not isinstance(extra, tuple) or not all(isinstance(c, str) and c for c in extra):
        raise ValueError(f"{name}: extra_csv_columns must be a tuple of names, got {extra!r}")
    clash = [c for c in extra if c in EVAL_CSV_COLUMNS or c in _ROW_KEYS]
    if clash or len(set(extra)) != len(extra):
        raise ValueError(
            f"{name}: extra_csv_columns {extra!r} repeats a name or a column of every eval "
            f"CSV ({clash or 'a repeat'})"
        )
    return extra


def eval_csv_columns(metrics: Iterable[Any]) -> tuple[str, ...]:
    """The header of a NEW eval CSV for these metrics: the seven columns, then every extra
    column the metrics declare, once each, in the order of the metrics."""
    cols = list(EVAL_CSV_COLUMNS)
    for m in metrics:
        cols += [c for c in declared_extra_columns(m) if c not in cols]
    return tuple(cols)


def extra_values_of(result: Any, columns: Iterable[str]) -> dict[str, float]:
    """``diagnostic[c]`` as a float (else NaN) for each extra column ``c``."""
    return {c: _diagnostic_float(result, c) for c in columns}


def _diagnostic_float(result: Any, key: str) -> float:
    """``diagnostic[key]`` of a metric result as a float, else NaN.

    Tolerates results without a ``diagnostic`` attribute (test doubles) and
    diagnostics that are not dicts or carry a non-numeric value.
    """
    diag = getattr(result, "diagnostic", None)
    if not isinstance(diag, dict):
        return float("nan")
    cov = diag.get(key)
    if cov is None:
        return float("nan")
    try:
        return float(cov)
    except (TypeError, ValueError):
        return float("nan")


def certainty_coverage_of(result: Any) -> float:
    """``diagnostic["certainty_coverage"]`` (A->B confident fraction), else NaN."""
    return _diagnostic_float(result, "certainty_coverage")


def certainty_coverage_ba_of(result: Any) -> float:
    """``diagnostic["certainty_coverage_ba"]`` (B->A confident fraction), else NaN."""
    return _diagnostic_float(result, "certainty_coverage_ba")


def evaluate(
    manifest_path: Path,
    metrics: Sequence[Metric],
    *,
    device: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Run every metric over every pair in the manifest.

    Returns one result dict per ``(pair, metric)`` cell. Skipped rows are
    included with ``skipped=True`` and a ``reason`` string.
    """
    dev = resolve_device(device)
    logger.info(f"Device: {dev}. Metrics: {[m.name for m in metrics]}")
    # Each metric scores under its own declared torch flags, see gconbench.utils.torch_state.
    isolated = [IsolatedMetric(m) for m in metrics]

    rows: list[dict[str, Any]] = []
    for i, pair in enumerate(read_manifest(manifest_path)):
        if limit is not None and i >= limit:
            break
        for metric in isolated:
            rows.append(_evaluate_one(pair, metric, device=dev))
    return rows


def _evaluate_one(pair: CanonicalPair, metric: Metric, *, device: str) -> dict[str, Any]:
    base = {"pair_id": pair.pair_id, "metric": metric.name}
    # A metric's own extra columns (NaN on every skipped row), so every row of one metric
    # has one shape; a metric without them gives the rows of before.
    extras = declared_extra_columns(metric)
    no_extras = dict.fromkeys(extras, float("nan"))

    # Skip rows carry the full key set like the error and success branches do,
    # so every row in evaluate()'s output has one shape.
    if not is_supported(device, metric.supported_devices):
        return {
            **base,
            "value": float("nan"),
            "per_region": None,
            "skipped": True,
            "reason": f"device {device} unsupported",
            "certainty_coverage": float("nan"),
            "certainty_coverage_ba": float("nan"),
            **no_extras,
        }

    missing = _missing_requirements(pair, metric.requires)
    if missing:
        return {
            **base,
            "value": float("nan"),
            "per_region": None,
            "skipped": True,
            "reason": f"missing GT: {sorted(missing)}",
            "certainty_coverage": float("nan"),
            "certainty_coverage_ba": float("nan"),
            **no_extras,
        }

    try:
        result: MetricResult = metric(pair)
    except Exception as exc:
        logger.warning(f"{metric.name} failed on {pair.pair_id}: {type(exc).__name__}: {exc}")
        return {
            **base,
            "value": float("nan"),
            "per_region": None,
            "skipped": True,
            "reason": f"error: {type(exc).__name__}: {str(exc)[:200]}",
            "certainty_coverage": float("nan"),
            "certainty_coverage_ba": float("nan"),
            **no_extras,
        }
    return {
        **base,
        "value": result.value,
        "per_region": result.per_region,
        "skipped": result.skipped,
        "reason": result.skip_reason,
        "certainty_coverage": certainty_coverage_of(result),
        "certainty_coverage_ba": certainty_coverage_ba_of(result),
        **extra_values_of(result, extras),
    }


def _missing_requirements(pair: CanonicalPair, requires: Iterable[str]) -> set[str]:
    """Return the set of geometry fields the metric requires but the pair lacks.

    Derived from the schema's own field list instead of a hand-written mirror:
    a typo'd requirement (or a new Geometry field this code forgot) previously
    read as "missing GT" and silently skipped the metric on every pair.
    """
    g = pair.geometry
    fields = type(g).model_fields
    missing: set[str] = set()
    for r in requires:
        if r not in fields:
            raise ValueError(
                f"metric requires unknown geometry field {r!r}; valid: {sorted(fields)}"
            )
        if getattr(g, r) is None:
            missing.add(r)
    return missing
