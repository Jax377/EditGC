"""Estimator-vs-ground-truth validation harness (offline diagnostic).

This is NOT a benchmark metric: it measures how accurate a geometry estimator
backbone is against true ground truth, so the noise floor of any
self-consistency metric built on that backbone is known. Run a predictor on a
GT-bearing image and compare to the dataset's ground truth; the median error
over the GT set IS the smallest geometry change that backbone can resolve. A
consistency score below that floor is estimator noise, not a real edit.

It runs the SAME registered ``requires``-declaring metric the eval path uses
(e.g. ``depth_anything_v2_vs_gt``), so the measured error reflects the same
preprocessing the live metrics use. Unlike :func:`gconbench.eval.runner.evaluate`
it keeps the full per-image ``diagnostic`` dict (AbsRel, delta1, ...), which the
summary CSV needs.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from gconbench.eval.runner import _missing_requirements
from gconbench.metrics.base import Metric
from gconbench.schema import CanonicalPair


def validate(pairs: Iterable[CanonicalPair], metric: Metric) -> list[dict[str, Any]]:
    """Run ``metric`` over GT-bearing ``pairs``, one result row each.

    A pair lacking the metric's required GT is skipped (with the same honest
    reason the runner produces, exercising the requires path) rather than
    crashing. A metric error is caught and recorded, never raised, so one bad
    image does not abort a sweep.
    """
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        missing = _missing_requirements(pair, metric.requires)
        if missing:
            rows.append(
                {
                    "pair_id": pair.pair_id,
                    "skipped": True,
                    "reason": f"missing GT: {sorted(missing)}",
                }
            )
            continue
        try:
            res = metric(pair)
        except Exception as exc:  # one bad image must not abort the sweep
            rows.append(
                {
                    "pair_id": pair.pair_id,
                    "skipped": True,
                    "reason": f"error: {type(exc).__name__}: {str(exc)[:200]}",
                }
            )
            continue
        row: dict[str, Any] = {
            "pair_id": pair.pair_id,
            "skipped": bool(res.skipped),
            "value": res.value,
        }
        if res.diagnostic:
            row.update(
                {k: v for k, v in res.diagnostic.items() if isinstance(v, (int, float, str, bool))}
            )
        rows.append(row)
    return rows


def summarize(rows: Iterable[dict[str, Any]], key: str = "value") -> dict[str, float]:
    """Reduce per-image rows to the noise-floor summary for one ``key``.

    Returns count plus median / mean / p90 over the finite, non-skipped values.
    The median is the headline noise-floor number.
    """
    vals = [
        float(r[key])
        for r in rows
        if not r.get("skipped")
        and isinstance(r.get(key), (int, float))
        and math.isfinite(float(r[key]))
    ]
    n = len(vals)
    if n == 0:
        return {"count": 0.0, "median": float("nan"), "mean": float("nan"), "p90": float("nan")}
    vals_sorted = sorted(vals)
    median = vals_sorted[n // 2] if n % 2 else 0.5 * (vals_sorted[n // 2 - 1] + vals_sorted[n // 2])
    p90 = vals_sorted[min(n - 1, math.ceil(0.9 * n) - 1)]
    return {"count": float(n), "median": median, "mean": sum(vals) / n, "p90": p90}


def write_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Write result rows to CSV, columns being the union of all row keys."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    return path


__all__ = ["summarize", "validate", "write_csv"]
