"""Load a ``gconbench-eval`` results CSV and index it by ``pair_id``.

The eval CLI writes a tidy per-pair CSV (``gconbench-eval --out``) with columns
``pair_id, metric, value, per_region, skipped, reason, certainty_coverage``. Set-level metrics
(``clean_fid``) appear as a single row whose ``pair_id`` is ``<set:N>``.

This module joins those scores back onto the generations the viewer already
shows: every viewer cell carries its ``pair_id``, so the join is exact. It uses
the stdlib ``csv`` module on purpose, the viewer stays torch/pandas-free and
starts in well under a second.

A missing or empty CSV is not an error: ``load_scores`` returns empty buckets
and the viewer simply shows no scores (the panel prompts the user to run
``gconbench-eval``).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger


@dataclass
class Scores:
    """Parsed eval results, indexed for the viewer."""

    # pair_id -> metric_name -> {"value": float|None, "skipped": bool, "reason": str|None}
    by_pair: dict[str, dict[str, dict[str, object]]] = field(default_factory=dict)
    # metric_name -> {"value", "skipped", "reason", "pair_id"} for set-level metrics
    set_level: dict[str, dict[str, object]] = field(default_factory=dict)
    source: str | None = None  # path the scores were read from, for logging

    @property
    def is_empty(self) -> bool:
        return not self.by_pair and not self.set_level


def _parse_float(raw: str | None) -> float | None:
    """Parse a CSV value cell. Empty / non-finite / unparseable -> ``None``.

    Non-finite is filtered, not just NaN: an ``inf`` value would survive into
    the manifest and ``json.dumps`` would emit the JSON-invalid ``Infinity``
    token, which kills ``JSON.parse`` in the browser for the whole run.
    """
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    if not math.isfinite(v):
        return None
    return v


def _parse_bool(raw: str | None) -> bool:
    return str(raw).strip().lower() in ("true", "1", "yes")


def _clean_reason(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = raw.strip()
    return s or None


def find_scores_csv(run_dir: Path) -> Path | None:
    """Return the newest ``eval*.csv`` directly under ``run_dir``, or ``None``.

    Prefers an exact ``eval.csv`` if present, otherwise the most recently
    modified ``eval*.csv`` (so ``eval_demo.csv``, ``eval_panel.csv``, etc. are
    picked up without a flag).
    """
    exact = run_dir / "eval.csv"
    if exact.exists():
        return exact
    candidates = sorted(
        run_dir.glob("eval*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def load_scores(path: str | Path | None) -> Scores:
    """Read an eval CSV into a :class:`Scores` index. ``None``/missing -> empty."""
    scores = Scores()
    if path is None:
        return scores
    p = Path(path)
    # is_file, not exists: Path("") normalizes to "." (a directory), and
    # open() on a directory raises instead of degrading to "no scores".
    if not p.is_file():
        return scores

    scores.source = str(p)
    try:
        with open(p, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None or "pair_id" not in reader.fieldnames:
                return scores
            for row in reader:
                pair_id = (row.get("pair_id") or "").strip()
                metric = (row.get("metric") or "").strip()
                if not pair_id or not metric:
                    continue
                entry = {
                    "value": _parse_float(row.get("value")),
                    "skipped": _parse_bool(row.get("skipped")),
                    "reason": _clean_reason(row.get("reason")),
                }
                if pair_id.startswith("<set:"):
                    scores.set_level[metric] = {**entry, "pair_id": pair_id}
                else:
                    scores.by_pair.setdefault(pair_id, {})[metric] = entry
    except (OSError, UnicodeDecodeError, csv.Error) as e:
        # A corrupt/truncated/binary eval CSV must not kill the viewer launch;
        # keep whatever parsed before the error.
        logger.warning(f"scores: failed reading {p}: {e!r}; keeping rows parsed so far")
    return scores


__all__ = ["Scores", "find_scores_csv", "load_scores"]
