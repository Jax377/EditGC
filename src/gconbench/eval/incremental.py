"""Crash-resilient per-cell metric evaluation (forward progress under native crashes).

The stock per-pair eval (``gconbench-eval``) buffers all results and writes the
CSV once at the end, so a native crash (a CUDA C-extension access violation, exit
``0xC0000005``) in any backbone discards the whole run. Several geometry
backbones use custom CUDA ops (PyTorch3D for MEt3R, the conic-conv op for
NeurVPS, mmcv for Metric3D) that can segfault under accumulated GPU memory, which
a Python ``try/except`` cannot catch.

This writes every ``(pair, metric)`` row to the CSV immediately and flushes, and
records each attempt in a sidecar BEFORE calling the metric. Re-run until
``remaining`` reaches 0.

What a restart skips, and what it runs again (2026-11-14):

- DONE: the cell's last row is an ANSWER, i.e. a value or a deliberate skip (the metric
  declared the pair out of its scope). Never run again.
- POISON: the cell has more attempts in the sidecar than rows in the CSV, so one attempt
  never came back: the process died inside the metric. Skipped after that one crash, so
  the run always makes forward progress.
- RETRIED: everything else. That is a cell never attempted, and a cell whose last row is
  an EXCEPTION row. A Python exception in a metric is written as ``skipped=True`` with
  reason ``error: ...``; the pair was not scored (out of memory when another job starts,
  an unreadable image), so the next run tries it again. Before this rule such a row
  counted as done for ever, and a reader that took it for a deliberate skip computed its
  statistic on fewer pairs without saying so.

Retries append a row. The last row for each cell is authoritative. Readers that
drop skipped rows never see the stale exception rows; ``gconbench.eval.population`` has
the reader-side rule.

Exposed as ``gconbench-eval --incremental --out <csv>``.
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

from loguru import logger

from gconbench.data.manifest import read_manifest
from gconbench.eval.csv_rows import ERROR_PREFIX
from gconbench.eval.runner import (
    EVAL_CSV_COLUMNS,
    _missing_requirements,
    certainty_coverage_ba_of,
    certainty_coverage_of,
    declared_extra_columns,
    extra_values_of,
)
from gconbench.metrics import load_all, registry
from gconbench.utils.torch_state import IsolatedMetric


def _is_exception_row(row: dict) -> bool:
    """A row written because the metric raised: skipped, with reason ``error: ...``."""
    skipped = str(row.get("skipped", "")).strip().lower() in ("true", "1")
    return skipped and str(row.get("reason") or "").startswith(ERROR_PREFIX)


def _load_cells(out: Path) -> tuple[Counter, set[tuple[str, str]]]:
    """(rows per cell, cells whose LAST row is an answer) of an eval CSV."""
    rows: Counter = Counter()
    answered: set[tuple[str, str]] = set()
    if out.exists():
        with open(out, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                cell = (row["pair_id"], row["metric"])
                rows[cell] += 1
                if _is_exception_row(row):
                    answered.discard(cell)
                else:
                    answered.add(cell)
    return rows, answered


def cells_to_skip(out: Path, attempts_path: Path) -> set[tuple[str, str]]:
    """The cells a restart must not run: done (last row is an answer) or poison (more
    attempts than rows, i.e. an attempt that never wrote a row)."""
    rows, answered = _load_cells(out)
    attempts = _load_attempts(attempts_path)
    poison = {cell for cell, n in attempts.items() if n > rows.get(cell, 0)}
    return answered | poison


def _existing_columns(out: Path) -> list[str] | None:
    """Header of an existing eval CSV, or ``None`` if the file is absent/empty."""
    if not out.exists():
        return None
    with open(out, newline="", encoding="utf-8") as f:
        header = next(csv.reader(f), None)
    return header or None


def _load_attempts(path: Path) -> Counter:
    """How often each cell was attempted (one sidecar line per attempt)."""
    seen: Counter = Counter()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "\t" in line:
                pid, name = line.split("\t", 1)
                seen[(pid, name)] += 1
    return seen


def _declared_extras(name: str) -> tuple[str, ...]:
    """The extra columns the registered metric ``name`` declares. An unknown name declares
    none here; its construction below fails and is logged, as before."""
    try:
        cls = registry.get(name)
    except Exception:
        return ()
    return declared_extra_columns(cls)


def run_incremental(
    manifest_path: Path,
    metric_names: Sequence[str],
    out_path: Path,
    *,
    device: str,
) -> dict[str, int]:
    """Evaluate per-pair metrics with immediate per-cell flush + resumable skip.

    Returns ``{"written": n, "remaining_before": m}``. Re-running skips done and
    poison cells and retries a cell whose last row is an exception row (module
    docstring), so a crash loses at most the in-flight cell.
    """
    load_all()
    pairs = list(read_manifest(manifest_path))
    names = [n.strip() for n in metric_names if n.strip()]
    # Extra columns are a property of the file (gconbench.eval.runner): a new file gets the
    # seven columns plus those the metrics of this call declare; a resumed file keeps its
    # header, and must already hold every extra column of this call (checked below).
    extras_of = {n: _declared_extras(n) for n in names}
    extras: list[str] = []
    for ex in extras_of.values():
        extras += [c for c in ex if c not in extras]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    attempts_path = out_path.with_suffix(out_path.suffix + ".attempts")
    skip = cells_to_skip(out_path, attempts_path)
    existing = _existing_columns(out_path)
    new_csv = existing is None
    # Resuming a file written before certainty_coverage existed (five columns):
    # keep that file's own shape so every row stays parseable, and say so. The
    # coverage of cells appended here is NOT persisted; re-score into a fresh
    # file to get it.
    columns = [*EVAL_CSV_COLUMNS, *extras] if new_csv else list(existing)
    known = (*EVAL_CSV_COLUMNS, *extras)
    unknown = [c for c in columns if c not in known]
    if unknown:
        raise ValueError(
            f"{out_path} has columns {columns!r}, not an eval CSV for the metrics {names!r} "
            f"(expected a subset of {list(known)!r}; {unknown!r} are no column of theirs)"
        )
    lacking = [c for c in extras if c not in columns]
    if lacking:
        # Stricter than a legacy file's missing coverage column (warned below): the extra
        # numbers of a metric would be dropped without a sign. Score it into a fresh file.
        owners = sorted(n for n, ex in extras_of.items() if set(ex) & set(lacking))
        raise ValueError(
            f"{out_path} was started without the columns {lacking!r} that {owners!r} write; "
            "a metric with extra columns is scored into a file started with it (a fresh file)"
        )
    missing = [c for c in EVAL_CSV_COLUMNS if c not in columns]
    if not new_csv and missing:
        # Five-column files predate certainty_coverage (2026-09-14), six-column
        # files predate certainty_coverage_ba (2026-10-14).
        logger.warning(
            f"{out_path} is a legacy eval CSV without {', '.join(missing)}; appending "
            f"in its {len(columns)}-column shape, those values of new cells are not "
            "persisted"
        )

    remaining = sum(1 for n in names for p in pairs if (p.pair_id, n) not in skip)
    logger.info(
        f"incremental eval: device={device} metrics={names} "
        f"pairs={len(pairs)} remaining={remaining}"
    )

    written = 0
    with (
        open(out_path, "a", newline="", encoding="utf-8") as out_f,
        open(attempts_path, "a", encoding="utf-8") as att_f,
    ):
        out_w = csv.writer(out_f)
        if new_csv:
            out_w.writerow(columns)
            out_f.flush()

        def _row(
            name: str,
            pair_id: str,
            value,
            skipped: bool,
            reason,
            coverage: float,
            coverage_ba: float = float("nan"),
            extra: dict[str, float] | None = None,
        ):
            full = {
                "pair_id": pair_id,
                "metric": name,
                "value": value,
                "skipped": skipped,
                "reason": reason,
                "certainty_coverage": coverage,
                "certainty_coverage_ba": coverage_ba,
                **dict.fromkeys(extras, float("nan")),  # skipped rows, other metrics
                **(extra or {}),
            }
            return [full[c] for c in columns]

        for name in names:
            try:
                # Each metric scores under its own declared torch flags, see gconbench.utils.torch_state.
                inst = IsolatedMetric(registry.get(name)(device=device))
            except Exception as exc:
                logger.warning(f"cannot construct {name}: {type(exc).__name__}: {exc}")
                continue
            for p in pairs:
                if (p.pair_id, name) in skip:
                    continue
                # The stock runner's own check: a pair without the
                # ground truth the metric declares in ``requires`` is a deliberate skip,
                # written without calling the metric and without an attempt.
                missing = _missing_requirements(p, inst.requires)
                if missing:
                    out_w.writerow(
                        _row(
                            name,
                            p.pair_id,
                            float("nan"),
                            True,
                            f"missing GT: {sorted(missing)}",
                            float("nan"),
                        )
                    )
                    out_f.flush()
                    written += 1
                    continue
                # Record the attempt BEFORE the call: if the next line segfaults,
                # the restart sees this cell as tried and skips it.
                att_f.write(f"{p.pair_id}\t{name}\n")
                att_f.flush()
                try:
                    res = inst(p)
                    out_w.writerow(
                        _row(
                            name,
                            p.pair_id,
                            res.value,
                            res.skipped,
                            res.skip_reason,
                            certainty_coverage_of(res),
                            certainty_coverage_ba_of(res),
                            extra_values_of(res, extras_of[name]),
                        )
                    )
                except Exception as exc:
                    out_w.writerow(
                        _row(
                            name,
                            p.pair_id,
                            float("nan"),
                            True,
                            f"{ERROR_PREFIX} {type(exc).__name__}: {str(exc)[:150]}",
                            float("nan"),
                        )
                    )
                out_f.flush()
                written += 1

    return {"written": written, "remaining_before": remaining}


__all__ = ["run_incremental"]
