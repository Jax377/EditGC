"""Population guard for readers of per-pair score files.

A manifest is the population. A score file written before the manifest was fixed still
holds rows of pairs that were removed and has no row for pairs that were added. For example,
the Hypersim ladder lost 49 warp rows and gained 47, the ScanNet++ test tier lost two
scenes, AlignedImages lost its shifted pairs. A reader that iterates the score file
quotes the old population; one that iterates the manifest and skips unscored pairs quotes
a population nobody defined. Both are silent.

So every reader of a quoted number does two things, with the functions below:
  1. keep only the pairs of the CURRENT manifest (``join_population``);
  2. refuse, with ``PopulationError``, when a pair of the current manifest has no score
     row (``require_population``).

What counts as a score row (``answered``). A value does. So does a DELIBERATE skip: the
metric declared the pair out of its scope (``skipped=True`` with its own reason, e.g.
spatial_relation_consistency on a frame with fewer than two objects). A row the
incremental runner wrote because the metric RAISED does not: it is ``skipped=True`` with
reason ``error: ...`` (gconbench.eval.csv_rows), and the pair was never scored. The
runner tries that cell again on its next run (gconbench.eval.incremental, since
2026-11-14; before, it counted as done for ever), so the row is a cell still open, not a
result. Readers that took it for a skip would compute their statistic on fewer pairs
without saying so.

A reader can also check that the manifest on disk IS the fixed population
(``require_sha256``, ``require_no_scenes``): a fresh ingest brings dropped rows back.

Pandas and numpy only; no torch.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from gconbench.eval.csv_rows import ERROR_PREFIX

# runs/hypersim_ladder_v2/manifest.jsonl after the population correction: 1,714
# pairs = 1,414 warp negatives + 300 recomb positives.
ISSUE15_LADDER_SHA256 = "bebc4202ebf607108c05c81c6b9879d998521b45f21a290a2847cb186ae91fb0"


class PopulationError(ValueError):
    """A score file does not cover the population it is read for, or a manifest is not
    the population it is taken for."""

    def __init__(self, message: str, missing: list[str] | None = None) -> None:
        super().__init__(message)
        self.missing = missing or []


def manifest_pair_ids(path: str | Path) -> list[str]:
    """The pair ids of a JSONL manifest, in file order."""
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line)["pair_id"] for line in fh if line.strip()]


def answered(df: pd.DataFrame) -> pd.Series:
    """Mask over eval rows (columns ``skipped`` and, if present, ``reason``): True where
    the metric answered for the pair, i.e. a value or a deliberate skip; False where the
    runner recorded an exception (``skipped`` with reason ``error: ...``)."""
    skipped = df["skipped"].astype(str).str.lower().isin(["true", "1"])
    if "reason" not in df.columns:
        return pd.Series(True, index=df.index)
    return ~(skipped & df["reason"].astype(str).str.startswith(ERROR_PREFIX))


def missing_pairs(have: Iterable[str], population: Iterable[str]) -> list[str]:
    """The population pairs with no score row, in population order."""
    have = set(have)
    return [p for p in population if p not in have]


def require_population(have: Iterable[str], population: Sequence[str], what: str) -> None:
    """Raise ``PopulationError`` unless every population pair has a score row."""
    missing = missing_pairs(have, population)
    if missing:
        raise PopulationError(
            f"{what}: {len(missing)} of {len(population)} pairs of the current manifest have "
            f"no score row (first: {missing[:3]}); refusing to read a partial population",
            missing,
        )


def join_population(
    df: pd.DataFrame, population: Sequence[str], what: str, key: str = "pair_id"
) -> pd.DataFrame:
    """The rows of ``df`` whose pair is in the population, in ``df``'s own order.

    ``key`` is a column, or the name of the index. Refuses when a population pair has no
    row (``require_population``) or when a population pair has more than one (it would be
    weighted twice).
    """
    ids = df[key] if key in df.columns else df.index
    require_population(ids, population, what)
    out = df[ids.isin(set(population))]
    out_ids = out[key] if key in out.columns else out.index
    twice = sorted(set(out_ids[out_ids.duplicated()]))
    if twice:
        raise PopulationError(
            f"{what}: {len(twice)} pairs of the population appear more than once "
            f"(first: {twice[:3]}); refusing to weight them twice"
        )
    return out


def metric_values(eval_csv: str | Path, metric: str, population: Sequence[str]) -> pd.Series:
    """One metric's finite, unskipped values for the pairs of a population, read from a
    per-cell eval csv (pair_id, metric, value, skipped, reason), indexed by pair_id in the
    order of ``population``.

    Refuses when a population pair has no row for the metric; an ``error: ...`` row is no
    row (``answered``). A pair the metric skipped deliberately is covered and simply has
    no value. A cell that appears twice keeps its last row.
    """
    df = pd.read_csv(eval_csv, dtype={"pair_id": str, "metric": str})
    rows = df[df["metric"] == metric].drop_duplicates("pair_id", keep="last")
    rows = rows[answered(rows)]
    require_population(rows["pair_id"], population, f"{eval_csv} metric {metric}")
    skipped = rows["skipped"].astype(str).str.lower().isin(["true", "1"])
    vals = pd.to_numeric(rows.loc[~skipped, "value"], errors="coerce")
    ok = rows.loc[~skipped].assign(value=vals).dropna(subset=["value"])
    ok = ok[ok["value"].abs() != float("inf")]
    return ok.set_index("pair_id")["value"].reindex(list(population)).dropna()


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_sha256(path: str | Path, expected: str, what: str) -> None:
    """Raise unless the file is byte for byte the recorded fixed population."""
    got = file_sha256(path)
    if got != expected:
        raise PopulationError(
            f"{what}: {path} (sha256 {got}) is not the fixed population (sha256 {expected}). "
            "A fresh ingest brings dropped rows back; apply the fix again before reading scores"
        )


def require_no_scenes(path: str | Path, scenes: Iterable[str], what: str) -> None:
    """Raise when a manifest still holds a row of a scene that was dropped from it."""
    dropped = set(scenes)
    with open(path, encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    scenes_of = [(r.get("provenance") or {}).get("scene") for r in rows]
    hit = [sc for sc in scenes_of if sc in dropped]
    if hit:
        raise PopulationError(
            f"{what}: {path} holds {len(hit)} row(s) of dropped scenes {sorted(set(hit))}; "
            "it is not the fixed population (a fresh ingest brings them back)"
        )


LABEL_FIELDS = ("flow_target", "warp_magnitude", "hole_frac_base")


def labels_from_rows(rows: Iterable[dict], numeric: Sequence[str] = LABEL_FIELDS) -> pd.DataFrame:
    """Per-pair labels from the provenance of manifest rows, indexed by pair_id: ``scene``
    (the scene_key when the row has one, else the scene), ``polarity`` and the numeric
    label fields as floats (NaN when a row lacks one)."""

    def num(v) -> float:
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    recs = []
    for r in rows:
        p = r.get("provenance") or {}
        rec = {
            "pair_id": r["pair_id"],
            "scene": p.get("scene_key", p.get("scene", "")),
            "polarity": p.get("control_polarity", ""),
        }
        rec.update({k: num(p.get(k)) for k in numeric})
        recs.append(rec)
    return pd.DataFrame(recs).set_index("pair_id")


def manifest_labels(path: str | Path, numeric: Sequence[str] = LABEL_FIELDS) -> pd.DataFrame:
    """``labels_from_rows`` of a JSONL manifest."""
    with open(path, encoding="utf-8") as fh:
        return labels_from_rows((json.loads(line) for line in fh if line.strip()), numeric)


def with_manifest_labels(scores: pd.DataFrame, labels: pd.DataFrame, what: str) -> pd.DataFrame:
    """A per-pair score frame (index pair_id) with its label columns REPLACED by the
    manifest's. A score file stores the labels of the day it was scored; when the labels
    of a population are fixed, the scores of an unchanged image pair stay valid and the
    stored labels do not. Refuses a pair of the frame whose manifest labels are missing
    or not finite."""
    lab = labels.reindex(scores.index)
    numeric = [c for c in lab.columns if c not in ("scene", "polarity")]
    finite = np.isfinite(lab[numeric].to_numpy(dtype=float)).all(axis=1)
    bad = int((~finite).sum())
    if bad:
        raise PopulationError(
            f"{what}: {bad} of {len(scores)} pairs have no finite labels "
            f"({', '.join(numeric)}) in the manifest; refusing"
        )
    return scores.drop(columns=list(lab.columns), errors="ignore").join(lab)
