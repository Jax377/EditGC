r"""The detection limit of each metric on a camera ladder.

The detection limit was specified before any pairs were scored.
per metric and ladder step, the AUROC of that step's pairs against the same metric's
content-only pairs; the detection limit of a metric is the smallest step from which the
AUROC stays at or above 0.9; intervals resampled by scene.

Detection limit:
  step            provenance.flow_target, the designed rung in px.
  ladder pairs    rows with flow_target > 0 (identity anchors are the zero of the ladder,
                  never a step) and hole_frac_base <= 0.05 (MAX_BASE_HOLE of
                  failure_analysis; --no-hole-filter turns it off and says so).
  negatives       --negatives floor: the rows of --floor-manifest (content-only pairs, no
                  filter), read three times: the albedo floor (recipe intrinsic_albedo),
                  the relight floor (intrinsic_relight) and both pooled. MAIN_FLOOR names
                  the one the table prints (albedo, decided 2026-11-16). A joint ladder
                  (rows with a "content" key) is read kind by kind against the floor of its
                  kind, and pooled against the pooled floor.
                  --negatives anchors: the ladder's own identity anchors (flow_target 0,
                  same hole filter). The construction-matched REFERENCE reading (same
                  forward splat, zero displacement); on HoliCity the only one. A joint
                  ladder: each kind against its own anchors, and pooled.
  direction       METRIC_INFO[m].lower_better, as failure_analysis.orient: higher = more
                  change, so a similarity is turned round. No entry: refused.
  AUROC           P(step pair > negative), ties count half (Mann-Whitney, average ranks).
  steps           a step with fewer than MIN_STEP_N pairs (or fewer negatives) has no AUROC
                  and takes no part in the limit.
  limit           smallest step s whose AUROC is >= THRESHOLD and stays so at every
                  evaluated step above s; None when the largest evaluated step is below.
                  A bootstrap draw evaluates only the steps that have an AUROC at the
                  point.
  bootstrap       clusters = provenance.scene (HoliCity rows, which have none: the
                  panorama of the crop id, the scene of the shared split); a draw takes as
                  many clusters as there are, with replacement, and keeps all their step
                  AND negative pairs; B = 3000; one fresh default_rng(0) per metric and
                  reading. Per-step interval: 2.5/97.5 percentiles over the draws in which
                  the step has an AUROC (n_boot). The limit is recomputed in every draw by
                  the same function; its interval is the 2.5 % point (numpy method "lower")
                  and the 97.5 % point (method "higher") of the B draw limits, a draw
                  without a limit counted as +inf (written null); share_never = share of
                  such draws. Below MIN_CLUSTERS clusters no interval is drawn
                  (too_few_clusters, intervals null).
  no value        a pair with no row for the metric, or whose last row is an "error:" row
                  or a skip, refuses the metric (exit, no file:
                  five of the 13 wrappers write every exception as a skip). A non-finite
                  value without a skip is "no value": dropped and counted in the primary
                  reading; a step or the
                  negatives with more than NO_VALUE_FLAG of their pairs without a value is
                  flagged. For the metrics in NO_VALUE_ABOVE_ALL (geowarp_consistency only)
                  a second, pre-registered entry counts a pair without a value as above
                  every value, on the ladder and among the negatives alike (the editor rule).

Output: one JSON record (schema ladder_detection_limit/1), no
timestamp, NaN as null, an existing file refused before anything is read.

    .venv/Scripts/python.exe scripts/ladder_detection_limit.py \
        --ladder-manifest runs/hypersim_final_warp/manifest.jsonl \
        --floor-manifest runs/hypersim_final_recomb/manifest.jsonl \
        --eval runs/sec51/hypersim_final/_eval/eval_sec51_2026-11-16.csv \
        --label "Hypersim test ladder, content unchanged" \
        --out runs/sec51/detection_limit_hsfinal_2026-11-16.json

CPU, pandas and numpy only.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # CPU only

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "training"))

from shared_split import holicity_panorama

from gconbench.eval.failure_analysis import MAX_BASE_HOLE, MIN_BIN_N
from gconbench.eval.population import PopulationError, metric_values
from gconbench.viewer.metric_info import METRIC_INFO

SCHEMA = "ladder_detection_limit/1"
THRESHOLD = 0.9
B = 3000
BOOT_SEED = 0
MIN_STEP_N = MIN_BIN_N  # 5
MIN_CLUSTERS = 5
NO_VALUE_FLAG = 0.10
STEP_FIELD = "flow_target"
HOLE_FIELD = "hole_frac_base"
NO_VALUE_ABOVE_ALL = frozenset({"geowarp_consistency"})
# The floors of the content-only manifest, by recipe. Every run reads all three (these two
# and both pooled); MAIN_FLOOR is the one the table prints. The main column uses the albedo floor.
FLOOR_KINDS = {"albedo": "intrinsic_albedo", "relight": "intrinsic_relight"}
MAIN_FLOOR: str | None = "albedo"
NEGATIVES = {
    "floor": ("content_only_floor", "primary"),
    "anchors": ("identity_anchors", "reference (construction-matched)"),
}


# ---------------------------------------------------------------------------- statistics
def auroc(pos, neg) -> float:
    """P(pos > neg), ties half (Mann-Whitney). NaN entries are left out; +inf counts (the
    "above every value" reading). NaN when either side is empty."""
    p = np.asarray(pos, dtype=np.float64).ravel()
    n = np.asarray(neg, dtype=np.float64).ravel()
    p, n = p[~np.isnan(p)], n[~np.isnan(n)]
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    return _auroc_sorted(p, np.sort(n))


def _auroc_sorted(p: np.ndarray, n_sorted: np.ndarray) -> float:
    left = np.searchsorted(n_sorted, p, side="left")
    right = np.searchsorted(n_sorted, p, side="right")
    return float((left + 0.5 * (right - left)).sum() / (len(p) * len(n_sorted)))


def limit_of(steps: Sequence, aurocs: Sequence[float], threshold: float = THRESHOLD):
    """Smallest step from which every evaluated (non-NaN) AUROC is >= threshold; None when
    the largest evaluated step is below it or no step is evaluated. Steps ascending."""
    ev = [(s, a) for s, a in zip(steps, aurocs, strict=True) if a is not None and not math.isnan(a)]
    if not ev or ev[-1][1] < threshold:
        return None
    i = len(ev) - 1
    while i > 0 and ev[i - 1][1] >= threshold:
        i -= 1
    return ev[i][0]


def limit_interval(draw_limits: Sequence) -> tuple[float | None, float | None, float | None]:
    """(lo, hi, share_never) of the draw limits: lo = 2.5 % point (method "lower"), hi =
    97.5 % point (method "higher"), None (no limit) counted as +inf and written None.
    No draws: (None, None, None)."""
    arr = np.array([math.inf if v is None else float(v) for v in draw_limits], dtype=float)
    if arr.size == 0:
        return None, None, None
    lo = float(np.percentile(arr, 2.5, method="lower"))
    hi = float(np.percentile(arr, 97.5, method="higher"))
    return _num(lo), _num(hi), float(np.isinf(arr).mean())


def outside_interval(limit, lo, hi) -> bool:
    """True when the point limit lies outside its own bootstrap interval. None means "no
    limit", i.e. +inf, for the point and for either end. Call it only where an interval was
    drawn. The rule "stays" can break in most draws when several steps sit just above the
    threshold, so the point can fall below the 2.5 % point."""
    x = math.inf if limit is None else float(limit)
    lo_ = math.inf if lo is None else float(lo)
    hi_ = math.inf if hi is None else float(hi)
    return bool(x < lo_ or x > hi_)


def lower_better(metric: str) -> bool:
    info = METRIC_INFO.get(metric)
    if info is None:
        raise SystemExit(f"{metric}: no METRIC_INFO entry, so no direction; refused")
    return bool(info.lower_better)


def oriented(values: np.ndarray, lower_is_better: bool) -> np.ndarray:
    """Higher = more change (failure_analysis.orient)."""
    v = np.asarray(values, dtype=np.float64)
    return v if lower_is_better else -v


def _num(x) -> float | None:
    """A float for the record; None for NaN and +-inf."""
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def evaluate(
    ladder: Sequence[tuple[str, float, str]],
    negatives: Sequence[tuple[str, str]],
    values: dict[str, float],
    lower_is_better: bool,
    *,
    b: int = B,
    seed: int = BOOT_SEED,
    no_value: str = "dropped",
    threshold: float = THRESHOLD,
) -> dict:
    """One metric, one reading. ladder: (pair_id, step, cluster); rows with step <= 0 are
    left out. negatives: (pair_id, cluster). values: pair_id -> raw reading (a missing or
    non-finite entry is "no value"). no_value: "dropped" or "above_all"."""
    if no_value not in ("dropped", "above_all"):
        raise ValueError(f"no_value must be 'dropped' or 'above_all', not {no_value!r}")
    ladder = [r for r in ladder if r[1] > 0]
    steps = sorted({float(s) for _, s, _ in ladder})

    def raw(p: str) -> float:
        v = values.get(p, float("nan"))
        return float(v) if v is not None else float("nan")

    def prep(ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
        v = oriented(np.array([raw(p) for p in ids], dtype=float), lower_is_better)
        missing = ~np.isfinite(v)
        if no_value == "above_all":
            v = np.where(missing, math.inf, v)
        return v, missing

    lv, lmiss = prep([p for p, _, _ in ladder])
    ls = np.array([steps.index(float(s)) for _, s, _ in ladder], dtype=int)
    lc = np.array([c for _, _, c in ladder], dtype=object)
    nv, nmiss = prep([p for p, _ in negatives])
    nc = np.array([c for _, c in negatives], dtype=object)
    if no_value == "dropped":
        keep_l, keep_n = ~lmiss, ~nmiss
    else:
        keep_l, keep_n = np.ones(len(lv), bool), np.ones(len(nv), bool)
    pv, ps, pc = lv[keep_l], ls[keep_l], lc[keep_l]
    qv, qc = nv[keep_n], nc[keep_n]

    def step_aurocs(pv_, ps_, q_sorted, allowed) -> list[float]:
        out = []
        for k in range(len(steps)):
            sel = pv_[ps_ == k]
            if not allowed[k] or len(sel) < MIN_STEP_N or len(q_sorted) < MIN_STEP_N:
                out.append(float("nan"))
            else:
                out.append(_auroc_sorted(sel, q_sorted))
        return out

    point = step_aurocs(pv, ps, np.sort(qv), [True] * len(steps))
    lim = limit_of(steps, point, threshold)
    # A draw may evaluate only the steps that have
    # an AUROC at the point; inside a draw such a step still needs MIN_STEP_N drawn pairs.
    at_point = [not math.isnan(a) for a in point]

    # Clusters of the reading: every pair of it, before values are dropped.
    clusters = sorted(set(lc.tolist()) | set(nc.tolist()))
    too_few = len(clusters) < MIN_CLUSTERS
    draws = np.full((0, len(steps)), np.nan)
    draw_limits: list = []
    if not too_few and b > 0:
        gp = {c: np.flatnonzero(pc == c) for c in clusters}
        gq = {c: np.flatnonzero(qc == c) for c in clusters}
        rng = np.random.default_rng(seed)
        rows = []
        for _ in range(b):
            pick = rng.choice(len(clusters), len(clusters), replace=True)
            ip = np.concatenate([gp[clusters[i]] for i in pick])
            iq = np.concatenate([gq[clusters[i]] for i in pick])
            a = step_aurocs(pv[ip], ps[ip], np.sort(qv[iq]), at_point)
            rows.append(a)
            draw_limits.append(limit_of(steps, a, threshold))
        draws = np.array(rows, dtype=float)

    step_rows = []
    for k, s in enumerate(steps):
        at = ls == k
        total = int(at.sum())
        miss = int((lmiss & at).sum())
        col = draws[:, k] if draws.size else np.array([])
        col = col[~np.isnan(col)]
        evaluated = not math.isnan(point[k])
        lo = hi = None
        if evaluated and col.size and not too_few:
            lo, hi = (float(x) for x in np.percentile(col, [2.5, 97.5]))
        step_rows.append(
            {
                "step": s,
                "n": int((ps == k).sum()),
                "no_value": miss,
                "no_value_share": miss / total if total else None,
                "flagged": bool(total and miss / total > NO_VALUE_FLAG),
                "auroc": _num(point[k]),
                "lo": lo,
                "hi": hi,
                "n_boot": int(col.size) if not too_few else 0,
            }
        )
    lim_lo = lim_hi = never = outside = None
    if not too_few and draw_limits:
        lim_lo, lim_hi, never = limit_interval(draw_limits)
        outside = outside_interval(lim, lim_lo, lim_hi)
    evaluated_steps = [s for s, a in zip(steps, point, strict=True) if not math.isnan(a)]
    n_neg_total = len(nv)
    n_neg_miss = int(nmiss.sum())
    return {
        "no_value_rule": no_value,
        "n_neg": len(qv),
        "neg_no_value": n_neg_miss,
        "neg_no_value_share": n_neg_miss / n_neg_total if n_neg_total else None,
        "neg_flagged": bool(n_neg_total and n_neg_miss / n_neg_total > NO_VALUE_FLAG),
        "n_clusters": len(clusters),
        "too_few_clusters": too_few,
        "steps": step_rows,
        "limit": lim,
        "limit_lo": lim_lo,
        "limit_hi": lim_hi,
        "max_step": evaluated_steps[-1] if evaluated_steps else None,
        "share_never": never,
        "limit_outside_interval": outside,
    }


# ---------------------------------------------------------------------------- inputs
def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rows(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _num_field(r: dict, key: str, path) -> float:
    v = (r.get("provenance") or {}).get(key)
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise SystemExit(
            f"{path}: pair {r['pair_id']} has no numeric provenance.{key} ({v!r})"
        ) from None
    if not math.isfinite(x):
        raise SystemExit(f"{path}: pair {r['pair_id']} has a non-finite provenance.{key}")
    return x


def _cluster(r: dict, path) -> tuple[str, str]:
    """(cluster kind, cluster id): provenance.scene, else the panorama of a HoliCity crop."""
    p = r.get("provenance") or {}
    if p.get("scene"):
        return "scene", str(p["scene"])
    if p.get("crop_id"):
        try:
            return "holicity_panorama", holicity_panorama(str(p["crop_id"]))
        except ValueError as e:
            raise SystemExit(f"{path}: {e}") from None
    raise SystemExit(f"{path}: pair {r['pair_id']} has neither provenance.scene nor crop_id")


def read_population(
    ladder_manifest: str | Path,
    floor_manifest: str | Path | None,
    *,
    negatives: str = "floor",
    hole_filter: bool = True,
) -> tuple[list[dict], dict]:
    """(groups, info) of the rule above, with every guard. A group is one set of negatives
    with the step pairs read against it: {"negatives", "ladder_rows", "steps",
    "negatives_rows"}; steps are (pair, step, cluster), negatives_rows (pair, cluster).

    --negatives floor: three groups, the albedo floor, the relight floor (by the floor
    row's recipe) and the pooled floor; a joint ladder is read kind by kind against the
    floor of its kind, and pooled against the pooled floor. --negatives anchors: the
    ladder's identity anchors; one group for a plain ladder, three for a joint ladder."""
    if negatives not in NEGATIVES:
        raise SystemExit(f"--negatives must be one of {sorted(NEGATIVES)}")
    if negatives == "floor" and floor_manifest is None:
        raise SystemExit("--negatives floor needs --floor-manifest")
    if negatives == "anchors" and floor_manifest is not None:
        raise SystemExit(
            "--negatives anchors reads the ladder's own anchors; drop --floor-manifest"
        )
    lad = _rows(ladder_manifest)
    ids = [r["pair_id"] for r in lad]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{ladder_manifest}: a pair_id appears twice")
    has_content = {"content" in (r.get("provenance") or {}) for r in lad}
    if len(has_content) > 1:
        raise SystemExit(
            f"{ladder_manifest}: mixes rows with and without a 'content' key "
            "(a plain and a joint ladder pooled by accident); refused"
        )
    joint = has_content == {True}
    kinds: set[str] = set()
    steps, anchors = [], []  # (pair, step, cluster, content), (pair, cluster, content)
    for r in lad:
        p = r.get("provenance") or {}
        if p.get("control_polarity") != "negative":
            raise SystemExit(f"{ladder_manifest}: pair {r['pair_id']} is not a negative row")
        s = _num_field(r, STEP_FIELD, ladder_manifest)
        h = _num_field(r, HOLE_FIELD, ladder_manifest)
        kind, cl = _cluster(r, ladder_manifest)
        kinds.add(kind)
        content = str(p["content"]) if joint else None
        if joint and content not in FLOOR_KINDS:
            raise SystemExit(f"{ladder_manifest}: pair {r['pair_id']} has content {content!r}")
        if hole_filter and h > MAX_BASE_HOLE:
            continue
        if s > 0:
            steps.append((r["pair_id"], s, cl, content))
        elif s == 0:
            anchors.append((r["pair_id"], cl, content))
        else:
            raise SystemExit(f"{ladder_manifest}: pair {r['pair_id']} has a negative step")

    def ladder_of(k: str | None) -> list[tuple[str, float, str]]:
        return [(q, s, c) for q, s, c, ct in steps if k is None or ct == k]

    def group(name: str, rows: str, st: list, neg: list) -> dict:
        return {"negatives": name, "ladder_rows": rows, "steps": st, "negatives_rows": neg}

    groups: list[dict] = []
    if negatives == "floor":
        floor: dict[str, list[tuple[str, str]]] = {k: [] for k in FLOOR_KINDS}
        for r in _rows(floor_manifest):
            p = r.get("provenance") or {}
            if p.get("control_polarity") != "positive":
                raise SystemExit(f"{floor_manifest}: pair {r['pair_id']} is not a positive row")
            recipe = p.get("recipe")
            k = next((k for k, v in FLOOR_KINDS.items() if v == recipe), None)
            if k is None:
                raise SystemExit(
                    f"{floor_manifest}: pair {r['pair_id']} has recipe {recipe!r}, not one of "
                    f"{sorted(FLOOR_KINDS.values())}"
                )
            kind, cl = _cluster(r, floor_manifest)
            kinds.add(kind)
            floor[k].append((r["pair_id"], cl))
        for k, v in FLOOR_KINDS.items():
            if not floor[k]:
                raise SystemExit(f"{floor_manifest}: no {v} row; every run reads all three floors")
        pooled = [x for k in FLOOR_KINDS for x in floor[k]]
        if len({q for q, _ in pooled}) != len(pooled):
            raise SystemExit(f"{floor_manifest}: a pair_id appears twice")
        if set(ids) & {q for q, _ in pooled}:
            raise SystemExit("the ladder and the floor share a pair_id")
        for k in FLOOR_KINDS:
            rows = f"content={k}" if joint else "all"
            groups.append(group(k, rows, ladder_of(k if joint else None), floor[k]))
        groups.append(group("pooled", "all", ladder_of(None), pooled))
    elif joint:
        for k in FLOOR_KINDS:
            own = [(q, c) for q, c, ct in anchors if ct == k]
            groups.append(group(f"identity_anchors_{k}", f"content={k}", ladder_of(k), own))
        every = [(q, c) for q, c, _ in anchors]
        groups.append(group("identity_anchors_pooled", "all", ladder_of(None), every))
    else:
        every = [(q, c) for q, c, _ in anchors]
        groups.append(group("identity_anchors", "all", ladder_of(None), every))
    if len(kinds) > 1:
        raise SystemExit(f"rows of different cluster kinds {sorted(kinds)}; refused")
    content = None
    if joint:
        content = sorted({str(r["provenance"]["content"]) for r in lad})
    info = {
        "cluster": kinds.pop() if kinds else "scene",
        "content": content,
        "negatives": NEGATIVES[negatives][0],
        "reading_role": NEGATIVES[negatives][1],
        "floor_manifest": None if floor_manifest is None else str(floor_manifest),
    }
    return groups, info


def population_of(groups: Sequence[dict]) -> list[str]:
    """Every pair any group reads, once, in a fixed order."""
    seen: dict[str, None] = {}
    for g in groups:
        for p, _, _ in g["steps"]:
            seen.setdefault(p)
        for p, _ in g["negatives_rows"]:
            seen.setdefault(p)
    return list(seen)


def eval_metrics(eval_files: Sequence[str | Path], population: set[str]) -> list[str]:
    names: set[str] = set()
    for f in eval_files:
        df = pd.read_csv(f, usecols=["pair_id", "metric"], dtype=str)
        names |= set(df.loc[df["pair_id"].isin(population), "metric"])
    return sorted(names)


def read_values(
    eval_files: Sequence[str | Path], metric: str, population: Sequence[str]
) -> dict[str, float]:
    """pair_id -> finite value of `metric` over the population, read through
    population.metric_values (last row per cell; an error row or no row refuses; a skip or
    a non-finite value is no value). A cell held by two eval files is refused."""
    pop = set(population)
    holder: dict[str, str] = {}
    for f in eval_files:
        df = pd.read_csv(f, usecols=["pair_id", "metric"], dtype=str)
        for p in set(df.loc[(df["metric"] == metric) & df["pair_id"].isin(pop), "pair_id"]):
            if p in holder:
                raise SystemExit(
                    f"{metric}: pair {p} is held by two eval files ({holder[p]}, {f}); refused"
                )
            holder[p] = str(f)
    missing = [p for p in population if p not in holder]
    if missing:
        raise SystemExit(
            f"{metric}: {len(missing)} of {len(population)} pairs have no row in any eval "
            f"file (first {missing[:3]}); refused"
        )
    # A skip row invalidates the metric. Five of the 13
    # default-panel wrappers write every exception as a skip, which the runner never
    # retries; on these populations no metric has a legitimate skip, and GeoWarp's only
    # skip is the device gate. A pair without a value is a NaN value without a skip.
    reasons: dict[str, int] = {}
    for f in eval_files:
        df = pd.read_csv(f, usecols=["pair_id", "metric", "skipped", "reason"], dtype=str)
        df = df[(df["metric"] == metric) & df["pair_id"].isin(pop)]
        last = df.drop_duplicates(subset=["pair_id"], keep="last")
        sk = last[last["skipped"].astype(str).str.lower().isin(["true", "1"])]
        for r in sk["reason"].fillna("").astype(str).str[:80]:
            reasons[r] = reasons.get(r, 0) + 1
    if reasons:
        listed = "; ".join(f"{n} x {r!r}" for r, n in sorted(reasons.items()))
        raise SystemExit(f"{metric}: {sum(reasons.values())} skip rows refuse the metric: {listed}")
    out: dict[str, float] = {}
    for f in eval_files:
        sub = [p for p in population if holder[p] == str(f)]
        if not sub:
            continue
        try:
            vals = metric_values(f, metric, sub)
        except PopulationError as e:
            raise SystemExit(f"{metric}: {e}") from None
        out.update({str(k): float(v) for k, v in vals.items()})
    return out


# ---------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ladder-manifest", required=True)
    ap.add_argument("--floor-manifest")
    ap.add_argument("--negatives", choices=sorted(NEGATIVES), default="floor")
    ap.add_argument("--no-hole-filter", action="store_true")
    ap.add_argument("--expect-ladder-sha256", help="refuse a ladder manifest with another sha256")
    ap.add_argument("--expect-floor-sha256", help="refuse a floor manifest with another sha256")
    ap.add_argument("--eval", action="append", required=True, help="eval csv (repeatable)")
    ap.add_argument("--metrics", nargs="+", help="default: every metric of the eval files")
    ap.add_argument("--label", required=True)
    ap.add_argument("--boot", type=int, default=B)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} exists; the reader writes a record once")
    if MAIN_FLOOR not in (*FLOOR_KINDS, "pooled"):
        raise SystemExit(f"the main floor is not pinned (MAIN_FLOOR={MAIN_FLOOR!r})")
    for path, want in ((a.ladder_manifest, a.expect_ladder_sha256),
                       (a.floor_manifest, a.expect_floor_sha256)):  # fmt: skip
        if want is not None:
            if path is None:
                raise SystemExit("an expected floor sha256 without --floor-manifest")
            got = sha256(path)
            if got != want:
                raise SystemExit(f"{path}: sha256 {got} is not the expected {want}; refused")
    groups, info = read_population(
        a.ladder_manifest, a.floor_manifest, negatives=a.negatives, hole_filter=not a.no_hole_filter
    )
    population = population_of(groups)
    metrics = a.metrics or eval_metrics(a.eval, set(population))
    if not metrics:
        raise SystemExit("no metric in the eval files covers this population")
    entries = []
    for m in metrics:
        lb = lower_better(m)
        vals = read_values(a.eval, m, population)
        readings = ["dropped"] + (["above_all"] if m in NO_VALUE_ABOVE_ALL else [])
        for g in groups:
            for rule in readings:
                e = evaluate(
                    g["steps"], g["negatives_rows"], vals, lb, b=a.boot, seed=BOOT_SEED,
                    no_value=rule,
                )  # fmt: skip
                name = "primary" if rule == "dropped" else "no_value_above_all"
                main_entry = (
                    a.negatives == "floor" and g["negatives"] == MAIN_FLOOR and name == "primary"
                )
                entries.append(
                    {
                        "metric": m,
                        "reading": name,
                        "negatives": g["negatives"],
                        "ladder_rows": g["ladder_rows"],
                        "main": main_entry,
                        "lower_better": lb,
                        **e,
                    }
                )
    step_pairs = {p for g in groups for p, _, _ in g["steps"]}
    neg_pairs = {p for g in groups for p, _ in g["negatives_rows"]}
    all_steps = sorted({s for g in groups for _, s, _ in g["steps"]})
    clusters = sorted(
        {c for g in groups for _, _, c in g["steps"]}
        | {c for g in groups for _, c in g["negatives_rows"]}
    )
    rec = {
        "schema": SCHEMA,
        "label": a.label,
        "threshold": THRESHOLD,
        "bootstrap_B": a.boot,
        "bootstrap_seed": BOOT_SEED,
        "cluster": info["cluster"],
        "min_clusters": MIN_CLUSTERS,
        "step_field": STEP_FIELD,
        "negatives": info["negatives"],
        "reading_role": info["reading_role"],
        "main_floor": MAIN_FLOOR,
        "anchors": "excluded" if a.negatives == "floor" else "negatives",
        "hole_filter": None if a.no_hole_filter else {"field": HOLE_FIELD, "max": MAX_BASE_HOLE},
        "min_step_n": MIN_STEP_N,
        "no_value_flag_share": NO_VALUE_FLAG,
        "floor": (
            "the floor manifest by recipe: albedo (intrinsic_albedo), relight "
            "(intrinsic_relight) and both pooled; no hole filter"
            if a.negatives == "floor"
            else None
        ),
        "ladder_manifest": {"path": str(a.ladder_manifest), "sha256": sha256(a.ladder_manifest)},
        "floor_manifest": (
            None
            if a.floor_manifest is None
            else {"path": str(a.floor_manifest), "sha256": sha256(a.floor_manifest)}
        ),
        "eval_files": [{"path": str(f), "sha256": sha256(f)} for f in a.eval],
        "content": info["content"],
        "steps": all_steps,
        "n_step_pairs": len(step_pairs),
        "n_negatives": len(neg_pairs),
        "n_clusters": len(clusters),
        "metrics": entries,
    }
    text = json.dumps(rec, indent=1, allow_nan=False) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(out)
    print(
        f"wrote {out} ({len(entries)} entries, {len(step_pairs)} step pairs, "
        f"{len(neg_pairs)} negatives, main floor {MAIN_FLOOR})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
