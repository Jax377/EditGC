"""Compare geometry and appearance sensitivity from saved evaluation scores.

For each metric, rank fixed-camera lighting controls in two ways. The raw
ranking shows the largest apparent changes of geometry. The residual
ranking first regresses the metric on LPIPS within each scene and sorts
the remaining differences by their standardized residual. The rankings
give complementary queues for visual inspection.

The ``locus`` field uses the share of variation explained by the appearance
reference to distinguish changes associated with lighting from unexplained
variation. Both analyses use the existing CSVs and manifests. Score direction
and grouping come from ``gconbench.viewer.metric_info``.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from gconbench.eval.population import answered
from gconbench.viewer.metric_info import METRIC_INFO

# A pair whose geometry is provably identical (fixed camera, lighting-only
# change, or an intrinsic recombination of the same frame). Its metric value is
# by construction a false positive.
CONTROL_KINDS = frozenset({"real_real"})
# A pair produced by an image-to-image editor: geometry may or may not have moved.
EDIT_KINDS = frozenset({"model_edit"})

# The appearance axis the residual is taken against. LPIPS is the field's default
# perceptual distance and is *not* a geometry estimator, so regressing on it
# cannot absorb genuine geometry signal on a control (there is none to absorb).
DEFAULT_APPEARANCE_REF = "pyiqa_lpips"
# Independent second axis (DINO/ViT rather than AlexNet). Any conclusion that
# flips between the two is an artifact of the reference, not a property of the
# metric, so both are always reported.
ALT_APPEARANCE_REF = "dreamsim"

# Minimum controls in a scene before an appearance model is fit there. With
# multilum's 24 illuminations per scene this is never binding; it guards small runs.
MIN_SCENE_N = 6
# |resid_z| at or above which a false positive is called "unexplained": the
# appearance model missed it by 2+ within-scene sigma.
UNEXPLAINED_Z = 2.0
# Minimum usable warp negatives before a metric is placed on the geometry axis.
# spatial_relation_consistency skips 74/80 hypersim pairs (a synthetic indoor
# frame has <2 COCO objects), leaving too few points to correlate; it must read
# as ABSENT from the axis, not as a correlation fit to a handful of pairs.
MIN_FLOW_N = 12
# Report small motions separately because a pooled correlation across
# 0 to 500 px is dominated by larger geometry changes.
LOW_FLOW_PX = 20.0
# Percentile of the same-domain appearance floor that a metric must clear before its
# reading counts as "detecting" geometry rather than restating an appearance change.
MDGC_FLOOR_Q = 95.0
# Minimum pairs in a flow bin (or in the floor population) before it is trusted.
MIN_BIN_N = 5
# Below this, a "flow" is the alpha-0 identity anchor's numerical residue (~3e-4 px),
# not a geometry change.
_FLOW_EPS = 0.01


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Run:
    """A run's eval cells joined to its manifest, oriented and typed."""

    run_id: str
    run_dir: Path
    cells: pd.DataFrame  # long: pair_id, metric, value, oriented, + pair metadata
    layers: dict[str, dict[str, dict[str, str]]]  # metric -> layer -> {kind,label}
    # metric -> the manifest pairs that have ANY row for it (a value or an explicit skip).
    # A manifest pair outside this set was never scored for that metric: the score file
    # belongs to another population (see `unscored`).
    scored: dict[str, frozenset[str]] = field(default_factory=dict)
    # metric -> cells dropped because the metric has no METRIC_INFO entry, i.e. it is no
    # longer registered (tests/unit/test_metric_info.py pins every registered metric to an
    # entry). The July eval files of multilum_test still hold the nine removed metrics.
    skipped_metrics: dict[str, int] = field(default_factory=dict)
    # metric -> {winning eval file: cells}: (pair, metric) cells that two eval files hold
    # with different values, decided by read order (a later file wins). Printed by the
    # reader as a warning; empty when every duplicate agrees.
    conflicts: dict[str, dict[str, int]] = field(default_factory=dict)

    def unscored(self, metric: str, pair_ids: Iterable[str]) -> int:
        """How many of `pair_ids` (manifest pairs) have no score row for `metric`."""
        have = self.scored.get(metric, frozenset())
        return sum(1 for p in pair_ids if p not in have)

    @property
    def controls(self) -> pd.DataFrame:
        """Geometry-preserved cells. Any non-floor value here is a false positive."""
        return self.cells[self.cells["pair_kind"].isin(CONTROL_KINDS)]

    @property
    def edits(self) -> pd.DataFrame:
        """Model-edit cells. The population a false positive is measured *against*."""
        return self.cells[self.cells["pair_kind"].isin(EDIT_KINDS)]

    def metrics(self, group: str | None = None) -> list[str]:
        names = sorted(self.cells["metric"].unique())
        if group is None:
            return names
        return [m for m in names if METRIC_INFO[m].group == group]


def orient(metric: str, value: pd.Series) -> pd.Series:
    """Re-sign a metric so **higher always means "more change / more drift"**.

    Every geometry metric is already lower-better (a drift), but ``pyiqa_ssim``
    and ``clip_image_similarity`` are similarities. Orienting once here means no
    downstream code has to remember the direction, which is where sign bugs live.
    """
    info = METRIC_INFO.get(metric)
    if info is None:
        raise KeyError(f"metric not in METRIC_INFO (add an entry): {metric!r}")
    return value if info.lower_better else -value


def _scene_of(rec: dict[str, Any]) -> str:
    prov = rec.get("provenance") or {}
    if prov.get("scene_key"):
        return str(prov["scene_key"])
    parts = str(rec["input"]["path"]).split("/")
    return "/".join(parts[:3]) if len(parts) >= 3 else str(rec["input"]["path"])


def _read_manifest(path: Path) -> pd.DataFrame:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            prov = d.get("provenance") or {}
            rows.append(
                {
                    "pair_id": d["pair_id"],
                    "pair_kind": d["pair_kind"],
                    "scene": _scene_of(d),
                    "preset_name": prov.get("preset_name"),
                    "preset_category": prov.get("preset_category"),
                    "provider_id": prov.get("provider_id"),
                    "polarity": prov.get("control_polarity"),
                    "ref_dir": prov.get("ref_dir"),
                    "var_dir": prov.get("var_dir"),
                    # hypersim GT-warp pairs carry their MEASURED per-pixel flow
                    "warp_magnitude": _maybe_float(prov.get("warp_magnitude")),
                    "hole_frac": _maybe_float(prov.get("hole_frac")),
                    # Disocclusion ONLY, with the anchor's invalid-depth (sky) baseline
                    # removed. Raw hole_frac is nonzero at zero geometry change wherever
                    # the room has sky, so filtering on it drops pairs for the wrong
                    # reason. v1 pairs predate this field; the fallback is applied below.
                    "hole_frac_excess": _maybe_float(prov.get("hole_frac_excess")),
                    # The anchor's invalid-depth (sky) fraction. The forward warp cannot
                    # splat those pixels, so the OUTPUT has black holes where the INPUT
                    # has rendered sky -- an appearance difference present even at zero
                    # geometry change. See MAX_BASE_HOLE.
                    "hole_frac_base": _maybe_float(prov.get("hole_frac_base")),
                    # v2 (flow-targeted) pairs also carry the bin they were AIMED at,
                    # which gives MDGC a designed set of bins instead of an arbitrary
                    # histogram cut. Absent (NaN) on the v1 alpha-ladder pairs.
                    "flow_target": _maybe_float(prov.get("flow_target")),
                    # Which appearance change a positive control applied. MDGC's floor
                    # is read off these, and the two recipes are NOT interchangeable:
                    # intrinsic_albedo strips all shading and is 4-16x harsher than
                    # intrinsic_relight. See mdgc().
                    "recipe": prov.get("recipe"),
                    "input_path": d["input"]["path"],
                    "output_path": d["output"]["path"],
                }
            )
    return pd.DataFrame(rows)


def _maybe_float(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _eval_cell_conflicts(df: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Cells that two FILES hold with different contents: metric -> {winning file: count}.

    ``df`` is the concatenation in read order with the file in ``_src``. Each file speaks
    through its last row of a (pair, metric): the incremental runner appends a retry to
    the same file (an error row, then the value), and that is the file's own record, not
    a disagreement. Two files conflict on a cell when one says skipped and the other does
    not, or when their values differ (two missing values agree). The winner is the file
    read last, the one the reader keeps. Two skips with different reasons do not count.
    """
    per_file = df.drop_duplicates(subset=["_src", "pair_id", "metric"], keep="last")
    dup = per_file[per_file.duplicated(subset=["pair_id", "metric"], keep=False)]
    if dup.empty:
        return {}
    dup = dup.assign(_v=pd.to_numeric(dup["value"], errors="coerce"))
    g = dup.groupby(["pair_id", "metric"], sort=False)
    stats = pd.DataFrame(
        {
            "n": g.size(),
            "n_value": g["_v"].count(),
            "vmin": g["_v"].min(),
            "vmax": g["_v"].max(),
            "n_skip_states": g["skipped"].nunique(),
            "winner": g["_src"].last(),
        }
    )
    clash = stats[
        (stats["n_skip_states"] > 1)
        | (stats["vmax"] > stats["vmin"])
        | ((stats["n_value"] > 0) & (stats["n_value"] < stats["n"]))
    ]
    out: dict[str, dict[str, int]] = {}
    for (metric, winner), n in clash.reset_index().groupby(["metric", "winner"]).size().items():
        out.setdefault(str(metric), {})[str(winner)] = int(n)
    return out


def _read_eval_rows_and_conflicts(
    run_dir: Path, extra_globs: Sequence[str] = ("eval*.csv",)
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """`_read_eval_rows` plus the conflicting cells it decided (see `_eval_cell_conflicts`)."""
    paths: list[Path] = []
    for pat in extra_globs:
        paths.extend(sorted(run_dir.glob(pat)))
    keep = [
        p
        for p in paths
        if p.suffix == ".csv"
        and not p.name.endswith((".attempts", ".bak", ".prefix_bak"))
        and p.name not in {"eval_all.csv", "calibration_report.csv"}
    ]
    if not keep:
        raise FileNotFoundError(f"no eval CSV under {run_dir}")
    df = pd.concat(
        [pd.read_csv(p).assign(_src=p.relative_to(run_dir).as_posix()) for p in keep],
        ignore_index=True,
    )
    df["skipped"] = df["skipped"].astype(str).str.lower().isin(["true", "1"])
    # A file wins by its place in the read order (sorted NAME within a glob, later globs
    # after earlier ones), not by its date. Where two files disagree on a cell the reader
    # says so: on multilum_test an older side file (eval_relight.csv) once overrode the
    # re-scored eval.csv on 64 controls and mixed two metric definitions in one column
    # without a word. Warn only: hypersim_ladder_v2 relies on its newer
    # eval_refix.csv overriding eval.csv.
    conflicts = _eval_cell_conflicts(df)
    if conflicts:
        n = sum(sum(w.values()) for w in conflicts.values())
        print(
            f"eval files of {run_dir.name}: {n} (pair, metric) cells are held by two files "
            "with different values; the file read last wins: "
            + ", ".join(
                f"{m} {k} ({f} wins)"
                for m, winners in sorted(conflicts.items())
                for f, k in sorted(winners.items())
            ),
            file=sys.stderr,
        )
    # A later file wins a duplicated cell AS A WHOLE ROW. Deduplicating only after the
    # skipped rows are gone would let an earlier value stand in for a later row that says
    # the metric skipped or raised on that pair.
    rows = df.drop_duplicates(subset=["pair_id", "metric"], keep="last").drop(columns="_src")
    return rows, conflicts


def _read_eval_rows(run_dir: Path, extra_globs: Sequence[str] = ("eval*.csv",)) -> pd.DataFrame:
    """Every row of a run's eval CSVs, skipped ones included (`skipped` as bool).

    Prints a warning for cells that two files hold with different values.
    """
    return _read_eval_rows_and_conflicts(run_dir, extra_globs)[0]


def _read_evals(run_dir: Path, extra_globs: Sequence[str] = ("eval*.csv",)) -> pd.DataFrame:
    """Concatenate every eval CSV in a run.

    Metrics were added to these runs over time, each landing in its own sidecar
    CSV (``eval_linevp.csv``, ``eval_roma.csv``, ...). ``eval_all.csv`` is a
    superset dump that would double-count, and ``.attempts`` / ``.bak`` are
    bookkeeping, so all three are excluded. Duplicate (pair, metric) cells (a
    metric re-run into a second file) keep the LAST occurrence.
    """
    return _valid_cells(_read_eval_rows(run_dir, extra_globs))


def _valid_cells(rows: pd.DataFrame) -> pd.DataFrame:
    df = rows[~rows["skipped"]].copy()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["value"])
    return df.drop_duplicates(subset=["pair_id", "metric"], keep="last")


def read_validity_mask(path: str | Path) -> set[str]:
    """Load the hand-reviewed set of INVALID generations (``configs/qc/*.json``).

    Unrelated or structureless outputs can inflate the reference distribution
    used for false-positive percentiles. Exclude the reviewed cases before
    calculating those percentiles.

    The mask records a manual review of the generated images.
    """
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return set(d.get("cells", {}))


def load_run(
    run_dir: str | Path,
    *,
    run_id: str | None = None,
    exclude: Iterable[str] | None = None,
    eval_globs: Sequence[str] = ("eval*.csv",),
    strict_metrics: bool = False,
) -> Run:
    """Join a run's eval CSVs to its manifest and orient every metric.

    Cells of a metric without a METRIC_INFO entry (a metric removed from the code; every
    registered metric has one, pinned by tests/unit/test_metric_info.py) are dropped, and
    the drop is printed to stderr with the cell count per metric and kept in
    ``Run.skipped_metrics``. ``strict_metrics=True`` refuses such a run instead.

    ``exclude`` drops pair_ids outright (the validity mask above). Controls are
    never in the mask (they are real photographs, not generations), so this only
    ever narrows the *edit* population.

    The join is on the CURRENT manifest: rows of pairs that are no longer in it are
    dropped. The reverse case, a manifest pair that no eval file scored, cannot be seen
    in ``cells``; it is recorded in ``Run.scored`` so a reader of a fixed population can
    refuse a metric instead of reading it on fewer pairs (``geometry_sensitivity``,
    ``mdgc``). A row the runner wrote because the metric raised (``skipped`` with reason
    ``error: ...``) is NOT a score (``gconbench.eval.population.answered``).

    ``eval_globs`` are relative to the run dir; a later file wins a duplicated cell. To
    read a population through its re-score, pass the re-score file ALONE: listed after an
    older file it would only replace the cells it has, and the older file would fill
    every cell it lacks.
    """
    run_dir = Path(run_dir)
    rows, conflicts = _read_eval_rows_and_conflicts(run_dir, eval_globs)
    ev = _valid_cells(rows)
    man = _read_manifest(run_dir / "manifest.jsonl")
    in_manifest = rows[rows["pair_id"].isin(set(man["pair_id"])) & answered(rows)]
    scored = {
        str(m): frozenset(ids)
        for m, ids in in_manifest.groupby("metric")["pair_id"].agg(set).items()
    }
    cells = ev.merge(man, on="pair_id", how="inner")
    if exclude:
        cells = cells[~cells["pair_id"].isin(set(exclude))].copy()
    unknown = sorted(set(cells["metric"]) - set(METRIC_INFO))
    skipped_metrics: dict[str, int] = {}
    if unknown:
        if strict_metrics:
            raise KeyError(f"metrics missing from METRIC_INFO: {unknown}")
        counts = cells[cells["metric"].isin(unknown)].groupby("metric").size()
        skipped_metrics = {str(m): int(n) for m, n in counts.items()}
        print(
            f"load_run {run_dir.name}: skipped {sum(skipped_metrics.values())} cells of "
            f"{len(unknown)} metrics that are not registered (no METRIC_INFO entry): "
            + ", ".join(f"{m} ({n})" for m, n in skipped_metrics.items()),
            file=sys.stderr,
        )
        cells = cells[~cells["metric"].isin(unknown)].copy()
        scored = {m: ids for m, ids in scored.items() if m not in set(unknown)}
    cells["oriented"] = cells.groupby("metric", group_keys=False)["value"].apply(
        lambda s: orient(str(s.name), s)
    )
    cells["group"] = cells["metric"].map(lambda m: METRIC_INFO[m].group)
    layers = {}
    idx = run_dir / "viewer_cache" / "diagnostics" / "index.json"
    if idx.exists():
        layers = json.loads(idx.read_text(encoding="utf-8"))
    return Run(
        run_id=run_id or run_dir.name,
        run_dir=run_dir,
        cells=cells,
        layers=layers,
        scored=scored,
        skipped_metrics=skipped_metrics,
        conflicts=conflicts,
    )


# --------------------------------------------------------------------------
# The appearance model: how much of the false positive is just lighting?
# --------------------------------------------------------------------------
def _fit_within_scene(controls: pd.DataFrame, metric: str, ref: str) -> pd.DataFrame:
    """Regress a metric on an appearance reference, **within each scene**.

    Within-scene is the honest scope: it holds the scene (and therefore the
    geometry, the estimator's operating point, the room's content) fixed, so the
    only thing varying along the x-axis is the lighting. Pooling across scenes
    would let between-scene variance masquerade as an appearance effect.

    Returns one row per control pair: the fitted value, the residual, the
    within-scene z-scored residual, and the scene's R^2 / slope.
    """
    if metric == ref:
        # The appearance reference explains itself exactly. Anchoring rather than
        # crashing keeps the reference on the panel, where it usefully marks the
        # x-axis maximum (an honest "this IS the appearance axis" datum).
        d = controls[controls["metric"] == metric][["pair_id", "scene"]].copy()
        d["fitted"] = np.nan
        d["resid"] = 0.0
        d["resid_z"] = 0.0
        d["scene_r2"] = 1.0
        d["scene_slope"] = 1.0
        return d
    wide = controls.pivot_table(
        index=["pair_id", "scene"], columns="metric", values="oriented"
    ).reset_index()
    if metric not in wide.columns or ref not in wide.columns:
        return pd.DataFrame()

    out = []
    for scene, g in wide.groupby("scene"):
        gg = g[["pair_id", metric, ref]].dropna()
        y = gg[metric].to_numpy(dtype=float)
        x = gg[ref].to_numpy(dtype=float)
        n = len(gg)
        if n < MIN_SCENE_N or np.ptp(x) == 0 or np.ptp(y) == 0:
            # Not enough leverage to fit: report the raw deviation from the
            # scene mean, and declare the appearance model absent (R^2 = nan)
            # rather than inventing a fit.
            resid = y - y.mean() if n else y
            sd = resid.std(ddof=1) if n > 1 else 0.0
            out.append(
                pd.DataFrame(
                    {
                        "pair_id": gg["pair_id"],
                        "scene": scene,
                        "fitted": np.full(n, y.mean() if n else np.nan),
                        "resid": resid,
                        "resid_z": resid / sd if sd > 0 else np.zeros(n),
                        "scene_r2": np.nan,
                        "scene_slope": np.nan,
                    }
                )
            )
            continue
        slope, intercept = np.polyfit(x, y, 1)
        fitted = slope * x + intercept
        resid = y - fitted
        ss_res = float((resid**2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
        # ddof=2: two parameters were fit, so the residual sd must not be
        # optimistic. With n=24 the correction is small but it is free.
        sd = float(np.sqrt(ss_res / max(n - 2, 1)))
        out.append(
            pd.DataFrame(
                {
                    "pair_id": gg["pair_id"],
                    "scene": scene,
                    "fitted": fitted,
                    "resid": resid,
                    "resid_z": resid / sd if sd > 0 else np.zeros(n),
                    "scene_r2": r2,
                    "scene_slope": slope,
                }
            )
        )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def within_scene_rho(controls: pd.DataFrame, metric: str, ref: str) -> float:
    """Mean |Spearman rho| between a metric and an appearance ref, within scene.

    This is the ``illum-rho`` of ``docs/metrics.md``: the purest contamination
    measure, because on these pairs geometry is identical, so *any* rank
    agreement with an appearance metric is leak.
    """
    if metric == ref:
        return 1.0  # the reference is the axis
    wide = controls.pivot_table(
        index=["pair_id", "scene"], columns="metric", values="oriented"
    ).reset_index()
    if metric not in wide.columns or ref not in wide.columns:
        return float("nan")
    rhos = []
    for _, g in wide.groupby("scene"):
        gg = g[[metric, ref]].dropna()
        if len(gg) >= 4 and gg[metric].nunique() > 1 and gg[ref].nunique() > 1:
            rho = spearmanr(gg[metric], gg[ref]).statistic
            if np.isfinite(rho):
                rhos.append(abs(float(rho)))
    return float(np.mean(rhos)) if rhos else float("nan")


# --------------------------------------------------------------------------
# The inspection queue
# --------------------------------------------------------------------------
def _pct_below(values: np.ndarray, x: float) -> float:
    """Fraction of ``values`` strictly below ``x``. Both are oriented."""
    if values.size == 0:
        return float("nan")
    return float((values < x).mean())


def false_positive_queue(
    run: Run,
    *,
    metrics: Iterable[str] | None = None,
    appearance_ref: str = DEFAULT_APPEARANCE_REF,
    top_n: int = 8,
    edits: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Rank the geometry-preserved controls by drift, per metric. The queue.

    For every geometry metric, take the controls (geometry provably identical),
    sort by the metric's own value, and keep the worst ``top_n`` by the raw
    ranking **and** the worst ``top_n`` by the appearance-residual ranking. The
    union is the queue: the first list finds the loudest failures, the second
    finds the *weird* ones, and a pair that tops both is the metric's signature
    failure.

    Columns that matter when you are standing in front of the image:

    - ``value`` / ``floor_pct``: what it read, and where that sits in its own
      floor distribution.
    - ``edit_pct``: **the number that hurts**. The fraction of *real editor
      edits* (same 8 scenes) that this metric scored as MORE geometrically
      consistent than this pure relight. ``edit_pct = 0.9`` means: nothing moved,
      and the metric still ranked it above 90% of genuine generative edits.
    - ``resid_z`` / ``fp_class``: is this explained by the lighting swing
      (comparator leak) or not (estimator instability)?
    - ``layers``: which diagnostic layers exist for this pair, so the viewer can
      open the estimator's own map rather than the scalar.
    """
    controls = run.controls
    edit_pop = run.edits if edits is None else edits
    names = list(metrics) if metrics is not None else run.metrics("geometry")

    rows: list[pd.DataFrame] = []
    for m in names:
        c = controls[controls["metric"] == m]
        if c.empty:
            continue
        fit = _fit_within_scene(controls, m, appearance_ref)
        e = edit_pop[edit_pop["metric"] == m]["oriented"].to_numpy(dtype=float)
        e_changing = edit_pop[
            (edit_pop["metric"] == m) & (edit_pop["preset_category"] == "changing")
        ]["oriented"].to_numpy(dtype=float)

        d = c.merge(fit, on=["pair_id", "scene"], how="left") if not fit.empty else c.copy()
        if fit.empty:
            d["resid_z"] = np.nan
            d["scene_r2"] = np.nan
        vals = d["oriented"].to_numpy(dtype=float)
        d["floor_pct"] = [_pct_below(vals, v) for v in vals]
        d["edit_pct"] = [_pct_below(e, v) for v in vals]
        d["edit_changing_pct"] = [_pct_below(e_changing, v) for v in vals]
        d["appearance_ref_value"] = d["pair_id"].map(
            controls[controls["metric"] == appearance_ref].set_index("pair_id")["value"].to_dict()
        )
        d["rank_raw"] = d["oriented"].rank(ascending=False, method="min").astype(int)
        d["rank_resid"] = d["resid_z"].rank(ascending=False, method="min").fillna(10**6).astype(int)
        d["fp_class"] = np.where(
            d["resid_z"] >= UNEXPLAINED_Z,
            "unexplained",
            np.where(d["floor_pct"] >= 0.9, "appearance-tracked", "typical"),
        )
        d["layers"] = ";".join(f"{m}/{lyr}" for lyr in run.layers.get(m, {})) or ""
        sel = d[(d["rank_raw"] <= top_n) | (d["rank_resid"] <= top_n)].copy()
        sel["queued_by"] = np.where(
            (sel["rank_raw"] <= top_n) & (sel["rank_resid"] <= top_n),
            "both",
            np.where(sel["rank_raw"] <= top_n, "raw", "residual"),
        )
        rows.append(sel)

    if not rows:
        return pd.DataFrame()
    q = pd.concat(rows, ignore_index=True)
    cols = [
        "metric",
        "queued_by",
        "rank_raw",
        "rank_resid",
        "pair_id",
        "scene",
        "ref_dir",
        "var_dir",
        "value",
        "floor_pct",
        "edit_pct",
        "edit_changing_pct",
        "resid_z",
        "scene_r2",
        "fp_class",
        "appearance_ref_value",
        "layers",
        "input_path",
        "output_path",
    ]
    q = q[[c for c in cols if c in q.columns]]
    return q.sort_values(["metric", "rank_raw"], ascending=[True, True]).reset_index(drop=True)


# --------------------------------------------------------------------------
# The panel: one row per metric (the plot's data)
# --------------------------------------------------------------------------
def _auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a random ``pos`` scores above a random ``neg``), ties at 0.5.

    Mann-Whitney U / n_pos n_neg. Both arrays are oriented, so ``pos`` should be
    the population with genuinely more geometry change.
    """
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    ranks = pd.Series(allv).rank().to_numpy()
    r_pos = ranks[: pos.size].sum()
    u = r_pos - pos.size * (pos.size + 1) / 2
    return float(u / (pos.size * neg.size))


def geometry_sensitivity(
    hypersim_dir: str | Path,
    *,
    metrics: Iterable[str] | None = None,
    eval_globs: Sequence[str] = ("eval*.csv",),
) -> pd.DataFrame:
    """Spearman of each metric against the **measured** geometry change.

    ``hypersim_calib`` forward-warps a Hypersim frame into an interpolated
    viewpoint using its ground-truth depth and pose, so each negative's geometry
    change is real (photorealistic pixels, not a synthetic distortion) *and*
    exactly known: ``warp_magnitude`` is the per-pixel reprojection flow in px
    (0-532, median 64 over 50 pairs, 11 of them near-identity anchors).

    A metric that deserves to be called a geometry metric must rise with that
    number. This is the y-axis of the panel plot, and unlike an AUROC it is a
    *graded* answer: it asks not "did you notice?" but "did you notice how much?".

    Caveat carried into the doc: forward-warping opens disocclusion holes
    (``hole_frac`` up to 0.59 on the v1 ladder) that a metric could be responding to
    instead of the geometry. ``rho_flow_lowhole`` re-computes on the subset with
    ``hole_frac_excess < 0.25`` (disocclusion only, the anchor's zero-flow baseline
    removed; raw ``hole_frac`` for v1 pairs, which have no excess field) as the
    robustness check.

    ``rho_flow_lowflow`` restricts to flow <= ``LOW_FLOW_PX``. Pooled ``rho_flow``
    spans 0 to 500 px. The first ladder has only one pair between 1 and
    20 px. The second ladder samples this range directly.

    Population guard: a metric whose eval files have no row for one of the negatives of
    the manifest is REFUSED (all rho columns NaN, ``n_missing_flow`` = how many), never
    correlated on the pairs it happens to have. That is the state of a score file
    written before the ladder was fixed.
    """
    run = load_run(hypersim_dir, eval_globs=eval_globs)
    man = _read_manifest(Path(hypersim_dir) / "manifest.jsonl")
    neg_ids = list(man.loc[man["polarity"] == "negative", "pair_id"])
    neg = run.cells[run.cells["polarity"] == "negative"].copy()
    names = list(metrics) if metrics is not None else sorted(neg["metric"].unique())
    # Filter on DISOCCLUSION, not on raw hole_frac. Raw hole_frac also counts pixels
    # with invalid depth (sky), which are holes at every alpha including zero, so a
    # raw-hole filter drops sky-heavy pairs regardless of how much geometry moved and
    # retains genuinely-disoccluded pairs that happen to have no sky. v1 pairs have no
    # excess field; fall back to the raw value there so the old numbers still compute.
    hole = neg["hole_frac_excess"].fillna(neg["hole_frac"])
    neg = neg.assign(_hole=hole, _sky=neg["hole_frac_base"])
    cols = ["oriented", "warp_magnitude", "_hole", "_sky"]

    def _rho(frame: pd.DataFrame) -> float:
        if len(frame) < MIN_FLOW_N:
            return np.nan
        r = spearmanr(frame["oriented"], frame["warp_magnitude"]).statistic
        return float(r) if np.isfinite(r) else np.nan

    out = []
    for m in names:
        n_missing = run.unscored(m, neg_ids)
        if n_missing:
            nan = dict.fromkeys(
                ("rho_flow", "rho_flow_lowhole", "rho_flow_lowflow", "rho_flow_lowsky"), np.nan
            )
            out.append(
                {"metric": m, **nan, "n_flow": 0, "n_flow_low": 0, "n_missing_flow": n_missing}
            )
            continue
        d = neg[neg["metric"] == m][cols].dropna(subset=["oriented", "warp_magnitude"])
        sub = d[d["warp_magnitude"] <= LOW_FLOW_PX]
        out.append(
            {
                "metric": m,
                "rho_flow": _rho(d),
                # Robustness: DISOCCLUSION only, sky baseline removed.
                "rho_flow_lowhole": _rho(d[d["_hole"] < 0.25]),
                # Correlation over the small-displacement range.
                "rho_flow_lowflow": _rho(sub),
                # Robustness: anchors whose warped output is not pocked with sky holes,
                # so the negatives carry no appearance artifact the positives lack. A
                # per-anchor offset barely moves a rank correlation, so this should be a
                # near-no-op -- but it is checked rather than assumed (MDGC, which
                # compares absolute levels, is genuinely broken by it; see MAX_BASE_HOLE).
                "rho_flow_lowsky": _rho(d[~(d["_sky"] > MAX_BASE_HOLE)]),
                "n_flow": len(d),
                "n_flow_low": len(sub),
                "n_missing_flow": 0,
            }
        )
    return pd.DataFrame(out)


# The two intrinsic-recombination positives are NOT interchangeable as an appearance
# floor. ``intrinsic_relight`` rescales the illumination (a plausible lighting change,
# and the same *kind* of change as the multilum controls that define the panel's
# x-axis). ``intrinsic_albedo`` deletes shading entirely, which moves the metrics 4-16x
# harder (met3r: median 0.36 vs 0.02) and is closer to an adversarial worst case than
# to an edit any model would produce. Pooling them lets albedo silently set the floor,
# so MDGC is reported separately for each. The main comparison uses albedo
# (mdgc_px_albedo). The relighting comparison uses mdgc_px.
FLOOR_RECIPE = "intrinsic_relight"
STRESS_FLOOR_RECIPE = "intrinsic_albedo"

# Max invalid-depth (sky) fraction of an anchor before its pairs are dropped from MDGC.
#
# The forward warp cannot splat a pixel whose GT depth is invalid, so the warped OUTPUT
# carries black holes where the INPUT has rendered sky. That is an *appearance*
# difference, present at every alpha including zero, and it inflates a metric's absolute
# reading on the negatives while the recomb positives (which define the floor) have no
# such holes. Left alone it makes MDGC optimistic: on this data deeplsd already reads
# 0.118 at ZERO geometry change against a relight floor of 0.105, i.e. the hole boundary
# alone outruns a relight. MDGC compares absolute levels across the two populations, so
# it is the statistic this actually breaks; the rank-based rho_flow is far less exposed
# (a per-anchor offset barely moves a rank correlation), but `rho_flow_lowsky` reports
# it under the same restriction so the point is checked rather than assumed.
#
# 0.05 keeps 81/119 anchors (985 negatives, 24 of 30 scenes), so the restriction costs
# coverage but not the multi-scene claim.
MAX_BASE_HOLE = 0.05


def mdgc(
    hypersim_dir: str | Path,
    *,
    metrics: Iterable[str] | None = None,
    floor_recipe: str | None = FLOOR_RECIPE,
    max_base_hole: float | None = MAX_BASE_HOLE,
    eval_globs: Sequence[str] = ("eval*.csv",),
) -> pd.DataFrame:
    """**Minimum detectable geometry change**: px of real flow before a metric fires.

    The panel's two rank correlations say how well a metric *orders* pairs, but not
    how much geometry has to actually move before the metric says anything an
    appearance change would not have said anyway. This does, in physical units:

        MDGC = the smallest measured flow at which the metric's median reading rises
               above the 95th percentile of its own SAME-DOMAIN appearance floor.

    The floor is the ``hypersim_recomb`` positives: intrinsic recombinations
    (photo->albedo, photo->relight) of the very same frames, so the geometry is
    byte-identical and only appearance moved. Same renderer, same rooms, same
    estimator operating point as the negatives, so no domain transfer is smuggled in
    (borrowing multilum's photographic floor would).

    Reading it: "roma fires at 3 px, neurvps needs 90" is a sharper and more
    defensible statement than a scatter plot with an empty corner, and it is the same
    claim in units a committee can argue with. A metric whose *largest* sampled bin
    still sits under its floor never separates geometry from appearance at any
    severity we can render: it is reported as censored (``mdgc_px = inf``,
    ``censored = True``) rather than as a large finite number.

    ``floor_recipe`` selects WHICH positive defines the floor (``None`` pools them,
    which lets the harsh albedo control dominate; see ``FLOOR_RECIPE``).

    Bins come from ``flow_target`` where the v2 flow-targeted ladder set them, and
    from flow quantiles otherwise, so this also runs on the v1 alpha-ladder data.
    MDGC is taken as the start of the top *contiguous* run of above-floor bins, so a
    single noisy low bin crossing the floor by luck cannot claim the whole result.

    Population guard, as in ``geometry_sensitivity``: a metric with no row for one of
    the negatives or floor positives of the manifest is refused (``mdgc_px`` NaN,
    ``n_missing_mdgc`` = how many).
    """
    run = load_run(hypersim_dir, eval_globs=eval_globs)
    man = _read_manifest(Path(hypersim_dir) / "manifest.jsonl")
    floor_rows = man[man["polarity"] == "positive"]
    if floor_recipe is not None:
        floor_rows = floor_rows[floor_rows["recipe"] == floor_recipe]
    need_ids = [*man.loc[man["polarity"] == "negative", "pair_id"], *floor_rows["pair_id"]]
    pos = run.cells[run.cells["polarity"] == "positive"]
    if floor_recipe is not None and "recipe" in pos.columns:
        pos = pos[pos["recipe"] == floor_recipe]
    neg = run.cells[run.cells["polarity"] == "negative"]
    # Drop sky-heavy anchors: their warped output has black holes the positives do not,
    # which inflates the negatives' absolute readings and biases MDGC low. NaN base
    # (v1 pairs, which predate the field) is kept rather than silently dropped.
    if max_base_hole is not None and "hole_frac_base" in neg.columns:
        neg = neg[~(neg["hole_frac_base"] > max_base_hole)]
    names = list(metrics) if metrics is not None else sorted(neg["metric"].unique())

    out = []
    for m in names:
        floor_vals = pos[pos["metric"] == m]["oriented"].dropna().to_numpy(dtype=float)
        d = neg[neg["metric"] == m][["oriented", "warp_magnitude", "flow_target"]].dropna(
            subset=["oriented", "warp_magnitude"]
        )
        # Exclude the identity anchors: they are the zero of the ladder, not a severity.
        # Test on the DESIGNED target, not the measured flow -- the alpha-0 warp has a
        # tiny numerical residue (~3e-4 px), so `warp_magnitude > 0` lets it through and
        # it forms a spurious "0.000 px" bin that MDGC then reports as the answer.
        d = (
            d[d["flow_target"] > 0.0]
            if d["flow_target"].notna().all()
            else d[d["warp_magnitude"] > _FLOW_EPS]
        )
        row = {
            "metric": m,
            "mdgc_px": np.nan,
            "censored": False,
            "floor_p95": np.nan,
            "n_floor": int(floor_vals.size),
            "n_flow": len(d),
            "max_flow_px": float(d["warp_magnitude"].max()) if len(d) else np.nan,
            "n_missing_mdgc": run.unscored(m, need_ids),
        }
        if row["n_missing_mdgc"]:
            out.append(row)  # the score file does not cover the population: refused
            continue
        if floor_vals.size < MIN_BIN_N or len(d) < MIN_FLOW_N:
            out.append(row)  # no same-domain floor, or not enough severities
            continue

        floor = float(np.percentile(floor_vals, MDGC_FLOOR_Q))
        row["floor_p95"] = floor

        # Bin the negatives: the designed flow targets where we have them, quantiles
        # otherwise. Under-populated bins are dropped, not merged.
        if d["flow_target"].notna().all() and d["flow_target"].nunique() > 1:
            d = d.assign(_bin=d["flow_target"])
        else:
            nq = min(8, max(2, len(d) // MIN_BIN_N))
            d = d.assign(_bin=pd.qcut(d["warp_magnitude"], nq, duplicates="drop"))
        g = d.groupby("_bin", observed=True).agg(
            flow=("warp_magnitude", "median"),
            resp=("oriented", "median"),
            n=("oriented", "size"),
        )
        g = g[g["n"] >= MIN_BIN_N].sort_values("flow")
        if g.empty:
            out.append(row)
            continue

        above = (g["resp"] > floor).to_numpy()
        flows = g["flow"].to_numpy(dtype=float)
        if not above[-1]:
            # Even the largest geometry change we can render does not lift this
            # metric clear of what a mere relight does to it.
            row["mdgc_px"] = float("inf")
            row["censored"] = True
            out.append(row)
            continue
        i = len(above) - 1
        while i > 0 and above[i - 1]:
            i -= 1
        row["mdgc_px"] = float(flows[i])
        out.append(row)
    return pd.DataFrame(out)


def synthwarp_auroc(synthwarp_dir: str | Path) -> pd.DataFrame:
    """AUROC separating geometric-warp negatives from photometric positives.

    The easy case, kept only as a robustness axis for the panel plot: on blatant
    synthetic breakage every metric scores 0.88-0.997, so this axis compresses
    and cannot rank. If the empty quadrant survives *this* y-axis too, the claim
    is not an artifact of the Hypersim axis choice.

    synthwarp predates ``control_polarity``, so its polarity lives in
    ``preset_category``: geometric warps are ``changing`` (n=104), photometric
    jitter is ``preserving`` (n=56), and ``calibration`` is the 8 identity
    anchors, which belong with the positives (they are the purest preserved
    pairs). That is the same 104-vs-64 split the separation-experiment doc cites.
    """
    run = load_run(synthwarp_dir)
    out = []
    for m in sorted(run.cells["metric"].unique()):
        d = run.cells[run.cells["metric"] == m]
        pos = d[d["preset_category"] == "changing"]["oriented"].to_numpy(dtype=float)
        neg = d[d["preset_category"].isin(["preserving", "calibration"])]["oriented"].to_numpy(
            dtype=float
        )
        out.append({"metric": m, "auroc_synthwarp": _auroc(pos, neg)})
    return pd.DataFrame(out)


def panel(
    run: Run,
    *,
    hypersim_dir: str | Path | None = None,
    synthwarp_dir: str | Path | None = None,
    appearance_ref: str = DEFAULT_APPEARANCE_REF,
    alt_appearance_ref: str = ALT_APPEARANCE_REF,
    hypersim_evals: Sequence[str] = ("eval*.csv",),
) -> pd.DataFrame:
    """One row per metric: its appearance sensitivity vs its geometry sensitivity.

    ``illum_rho`` is the within-scene absolute Spearman correlation with
    LPIPS on lighting controls. ``rho_flow`` is the Spearman correlation
    with ground-truth reprojection flow on Hypersim warps. A metric
    sensitive to geometry and robust to lighting should yield a high
    ``rho_flow`` and low ``illum_rho``.

    Also carried, because the cards need them: the appearance-explained variance
    of the floor (``appearance_r2``, the locus discriminator), the false-positive
    rate against a median real edit, and the magnitude-domain signal-to-floor
    ratio (which is where ``roma_warp`` looks much better than its rank
    correlation suggests, and the reason the doc reports both).
    """
    controls, edits = run.controls, run.edits
    rows = []
    for m in run.metrics():
        c = controls[controls["metric"] == m]
        e = edits[edits["metric"] == m]
        if c.empty and e.empty:
            continue
        cv = c["oriented"].to_numpy(dtype=float)
        ev = e["oriented"].to_numpy(dtype=float)
        e_chg = e[e["preset_category"] == "changing"]["oriented"].to_numpy(dtype=float)
        e_pre = e[e["preset_category"] == "preserving"]["oriented"].to_numpy(dtype=float)
        fit = _fit_within_scene(controls, m, appearance_ref)
        r2 = (
            float(np.nanmean(fit.groupby("scene")["scene_r2"].first())) if not fit.empty else np.nan
        )
        raw_c = c["value"].to_numpy(dtype=float)
        raw_e = e["value"].to_numpy(dtype=float)
        rows.append(
            {
                "metric": m,
                "group": METRIC_INFO[m].group,
                "unit": METRIC_INFO[m].unit,
                # --- x-axis: appearance sensitivity on provably-identical geometry
                "illum_rho": within_scene_rho(controls, m, appearance_ref),
                "illum_rho_alt": within_scene_rho(controls, m, alt_appearance_ref),
                "appearance_r2": r2,
                # --- the floor itself, in the metric's own units
                "floor_mean": float(np.mean(raw_c)) if raw_c.size else np.nan,
                "floor_median": float(np.median(raw_c)) if raw_c.size else np.nan,
                "floor_p95": float(np.percentile(raw_c, 95)) if raw_c.size else np.nan,
                "edit_median": float(np.median(raw_e)) if raw_e.size else np.nan,
                # magnitude-domain separation: how far a real edit sits above the
                # floor. A rank correlation cannot see this; roma_warp's whole
                # case rests on it (tiny floor, so a big ratio).
                "signal_to_floor": (
                    float(np.median(ev) / np.median(cv))
                    if cv.size and ev.size and np.median(cv) != 0
                    else np.nan
                ),
                # --- false-positive severity
                "fp_rate_vs_edit_median": (
                    float((cv >= np.median(ev)).mean()) if cv.size and ev.size else np.nan
                ),
                "auroc_control_vs_changing": _auroc(e_chg, cv),
                "auroc_changing_vs_preserving": _auroc(e_chg, e_pre),
                "n_control": int(cv.size),
                "n_edit": int(ev.size),
            }
        )
    p = pd.DataFrame(rows)
    if hypersim_dir is not None:
        p = p.merge(
            geometry_sensitivity(hypersim_dir, eval_globs=hypersim_evals), on="metric", how="left"
        )
        # MDGC against BOTH floors. ``mdgc_px`` is against the relight floor, the mild
        # one (the same kind of appearance change as the x-axis controls).
        # ``mdgc_px_albedo`` is against the albedo floor, the harsh one, and it is the
        # MDGC used for the albedo comparison. A metric that only
        # detects geometry under the mild floor has its sensitivity bounded by how
        # violent the appearance change is, and the gap between the two columns says
        # by how much.
        # NB: rename mdgc's floor column. `panel` already carries a `floor_p95` (the
        # metric's floor on the MULTILUM controls, a different population entirely);
        # letting the two collide would silently suffix them and make the panel's own
        # floor unreadable.
        soft = (
            mdgc(hypersim_dir, floor_recipe=FLOOR_RECIPE, eval_globs=hypersim_evals)
            .drop(columns=["n_flow", "n_missing_mdgc"])
            .rename(columns={"floor_p95": "mdgc_floor_p95", "n_floor": "mdgc_n_floor"})
        )
        hard = mdgc(hypersim_dir, floor_recipe=STRESS_FLOOR_RECIPE, eval_globs=hypersim_evals)[
            ["metric", "mdgc_px", "censored", "floor_p95"]
        ].rename(
            columns={
                "mdgc_px": "mdgc_px_albedo",
                "censored": "censored_albedo",
                "floor_p95": "mdgc_floor_p95_albedo",
            }
        )
        p = p.merge(soft, on="metric", how="left").merge(hard, on="metric", how="left")
        # The null model. A geometric warp moves the *pixels* too, so a pure
        # appearance metric scores high on the flow axis with zero geometric
        # understanding: LPIPS reaches rho_flow ~0.87. That is the bar. A
        # geometry metric scoring BELOW its own appearance null is not
        # demonstrating geometry sensitivity at all, it is reading the pixel
        # change that the warp incidentally caused. Reported as a signed gain so
        # the sign alone answers "does this metric beat LPIPS at its own job?".
        ref_row = p.loc[p["metric"] == appearance_ref, "rho_flow"]
        null_rho = float(ref_row.iloc[0]) if len(ref_row) else np.nan
        p["rho_flow_null"] = null_rho
        p["rho_flow_gain"] = p["rho_flow"] - null_rho
    if synthwarp_dir is not None:
        p = p.merge(synthwarp_auroc(synthwarp_dir), on="metric", how="left")
    return p.sort_values(["group", "metric"]).reset_index(drop=True)


def deep_link(base_url: str, run_id: str, pair_id: str, layer: str | None, mode: str) -> str:
    """URL that opens the viewer on exactly this pair, with the layer already on.

    The viewer's hash router (``static/router.js``) resolves ``pair`` to its scene
    and cell, so a queue row is one click from the estimator's own map.
    """
    frag = f"pair={pair_id}&mode={mode}"
    if layer:
        frag += f"&layer={layer}"
    return f"{base_url.rstrip('/')}/#{frag}"


__all__ = [
    "CONTROL_KINDS",
    "DEFAULT_APPEARANCE_REF",
    "EDIT_KINDS",
    "Run",
    "deep_link",
    "false_positive_queue",
    "geometry_sensitivity",
    "load_run",
    "orient",
    "panel",
    "synthwarp_auroc",
    "within_scene_rho",
]
