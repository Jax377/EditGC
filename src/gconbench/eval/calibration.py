"""Separation + monotonicity analysis for synthetic-warp calibration controls.

Turns a metric number into something interpretable. Given a run whose manifest
mixes geometric-warp NEGATIVES (geometry broken, known severity) and
photometric POSITIVES (geometry preserved), plus severity-0 identity anchors,
this joins the eval scores to the manifest provenance and, per metric, reports:

  - separation: AUROC and d-prime between broken and preserved, plus the
    Youden-J operating threshold (the calibrated consistent-vs-broken cut). An
    AUROC near 0.5 means the metric cannot tell preserved from broken.
  - monotonicity: per geometric family, the Spearman correlation of the metric
    value against the true severity knob. A geometry metric must rise
    monotonically with breakage; flat means it is blind to that warp axis.

Only the deterministic ``synthwarp`` provider is read, so the magnitudes are the
true knob, never a generative editor's unknown realised change. The pure stats
are numpy/stdlib only, so they unit-test without any backbone. The CLI wrapper is
``gconbench-calibrate separation``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from statistics import mean, pvariance

from gconbench.data.manifest import read_manifest
from gconbench.data.renderers.synthwarp import family_polarity
from gconbench.viewer import metric_info as mi
from gconbench.viewer.scores import load_scores

_EPS = 1e-12


def separation_auc(broken: list[float], preserved: list[float]) -> float:
    """P(a random broken scores higher than a random preserved), ties = 0.5.

    Inputs must already be oriented so higher == more broken. 1.0 = perfect
    separation, 0.5 = no discrimination.
    """
    if not broken or not preserved:
        return float("nan")
    wins = sum((1.0 if b > p else 0.5 if b == p else 0.0) for b in broken for p in preserved)
    return wins / (len(broken) * len(preserved))


def dprime(broken: list[float], preserved: list[float]) -> float:
    """Standardized mean difference (broken - preserved) / pooled std."""
    if len(broken) < 2 or len(preserved) < 2:
        return float("nan")
    pooled = math.sqrt(0.5 * (pvariance(broken) + pvariance(preserved)))
    return (mean(broken) - mean(preserved)) / pooled if pooled > _EPS else float("nan")


def youden_threshold(broken: list[float], preserved: list[float]) -> tuple[float, float]:
    """Threshold maximizing TPR - FPR (predict broken if value > t). Returns (t, J)."""
    if not broken or not preserved:
        return float("nan"), float("nan")
    best_t, best_j = float("nan"), -math.inf
    for t in sorted(set(broken) | set(preserved)):
        tpr = mean([1.0 if b > t else 0.0 for b in broken])
        fpr = mean([1.0 if p > t else 0.0 for p in preserved])
        if tpr - fpr > best_j:
            best_j, best_t = tpr - fpr, t
    return best_t, best_j


def _ranks(xs: list[float]) -> list[float]:
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    """Spearman rank correlation. NaN if fewer than 3 points or no variance."""
    if len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    mx, my = mean(rx), mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return cov / (sx * sy) if sx > _EPS and sy > _EPS else float("nan")


def load_calibration_pairs(manifest_path: str | Path) -> dict[str, dict]:
    """``pair_id -> {family, severity, polarity, klass}`` for calibration rows.

    Two row sources are recognized so a calibration manifest can mix them:

      - ``synthwarp`` provider rows carry ``family``/``severity`` in
        ``effective_params_json``. ``klass`` collapses polarity and severity:
        severity-0 anchors and photometric families are ``preserved``, geometric
        families are ``broken``.
      - adapter positive-control rows (``role == "positive_control"``, e.g.
        multilum relighting or AlignedImages time-lapse) are real
        geometry-preserved/appearance-changed pairs, classified ``preserved``.
      - adapter negative-control rows (``role == "negative_control"``, e.g. the
        Hypersim GT depth+pose forward warp) are real geometry-CHANGED pairs whose
        magnitude is measured (``warp_magnitude``, px). They are classified
        ``broken`` and their family feeds the monotonicity regression alongside
        the synthwarp ladders; a measured-zero (identity) row counts ``preserved``.
    """
    out: dict[str, dict] = {}
    for pair in read_manifest(manifest_path):
        prov = pair.provenance
        if prov.get("provider_id") == "synthwarp":
            params = json.loads(prov.get("effective_params_json", "{}"))
            family = str(params.get("family", ""))
            severity = float(params.get("severity", 0.0))
            polarity = family_polarity(family)
            if severity == 0.0 or polarity == "positive":
                klass = "preserved"
            elif polarity == "negative":
                klass = "broken"
            else:
                klass = "unknown"
            out[pair.pair_id] = {
                "family": family,
                "severity": severity,
                "polarity": polarity,
                "klass": klass,
            }
        elif prov.get("role") == "positive_control":
            # Real same-camera pair (relight / time-lapse): geometry preserved.
            out[pair.pair_id] = {
                "family": pair.source_id,
                "severity": 0.0,
                "polarity": "positive",
                "klass": "preserved",
            }
        elif prov.get("role") == "negative_control":
            # Real geometry-changed pair with a measured magnitude (e.g. Hypersim
            # GT depth+pose warp). Polarity is negative so it joins the per-family
            # monotonicity regression; the measured-zero identity row is preserved.
            severity = float(prov.get("warp_magnitude") or prov.get("severity") or 0.0)
            out[pair.pair_id] = {
                "family": prov.get("family", pair.source_id),
                "severity": severity,
                "polarity": "negative",
                "klass": "preserved" if severity == 0.0 else "broken",
            }
    return out


def build_report(manifest_path: str | Path, scores_csv: str | Path | None) -> list[dict]:
    """Compute separation + monotonicity rows for every metric in the scores."""
    pairs = load_calibration_pairs(manifest_path)
    scores = load_scores(scores_csv)

    by_metric: dict[str, list[tuple[dict, float]]] = {}
    for pair_id, meta in pairs.items():
        for metric, entry in scores.by_pair.get(pair_id, {}).items():
            val = entry.get("value")
            if entry.get("skipped") or val is None:
                continue
            by_metric.setdefault(metric, []).append((meta, float(val)))

    rows: list[dict] = []
    for metric in sorted(by_metric):
        info = mi.info_for(metric)
        lower_better = info.lower_better if info else True
        group = info.group if info else "?"
        observations = by_metric[metric]

        # Orient so higher == more broken (geometry metrics are lower-better).
        sign = 1.0 if lower_better else -1.0
        broken = [sign * v for m, v in observations if m["klass"] == "broken"]
        preserved = [sign * v for m, v in observations if m["klass"] == "preserved"]
        t, j = youden_threshold(broken, preserved)
        rows.append(
            {
                "kind": "separation",
                "metric": metric,
                "group": group,
                "n_broken": len(broken),
                "n_preserved": len(preserved),
                "auroc": round(separation_auc(broken, preserved), 4),
                "dprime": round(dprime(broken, preserved), 4),
                "youden_threshold": (round(sign * t, 6) if math.isfinite(t) else float("nan")),
                "youden_j": round(j, 4) if math.isfinite(j) else float("nan"),
            }
        )

        # Per geometric family: does the value rise monotonically with severity?
        fams: dict[str, list[tuple[float, float]]] = {}
        for m, v in observations:
            if m["polarity"] == "negative":
                fams.setdefault(m["family"], []).append((m["severity"], v))
        for family in sorted(fams):
            sev = [s for s, _ in fams[family]]
            vals = [v for _, v in fams[family]]
            rows.append(
                {
                    "kind": "monotonicity",
                    "metric": metric,
                    "group": group,
                    "family": family,
                    "n_levels": len(sev),
                    "spearman_value_vs_severity": round(spearman(sev, vals), 4),
                }
            )
    return rows


__all__ = [
    "build_report",
    "dprime",
    "load_calibration_pairs",
    "separation_auc",
    "spearman",
    "youden_threshold",
]
