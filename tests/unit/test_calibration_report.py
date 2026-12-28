"""Tests for the calibration separation/monotonicity report.

The pure stats (AUROC, d-prime, Youden, Spearman) are tested on known inputs,
and `build_report` is tested end to end on a tiny synthetic manifest + scores so
the manifest<->scores join and the broken/preserved classification are locked.
"""

from __future__ import annotations

import json
import math

import pytest

from gconbench.data.manifest import write_manifest
from gconbench.eval import calibration as cr
from gconbench.schema import CanonicalPair, Geometry, ImageRef

_HEX = "a" * 64


def test_separation_auc_perfect_and_chance():
    assert cr.separation_auc([3.0, 4.0], [1.0, 2.0]) == 1.0  # broken all higher
    assert cr.separation_auc([1.0, 2.0], [1.0, 2.0]) == 0.5  # identical -> chance


def test_dprime_sign():
    assert cr.dprime([5.0, 6.0, 7.0], [1.0, 2.0, 3.0]) > 0


def test_youden_threshold_separates():
    t, j = cr.youden_threshold([3.0, 4.0], [1.0, 2.0])
    assert j == pytest.approx(1.0)
    assert 2.0 <= t < 3.0


def test_spearman_monotonic():
    assert cr.spearman([0.0, 0.5, 1.0], [0.1, 0.4, 0.9]) == pytest.approx(1.0)
    assert cr.spearman([0.0, 0.5, 1.0], [0.9, 0.4, 0.1]) == pytest.approx(-1.0)
    assert math.isnan(cr.spearman([0.0, 1.0], [1.0, 2.0]))  # <3 points


def _ref() -> ImageRef:
    return ImageRef(path="x.png", sha256=_HEX, height=8, width=8, channels=3, colorspace="sRGB")


def _pair(pid: str, family: str, severity: float) -> CanonicalPair:
    return CanonicalPair(
        pair_id=pid,
        source_id="user_seed_inputs",
        source_version="v1",
        pair_kind="model_edit",
        input=_ref(),
        output=_ref(),
        geometry=Geometry(),
        license="synthwarp-deterministic|input:user-supplied",
        provenance={
            "provider_id": "synthwarp",
            "effective_params_json": json.dumps({"family": family, "severity": severity}),
        },
    )


def test_build_report_end_to_end(tmp_path):
    pairs = [
        _pair("t1", "homography_tilt", 0.25),
        _pair("t2", "homography_tilt", 0.5),
        _pair("t3", "homography_tilt", 1.0),
        _pair("b1", "brightness", 0.5),
        _pair("id", "homography_tilt", 0.0),  # identity anchor -> preserved
    ]
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(manifest, pairs)

    metric = "depth_anything_v2_vs_gt"  # lower_better geometry metric, in metric_info
    values = {"t1": 0.2, "t2": 0.4, "t3": 0.6, "b1": 0.02, "id": 0.0}
    scores = tmp_path / "eval.csv"
    scores.write_text(
        "pair_id,metric,value,per_region,skipped,reason\n"
        + "".join(f"{pid},{metric},{v},,False,\n" for pid, v in values.items()),
        encoding="utf-8",
    )

    rows = cr.build_report(manifest, scores)
    sep = next(r for r in rows if r["kind"] == "separation" and r["metric"] == metric)
    assert sep["n_broken"] == 3  # the three tilt severities > 0
    assert sep["n_preserved"] == 2  # brightness + identity anchor
    assert sep["auroc"] == 1.0  # broken all score higher than preserved
    assert sep["dprime"] > 0

    # The identity anchor (same family, severity 0) joins its family's ladder as
    # the bottom (severity 0 -> floor value), so the tilt ladder has 4 levels.
    mono = next(r for r in rows if r["kind"] == "monotonicity" and r["family"] == "homography_tilt")
    assert mono["n_levels"] == 4
    assert mono["spearman_value_vs_severity"] == pytest.approx(1.0)


def _positive_control_pair(pid: str) -> CanonicalPair:
    return CanonicalPair(
        pair_id=pid,
        source_id="multilum",
        source_version="v1",
        pair_kind="real_real",
        input=_ref(),
        output=_ref(),
        geometry=Geometry(),
        license="Research, non-commercial (verify)",
        provenance={"role": "positive_control", "control_polarity": "positive", "scene": "s"},
    )


def test_adapter_positive_control_counts_as_preserved(tmp_path):
    pairs = [
        _pair("t1", "homography_tilt", 0.5),
        _pair("t2", "homography_tilt", 1.0),
        _positive_control_pair("m1"),  # real relight pair, geometry preserved
        _positive_control_pair("m2"),
    ]
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(manifest, pairs)

    metric = "depth_anything_v2_vs_gt"
    values = {"t1": 0.4, "t2": 0.6, "m1": 0.03, "m2": 0.05}  # relights low, like preserved
    scores = tmp_path / "eval.csv"
    scores.write_text(
        "pair_id,metric,value,per_region,skipped,reason\n"
        + "".join(f"{pid},{metric},{v},,False,\n" for pid, v in values.items()),
        encoding="utf-8",
    )
    rows = cr.build_report(manifest, scores)
    sep = next(r for r in rows if r["kind"] == "separation" and r["metric"] == metric)
    assert sep["n_broken"] == 2  # the two tilt severities
    assert sep["n_preserved"] == 2  # the two multilum relight pairs
    assert sep["auroc"] == 1.0  # broken score higher than the real preserved pairs
