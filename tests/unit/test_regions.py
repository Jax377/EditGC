"""Tests for the per-region error breakdown.

Locks the pure aggregation (per-class means, sentinel + small-region filtering,
NaN exclusion) and the provenance-driven `region_breakdown` integration.
"""

from __future__ import annotations

import numpy as np

from gconbench.metrics._regions import per_region_mean, region_breakdown
from gconbench.schema import CanonicalPair, Geometry, ImageRef

_HEX = "a" * 64


def test_per_region_mean_groups_by_id():
    err = np.array([[1.0, 1.0], [3.0, 3.0]])
    region = np.array([[0, 0], [7, 7]])
    valid = np.ones((2, 2), dtype=bool)
    out = per_region_mean(err, region, valid, min_pixels=1)
    assert out == {"0": 1.0, "7": 3.0}


def test_per_region_mean_filters_sentinel_and_small():
    err = np.array([[1.0, 2.0, 9.0, 9.0]])
    region = np.array([[-1, 5, 8, 8]])  # -1 sentinel, id 5 too small, id 8 has 2 px
    valid = np.ones((1, 4), dtype=bool)
    out = per_region_mean(err, region, valid, min_pixels=2)
    assert out == {"8": 9.0}  # -1 ignored, 5 below min_pixels


def test_per_region_mean_excludes_nan_error():
    err = np.array([[np.nan, 4.0, 4.0]])
    region = np.array([[2, 2, 2]])
    valid = np.array([[True, True, True]])
    out = per_region_mean(err, region, valid, min_pixels=1)
    assert out == {"2": 4.0}  # the NaN pixel does not poison the mean


def test_per_region_mean_shape_mismatch_returns_empty():
    assert per_region_mean(np.zeros((2, 2)), np.zeros((3, 3)), np.ones((2, 2), bool)) == {}


def _pair(provenance: dict) -> CanonicalPair:
    ref = ImageRef(path="x.png", sha256=_HEX, height=2, width=2, channels=3, colorspace="sRGB")
    return CanonicalPair(
        pair_id="p",
        source_id="t",
        source_version="v1",
        pair_kind="modality",
        input=ref,
        output=ref,
        geometry=Geometry(),
        license="X",
        provenance=provenance,
    )


def test_region_breakdown_reads_provenance_map(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    # 16x16: top half region 0, bottom half region 1, so each has 128 px >= the
    # production min_pixels (64) that region_breakdown applies.
    region = np.zeros((16, 16), dtype=np.int64)
    region[8:] = 1
    np.save(tmp_path / "region.npy", region)
    err = np.where(region == 0, 2.0, 6.0).astype(float)
    valid = np.ones((16, 16), dtype=bool)
    out = region_breakdown(err, valid, _pair({"region_map_path": "region.npy"}))
    assert out == {"0": 2.0, "1": 6.0}


def test_region_breakdown_none_without_map():
    err = np.zeros((16, 16))
    assert region_breakdown(err, np.ones((16, 16), bool), _pair({})) is None
