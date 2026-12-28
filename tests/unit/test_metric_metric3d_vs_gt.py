"""Tests for the Metric3D-vs-GT normal-angular-error helper + requires contract.

The pure angular maths are tested directly; the GT-requires path is tested via
`_missing_requirements`, so neither test loads the CUDA-only Metric3D backbone.
"""

from __future__ import annotations

import numpy as np
import pytest

from gconbench.eval.runner import _missing_requirements
from gconbench.metrics.metric3d import normal_angular_error_vs_gt
from gconbench.schema import ArrayRef, CanonicalPair, Geometry, ImageRef

_HEX = "a" * 64


def _up(h=2, w=2):
    n = np.zeros((h, w, 3))
    n[..., 2] = 1.0  # all +z
    return n


def test_identical_normals_zero_error():
    gt = _up()
    stats = normal_angular_error_vs_gt(gt.copy(), gt)
    assert stats["median_deg"] == pytest.approx(0.0, abs=1e-4)
    assert stats["n_valid"] == 4.0
    assert stats["pct_within_11_25"] == 1.0


def test_sign_invariant():
    gt = _up()
    assert normal_angular_error_vs_gt(-gt, gt)["median_deg"] == pytest.approx(0.0, abs=1e-4)


def test_orthogonal_is_90_deg():
    gt = _up(1, 1)
    pred = np.zeros((1, 1, 3))
    pred[..., 0] = 1.0
    assert normal_angular_error_vs_gt(pred, gt)["median_deg"] == pytest.approx(90.0, abs=1e-3)


def test_masks_zero_vector_gt():
    gt = np.zeros((1, 2, 3))
    gt[0, 0, 2] = 1.0  # pixel 0 valid, pixel 1 is the zero-vector (sky/invalid)
    pred = _up(1, 2)
    assert normal_angular_error_vs_gt(pred, gt)["n_valid"] == 1.0


def test_accepts_chw_prediction():
    gt = _up()
    pred_chw = np.transpose(gt, (2, 0, 1))  # (3, H, W)
    assert normal_angular_error_vs_gt(pred_chw, gt)["median_deg"] == pytest.approx(0.0, abs=1e-4)


def _ref():
    return ImageRef(path="x.png", sha256=_HEX, height=2, width=2, channels=3, colorspace="sRGB")


def _pair(geo: Geometry) -> CanonicalPair:
    return CanonicalPair(
        pair_id="p",
        source_id="t",
        source_version="v1",
        pair_kind="modality",
        input=_ref(),
        output=_ref(),
        geometry=geo,
        license="X",
    )


def test_requires_depth_and_normals_gt():
    normals = ArrayRef(
        path="n.npy", sha256=_HEX, shape=(2, 2, 3), dtype="float32", unit="unit_vector"
    )
    depth = ArrayRef(path="d.npy", sha256=_HEX, shape=(2, 2), dtype="float32", unit="meters")
    assert (
        _missing_requirements(_pair(Geometry(normals_gt=normals)), frozenset({"normals_gt"}))
        == set()
    )
    assert _missing_requirements(_pair(Geometry()), frozenset({"normals_gt"})) == {"normals_gt"}
    assert _missing_requirements(_pair(Geometry(depth_gt=depth)), frozenset({"depth_gt"})) == set()
