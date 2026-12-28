"""Tests for the depth-vs-GT comparison and the validation harness.

The comparison maths are tested directly (numpy only, no backbone or GPU). The
runner/harness skip path is tested with a fake metric so the currently-dead
``requires`` GT skip is actually exercised, and so a pair lacking GT never
reaches a (potentially crashing) backbone.
"""

from __future__ import annotations

import numpy as np
import pytest

from gconbench.data.adapters._gt_io import imageref_for_existing, write_npy_arrayref
from gconbench.eval.gt_validate import summarize, validate
from gconbench.metrics.base import MetricResult
from gconbench.metrics.depth import _align_pred_depth, depth_error_vs_gt
from gconbench.schema import CanonicalPair, Geometry


def test_depth_error_perfect_disparity_prediction():
    gt = np.array([[5.0, 10.0], [np.nan, 20.0]], dtype=np.float32)
    # A perfect disparity-space predictor: pred proportional to 1/depth.
    pred = np.where(np.isfinite(gt) & (gt > 0), 1.0 / np.where(gt > 0, gt, 1.0), 0.0)
    stats = depth_error_vs_gt(pred, gt, align_space="disparity")
    assert stats["n_valid"] == 3.0
    assert stats["absrel"] == pytest.approx(0.0, abs=1e-6)
    assert stats["delta1"] == pytest.approx(1.0)
    assert stats["affine_scale"] == pytest.approx(1.0, abs=1e-5)


def test_depth_error_perfect_depth_space_prediction():
    gt = np.array([[5.0, 10.0], [15.0, 20.0]], dtype=np.float32)
    stats = depth_error_vs_gt(gt.copy(), gt, align_space="depth")
    assert stats["absrel"] == pytest.approx(0.0, abs=1e-6)
    assert stats["delta1"] == pytest.approx(1.0)


def test_depth_error_all_invalid_returns_nan():
    gt = np.zeros((2, 2), dtype=np.float32)  # all sky
    stats = depth_error_vs_gt(np.ones((2, 2)), gt)
    assert stats["n_valid"] == 0.0
    assert np.isnan(stats["absrel"])


def test_depth_error_fences_gt_outlier_far_tail():
    # The catastrophic HoliCity case: a far pixel whose disparity-space aligned value
    # collapses to <= 0 and, with that pixel's GT also being an extreme outlier, used
    # to invert to ~1e8 m and drive AbsRel to ~5e4. The Tukey far-out fence
    # (q3 + 3*IQR) drops the outlier GT before fitting, so the score stays a sane
    # relative error < 1 instead of exploding.
    pred = np.array([100.0, 80.0, 60.0, 40.0, 0.0])  # disparity-like; far pixel -> 0
    gt = np.array([2.0, 3.0, 5.0, 10.0, 50.0], dtype=np.float32)  # 50 is the far outlier
    stats = depth_error_vs_gt(pred, gt, align_space="disparity")
    assert stats["n_valid"] == 4.0  # the gt=50 outlier is fenced out (q3+3*IQR = 31)
    assert np.isfinite(stats["absrel"]) and stats["absrel"] < 1.0
    assert np.isfinite(stats["rmse"]) and stats["rmse"] < float(gt.max())


def test_depth_error_clamps_in_range_inversion_no_blowup():
    # Most pixels are clean disparity anchors; three "estimator says infinitely far"
    # pixels (pred = 0) sit at a mid-range GT well inside the fence, so they are NOT
    # excluded -- they must be CLAMPED. Without the clamp they invert to ~1e8 m.
    anchors_gt = np.arange(2.0, 11.0)  # 2..10
    pred = np.concatenate([1.0 / anchors_gt, np.zeros(3)])  # perfect disparity + 3 zeros
    gt = np.concatenate([anchors_gt, np.full(3, 5.0)]).astype(np.float32)  # zeros sit at 5 m
    depth_full, mask, _, _ = _align_pred_depth(pred, gt.astype(np.float64), "disparity")
    assert int(mask.sum()) == 12  # fence (q3+3*IQR ~ 14.75) keeps every pixel
    recovered = depth_full[mask]
    assert np.all(np.isfinite(recovered)) and recovered.max() <= float(gt.max()) + 1e-6
    stats = depth_error_vs_gt(pred, gt, align_space="disparity")
    assert np.isfinite(stats["absrel"]) and stats["absrel"] < 1.0


def test_depth_error_masks_nan_and_zero_sky():
    # Sky as NaN and sky as the 0-meter sentinel are BOTH excluded; the garbage
    # prediction values sitting on those pixels must not leak into the score.
    gt = np.array([[5.0, 10.0, np.nan], [0.0, 20.0, 40.0]], dtype=np.float32)
    pred = np.array([[0.2, 0.1, 7.0], [3.0, 0.05, 0.025]])  # 1/gt on valid; junk on sky
    stats = depth_error_vs_gt(pred, gt, align_space="disparity")
    assert stats["n_valid"] == 4.0  # the NaN and the 0 are dropped (40 is within the fence)
    # A perfect disparity predictor on the valid pixels -> ~0; non-zero only if the
    # sky pixels (pred 7.0 / 3.0) had leaked into the fit or the error.
    assert stats["absrel"] == pytest.approx(0.0, abs=1e-6)


class _FakeDepthVsGT:
    """Stand-in metric declaring depth_gt, so no real backbone is loaded."""

    name = "fake_depth_vs_gt"
    requires = frozenset({"depth_gt"})
    supported_devices = None

    def __init__(self, should_be_called: bool):
        self._should = should_be_called

    def __call__(self, pair):
        assert self._should, "metric was called on a pair it should have been skipped for"
        return MetricResult(
            name=self.name, value=0.123, diagnostic={"absrel": 0.111, "delta1": 0.9}
        )


def _imageref(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    from PIL import Image

    from gconbench.utils.paths import resolve_in_data

    Image.new("RGB", (2, 2)).save(resolve_in_data("img.png"))
    return imageref_for_existing("img.png")


def test_validate_skips_pair_without_gt(tmp_path, monkeypatch):
    ref = _imageref(tmp_path, monkeypatch)
    pair = CanonicalPair(
        pair_id="p1",
        source_id="t",
        source_version="v1",
        pair_kind="modality",
        input=ref,
        output=ref,
        geometry=Geometry(),  # no depth_gt
        license="X",
    )
    rows = validate([pair], _FakeDepthVsGT(should_be_called=False))
    assert rows[0]["skipped"] is True
    assert "depth_gt" in rows[0]["reason"]


def test_validate_runs_metric_when_gt_present(tmp_path, monkeypatch):
    ref = _imageref(tmp_path, monkeypatch)
    depth_ref = write_npy_arrayref(
        np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), "depth_gt.npy", unit="meters"
    )
    pair = CanonicalPair(
        pair_id="p2",
        source_id="t",
        source_version="v1",
        pair_kind="modality",
        input=ref,
        output=ref,
        geometry=Geometry(depth_gt=depth_ref),
        license="X",
    )
    rows = validate([pair], _FakeDepthVsGT(should_be_called=True))
    assert rows[0]["skipped"] is False
    assert rows[0]["value"] == pytest.approx(0.123)
    assert rows[0]["absrel"] == pytest.approx(0.111)

    summary = summarize(rows, key="absrel")
    assert summary["count"] == 1.0
    assert summary["median"] == pytest.approx(0.111)


def test_render_diagnostics_without_gt_returns_empty_bundle(tmp_path, monkeypatch):
    # A vs-GT metric has nothing to show on a pair without depth_gt (MultiLum /
    # AlignedImages carry Geometry() all-None). The guard must return an empty
    # bundle -- not crash on `None.geometry.depth_gt.path`, and not load a backbone
    # (so this test is hermetic: no torch model, no GPU).
    from gconbench.metrics.depth import DepthAnythingV2VsGT

    ref = _imageref(tmp_path, monkeypatch)
    pair = CanonicalPair(
        pair_id="p3",
        source_id="t",
        source_version="v1",
        pair_kind="modality",
        input=ref,
        output=ref,
        geometry=Geometry(),  # no depth_gt
        license="X",
    )
    bundle = DepthAnythingV2VsGT(device="cpu").render_diagnostics(pair)
    assert bundle.layers == []
