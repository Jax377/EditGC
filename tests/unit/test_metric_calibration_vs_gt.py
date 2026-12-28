"""Tests for the GeoCalib-vs-GT FoV helper and its requires contract.

The pure vFoV maths are tested directly; the camera-requires path is tested via
the runner's `_missing_requirements`, so neither test loads the GeoCalib backbone.
"""

from __future__ import annotations

import pytest

from gconbench.eval.runner import _missing_requirements
from gconbench.metrics.calibration import vfov_from_intrinsics
from gconbench.schema import CameraIntrinsicsExtrinsics, CanonicalPair, Geometry, ImageRef

_HEX = "a" * 64


def _ref() -> ImageRef:
    return ImageRef(path="x.png", sha256=_HEX, height=512, width=512, channels=3, colorspace="sRGB")


def _pair(geometry: Geometry) -> CanonicalPair:
    return CanonicalPair(
        pair_id="p",
        source_id="t",
        source_version="v1",
        pair_kind="modality",
        input=_ref(),
        output=_ref(),
        geometry=geometry,
        license="X",
    )


def test_vfov_holicity_square_90():
    # HoliCity: fy = cx = 256 at 512px, fov = 90 deg (square crop).
    assert vfov_from_intrinsics(256.0, 512) == pytest.approx(90.0, abs=1e-6)


def test_vfov_hypersim_default():
    # Hypersim: fy = 886.81 at 768px -> ~46.8 deg vertical FoV.
    assert vfov_from_intrinsics(886.81, 768) == pytest.approx(46.83, abs=0.05)


def test_camera_requirement_present_and_absent():
    cam = CameraIntrinsicsExtrinsics(
        K=[[256.0, 0.0, 256.0], [0.0, 256.0, 256.0], [0.0, 0.0, 1.0]],
        Rt=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        image_height=512,
        image_width=512,
    )
    with_cam = _pair(Geometry(camera=cam))
    without = _pair(Geometry())
    assert _missing_requirements(with_cam, frozenset({"camera"})) == set()
    assert _missing_requirements(without, frozenset({"camera"})) == {"camera"}


def test_fov_vs_gt_render_diagnostics_emits_no_layer():
    # GeoCalibFovVsGT owns no visual layer: the single horizon lives on
    # geocalib_gravity_vs_gt (the FoV overlay was a pixel-identical duplicate on a
    # world-up dataset). The override returns an empty bundle unconditionally, before
    # any backbone load, so this stays hermetic (no geocalib, no GPU) -- and emits
    # nothing even for a pair carrying a full GT camera (locking the dedupe).
    from gconbench.metrics.calibration import GeoCalibFovVsGT

    metric = GeoCalibFovVsGT(device="cpu")
    assert metric.render_diagnostics(_pair(Geometry())).layers == []
    cam = CameraIntrinsicsExtrinsics(
        K=[[256.0, 0.0, 256.0], [0.0, 256.0, 256.0], [0.0, 0.0, 1.0]],
        Rt=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        image_height=512,
        image_width=512,
    )
    assert metric.render_diagnostics(_pair(Geometry(camera=cam))).layers == []
