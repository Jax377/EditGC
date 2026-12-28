"""Tests for geocalib_gravity_vs_gt: GT-gravity derivation + the honest skip.

The honest-skip path (no world_up in provenance) needs no GeoCalib install and
returns before any backbone import. The GT-derivation test importorskips geocalib
and checks the upright-camera invariant. The model-side absolute error is covered
transitively by geocalib_camera_drift's heavy tests (see the spec's DEFER 2).
"""

from __future__ import annotations

import pytest

from gconbench.metrics.calibration import GeoCalibGravityVsGT
from gconbench.schema import CameraIntrinsicsExtrinsics, CanonicalPair, Geometry, ImageRef

_HEX = "a" * 64


def _camera(rt) -> CameraIntrinsicsExtrinsics:
    return CameraIntrinsicsExtrinsics(
        K=[[256.0, 0.0, 256.0], [0.0, 256.0, 256.0], [0.0, 0.0, 1.0]],
        Rt=rt,
        image_height=512,
        image_width=512,
    )


def _pair(geometry: Geometry, provenance: dict | None = None) -> CanonicalPair:
    ref = ImageRef(path="x.png", sha256=_HEX, height=512, width=512, channels=3, colorspace="sRGB")
    return CanonicalPair(
        pair_id="p",
        source_id="t",
        source_version="v1",
        pair_kind="modality",
        input=ref,
        output=ref,
        geometry=geometry,
        license="X",
        provenance=provenance or {},
    )


def test_skips_honestly_without_world_up():
    # camera present but no provenance world_up -> skip, no GeoCalib import needed.
    cam = _camera([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    res = GeoCalibGravityVsGT(device="cpu")(_pair(Geometry(camera=cam), {}))
    assert res.skipped is True
    assert "world_up" in (res.skip_reason or "")


def test_render_diagnostics_without_camera_returns_empty_bundle():
    # No camera GT -> nothing to show. The guard must return an empty bundle, not
    # crash on `None.geometry.camera.Rt`, and not load the GeoCalib backbone
    # (hermetic: no geocalib install, no GPU). Mirrors the depth-vs-GT guard test.
    bundle = GeoCalibGravityVsGT(device="cpu").render_diagnostics(_pair(Geometry()))
    assert bundle.layers == []


def test_render_diagnostics_without_world_up_returns_empty_bundle():
    # camera present but no provenance world_up -> gravity GT undefined, so the
    # overlay guard returns an empty bundle (same honest gate as __call__'s skip),
    # before any GeoCalib import. Hermetic.
    cam = _camera([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    bundle = GeoCalibGravityVsGT(device="cpu").render_diagnostics(_pair(Geometry(camera=cam), {}))
    assert bundle.layers == []


def test_gt_gravity_upright_camera_is_level():
    pytest.importorskip("torch")
    pytest.importorskip("geocalib")
    from gconbench.metrics.calibration import gt_gravity_roll_pitch

    # A level camera in a +Z-up world looking along +X with image-up = world +Z:
    # R_w2c maps world-up (0,0,1) to camera (0,-1,0) = image up, so roll/pitch ~ 0.
    r_w2c = [[0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
    roll, pitch = gt_gravity_roll_pitch(r_w2c, [0.0, 0.0, 1.0])
    assert abs(roll) < 1.0
    assert abs(pitch) < 1.0


def test_gt_gravity_pitched_camera_changes_pitch():
    pytest.importorskip("torch")
    pytest.importorskip("geocalib")
    import numpy as np

    from gconbench.metrics.calibration import gt_gravity_roll_pitch

    # Start from the level pose, then pitch the camera down 20 deg about its x
    # axis (rotate the camera frame), which must move GT pitch away from 0.
    base = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    a = np.radians(20.0)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    r_w2c = rx @ base
    rt = [[*row, 0.0] for row in r_w2c.tolist()]
    _, pitch = gt_gravity_roll_pitch(rt, [0.0, 0.0, 1.0])
    assert abs(pitch) > 5.0  # a 20 deg tilt registers as non-trivial pitch
