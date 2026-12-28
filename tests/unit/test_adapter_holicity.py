"""HoliCity adapter against a tiny synthetic on-disk layout.

Builds the exact directory shape the real dataset uses (double-nested image and
depth, flat camr) at 2x2 so the test is fast, then asserts the emitted
CanonicalPair carries planar-Z depth GT (sky -> NaN) and a derived camera, with
data-root-relative POSIX paths and the DATA_LICENSES label.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from gconbench.data.adapters.holicity import HoliCityAdapter
from gconbench.utils.paths import resolve_in_data

CROP_ID = "abcPANO_LD_003_13"
DATE = "2019-04"


@pytest.fixture
def holicity_root(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    root = tmp_path / "holicity" / "perspective"

    img_dir = root / "image-v1" / "image-v1" / DATE
    depth_dir = root / "depth-v1" / "depth-v1" / DATE
    camr_dir = root / "camr-v1" / DATE
    normal_dir = root / "normal-v1" / "normal-v1" / DATE
    for d in (img_dir, depth_dir, camr_dir, normal_dir):
        d.mkdir(parents=True)

    Image.new("RGB", (2, 2), (120, 60, 200)).save(img_dir / f"{CROP_ID}_imag.jpg", "JPEG")

    depth = np.array([[0.0, 10.0], [5.0, 20.0]], dtype=np.float32).reshape(2, 2, 1)
    np.savez(depth_dir / f"{CROP_ID}_dpth.npz", depth=depth)

    # OpenGL camera-frame normals, all "up" (0,1,0); adapter must flip to OpenCV.
    normal = np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (2, 2, 1))
    np.savez(normal_dir / f"{CROP_ID}_nrml.npz", normal=normal)

    np.savez(
        camr_dir / f"{CROP_ID}_camr.npz",
        R=np.eye(4, dtype=np.float64),
        fov=np.array(90, dtype=np.int64),
        loc=np.zeros(3),
    )
    return tmp_path / "holicity"


def test_holicity_adapter_emits_gt_pair(holicity_root):
    pairs = list(HoliCityAdapter(holicity_root).pairs())
    assert len(pairs) == 1
    p = pairs[0]

    assert p.source_id == "holicity"
    assert p.pair_kind == "modality"
    assert p.license == "Non-commercial research"
    assert p.provenance["crop_id"] == CROP_ID
    assert p.provenance["date"] == DATE
    assert p.provenance["normals_available"] == "True"

    # normals_gt: stored OpenGL "up" (0,1,0) flipped to OpenCV (0,-1,0).
    assert p.geometry.normals_gt is not None
    assert p.geometry.normals_gt.unit == "unit_vector"
    normals = np.load(resolve_in_data(p.geometry.normals_gt.path))
    assert normals.shape == (2, 2, 3)
    np.testing.assert_allclose(normals[1, 1], [0.0, -1.0, 0.0], atol=1e-4)

    # input references the source jpg in place, POSIX-relative.
    assert p.input.path.endswith(f"{CROP_ID}_imag.jpg")
    assert "\\" not in p.input.path
    assert p.input.channels == 3

    # depth GT: planar Z, sky sentinel (0) -> NaN, the rest preserved.
    assert p.geometry.depth_gt is not None
    assert p.geometry.depth_gt.unit == "meters"
    depth = np.load(resolve_in_data(p.geometry.depth_gt.path))
    assert depth.shape == (2, 2)
    assert np.isnan(depth[0, 0])  # was 0 -> sky -> NaN
    assert depth[1, 1] == pytest.approx(20.0)

    # camera derived from fov=90 at 2px: f = (2/2)/tan(45deg) = 1, center at 1.
    cam = p.geometry.camera
    assert cam is not None
    assert cam.K[0][0] == pytest.approx(1.0, abs=1e-6)
    assert cam.image_height == 2 and cam.image_width == 2
    # R=identity flipped OpenGL->OpenCV (negate y,z camera axes) -> diag(1,-1,-1).
    assert cam.Rt == [[1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0]]
    assert p.provenance["world_up"] == "0,0,1"  # enables gravity-vs-GT on HoliCity


def test_holicity_adapter_skips_crop_without_camera(holicity_root):
    # Remove the camera file: the crop is no longer fully joinable, so it is
    # dropped rather than emitting an ArrayRef to a missing file.
    (holicity_root / "perspective" / "camr-v1" / DATE / f"{CROP_ID}_camr.npz").unlink()
    assert list(HoliCityAdapter(holicity_root).pairs()) == []


def _add_second_crop(holicity_root, crop_id: str) -> None:
    root = holicity_root / "perspective"
    Image.new("RGB", (2, 2), (1, 2, 3)).save(
        root / "image-v1" / "image-v1" / DATE / f"{crop_id}_imag.jpg", "JPEG"
    )
    np.savez(
        root / "depth-v1" / "depth-v1" / DATE / f"{crop_id}_dpth.npz",
        depth=np.ones((2, 2, 1), dtype=np.float32),
    )
    np.savez(
        root / "camr-v1" / DATE / f"{crop_id}_camr.npz",
        R=np.eye(4, dtype=np.float64),
        fov=np.array(90, dtype=np.int64),
        loc=np.zeros(3),
    )


def test_holicity_adapter_crop_ids_selects_only_those(holicity_root):
    # The fresh test inputs are a fixed list of crop
    # ids from configs/shared_split.json; the adapter must emit exactly those.
    other = "xyzPANO_LD_100_20"
    _add_second_crop(holicity_root, other)
    assert len(list(HoliCityAdapter(holicity_root).pairs())) == 2

    pairs = list(HoliCityAdapter(holicity_root, crop_ids=[other]).pairs())
    assert [p.provenance["crop_id"] for p in pairs] == [other]


def test_holicity_adapter_crop_ids_missing_raises(holicity_root):
    # A requested crop that never resolves (no files, or not fully joinable) is
    # an error, not a silently shorter manifest.
    with pytest.raises(ValueError, match="nopePANO_LD_000_00"):
        list(HoliCityAdapter(holicity_root, crop_ids=[CROP_ID, "nopePANO_LD_000_00"]).pairs())
