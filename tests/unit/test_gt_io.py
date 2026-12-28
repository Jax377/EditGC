"""Tiny-fixture tests for the shared GT-I/O helpers.

These guard the per-dataset gotchas (ray->planar Z, axis flip, tonemap) and the
ArrayRef/ImageRef materialization that every adapter relies on. A wrong
conversion here produces plausible-but-wrong GT that a vs-GT metric cannot catch.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from gconbench.data.adapters._gt_io import (
    hypersim_normals_to_opencv,
    imageref_for_existing,
    ray_to_planar_z,
    tonemap_hdr,
    write_npy_arrayref,
    write_png_imageref,
)
from gconbench.utils.paths import resolve_in_data


@pytest.fixture
def data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    return tmp_path


def test_ray_to_planar_z_center_and_corner():
    # cx=cy=1 puts the principal point at pixel (1,1); fx=fy=2 makes the corner
    # ray direction (-0.5, -0.5), so Z = ray / sqrt(1 + 0.25 + 0.25).
    ray = np.full((3, 3), 10.0, dtype=np.float32)
    z = ray_to_planar_z(ray, fx=2.0, fy=2.0, cx=1.0, cy=1.0)
    assert z[1, 1] == pytest.approx(10.0, abs=1e-5)  # on-axis pixel: Z == ray
    assert z[0, 0] == pytest.approx(10.0 / math.sqrt(1.5), abs=1e-4)
    assert z[0, 0] < z[1, 1]  # corners are nearer in planar Z than the ray says


def test_hypersim_normals_flip_y_z():
    n = np.array([[[1.0, 1.0, 1.0], [0.0, 0.0, 1.0]]], dtype=np.float32)
    out = hypersim_normals_to_opencv(n)
    np.testing.assert_allclose(out, [[[1.0, -1.0, -1.0], [0.0, 0.0, -1.0]]])
    # input not mutated
    assert n[0, 0, 1] == 1.0


def test_tonemap_hdr_maps_into_uint8():
    rgb = np.zeros((4, 4, 3), dtype=np.float32)
    rgb[0, 0] = 50.0  # a bright HDR pixel well above 1
    out = tonemap_hdr(rgb)
    assert out.dtype == np.uint8
    assert out.shape == (4, 4, 3)
    assert int(out.max()) <= 255
    assert int(out[1, 1].max()) == 0  # a black pixel stays black


def test_write_npy_arrayref_roundtrip_preserves_nan(data_root):
    arr = np.array([[1.0, np.nan], [3.0, 4.0]], dtype=np.float32)
    ref = write_npy_arrayref(arr, "holicity/canonical/x/depth_gt.npy", unit="meters")
    assert ref.path == "holicity/canonical/x/depth_gt.npy"
    assert "\\" not in ref.path
    assert ref.shape == (2, 2)
    assert ref.dtype == "float32"
    assert ref.unit == "meters"
    loaded = np.load(resolve_in_data(ref.path))
    assert np.isnan(loaded[0, 1])
    np.testing.assert_array_equal(np.isnan(loaded), np.isnan(arr))
    # sha256 matches the on-disk file
    from gconbench.utils.hashing import sha256_file

    assert ref.sha256 == sha256_file(resolve_in_data(ref.path))


def test_write_npy_arrayref_rejects_bad_paths(data_root):
    arr = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(ValueError):
        write_npy_arrayref(arr, "holicity/x/depth_gt.bin")  # wrong suffix
    with pytest.raises(ValueError):
        write_npy_arrayref(arr, "holicity\\x\\depth_gt.npy")  # backslashes
    with pytest.raises(ValueError):
        write_npy_arrayref(arr, "../escape/depth_gt.npy")  # escapes the root


def test_imageref_for_existing_reads_dims(data_root):
    rel = "img.png"
    Image.new("RGB", (4, 3), (10, 20, 30)).save(resolve_in_data(rel))
    ref = imageref_for_existing(rel)
    assert (ref.width, ref.height, ref.channels) == (4, 3, 3)
    assert ref.colorspace == "sRGB"


def test_write_png_imageref_roundtrip(data_root):
    arr = np.zeros((3, 5, 3), dtype=np.uint8)
    ref = write_png_imageref(arr, "holicity/render.png")
    assert (ref.width, ref.height) == (5, 3)
    assert resolve_in_data(ref.path).is_file()
