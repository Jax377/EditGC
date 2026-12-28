"""Hypersim intrinsic-recombination adapter against a tiny synthetic scene.

Asserts the adapter emits same-domain geometry-PRESERVED positive controls
(photo->albedo, photo->relight) that carry the GT geometry block and are
classified ``preserved`` by the separation report.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from gconbench.data.adapters.hypersim_recomb import HypersimRecombAdapter
from gconbench.data.manifest import write_manifest
from gconbench.eval.calibration import load_calibration_pairs
from gconbench.utils.paths import resolve_in_data

SCENE = "ai_test_001"
CAM = "cam_00"


def _h5w(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset", data=arr)


@pytest.fixture
def hypersim_root(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    scene = tmp_path / "hypersim" / SCENE
    detail = scene / "_detail"
    detail.mkdir(parents=True)
    (detail / "metadata_scene.csv").write_text(
        "parameter_name,parameter_value\nmeters_per_asset_unit,0.0254\n", encoding="utf-8"
    )
    _h5w(detail / CAM / "camera_keyframe_orientations.hdf5", np.eye(3)[None])
    _h5w(detail / CAM / "camera_keyframe_positions.hdf5", np.zeros((1, 3)))

    fdir = scene / "images" / f"scene_{CAM}_final_hdf5"
    refl = np.full((4, 4, 3), 0.5, dtype=np.float16)
    illum = np.full((4, 4, 3), 2.0, dtype=np.float16)
    resid = np.zeros((4, 4, 3), dtype=np.float16)
    _h5w(fdir / "frame.0000.color.hdf5", (refl.astype(np.float32) * illum + resid))
    _h5w(fdir / "frame.0000.diffuse_reflectance.hdf5", refl)
    _h5w(fdir / "frame.0000.diffuse_illumination.hdf5", illum)
    _h5w(fdir / "frame.0000.residual.hdf5", resid)

    geom = scene / "images" / f"scene_{CAM}_geometry_hdf5"
    _h5w(geom / "frame.0000.depth_meters.hdf5", np.full((4, 4), 5.0, dtype=np.float16))
    _h5w(
        geom / "frame.0000.normal_cam.hdf5",
        np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float16), (4, 4, 1)),
    )
    _h5w(geom / "frame.0000.semantic.hdf5", np.zeros((4, 4), dtype=np.int16))
    return tmp_path / "hypersim"


def test_recomb_emits_positive_controls_with_gt(hypersim_root):
    pairs = list(HypersimRecombAdapter(hypersim_root).pairs())
    assert len(pairs) == 2  # albedo + relight
    recipes = sorted(p.provenance["recipe"] for p in pairs)
    assert recipes == ["intrinsic_albedo", "intrinsic_relight"]

    for p in pairs:
        assert p.source_id == "hypersim_recomb"
        assert p.pair_kind == "synth_synth"
        assert p.provenance["role"] == "positive_control"
        assert p.provenance["control_polarity"] == "positive"
        # Carries the GT geometry block (doubles as estimator-vs-GT).
        assert p.geometry.depth_gt is not None
        assert p.geometry.normals_gt is not None
        assert p.geometry.camera is not None
        assert "\\" not in p.output.path and not p.output.path.startswith("/")
        assert resolve_in_data(p.output.path).is_file()


def test_recomb_rows_classified_preserved(hypersim_root, tmp_path):
    pairs = list(HypersimRecombAdapter(hypersim_root).pairs())
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, pairs)
    meta = load_calibration_pairs(manifest)
    assert len(meta) == 2
    assert all(m["klass"] == "preserved" and m["polarity"] == "positive" for m in meta.values())
