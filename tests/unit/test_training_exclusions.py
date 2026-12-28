"""Check the scene exclusions applied by the training loaders on synthetic inputs."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image

# scripts/training/* import romatch (the upstream RoMa clone) at module level. The
# patched clone goes first, before romatch is imported, so the trainer's nomatch_B
# guard passes when this file runs on its own (as tests/unit files are run).
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "external" / "clones" / "roma_v1"))
pytest.importorskip("romatch", reason="romatch not installed")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "training"))

import blendedmvs_pairs as bp
import extra_cells as ec
import hypersim_pairs as hp
import scannetpp_crossed_dataset as xd
import scannetpp_train_pairs as sp
import shared_split as ss
import training_exclusions as te

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "training_exclusions.json"

EXPECTED = {
    # The excluded scenes failed the depth or camera-convention checks.
    # Individual pair exclusions are listed in hypersim_pair_exclusions.json.
    "hypersim": {
        "ai_039_010",
        "ai_003_001",
        "ai_039_004",
        "ai_053_001",
    },
    "multilum": {
        "elm_storage27",
        "elm_basebath3",
        "willow_atrium3",
        "elm_storage21",
        "kingston_storage8",
    },
    "blendedmvs": {"5bf21799d43923194842c001"},
}


def _write_exclusions(path: Path, dataset: str, scenes: list[str]) -> Path:
    data = {
        dataset: [
            {"scene": s, "reason": "synthetic test entry", "date": "2026-10-12"} for s in scenes
        ]
    }
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


# the shipped config


def test_config_lists_the_audited_scenes_with_reason_and_date():
    # the shared-split test slices (source "shared split") are checked in
    # test_shared_split.py; here only the audit entries
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    for dataset in te.KNOWN_DATASETS:
        entries = data.get(dataset, [])
        for e in entries:
            assert e["reason"].strip()
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", e["date"])
        audit = {e["scene"] for e in entries if ss.SOURCE_TAG not in e.get("source", "")}
        assert audit == EXPECTED.get(dataset, set()), dataset
        assert audit <= set(te.load_exclusions(dataset))


def test_config_has_no_absolute_paths():
    text = CONFIG.read_text(encoding="utf-8")
    assert not re.search(r"[A-Za-z]:[\\/]", text)
    assert "/mnt/" not in text and "/home/" not in text


def test_load_rejects_entry_without_reason(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"hypersim": [{"scene": "a", "date": "2026-10-12"}]}))
    with pytest.raises(ValueError):
        te.load_exclusions("hypersim", p)


def test_load_missing_dataset_key_is_empty(tmp_path):
    p = _write_exclusions(tmp_path / "x.json", "hypersim", ["a"])
    assert te.load_exclusions("blendedmvs", p) == {}


def test_load_rejects_unknown_dataset_name(tmp_path):
    # a call-site typo must not read as "nothing excluded"
    p = _write_exclusions(tmp_path / "x.json", "blendedmvs", ["a"])
    with pytest.raises(ValueError, match="blendedMVS"):
        te.load_exclusions("blendedMVS", p)


def test_load_rejects_unknown_config_key(tmp_path):
    # a config-key typo must not silently exclude nothing for the real dataset
    p = _write_exclusions(tmp_path / "x.json", "blendedMVS", ["a"])
    with pytest.raises(ValueError, match="blendedMVS"):
        te.load_exclusions("blendedmvs", p)


def test_load_allows_underscore_doc_keys(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"_doc": "notes", "hypersim": []}), encoding="utf-8")
    assert te.load_exclusions("hypersim", p) == {}


# Hypersim


def _h5(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset", data=arr)


def _hypersim_scene(root: Path, name: str, n_frames: int = 3) -> None:
    scene = root / name
    geom = scene / "images" / "scene_cam_00_geometry_hdf5"
    geom.mkdir(parents=True)
    (scene / ".downloaded").write_text("ok\n")
    for i in range(n_frames):
        _h5(geom / f"frame.{i:04d}.depth_meters.hdf5", np.full((4, 6), 2.0, dtype=np.float32))
    _h5(
        scene / "_detail" / "cam_00" / "camera_keyframe_orientations.hdf5",
        np.stack([np.eye(3)] * n_frames),
    )


def test_hypersim_excluded_scene_removed_and_logged(tmp_path, capsys):
    root = tmp_path / "hypersim"
    _hypersim_scene(root, "ai_keep")
    _hypersim_scene(root, "ai_drop")
    excl = _write_exclusions(tmp_path / "excl.json", "hypersim", ["ai_drop"])
    ds = hp.HypersimPairs(root, ["ai_keep", "ai_drop"], strides=(1, 2), exclusions=excl)
    # 3 frames, strides 1 and 2 -> pairs (0,1), (0,2), (1,2) per scene
    assert {s for s, *_ in ds.index} == {"ai_keep"}
    assert len(ds.index) == 3
    out = capsys.readouterr().out
    assert "hypersim" in out and "removed 1 of 2 scenes" in out
    assert "3 of 6 pairs" in out and "ai_drop" in out


def test_hypersim_no_exclusion_hit_logs_zero(tmp_path, capsys):
    root = tmp_path / "hypersim"
    _hypersim_scene(root, "ai_keep")
    excl = _write_exclusions(tmp_path / "excl.json", "hypersim", ["ai_other"])
    ds = hp.HypersimPairs(root, ["ai_keep"], strides=(1,), exclusions=excl)
    assert len(ds.index) == 2
    assert "removed 0 of 1 scenes" in capsys.readouterr().out


# multilum (zero-motion and homography cells share the scene list)


def _multilum_root(root: Path, names: list[str]) -> Path:
    for s in names:
        d = root / s
        d.mkdir(parents=True)
        for i in range(2):
            Image.fromarray(np.full((8, 8, 3), 40 * (i + 1), dtype=np.uint8)).save(
                d / f"dir_{i}_mip2.jpg"
            )
    return root


@pytest.mark.parametrize("cls", [ec.MultilumZeroMotion, ec.HomographyPlanarPairs])
def test_multilum_drift_scene_removed_and_logged(tmp_path, capsys, cls):
    root = _multilum_root(tmp_path / "mm", ["aaa_room1", "elm_storage27", "zzz_room2"])
    excl = _write_exclusions(tmp_path / "excl.json", "multilum", ["elm_storage27"])
    ds = cls(root, scenes=None, ht=8, wt=8, pairs_per_scene=4, exclusions=excl)
    assert ds.scenes == ["aaa_room1", "zzz_room2"]
    assert len(ds) == 8
    out = capsys.readouterr().out
    assert "multilum" in out and "removed 1 of 3 scenes" in out
    # 24 relight samples per scene and epoch, not view pairs: the log says so
    assert "4 of 12 samples" in out and "elm_storage27" in out


def test_multilum_explicit_scene_list_is_filtered(tmp_path):
    root = _multilum_root(tmp_path / "mm", ["aaa_room1", "elm_storage27"])
    excl = _write_exclusions(tmp_path / "excl.json", "multilum", ["elm_storage27"])
    ds = ec.MultilumZeroMotion(
        root, scenes=["aaa_room1", "elm_storage27"], ht=8, wt=8, exclusions=excl
    )
    assert ds.scenes == ["aaa_room1"]


# BlendedMVS


def _bmvs_scene(root: Path, pid: str) -> None:
    cams = root / pid / "cams"
    cams.mkdir(parents=True)
    # 3 reference views, each with 2 scored sources -> 6 pairs at top_k >= 2
    (cams / "pair.txt").write_text(
        "3\n0\n2 1 100.0 2 50.0\n1\n2 0 100.0 2 40.0\n2\n2 0 80.0 1 30.0\n"
    )


def test_blendedmvs_excluded_scene_removed_and_logged(tmp_path, capsys):
    root = tmp_path / "bmvs"
    _bmvs_scene(root, "5bf_keep")
    _bmvs_scene(root, "5bf_drop")
    excl = _write_exclusions(tmp_path / "excl.json", "blendedmvs", ["5bf_drop"])
    ds = bp.BlendedMVSPairs(root, scenes=None, exclusions=excl)
    assert {s for s, *_ in ds.index} == {"5bf_keep"}
    assert len(ds) == 6
    out = capsys.readouterr().out
    assert "blendedmvs" in out and "removed 1 of 2 scenes" in out
    assert "6 of 12 pairs" in out and "5bf_drop" in out


def test_blendedmvs_explicit_scene_list_is_filtered(tmp_path):
    root = tmp_path / "bmvs"
    _bmvs_scene(root, "5bf_keep")
    _bmvs_scene(root, "5bf_drop")
    excl = _write_exclusions(tmp_path / "excl.json", "blendedmvs", ["5bf_drop"])
    ds = bp.BlendedMVSPairs(root, scenes=["5bf_drop", "5bf_keep"], exclusions=excl)
    assert {s for s, *_ in ds.index} == {"5bf_keep"}


# ScanNet++ (replay and crossed cells; the test slice is listed under "scannetpp")


def _spp_cache(root: Path, sid: str) -> None:
    d = root / "_train_cache" / sid
    d.mkdir(parents=True)
    eye = np.eye(4)
    np.savez(
        d / "index.npz",
        pairs=np.array([[0, 1], [1, 2]]),
        images=np.array([f"scannetpp/{sid}/{i}.jpg" for i in range(3)]),
        names=np.array([f"DSC{i:05d}.JPG" for i in range(3)]),
        poses=np.stack([eye] * 3),
        k=np.eye(3),
    )


def test_scannetpp_replay_excluded_scene_removed_and_logged(tmp_path, capsys):
    root = tmp_path / "scannetpp"
    _spp_cache(root, "keep")
    _spp_cache(root, "drop")
    excl = _write_exclusions(tmp_path / "excl.json", "scannetpp", ["drop"])
    ds = sp.ScanNetPPPairs(root, scenes=["keep", "drop"], exclusions=excl)
    assert [s["id"] for s in ds.scenes] == ["keep"]
    assert len(ds) == 2
    out = capsys.readouterr().out
    assert "scannetpp: removed 1 of 2 scenes (drop)" in out


def _crossed_cache(root: Path, sid: str) -> None:
    out = root / "_train_cache" / sid / "crossed"
    out.mkdir(parents=True)
    eye = np.eye(4)
    np.savez(
        out / "index.npz",
        iphone_image=np.array([f"scannetpp/{sid}/ip.jpg"]),
        dslr_image=np.array([f"scannetpp/{sid}/ds.jpg"]),
        iphone_name=np.array(["frame_000001"]),
        dslr_name=np.array(["DSC00001"]),
        iphone_pose=eye[None],
        dslr_pose=eye[None],
        k_iphone=np.eye(3),
        k_dslr=np.eye(3),
    )


def test_scannetpp_crossed_excluded_scene_removed_and_logged(tmp_path, capsys):
    root = tmp_path / "scannetpp"
    for sid in ("keep", "drop"):
        _crossed_cache(root, sid)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"train": ["keep", "drop"]}))
    excl = _write_exclusions(tmp_path / "excl.json", "scannetpp", ["drop"])
    ds = xd.ScanNetPPCrossed(root, config_path=cfg, gate=None, exclusions=excl)
    assert {it["scene"] for it in ds.items} == {"keep"}
    assert "scannetpp: removed 1 of 2 scenes (drop)" in capsys.readouterr().out


def test_scannetpp_crossed_gate_fingerprint_skips_an_excluded_scene(tmp_path):
    # the checkpoint fingerprint hashes only the csvs of scenes the cell trains on
    root = tmp_path / "scannetpp"
    for sid in ("keep", "drop"):
        _crossed_cache(root, sid)
    cfg = tmp_path / "cfg.json"
    gate = {"max_median_deg": 0.3, "min_valid_inliers": 15}
    cfg.write_text(json.dumps({"train": ["keep", "drop"], "crossed_pair_gate": gate}))
    excl = _write_exclusions(tmp_path / "excl.json", "scannetpp", ["drop"])
    assert xd.gated_scenes(root, ["keep", "drop"], cfg, exclusions=excl) == ["keep"]
    fp = xd.gate_fingerprint(root, ["keep", "drop"], config_path=cfg, exclusions=excl)
    assert list(fp) == ["scannetpp/_train_cache/keep/crossed/label_agreement.csv"]


# MegaDepth replay (romatch's builder, pinned pool)


def test_megadepth_excluded_scene_never_reaches_romatchs_builder(tmp_path, monkeypatch, capsys):
    v1 = pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")
    import romatch.datasets.megadepth as rmd
    import torch

    built: list[list[str]] = []

    class FakeBuilder:
        def __init__(self, **kw):
            pass

        def build_scenes(self, *, split, scene_names, **kw):
            assert split == "custom"
            built.append(list(scene_names))
            return [torch.utils.data.TensorDataset(torch.zeros(1))]  # ConcatDataset needs one

        def weight_scenes(self, ds, alpha):
            return None

    monkeypatch.setattr(rmd, "MegadepthBuilder", FakeBuilder)
    monkeypatch.setattr(v1, "megadepth_pool_digest", lambda ds: "x")
    monkeypatch.setattr(v1.dz, "override_megadepth_depth_ops", lambda ds, mode: 0)
    prep = tmp_path / "megadepth" / "prep_scene_info"
    prep.mkdir(parents=True)
    for s in ("0001", "0002", "0003", "0004", "0005"):
        np.save(prep / f"{s}.npy", {}, allow_pickle=True)
    excl = _write_exclusions(tmp_path / "excl.json", "megadepth", ["0002"])
    v1.build_megadepth(tmp_path / "megadepth", 64, 64, exclusions=excl)
    # train = all but the last 2 (val), minus the excluded scene; val unchanged
    assert built[0] == built[1] == ["0001.npy", "0003.npy"]
    assert built[2] == ["0004.npy", "0005.npy"]
    assert "megadepth: removed 1 of 5 scenes (0002)" in capsys.readouterr().out
    # a pinned pool (--md-scenes) that names the excluded scene drops it too
    built.clear()
    v1.build_megadepth(
        tmp_path / "megadepth", 64, 64, scenes=["0002", "0003", "0004", "0005"], exclusions=excl
    )
    assert built[0] == ["0003.npy"] and built[2] == ["0004.npy", "0005.npy"]
