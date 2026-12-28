"""Config-driven scene exclusion for the ScanNet++ cross-sensor cell (GT audit
2026-10-11, D3: scene 0452249a1e has COLMAP fx 12.6 % off the ARKit value, so its
iPhone-vs-DSLR labels are off by tens of px). The exclusion lives in
configs/scannetpp_eval_scenes.json under ``crossed_exclude`` and is honoured by
both the cache builder and the training dataset."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2", reason="cv2 not installed")
pytest.importorskip("torch", reason="torch not installed")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
sys.path.insert(0, str(ROOT / "external" / "clones" / "roma_v1"))
pytest.importorskip("romatch", reason="romatch clone not available")

import scannetpp_crossed_dataset as xd  # noqa: E402
import scannetpp_crossed_prep as xp  # noqa: E402


def test_crossed_excluded_reads_the_config_key():
    assert xp.crossed_excluded({"train": ["a"], "crossed_exclude": ["b", "c"]}) == {"b", "c"}
    assert xp.crossed_excluded({"train": ["a"]}) == set()


def test_shipped_config_excludes_the_bad_scene():
    cfg = json.loads((ROOT / "configs" / "scannetpp_eval_scenes.json").read_text(encoding="utf-8"))
    assert "0452249a1e" in xp.crossed_excluded(cfg)
    assert "0452249a1e" in cfg["train"]  # still a replay scene; only the crossed cell drops it


def _fake_crossed_cache(root: Path, sid: str) -> None:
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


def test_dataset_drops_excluded_scenes_even_when_cached(tmp_path):
    spp = tmp_path / "scannetpp"
    for sid in ("good", "bad"):
        _fake_crossed_cache(spp, sid)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"train": ["good", "bad"], "crossed_exclude": ["bad"]}))

    explicit = xd.ScanNetPPCrossed(spp, scenes=["good", "bad"], config_path=cfg)
    assert {it["scene"] for it in explicit.items} == {"good"}
    default = xd.ScanNetPPCrossed(spp, config_path=cfg)
    assert {it["scene"] for it in default.items} == {"good"}
