"""MultiLum adapter against a tiny synthetic scene.

Asserts within-scene relit pairs are emitted as geometry-free real_real
positive controls with data-root-relative paths and the DATA_LICENSES label.
"""

from __future__ import annotations

import json

import pytest
from PIL import Image

from gconbench.data.adapters.multilum import MultiLumAdapter


@pytest.fixture
def multilum_root(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    scene = tmp_path / "multilum" / "train" / "everett_test1"
    scene.mkdir(parents=True)
    (scene / "probes").mkdir()
    for i in range(6):
        Image.new("RGB", (4, 4), (i * 10, 0, 0)).save(scene / f"dir_{i}_mip2.jpg", "JPEG")
    Image.new("RGB", (4, 4)).save(scene / "materials_mip2.png")  # not a pairable frame
    (scene / "meta.json").write_text(json.dumps({"room": "x"}), encoding="utf-8")
    return tmp_path / "multilum"


def test_multilum_emits_relight_positive_controls(multilum_root):
    pairs = list(MultiLumAdapter(multilum_root, lighting_pairs_per_scene=2).pairs())
    assert len(pairs) == 2
    for p in pairs:
        assert p.source_id == "multilum"
        assert p.pair_kind == "real_real"
        assert p.license == "CC-BY"
        assert p.geometry.depth_gt is None and p.geometry.camera is None  # no GT
        assert p.provenance["role"] == "positive_control"
        assert p.provenance["ref_dir"] == "0"  # dir_0 reference
        assert p.input.path.endswith("dir_0_mip2.jpg")
        assert p.output.path.endswith("_mip2.jpg") and p.output.path != p.input.path
        assert "\\" not in p.input.path
    # the two outputs are distinct lighting directions
    assert len({p.output.path for p in pairs}) == 2
