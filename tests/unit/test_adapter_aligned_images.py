"""AlignedImages adapter against a tiny synthetic layout.

Asserts the literal `test` folder and drift folders are excluded, the reference
is the sharpest (highest-edge) frame, and pairs are geometry-free real_real
positive controls.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from gconbench.data.adapters.aligned_images import DRIFT_FOLDERS, AlignedImagesAdapter


def _flat(path, val=128):
    Image.new("RGB", (16, 16), (val, val, val)).save(path, "JPEG")


def _sharp(path):
    # A high-contrast checkerboard: maximal edge energy -> chosen as reference.
    a = np.indices((16, 16)).sum(0) % 2 * 255
    Image.fromarray(np.stack([a] * 3, -1).astype(np.uint8), "RGB").save(path, "JPEG")


@pytest.fixture
def aligned_root(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    root = tmp_path / "aligned_images"
    scene = root / "00000001"
    scene.mkdir(parents=True)
    _flat(scene / "1.jpg")
    _sharp(scene / "2.jpg")  # sharpest -> reference
    _flat(scene / "3.jpg")
    _flat(scene / "4.jpg")
    # excluded folders
    (root / "test").mkdir()
    _flat(root / "test" / "1.jpg")
    # Reserve 00017632 for the separate timestamp regression below.
    drift = "00017613"
    assert drift in DRIFT_FOLDERS
    (root / drift).mkdir()
    _flat(root / drift / "1.jpg")
    _flat(root / drift / "2.jpg")
    return root


def test_aligned_emits_positive_controls_and_skips_excluded(aligned_root):
    pairs = list(AlignedImagesAdapter(aligned_root, variants_per_scene=2).pairs())
    assert len(pairs) == 2
    scenes = {p.provenance["scene"] for p in pairs}
    assert scenes == {"00000001"}  # test/ and the drift folder are excluded
    for p in pairs:
        assert p.source_id == "aligned_images"
        assert p.pair_kind == "real_real"
        assert p.license == "Unknown/restricted (verify)"
        assert p.geometry.camera is None and p.geometry.depth_gt is None
        assert p.provenance["role"] == "positive_control"
        assert p.input.path.endswith("2.jpg")  # the sharp checkerboard frame
        assert p.output.path != p.input.path


def test_aligned_skips_folder_with_one_frame(aligned_root):
    lonely = aligned_root / "00000002"
    lonely.mkdir()
    _flat(lonely / "1.jpg")
    scenes = {p.provenance["scene"] for p in AlignedImagesAdapter(aligned_root).pairs()}
    assert "00000002" not in scenes


def test_aligned_skips_timestamp_folder_with_measured_drift(aligned_root):
    """00017632 is a timestamp-named folder whose camera moved 19.9 px between two of its
    frames (GT audit 2026-10-11, three estimators and a visual check). The original drift
    QC only saw integer-named folders, so it was ingested as geometry-preserved. It must
    be excluded like the five integer-named drift folders."""
    assert "00017632" in DRIFT_FOLDERS
    moved = aligned_root / "00017632"
    moved.mkdir()
    _flat(moved / "20120216_205711.jpg")
    _sharp(moved / "20120301_120000.jpg")
    _flat(moved / "20120319_215710.jpg")
    scenes = {p.provenance["scene"] for p in AlignedImagesAdapter(aligned_root).pairs()}
    assert "00017632" not in scenes
    assert "00000001" in scenes  # the clean folder is still emitted


def test_aligned_accepts_amos_timestamp_filenames(aligned_root):
    """Folders named with AMOS-style YYYYMMDD_HHMMSS frames must be ingested too.

    The dataset mixes two on-disk schemes: a bare integer index (``101.jpg``) and
    a capture timestamp (``20120624_091006.jpg``). The timestamp scheme is the
    majority on disk; a frame parser that only accepts pure-digit stems silently
    drops those whole folders (~75% of the dataset). Both must pair, ordered
    chronologically.
    """
    ts = aligned_root / "00000003"
    ts.mkdir()
    _flat(ts / "20120624_091006.jpg")
    _sharp(ts / "20120624_131006.jpg")  # sharpest -> reference
    _flat(ts / "20120625_000946.jpg")
    _flat(ts / "20120626_204015.jpg")

    pairs = [
        p
        for p in AlignedImagesAdapter(aligned_root, variants_per_scene=3).pairs()
        if p.provenance["scene"] == "00000003"
    ]
    assert len(pairs) == 3  # ref vs 3 sampled variants
    for p in pairs:
        assert p.pair_kind == "real_real"
        assert p.input.path.endswith("20120624_131006.jpg")  # sharp frame is the ref
        assert p.output.path != p.input.path
    # variants are drawn from the other timestamps, never the ref itself
    var_stems = {p.provenance["var_frame"] for p in pairs}
    assert "20120624_131006" not in var_stems
