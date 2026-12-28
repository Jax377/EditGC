"""Check the camera matrices and scene splits with synthetic CSVs and optional Hypersim metadata."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import build_hypersim_cameras as b  # noqa: E402

META = Path(os.environ.get("GCONBENCH_HYPERSIM_META", REPO / "data" / "hypersim" / "metadata"))
REAL_CAM = META / "metadata_camera_parameters.csv"
REAL_SPLIT = META / "metadata_images_split_scene_v1.csv"
needs_real = pytest.mark.skipif(
    not (REAL_CAM.is_file() and REAL_SPLIT.is_file()), reason="Apple metadata csv not on disk"
)

M_COLS = [f"M_cam_from_uv_{i}{j}" for i in range(3) for j in range(3)]


def _write_cam_csv(path: Path, rows: dict[str, list[float]], size=(1024, 768)) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["scene_name", "settings_output_img_height", "settings_output_img_width", *M_COLS]
        )
        for scene, vals in rows.items():
            w.writerow([scene, float(size[1]), float(size[0]), *vals])


def _write_split_csv(path: Path, rows: list[tuple[str, str, int, str, str]]) -> None:
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "scene_name",
                "camera_name",
                "frame_id",
                "included_in_public_release",
                "exclude_reason",
                "split_partition_name",
            ]
        )
        for scene, cam, fid, public, part in rows:
            w.writerow([scene, cam, fid, public, "", part])


def test_matrix_parse_is_exact_float_of_csv_text(tmp_path):
    p = tmp_path / "cam.csv"
    text = ["0.5921100334279958", "0.0", "-0.03552660121159832", "0.0", "0.44294547502683684"]
    vals = [*text, "0.35435649970875766", "-0.0", "0.03175838828849088", "-1.0255646263489975"]
    _write_cam_csv(p, {"ai_021_002": vals})
    m = b.read_camera_matrices(p)["ai_021_002"]
    assert m == [
        [float(v) for v in vals[0:3]],
        [float(v) for v in vals[3:6]],
        [float(v) for v in vals[6:9]],
    ]
    assert m[0][2] == -0.03552660121159832  # not one ulp off (pandas' fast parser would be)


def test_wrong_image_size_is_an_error(tmp_path):
    p = tmp_path / "cam.csv"
    _write_cam_csv(p, {"ai_002_001": ["1"] * 9}, size=(640, 480))
    with pytest.raises(ValueError, match="image size"):
        b.read_camera_matrices(p)


def test_duplicate_scene_row_is_an_error(tmp_path):
    p = tmp_path / "cam.csv"
    _write_cam_csv(p, {"ai_002_001": ["1"] * 9})
    p.write_text(p.read_text() + p.read_text().splitlines()[1] + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        b.read_camera_matrices(p)


def test_parity_flags_exactly_the_differing_scenes():
    a = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
    c = [[1.0, 0.0, 1e-16], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]
    assert b.parity({"s1": a, "s2": a}, {"s1": a, "s2": c, "s3": a}) == ["s2"]
    assert b.parity({"s1": a}, {}) == ["s1"]  # a missing scene is a mismatch too


def test_merge_never_changes_an_existing_entry():
    a = [[1.0]]
    c = [[2.0]]
    assert b.merge_cameras({"s1": a}, {"s2": c}) == {"s1": a, "s2": c}
    assert b.merge_cameras({"s1": a}, {"s1": a}) == {"s1": a}
    with pytest.raises(ValueError, match="existing"):
        b.merge_cameras({"s1": a}, {"s1": c})


def test_split_reader_counts_only_public_train_frames(tmp_path):
    p = tmp_path / "split.csv"
    rows = [("ai_002_002", "cam_00", i, "True", "train") for i in range(3)]
    rows += [
        ("ai_002_002", "cam_00", 3, "False", "train"),
        ("ai_002_002", "cam_01", 0, "True", "val"),
    ]
    rows += [("ai_002_002", "cam_01", 1, "True", "train")]
    _write_split_csv(p, rows)
    assert b.read_train_frames(p) == {"ai_002_002": {"cam_00": 3, "cam_01": 1}}


def test_select_scenes_applies_every_clause_of_the_rule():
    frames = {
        "ai_002_001": {"cam_00": 90},  # kept (exactly 90)
        "ai_002_002": {"cam_00": 89},  # too few frames
        "ai_002_003": {"cam_00": 50, "cam_01": 50},  # frames add up over cameras
        "ai_001_001": {"cam_00": 200},  # eval volume
        "ai_046_002": {"cam_00": 200},  # eval volume
        "ai_039_010": {"cam_00": 200},  # excluded
        "ai_003_001": {"cam_00": 200},  # earlier tranche
    }
    out = b.select_scenes(frames, exclude={"ai_039_010", "ai_003_001"})
    assert out == ["ai_002_001", "ai_002_003"]


def test_tranche3_json_is_sorted_and_the_cameras_file_is_unchanged_by_a_dump_roundtrip():
    doc = json.loads(b.tranche3_json(["ai_002_003", "ai_002_001"]))
    assert doc["scenes"] == ["ai_002_003", "ai_002_001"]  # order is the caller's (sorted upstream)
    text = (REPO / "configs" / "hypersim_cameras.json").read_text(encoding="utf-8")
    assert b.dump_cameras(json.loads(text)) == text  # append-only edits keep old bytes


@pytest.mark.integration
@needs_real
def test_builder_reproduces_all_shipped_camera_entries():
    shipped = json.loads((REPO / "configs" / "hypersim_cameras.json").read_text(encoding="utf-8"))[
        "scenes"
    ]
    built = b.read_camera_matrices(REAL_CAM)
    assert len(shipped) >= 105
    assert b.parity(shipped, built) == []


@pytest.mark.integration
@needs_real
def test_tranche_rule_admits_every_scene_of_tranches_1_and_2():
    frames = b.read_train_frames(REAL_SPLIT)
    for name in b.TRANCHES:
        scenes = json.loads((REPO / "configs" / name).read_text(encoding="utf-8"))["scenes"]
        rule = set(b.select_scenes(frames, exclude=set()))
        assert set(scenes) <= rule, (name, sorted(set(scenes) - rule))


@pytest.mark.integration
@needs_real
def test_committed_tranche3_matches_the_rule_and_is_disjoint():
    p = REPO / "configs" / "hypersim_train_tranche3.json"
    if not p.is_file():
        pytest.skip("tranche 3 not written yet")
    t3 = json.loads(p.read_text(encoding="utf-8"))["scenes"]
    # an audit exclusion appended after the list was written stays listed (the loader drops it)
    want = b.select_scenes(b.read_train_frames(REAL_SPLIT), exclude=b.load_tranche_scenes())
    assert set(want) - b.load_exclusion_scenes() <= set(t3) <= set(want)
    assert not set(t3) & b.load_tranche_scenes()
    shipped = json.loads((REPO / "configs" / "hypersim_cameras.json").read_text(encoding="utf-8"))[
        "scenes"
    ]
    assert set(t3) <= set(shipped)
