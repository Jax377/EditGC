"""scripts/gt_audit/hypersim_scene_audit.py: the covisible-warp ZNCC check, the completeness
check and C7 (semantic -1 pixels against the training label's cross-frame depth gate), on tiny
synthetic fixtures (no data on disk)."""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "gt_audit"))
sys.path.insert(0, str(REPO / "scripts" / "training"))
sys.path.insert(0, str(REPO / "scripts"))

pytest.importorskip("romatch", reason="the label audit uses RoMa's depth projection")
if torch.cuda.is_available():
    pytest.skip("run the CPU audit with CUDA_VISIBLE_DEVICES=-1", allow_module_level=True)

import hypersim_scene_audit as a  # noqa: E402


def _item(h=48, w=64, shift_px=0.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    im = torch.rand(3, h, w, generator=g)
    k = torch.tensor([[60.0, 0, w / 2], [0, 60.0, h / 2], [0, 0, 1]])
    t = torch.eye(4)
    # a pure x translation of tx metres at depth 2 shifts the image by 60 * tx / 2 pixels
    t[0, 3] = shift_px * 2.0 / 60.0
    return {
        "im_A": (im - a.MEAN) / a.STD,
        "im_B": (im - a.MEAN) / a.STD,
        "im_A_depth": torch.full((h, w), 2.0),
        "im_B_depth": torch.full((h, w), 2.0),
        "K1": k,
        "T_1to2": t,
    }


def test_identity_pair_has_zncc_one_and_full_validity():
    z, share = a.warp_zncc(_item())
    assert z > 0.999
    assert share > 0.99


def test_a_wrong_geometry_label_drops_the_zncc():
    good, _ = a.warp_zncc(_item())
    bad, _ = a.warp_zncc(_item(shift_px=5.0))  # label says 5 px, images are identical
    assert bad < good - 0.5


def test_depth_inconsistency_removes_pixels_from_the_valid_share():
    it = _item()
    it["im_B_depth"] = torch.full_like(it["im_B_depth"], 3.0)  # B sees 50 % farther surfaces
    _, share = a.warp_zncc(it)
    assert share == 0.0


def test_check_complete_reports_missing_sentinel_and_modalities(tmp_path):
    assert a.check_complete(tmp_path, None) == ["no .downloaded sentinel"]
    (tmp_path / ".downloaded").write_text("ok\n")
    assert a.check_complete(tmp_path, None) == ["no camera geometry directories"]
    geom = tmp_path / "images" / "scene_cam_00_geometry_hdf5"
    geom.mkdir(parents=True)
    (geom / "frame.0000.depth_meters.hdf5").write_bytes(b"")
    problems = a.check_complete(tmp_path, {"cam_00": 2})
    assert any("semantic has 0 files" in p for p in problems)
    assert any("differ from Apple's" in p for p in problems)


# C7 tests individual pairs. The scene-level mean can hide bad depth labels
# on unlabelled pixels. The training loader excludes failing pairs.
RECIPE = {
    # a non-integer resize of the 16 x 24 renders: the semantic map must follow the depth
    "ht": 20,
    "wt": 30,
    "depth_resize": "nearest-exact",
    "mask_resize": "nearest-exact",
    "epsilon_rescale": "on",
    "loss_depth_read": "nearest",
}


def _h5w(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset", data=arr)


def _scene(
    root: Path, name: str, m1: np.ndarray, m1_step: float, m1_depths: list[float] | None = None
) -> Path:
    """Static camera (every pose the identity), labelled pixels at 2 m ray depth in every frame.
    The semantic -1 pixels (mask m1) sit at m1_depths[frame] metres, by default 2 + m1_step *
    frame for 4 frames: m1_step 0 is consistent geometry, m1_step 1 makes their depth disagree
    across frames (the ai_039_010 signature). One -1 pixel has NaN depth (no geometry), which C7
    must leave out of both rates."""
    if m1_depths is None:
        m1_depths = [2.0 + m1_step * i for i in range(4)]
    n_frames = len(m1_depths)
    h, w = m1.shape
    scene = root / name
    final = scene / "images" / "scene_cam_00_final_hdf5"
    geom = scene / "images" / "scene_cam_00_geometry_hdf5"
    detail = scene / "_detail"
    (detail / "cam_00").mkdir(parents=True)
    final.mkdir(parents=True)
    (detail / "metadata_scene.csv").write_text(
        "parameter_name,parameter_value\nmeters_per_asset_unit,1.0\n"
    )
    (scene / ".downloaded").write_text("ok\n")
    sem = np.where(m1, -1, 3).astype(np.int16)
    nan_px = np.argwhere(m1)[0]
    for i in range(n_frames):
        rgb = np.full((h, w, 3), 0.4 + 0.1 * i, dtype=np.float32)
        _h5w(final / f"frame.{i:04d}.color.hdf5", rgb)
        depth = np.where(m1, m1_depths[i], 2.0).astype(np.float32)
        depth[nan_px[0], nan_px[1]] = np.nan
        _h5w(geom / f"frame.{i:04d}.depth_meters.hdf5", depth)
        _h5w(geom / f"frame.{i:04d}.semantic.hdf5", sem)
    _h5w(detail / "cam_00" / "camera_keyframe_orientations.hdf5", np.stack([np.eye(3)] * n_frames))
    _h5w(detail / "cam_00" / "camera_keyframe_positions.hdf5", np.zeros((n_frames, 3)))
    return root


def _block(h: int = 16, w: int = 24, rows=(4, 12), cols=(6, 18)) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[rows[0] : rows[1], cols[0] : cols[1]] = True
    return m


def _c7(root: Path, name: str, tmp_path: Path) -> dict:
    excl = tmp_path / "no_exclusions.json"
    excl.write_text('{"hypersim": []}\n', encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # synthetic scene: no camera-table entry, default lens
        return a.c7_scene(name, root, n_pairs=a.C7_PAIRS, recipe=RECIPE, exclusions=excl)


def test_c7_flags_every_pair_of_a_scene_whose_m1_depth_is_inconsistent_across_frames(tmp_path):
    m1 = _block()  # 96 of 384 pixels = 25 % semantic -1
    root = _scene(tmp_path / "hs", "ai_900_001", m1, m1_step=1.0)
    d = _c7(root, "ai_900_001", tmp_path)
    assert d["pairs"] == d["n_index_pairs"] == 5  # 4 frames, strides 1 and 2: every pair tested
    assert (d["failing_pairs"], d["passing_pairs"], d["undecided_pairs"]) == (5, 0, 0)
    assert d["m1_share_in_b"] > 0.05
    assert d["m1_pass_rate"] == 0.0  # every -1 pixel disagrees with B by >= 1/5 of its depth
    assert d["labelled_pass_rate"] == 1.0  # static camera: every labelled pixel is its own match
    assert d["gate_rel_depth_threshold"] == 0.05
    assert [p["verdict"] for p in d["per_pair"]] == ["fail"] * 5


def test_c7_passes_every_pair_of_the_same_scene_with_consistent_m1_depth(tmp_path):
    root = _scene(tmp_path / "hs", "ai_900_001", _block(), m1_step=0.0)
    d = _c7(root, "ai_900_001", tmp_path)
    assert (d["failing_pairs"], d["passing_pairs"], d["undecided_pairs"]) == (0, 5, 0)
    assert d["m1_pass_rate"] == 1.0 and d["labelled_pass_rate"] == 1.0


def test_c7_passes_pairs_with_at_most_5_percent_m1_pixels_in_b_regardless(tmp_path):
    m1 = _block(rows=(6, 8), cols=(8, 14))  # 12 of 384 pixels = 3.1 %, depth inconsistent
    root = _scene(tmp_path / "hs", "ai_900_001", m1, m1_step=1.0)
    d = _c7(root, "ai_900_001", tmp_path)
    assert d["m1_share_in_b"] <= 0.05
    assert d["m1_pass_rate"] == 0.0 and d["labelled_pass_rate"] == 1.0
    assert (d["failing_pairs"], d["passing_pairs"]) == (0, 5)


def test_c7_flags_exactly_the_pairs_of_a_frame_local_defect(tmp_path):
    # 6 frames, strides 1 and 2: 9 pairs; only frame 0's -1 depth is off, so exactly the two
    # pairs with frame 0 as A fail, while the pooled -1 rate (7/9) is far above half the
    # labelled rate: the ai_039_010 situation that the scene-pooled rule missed
    m1 = _block()
    root = _scene(tmp_path / "hs", "ai_900_001", m1, 0.0, m1_depths=[3.0] + [2.0] * 5)
    d = _c7(root, "ai_900_001", tmp_path)
    assert d["pairs"] == 9 and (d["failing_pairs"], d["passing_pairs"]) == (2, 7)
    assert d["m1_pass_rate"] == pytest.approx(7 / 9) and d["labelled_pass_rate"] == 1.0
    fails = {(p["cam"], p["a"], p["b"]) for p in d["per_pair"] if p["verdict"] == "fail"}
    assert fails == {("cam_00", 0, 1), ("cam_00", 0, 2)}


def test_c7_nan_depth_m1_pixels_count_in_the_share_but_not_in_the_rates(tmp_path):
    root = _scene(tmp_path / "hs", "ai_900_001", _block(), m1_step=0.0)
    d = _c7(root, "ai_900_001", tmp_path)
    # every pixel of the 20 x 30 grid is in the all-pixel share; the NaN pixel (and its resize
    # copies) and the last row and column (outside romatch's covisible test) are not in B
    assert d["m1_pixels"] > d["m1_in_b"] > 0
    assert d["m1_share"] == pytest.approx(d["m1_pixels"] / d["pixels"])
    assert d["m1_share_in_b"] == pytest.approx(d["m1_in_b"] / (d["m1_in_b"] + d["labelled_in_b"]))


def _counts(**kw) -> dict:
    base = dict(pixels=1000, m1_pixels=0, m1_in_b=0, m1_pass=0, labelled_in_b=0, labelled_pass=0)
    return {**base, **kw}


def test_c7_pair_rule_edges():
    lab = dict(labelled_in_b=100, labelled_pass=80)
    # below half the labelled rate fails, exactly half passes
    v, _ = a.c7_pair_verdict(_counts(m1_pixels=100, m1_in_b=100, m1_pass=39, **lab))
    assert v == "fail"
    v, _ = a.c7_pair_verdict(_counts(m1_pixels=100, m1_in_b=100, m1_pass=40, **lab))
    assert v == "pass"
    # the share counts pixels that land in B: exactly 5 % of them is not "more than 5 %",
    # however many -1 pixels frame A has elsewhere
    v, d = a.c7_pair_verdict(
        _counts(m1_pixels=900, m1_in_b=5, m1_pass=0, labelled_in_b=95, labelled_pass=95)
    )
    assert v == "pass" and d["m1_share_in_b"] == 0.05
    v, _ = a.c7_pair_verdict(
        _counts(m1_pixels=900, m1_in_b=6, m1_pass=0, labelled_in_b=95, labelled_pass=95)
    )
    assert v == "fail"
    # no -1 pixel in B: a decided pass
    v, d = a.c7_pair_verdict(_counts(m1_pixels=300, **lab))
    assert v == "pass" and d["m1_pass_rate"] is None
    # nothing lands in B, or no labelled pixel in B (no reference rate): undecided
    v, _ = a.c7_pair_verdict(_counts(m1_pixels=300))
    assert v == "undecided"
    v, d = a.c7_pair_verdict(_counts(m1_pixels=1000, m1_in_b=800, m1_pass=10))
    assert v == "undecided" and d["labelled_pass_rate"] is None


def test_c7_tally_has_no_scene_verdict_only_counts():
    t = a.c7_tally(["fail"] + ["pass"] * 9 + ["undecided"] * 5)
    assert t == {
        "pairs": 15,
        "failing_pairs": 1,
        "passing_pairs": 9,
        "undecided_pairs": 5,
        "failing_share_of_decided": 0.1,
    }
    assert a.c7_tally(["undecided"] * 3)["failing_share_of_decided"] is None
    with pytest.raises(ValueError):
        a.c7_tally(["pass", "maybe"])


def test_c7_tests_every_pair_by_default_and_keys_an_optional_sample():
    assert a.C7_PAIRS is None  # 18:07: every index pair of every training scene
    assert a.c7_picks("ai_002_003", 197, None) == list(range(197))
    p = a.c7_picks("ai_002_003", 197, 48)
    assert p == a.c7_picks("ai_002_003", 197, 48)
    assert len(p) == 48 and p == sorted(set(p)) and p[0] >= 0 and p[-1] < 197
    assert p != a.c7_picks("ai_002_004", 197, 48)
    assert a.c7_picks("ai_002_003", 5, 48) == [0, 1, 2, 3, 4]


def _result(scene: str, pairs: list[tuple]) -> dict:
    """An audit result whose C7 tested (cam, a, b, verdict, counts) pairs."""
    per_pair = [{"cam": c, "a": fa, "b": fb, "verdict": v, **cnt} for c, fa, fb, v, cnt in pairs]
    detail = {**a.c7_tally([p["verdict"] for p in per_pair]), "per_pair": per_pair}
    return {"scene": scene, "checks": {"C7_m1_pairs": {"ok": True, "detail": detail}}}


def test_pair_exclusions_doc_lists_failing_pairs_with_identity_direction_and_rates():
    bad = _counts(m1_pixels=500, m1_in_b=100, m1_pass=10, labelled_in_b=300, labelled_pass=240)
    ok = _counts(m1_pixels=10, m1_in_b=1, m1_pass=1, labelled_in_b=300, labelled_pass=240)
    results = [
        _result("ai_002_010", [("cam_01", 24, 25, "fail", bad), ("cam_00", 3, 4, "pass", ok)]),
        _result("ai_001_002", [("cam_00", 7, 9, "fail", bad), ("cam_00", 1, 2, "undecided", ok)]),
        {"scene": "ai_000_001", "checks": {"C1_complete": {"ok": False, "detail": ["x"]}}},
    ]
    doc = a.pair_exclusions_doc(results, "runs/gt_audit/hypersim_c7/x/audit.json", "2026-10-17")
    assert doc["date"] == "2026-10-17" and doc["source"].startswith("runs/")
    assert doc["scenes_tested"] == 2 and doc["index_pairs_tested"] == 4
    assert doc["_doc"].strip() and "5%" in doc["rule"] and "0.5" in doc["rule"]
    assert doc["pairs"] == [  # sorted by scene, camera, frame_a, frame_b
        {
            "scene": "ai_001_002",
            "camera": "cam_00",
            "frame_a": 7,
            "frame_b": 9,
            "m1_share_in_b": 0.25,
            "m1_pass_rate": 0.1,
            "labelled_pass_rate": 0.8,
        },
        {
            "scene": "ai_002_010",
            "camera": "cam_01",
            "frame_a": 24,
            "frame_b": 25,
            "m1_share_in_b": 0.25,
            "m1_pass_rate": 0.1,
            "labelled_pass_rate": 0.8,
        },
    ]
    assert a.c7_totals(results)["failing_pairs"] == 2 and a.c7_totals(results)["pairs"] == 4


def test_merge_audits_refuses_a_scene_audited_twice_and_keeps_training_scenes_only():
    r1 = [_result("ai_001_002", []), _result("ai_003_001", [])]
    r2 = [_result("ai_007_010", [])]
    merged = a.merge_audits([r1, r2])
    assert [r["scene"] for r in merged] == ["ai_001_002", "ai_003_001", "ai_007_010"]
    with pytest.raises(ValueError, match="ai_007_010"):
        a.merge_audits([r2, r2])
    tag = {"ai_001_002": (1, "train"), "ai_003_001": (2, "train"), "ai_007_010": (3, "val")}
    kept = a.keep_training(merged, tag, excluded={"ai_003_001"})
    assert [r["scene"] for r in kept] == ["ai_001_002"]


def test_runs_relative_strips_the_absolute_prefix(tmp_path):
    p = tmp_path / "runs/gt_audit/hypersim_c7/train/audit.json"
    assert a._runs_relative(p) == "runs/gt_audit/hypersim_c7/train/audit.json"


# C6a checks diffuse reflectance at the same projected positions.
# C6 on final images is appearance-confounded (reflections, lighting); a C6 failure is
# decided by the luminance ZNCC of the diffuse-reflectance images at the same GT warp,
# same pairs and covisibility: the scene passes iff that median is at least 0.95.


def _albedo_scene(root: Path, name: str = "ai_901_001", n_frames: int = 3) -> Path:
    """Static camera, 2 m depth everywhere; the final images are independent noise per frame
    (pure view-dependent appearance), the diffuse reflectance one smooth texture in every frame
    (the geometry the labels must match)."""
    h, w = 16, 24
    scene = root / name
    final = scene / "images" / "scene_cam_00_final_hdf5"
    geom = scene / "images" / "scene_cam_00_geometry_hdf5"
    detail = scene / "_detail"
    (detail / "cam_00").mkdir(parents=True)
    (detail / "metadata_scene.csv").write_text(
        "parameter_name,parameter_value\nmeters_per_asset_unit,1.0\n"
    )
    (scene / ".downloaded").write_text("ok\n")
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    tex = 0.3 + 0.2 * np.sin(uu / 3.0) * np.cos(vv / 2.5)
    refl = np.stack([tex, 0.8 * tex, 0.6 * tex], -1).astype(np.float32)
    rng = np.random.default_rng(0)
    for i in range(n_frames):
        _h5w(
            final / f"frame.{i:04d}.color.hdf5", rng.uniform(0.1, 1.0, (h, w, 3)).astype(np.float32)
        )
        _h5w(final / f"frame.{i:04d}.diffuse_reflectance.hdf5", refl)
        _h5w(geom / f"frame.{i:04d}.depth_meters.hdf5", np.full((h, w), 2.0, np.float32))
    _h5w(detail / "cam_00" / "camera_keyframe_orientations.hdf5", np.stack([np.eye(3)] * n_frames))
    _h5w(detail / "cam_00" / "camera_keyframe_positions.hdf5", np.zeros((n_frames, 3)))
    return root


def test_albedo_item_swaps_only_the_images_for_the_diffuse_reflectance(tmp_path):
    root = _albedo_scene(tmp_path / "hs")
    excl = tmp_path / "no_exclusions.json"
    excl.write_text('{"hypersim": []}\n', encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = a.hp.HypersimPairs(
            root, ["ai_901_001"], ht=16, wt=24, cells={"native": 1.0}, paste_p=0.0, exclusions=excl
        )
        item = ds[0]
        alb = a.albedo_item(ds, 0)
    for k in ("im_A_depth", "im_B_depth", "K1", "K2", "T_1to2"):
        assert torch.equal(alb[k], item[k]), k
    assert not torch.equal(alb["im_A"], item["im_A"])
    z_final, v_final = a.warp_zncc(item)
    z_alb, v_alb = a.warp_zncc(alb)
    assert v_alb == v_final > 0.9  # same covisible, depth-consistent pixels
    assert z_final < 0.5 < 0.99 < z_alb  # appearance noise vs the geometry under it


def test_c6_verdict_lets_the_albedo_zncc_decide_a_final_image_failure():
    # final image passes: albedo not consulted
    assert a.c6_verdict(0.9, 0.5, float("nan")) == (True, "final_image")
    # final image fails (ZNCC or covisible share): albedo >= 0.95 passes, below fails
    assert a.c6_verdict(0.42, 0.68, 0.996) == (True, "albedo")
    assert a.c6_verdict(0.9, 0.1, 0.95) == (True, "albedo")
    assert a.c6_verdict(0.42, 0.68, 0.949) == (False, "albedo")
    assert a.c6_verdict(0.42, 0.68, float("nan")) == (False, "albedo")
    assert a.ALBEDO_ZNCC_MIN == 0.95


def test_tranche_scenes_tag_train_val_by_the_trainer_rule(tmp_path):
    cfg = tmp_path / "configs"
    cfg.mkdir()
    names = [f"ai_00{i}_001" for i in range(1, 7)]
    (cfg / "hypersim_train_tranche1.json").write_text(json.dumps({"scenes": names}))
    root = tmp_path / "hypersim"
    for s in names[:5]:  # the last scene is not downloaded: the val cut moves with it
        (root / s).mkdir(parents=True)
        (root / s / ".downloaded").write_text("ok\n")
    tagged = a.tranche_scenes([1], cfg, root)
    assert tagged == [
        (names[0], 1, "train"),
        (names[1], 1, "train"),
        (names[2], 1, "val"),
        (names[3], 1, "val"),
        (names[4], 1, "val"),
        (names[5], 1, "absent"),
    ]


def test_c7_recipe_is_the_round1_training_recipe():
    r = a.load_c7_recipe()
    assert (r["ht"], r["wt"]) == (640, 640)
    assert r["depth_resize"] == "nearest-exact"
    assert r["loss_depth_read"] == "nearest"
    assert r["epsilon_rescale"] == "on"
