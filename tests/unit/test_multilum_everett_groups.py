"""configs/multilum_everett_groups.json maps each of the 30 everett test scenes to a tripod
position, a view and a room. An evaluation that resamples everett by cluster reads it, so
its shape is checked here, together with the rule of
scripts/build_multilum_everett_groups.py on a synthetic fixture (no dataset needed)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import build_multilum_everett_groups as g  # noqa: E402

GROUPS_JSON = REPO / "configs" / "multilum_everett_groups.json"
ROOMS = {"dining", "kitchen", "living", "lobby"}


def test_rule_thresholds():
    assert (g.MIN_MATCHES, g.MAX_DISP_PX, g.VIEW_MAX_DISP_PX, g.WIDTH_PX) == (20, 6.0, 60.0, 750)
    assert g.is_link(20, 6.0)
    assert g.is_link(348, 0.5)
    assert not g.is_link(19, 0.1)  # too few matches
    assert not g.is_link(200, 6.1)  # the camera moved
    assert not g.is_link(0, float("nan"))
    assert not g.is_link(0, None)
    assert g.is_link(46, 18.4, g.VIEW_MAX_DISP_PX)
    assert not g.is_link(69, 470.7, g.VIEW_MAX_DISP_PX)  # a prop that stands elsewhere


def test_components_close_pairs_into_groups():
    scenes = ["s5", "s1", "s2", "s3", "s4"]
    # a chain s1-s2, s2-s3 is one group although s1-s3 is no link; s4 and s5 stay alone
    tripod = g.components(scenes, [("s2", "s1"), ("s3", "s2")])
    assert tripod == {"s1": "s1", "s2": "s1", "s3": "s1", "s4": "s4", "s5": "s5"}
    assert g.components(scenes, []) == {s: s for s in scenes}
    with pytest.raises(KeyError):
        g.components(scenes, [("s1", "unknown")])


def _texture(seed: int) -> np.ndarray:
    """A 500 x 750 grey image with enough corners for SIFT."""
    rng = np.random.default_rng(seed)
    img = np.full((500, 750), 128, np.uint8)
    for _ in range(400):
        x, y = int(rng.integers(0, 720)), int(rng.integers(0, 470))
        w, h = int(rng.integers(8, 40)), int(rng.integers(8, 40))
        img[y : y + h, x : x + w] = int(rng.integers(0, 256))
    return img


def test_pair_evidence_on_synthetic_images():
    a = _texture(0)
    same = np.clip(a.astype(np.int16) + 12, 0, 255).astype(np.uint8)  # relit, camera fixed
    moved = np.roll(a, 40, axis=1)  # camera moved by 40 px
    other = _texture(1)
    fa = g.features(a)
    n, d = g.pair_evidence(fa, g.features(same))
    assert g.is_link(n, d) and d < 1.0
    n, d = g.pair_evidence(fa, g.features(moved))
    assert n >= g.MIN_MATCHES and d == pytest.approx(40, abs=1.0)
    assert not g.is_link(n, d) and g.is_link(n, d, g.VIEW_MAX_DISP_PX)
    n, d = g.pair_evidence(fa, g.features(other))
    assert not g.is_link(n, d, g.VIEW_MAX_DISP_PX)


def test_matches_on_a_ball_alone_are_no_scene_evidence():
    # two different scenes that share only a "ball": the same texture patch at the same place
    a, b = _texture(2), _texture(3)
    ball = _texture(4)[100:220, 100:220]
    a[330:450, 500:620] = ball
    b[330:450, 500:620] = ball
    box = [(500.0, 330.0, 620.0, 450.0)]
    fa, fb = g.features(a), g.features(b)
    n, d = g.pair_evidence(fa, fb)
    assert n >= 10 and d < 1.0  # the pair looks like an unmoved camera
    pts, _ = g.outside_balls(fa, box)
    in_x = (pts[:, 0] >= 500 - g.BALL_PAD_PX) & (pts[:, 0] <= 620 + g.BALL_PAD_PX)
    assert not (in_x & (pts[:, 1] >= 330 - g.BALL_PAD_PX)).any()  # ball and stick are gone
    ns, ds = g.pair_evidence(g.outside_balls(fa, box), g.outside_balls(fb, box))
    assert not g.is_link(ns, ds, g.VIEW_MAX_DISP_PX)  # and with them the evidence


def test_ball_boxes_scale_to_the_small_image():
    meta = {
        "chrome": {"bounding_box": {"x": 4800, "y": 2400, "w": 800, "h": 800}},
        "gray": {"bounding_box": {"x": 0, "y": 3200, "w": 1200, "h": 800}},
    }
    boxes = g.ball_boxes(meta)
    assert boxes == [(600.0, 300.0, 700.0, 400.0), (0.0, 400.0, 150.0, 500.0)]
    assert g.probe_shift(boxes, boxes) == 0.0
    moved = [(603.0, 304.0, 703.0, 404.0), boxes[1]]
    assert g.probe_shift(boxes, moved) == pytest.approx(5.0)


def test_committed_file_shape():
    rec = json.loads(GROUPS_JSON.read_text(encoding="utf-8"))
    split = json.loads((REPO / "configs" / "shared_split.json").read_text(encoding="utf-8"))
    everett = next(s for s in split["slices"] if s["name"] == "multilum_everett")["scenes"]
    scenes = rec["scenes"]

    assert sorted(scenes) == sorted(everett) and len(scenes) == 30
    assert rec["n_scenes"] == 30 and rec["n_rooms"] == 4
    assert rec["n_tripod_groups"] == len(rec["tripod_groups"]) == 25
    assert rec["n_view_groups"] == len(rec["view_groups"]) == 19
    assert {v["room"] for v in scenes.values()} == ROOMS

    rule = rec["rule"]
    assert (rule["min_matches"], rule["image_width_px"]) == (g.MIN_MATCHES, g.WIDTH_PX)
    assert rule["opencv"]
    limit = {
        "tripod": rule["max_median_displacement_px"],
        "view": rule["view_max_median_displacement_px"],
    }
    assert limit == {"tripod": g.MAX_DISP_PX, "view": g.VIEW_MAX_DISP_PX}

    for level in ("tripod", "view"):
        groups = rec[f"{level}_groups"]
        members = [s for lst in groups.values() for s in lst]
        assert sorted(members) == sorted(scenes)  # every scene in exactly one group
        for name, lst in groups.items():
            assert lst == sorted(lst) and name == lst[0]  # a group is named by its first scene
            assert {scenes[s][level] for s in lst} == {name}
            assert len({scenes[s]["room"] for s in lst}) == 1  # a group lies in one room
        # the groups are exactly the connected components of the recorded links
        links = rec[f"{level}_links"]
        ids = g.components(sorted(scenes), [(x["a"], x["b"]) for x in links])
        assert ids == {s: v[level] for s, v in scenes.items()}
        for x in links:
            assert x["source"] in ("rule", "by eye")
            assert {"scene_matches", "scene_median_displacement_px", "probe_shift_px"} <= set(x)
            if x["source"] == "rule":
                assert g.is_link(x["matches"], x["median_displacement_px"], limit[level])
            else:
                assert x["reason"]
    # the tripod level is the rule alone, and every tripod link also holds on the scene
    # itself: with the probe balls masked the displacement stays below the tripod limit
    for x in rec["tripod_links"]:
        assert x["source"] == "rule"
        assert x["scene_matches"] >= 10 and x["scene_median_displacement_px"] <= g.MAX_DISP_PX
    # a tripod group lies inside one view group
    for lst in rec["tripod_groups"].values():
        assert len({scenes[s]["view"] for s in lst}) == 1
    # a borderline pair that was grouped by eye is a link, any other is none
    linked = {(x["a"], x["b"]) for x in rec["view_links"]}
    for x in rec["borderline"]:
        grouped = "grouped by eye" in x["decision"] or "tripod link by the rule" in x["decision"]
        assert ((x["a"], x["b"]) in linked) == grouped


@pytest.mark.integration
def test_rooms_match_the_dataset_metadata():
    from gconbench.utils.paths import data_root

    test_dir = data_root() / "multilum" / "test"
    if not test_dir.is_dir():
        pytest.skip("Multi-Illumination test split not on disk")
    rec = json.loads(GROUPS_JSON.read_text(encoding="utf-8"))
    for scene, v in rec["scenes"].items():
        meta = json.loads((test_dir / scene / "meta.json").read_text(encoding="utf-8"))
        assert meta["building"] == "everett" and meta["room"] == v["room"]
