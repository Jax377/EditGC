"""scripts/hypersim_ladder_reanchor.py: anchor choice, block ordering and the recomb drop."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import hypersim_ladder_reanchor as ra  # noqa: E402


def test_pick_anchor_skips_invalid_and_taken():
    valid = [False, True, True, True, False, True, True]
    assert ra.pick_anchor(valid, 0, taken={0}) == 1
    # position 1 is taken, 2 is fine (2 and 3 valid)
    assert ra.pick_anchor(valid, 0, taken={0, 1}) == 2
    # 3 fails because 4 (its next keyframe) is invalid; 5 and 6 pass
    assert ra.pick_anchor(valid, 0, taken={0, 1, 2}) == 5
    # the last position has no next frame
    assert ra.pick_anchor(valid, 0, taken={0, 1, 2, 5}) is None


def test_is_rotation_uses_the_adapter_check():
    a = np.sqrt(1.006)
    assert ra.is_rotation(np.eye(3))
    assert not ra.is_rotation(np.diag([a, 1.0 / a, 1.0]))  # det 1, anisotropic
    assert not ra.is_rotation(2.0 * np.eye(3))


def test_is_dev_matches_probe_volumes():
    assert ra.is_dev("ai_011_003")
    assert not ra.is_dev("ai_036_002")
    assert not ra.is_dev("ai_046_002")


def _warp(scene, cam, src, target):
    pv = {"scene": scene, "cam": cam, "src_frame": str(src), "dst_frame": str(src + 1),
          "flow_target": target}  # fmt: skip
    return (json.dumps({"provenance": pv}) + "\n").encode()


def test_blocks_reassemble_in_adapter_order_with_an_inserted_block():
    lines = [
        _warp("ai_001_001", "cam_00", 33, "0"),
        _warp("ai_001_001", "cam_00", 33, "1"),
        _warp("ai_001_001", "cam_01", 0, "0"),
        _warp("ai_002_001", "cam_00", 0, "0"),
    ]
    blocks = ra.group_blocks(lines)
    assert list(blocks) == [("ai_001_001", "cam_00", 33), ("ai_001_001", "cam_01", 0),
                            ("ai_002_001", "cam_00", 0)]  # fmt: skip
    assert ra.assemble(blocks) == lines
    # a re-anchored block at frame 1 of ai_001_001 cam_00 lands before its frame-33 block
    new = [_warp("ai_001_001", "cam_00", 1, "0")]
    blocks[("ai_001_001", "cam_00", 1)] = new
    assert ra.assemble(blocks) == new + lines


def test_out_of_order_input_is_refused():
    lines = [_warp("ai_002_001", "cam_00", 0, "0"), _warp("ai_001_001", "cam_00", 0, "0")]
    with pytest.raises(AssertionError, match="order"):
        ra.group_blocks(lines)


def _recomb(scene, cam, frame, recipe):
    pv = {"scene": scene, "cam": cam, "frame": str(frame), "recipe": recipe}
    return (json.dumps({"provenance": pv}) + "\n").encode()


def test_recomb_rows_on_failing_keyframes_are_dropped_in_place():
    lines = [
        _recomb("s", "cam_00", 0, "a"),
        _recomb("s", "cam_00", 0, "r"),
        _recomb("s", "cam_00", 33, "a"),
        _recomb("t", "cam_00", 0, "a"),
    ]
    valid = {("s", "cam_00"): [False] + [True] * 40, ("t", "cam_00"): [True] * 40}
    kept, dropped = ra.drop_recomb(lines, lambda s, c: valid[(s, c)])
    assert kept == [lines[2], lines[3]]
    assert dropped == [("s", "cam_00", 0), ("s", "cam_00", 0)]


def test_det_rejected_is_the_july_adapter_check():
    a = np.sqrt(1.006)
    assert not ra.det_rejected(np.diag([a, 1.0 / a, 1.0]))  # det 1: July let it through
    assert ra.det_rejected(2.56 * np.eye(3))  # scaled: July skipped it already


def test_ladder_scenes_are_the_30_pinned_ones():
    assert len(ra.LADDER_SCENES) == 30 == len(set(ra.LADDER_SCENES))
    assert list(ra.LADDER_SCENES) == sorted(ra.LADDER_SCENES)
    assert sum(ra.is_dev(s) for s in ra.LADDER_SCENES) == 15
