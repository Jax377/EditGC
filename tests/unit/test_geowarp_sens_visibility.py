"""T4 visibility instrument: covisibility labels and arm masks on tiny synthetic fixtures.

No model, no data files. The covisibility check is a fronto-parallel plane seen
by a camera that translates sideways: the out-of-frame strip must have the
width f * t / Z, an occluder at half the depth in B must produce exactly the
occluded stratum, and the bounds="romatch" mode must reproduce
romatch.utils.get_gt_warp bit for bit.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("romatch", reason="romatch not installed")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import geowarp_sens_visibility as V  # noqa: N812

H, W = 40, 60
F_PX = 50.0
Z0 = 5.0
K = np.array([[F_PX, 0.0, W / 2.0], [0.0, F_PX, H / 2.0], [0.0, 0.0, 1.0]])


def _translate_x(tx: float) -> np.ndarray:
    """Camera B moved by +tx along x: a point X in A's camera is X - tx in B's."""
    t = np.eye(4)
    t[0, 3] = -tx
    return t


def _plane(z: float = Z0) -> np.ndarray:
    return np.full((H, W), z, dtype=np.float32)


def test_zero_motion_everything_visible_with_exact_bounds():
    s, g = V.covis_strata(_plane(), _plane(), np.eye(4), K, K, grid=(H, W))
    assert (s == V.VISIBLE).all()
    # identity flow: the projected positions are the grid itself
    pts = V._grid_points(H, W).reshape(H, W, 2).numpy()
    assert np.abs(g - pts).max() < 1e-5


def test_romatch_bounds_drop_last_row_and_column_at_zero_motion():
    s, _ = V.covis_strata(_plane(), _plane(), np.eye(4), K, K, grid=(H, W), bounds="romatch")
    assert (s[-1, :] == V.OUT_OF_FRAME).all()
    assert (s[:, -1] == V.OUT_OF_FRAME).all()
    assert (s[:-1, :-1] == V.VISIBLE).all()


def test_translation_out_of_frame_strip_width():
    shift_px = 6.0  # f * tx / Z
    t = _translate_x(shift_px * Z0 / F_PX)
    s, _ = V.covis_strata(_plane(), _plane(), t, K, K, grid=(H, W))
    # A column i (centre i + 0.5) lands at i + 0.5 - 6, inside iff i >= 6
    assert (s[:, :6] == V.OUT_OF_FRAME).all()
    assert (s[:, 6:] == V.VISIBLE).all()
    assert int((s == V.OUT_OF_FRAME).sum()) == 6 * H


def test_strip_scales_on_a_coarser_grid():
    # same geometry, labels on a 20x30 grid (2 native px per cell): strip is 3 cells
    t = _translate_x(6.0 * Z0 / F_PX)
    s, _ = V.covis_strata(_plane(), _plane(), t, K, K, grid=(20, 30))
    assert (s[:, :3] == V.OUT_OF_FRAME).all()
    assert (s[:, 3:] == V.VISIBLE).all()


def test_occluder_in_b_gives_occluded_stratum():
    shift_px = 6.0
    t = _translate_x(shift_px * Z0 / F_PX)
    depth_b = _plane()
    depth_b[10:20, 30:40] = Z0 / 2.0  # an occluder in B, nearer than the plane
    s, _ = V.covis_strata(_plane(), depth_b, t, K, K, grid=(H, W))
    # A pixel (i, j) lands at column i - 6 in B; it is occluded iff that lands in the block
    exp = np.zeros((H, W), dtype=bool)
    exp[10:20, 36:46] = True
    assert ((s == V.OCCLUDED) == exp).all()
    assert (s[:, :6] == V.OUT_OF_FRAME).all()
    assert int((s == V.VISIBLE).sum()) == H * W - 6 * H - 100


def test_missing_depth_strata():
    depth_a = _plane()
    depth_a[0, 10] = 0.0
    depth_b = _plane()
    depth_b[5, 20] = 0.0
    s, _ = V.covis_strata(depth_a, depth_b, np.eye(4), K, K, grid=(H, W))
    assert s[0, 10] == V.UNKNOWN_A
    assert s[5, 20] == V.UNKNOWN_B
    assert int((s == V.VISIBLE).sum()) == H * W - 2


def test_behind_camera_is_out_of_frame():
    t = np.eye(4)
    t[2, 3] = -2.0 * Z0  # B sits beyond the plane, looking the same way: the plane is behind it
    s, _ = V.covis_strata(_plane(), _plane(), t, K, K, grid=(H, W))
    assert (s == V.OUT_OF_FRAME).all()


@pytest.mark.parametrize("tx_px", [0.0, 3.0, 7.5])
def test_romatch_parity(tx_px):
    depth_b = _plane()
    depth_b[10:20, 30:40] = Z0 / 2.0
    depth_a = _plane()
    depth_a[3, 3] = 0.0
    t = _translate_x(tx_px * Z0 / F_PX)
    assert V.romatch_parity_mismatch(depth_a, depth_b, t, K, K, grid=(H, W)) == 0
    assert V.romatch_parity_mismatch(depth_a, depth_b, t, K, K, grid=(20, 30)) == 0


def test_reverse_half_mirrors_strip():
    t = _translate_x(6.0 * Z0 / F_PX)
    s, _ = V.covis_strata(_plane(), _plane(), np.linalg.inv(t), K, K, grid=(H, W))
    assert (s[:, -6:] == V.OUT_OF_FRAME).all()
    assert (s[:, :-6] == V.VISIBLE).all()


def test_auroc_basic():
    cert = np.array([0.9] * 200 + [0.1] * 200)
    lab = np.array([True] * 200 + [False] * 200)
    assert V.auroc(cert, lab) == 1.0
    assert V.auroc(-cert, lab) == 0.0
    assert np.isnan(V.auroc(cert[:250], lab[:250]))  # 50 negatives < MIN_CLASS
    keep = np.ones(400, dtype=bool)
    keep[250:] = False  # 50 negatives left
    assert np.isnan(V.auroc(cert, lab, keep))


def test_auroc_equals_sklearn_with_ties():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    lab = rng.random(5000) < 0.3
    cert = np.round(rng.random(5000) * 0.5 + 0.4 * lab, 2)  # coarse values, many ties
    assert V.auroc(cert, lab) == pytest.approx(sk.roc_auc_score(lab, cert), abs=1e-12)
    keep = rng.random(5000) < 0.6
    assert V.auroc(cert, lab, keep) == pytest.approx(
        sk.roc_auc_score(lab[keep], cert[keep]), abs=1e-12
    )


def test_instance_candidates_area_band():
    inst = -np.ones((100, 100), dtype=np.int16)
    inst[:10, :10] = 1  # 1 percent, below the band
    inst[20:40, 20:40] = 2  # 4 percent, small bucket
    inst[50:80, 50:80] = 3  # 9 percent, large bucket
    inst[:, 90:] = 4  # 10 percent
    inst[80:, :50] = 5  # 10 percent
    inst[0:45, 45:90] = 6  # 20.25 percent minus overlaps, above the band
    cands = dict(V.instance_candidates(inst))
    for a in cands.values():
        assert V.AREA_BAND[0] <= a <= V.AREA_BAND[1]
    assert 1 not in cands and 6 not in cands
    assert V.bucket_of(cands[2]) == "small" and V.bucket_of(cands[3]) == "large"


def test_paste_stays_inside_frame_and_keeps_area():
    rng = random.Random(0)
    donor_mask = np.zeros((48, 64), dtype=bool)
    donor_mask[5:25, 40:62] = True
    donor_mask[5:10, 40:45] = False  # not a rectangle
    donor_img = np.full((48, 64, 3), 200, dtype=np.uint8)
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    for _ in range(50):
        x0, y0, bbox = V.paste_offset(rng, donor_mask, 64, 48)
        out, pasted = V.make_paste(img, donor_img, donor_mask, x0, y0, bbox)
        assert pasted.sum() == donor_mask.sum()
        assert (out[pasted] == 200).all() and (out[~pasted] == 0).all()
    with pytest.raises(ValueError):
        V.make_paste(img, donor_img, donor_mask, 60, 0, bbox)


def test_remove_and_blur_touch_only_the_mask():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(48, 64, 3), dtype=np.uint8)
    mask = np.zeros((48, 64), dtype=bool)
    mask[10:30, 20:40] = True
    for out in (V.make_remove(img, mask), V.make_blur(img, mask)):
        assert (out[~mask] == img[~mask]).all()
        assert not (out[mask] == img[mask]).all()


def test_boundary_band():
    m = np.zeros((30, 30), dtype=bool)
    m[10:20, 10:20] = True
    b = V.boundary_band(m, 2)
    assert b[10, 10] and b[8, 15] and b[11, 15]
    assert not b[15, 15] and not b[5, 5]


def test_region_stats_blur_has_no_truth_auroc():
    g = 40
    region = np.zeros((g, g), dtype=bool)
    region[10:30, 10:30] = True
    cert = np.where(region, 0.1, 0.9).astype(np.float32)
    maps = {
        "disp_ab": np.zeros((g, g, 2), np.float32),
        "cert_ab": cert,
        "disp_ba": np.zeros((g, g, 2), np.float32),
        "cert_ba": cert,
    }
    rem = V.region_vis_stats(maps, region, "remove")
    blur = V.region_vis_stats(maps, region, "blur_null")
    assert rem["auroc_ab"] == 1.0 and rem["auroc_region_ab"] == 1.0
    assert np.isnan(blur["auroc_ab"]) and blur["auroc_region_ab"] == 1.0
    assert blur["conf_frac_cp_ab"] == pytest.approx(0.75)


# occluded-stratum diagnostics


def test_occlusion_detail_nearer_occluder_flags_only_the_boundary():
    # occluder at half depth in B: a true occlusion, never in front; the cells whose
    # landing pixel touches the block boundary have a plane neighbour that agrees
    t = _translate_x(6.0 * Z0 / F_PX)
    depth_b = _plane()
    depth_b[10:20, 30:40] = Z0 / 2.0
    s, _ = V.covis_strata(_plane(), depth_b, t, K, K, grid=(H, W))
    front, near = V.occlusion_detail(_plane(), depth_b, t, K, K, s, grid=(H, W))
    occ = s == V.OCCLUDED
    assert not front.any()
    assert not (near & ~occ).any()
    inner = np.zeros((H, W), dtype=bool)
    inner[11:19, 37:45] = True  # the occluded block [10:20, 36:46] minus its one-cell rim
    assert ((occ & ~near) == inner).all()


def test_occlusion_detail_farther_surface_is_in_front():
    # B sees a FARTHER surface where A's plane should be: the projected point would sit
    # in front of what B sees, which no true occlusion can produce
    depth_b = _plane()
    depth_b[10:20, 20:30] = 2.0 * Z0
    s, _ = V.covis_strata(_plane(), depth_b, np.eye(4), K, K, grid=(H, W))
    front, near = V.occlusion_detail(_plane(), depth_b, np.eye(4), K, K, s, grid=(H, W))
    blk = np.zeros((H, W), dtype=bool)
    blk[10:20, 20:30] = True
    assert ((s == V.OCCLUDED) == blk).all()
    assert (front == blk).all()
    inner = np.zeros((H, W), dtype=bool)
    inner[11:19, 21:29] = True
    assert (near == (blk & ~inner)).all()


def test_auroc_occ_clean_drops_flagged_cells():
    g = 60
    strata = {h: np.full((g, g), V.VISIBLE, dtype=np.uint8) for h in ("ab", "ba")}
    occ = np.zeros((g, g), dtype=bool)
    occ[10:30, 10:30] = True  # 400 occluded cells
    near = np.zeros((g, g), dtype=bool)
    near[10:30, 10:12] = True  # 40 of them are near misses
    for h in strata:
        strata[h][occ] = V.OCCLUDED
    cert = np.where(occ, 0.1, 0.9).astype(np.float32)
    cert[near] = 0.95  # the near misses look visible to the model
    maps = {
        "disp_ab": np.zeros((g, g, 2), np.float32),
        "cert_ab": cert,
        "disp_ba": np.zeros((g, g, 2), np.float32),
        "cert_ba": cert,
    }
    zero = np.zeros((g, g), dtype=bool)
    st = V.native_vis_stats(maps, strata, {h: (zero, near) for h in ("ab", "ba")})
    assert st["auroc_occ_ab"] < 1.0
    assert st["auroc_occ_clean_ab"] == 1.0
    assert st["occ_near_frac_ab"] == pytest.approx(0.1)
    assert st["occ_front_frac_ab"] == 0.0
    assert set(V.VIS_KEYS) >= {"auroc_occ_clean_ab", "occ_near_frac_ba", "cert_occ_clean_ab"}


# run plumbing


def test_repair_csv_cuts_partial_last_line(tmp_path):
    p = tmp_path / "v.csv"
    p.write_bytes(b"pair_id,x\r\nvis_a,1\r\nvis_b,0.5")  # killed while writing vis_b
    assert V.repair_csv(p, ["pair_id", "x"]) == len(b"vis_b,0.5")
    assert p.read_bytes() == b"pair_id,x\r\nvis_a,1\r\n"
    assert V.repair_csv(p, ["pair_id", "x"]) == 0  # a clean file is left alone
    with pytest.raises(SystemExit):
        V.repair_csv(p, ["pair_id", "y"])  # a different header refuses the resume


def test_json_safe_is_strict():
    import json

    out = json.dumps(
        V.json_safe({"a": float("nan"), "b": [np.float64(np.inf), 1.5], "c": np.bool_(True)}),
        allow_nan=False,
    )
    assert json.loads(out) == {"a": None, "b": [None, 1.5], "c": True}


def test_summary_paired_rule_and_strict_json(tmp_path):
    import csv
    import json

    def write(tag, occ_vals):
        with (tmp_path / f"visibility_{tag}.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=V.FIELDS)
            w.writeheader()
            for i, occ in enumerate(occ_vals):
                w.writerow(
                    {
                        "pair_id": f"p{i}",
                        "arm": "native",
                        "auroc_oof_ab": "0.95",
                        "auroc_occ_ab": occ,
                        "romatch_mismatch_ab": "0",
                    }
                )

    # paired differences r3 - base = -0.01, -0.01, -0.01: the paired rule passes
    write("base", ["0.80", "0.85", "0.95"])
    write("r3", ["0.79", "0.84", "0.94"])
    res = V.summarize(tmp_path)
    r = res["rules"]["native_r3_minus_base_median_auroc_occ_ab"]
    assert r["value"] == pytest.approx(-0.01) and r["pass"]
    assert res["info_unpaired"]["native_median_r3_minus_median_base_auroc_occ_ab"] == pytest.approx(
        -0.01
    )
    json.loads(
        json.dumps(V.json_safe(res), allow_nan=False)
    )  # no remove rows: NaN values become null
