"""Tests for the human-study builder v5 (synthetic fixtures only, no data access, no GPU).

Covers the geometry (composite rotation ground truth, the margin sentinel, one-pass sharpness),
the Latin-square selection rule (exactly 50 trials per group with the block counts), sign
balance, items.json opacity, token determinism, the per-crop option functions of every block,
the crop allocator on a synthetic universe, page substitution, bundle archiving, and a mini
end-to-end build with a fake loader.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import human_study_sample as hss

# synthetic data

EDITORS = ("ed_a", "ed_b", "ed_c", "ed_d", "ed_e")
PRESETS = (
    ("pre_noop_reemit", "preserving"),
    ("pre_relight_low_sun_hard", "preserving"),
    ("pre_hue_rotate_extreme", "preserving"),
    ("pre_monochrome_contrast", "preserving"),
    ("pre_material_plastic", "preserving"),
    ("pre_style_cad_render", "preserving"),
    ("chg_layout_move_object_across", "changing"),
    ("chg_stretch_object", "changing"),
    ("chg_persp_flatten", "changing"),
    ("chg_persp_exaggerate", "changing"),
    ("chg_probe_camera_dolly_left", "changing"),
    ("chg_fog_depth_heavy", "changing"),
)


def noise_frame(seed: int = 0) -> np.ndarray:
    """512x512 RGB with values in [1, 255] so a BORDER_CONSTANT 0 is always detectable."""
    rng = np.random.default_rng(seed)
    return rng.integers(1, 256, (512, 512, 3), dtype=np.uint8)


def smooth_frame() -> np.ndarray:
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
    r = 128 + 70 * np.sin(2 * np.pi * xx / 211) * np.cos(2 * np.pi * yy / 173)
    g = 120 + 60 * np.sin(2 * np.pi * (xx + yy) / 257)
    b = 110 + 50 * np.cos(2 * np.pi * (xx - 2 * yy) / 307)
    return np.clip(np.stack([r, g, b], -1), 1, 255).astype(np.uint8)


def synthetic_universe(n_pano: int, seed: int = 0):
    """(by_crop, info) with n_pano panoramas of 3 crops and 5 editors x 12 presets per crop."""
    rng = np.random.default_rng(seed)
    by_crop, info = {}, {}
    for p in range(n_pano):
        for k in range(3):
            yaw = (p * 37 + k * 120) % 360
            crop_id = f"holicity/x/pano{p:03d}_LD_{yaw:03d}_{k:02d}_imag.jpg"
            info[crop_id] = {
                "crop": crop_id,
                "pano": f"pano{p:03d}",
                "yaw": yaw,
                "pitch": k,
                "face": False,
                "v4": False,
            }
            es = []
            for ei, ed in enumerate(EDITORS):
                for pi, (preset, cat) in enumerate(PRESETS):
                    if preset == "pre_noop_reemit":
                        score, lp = rng.uniform(0.02, 0.25), rng.uniform(0.03, 0.2)
                    elif preset == "pre_relight_low_sun_hard":
                        score, lp = rng.uniform(0.02, 0.25), rng.uniform(0.1, 0.3)
                    elif cat == "preserving":
                        score, lp = rng.uniform(0.02, 0.25), rng.uniform(0.3, 0.75)
                    elif preset == "chg_fog_depth_heavy":
                        score, lp = rng.uniform(0.5, 30.0), rng.uniform(0.2, 0.6)
                    else:
                        u = rng.uniform()
                        score = (
                            rng.uniform(0.1, 0.9)
                            if u < 0.3
                            else rng.uniform(1, 8)
                            if u < 0.6
                            else rng.uniform(8, 80)
                        )
                        lp = rng.uniform(0.1, 0.6)
                    es.append(
                        {
                            "pair_id": f"{p:03d}{k}{ei}{pi:02d}",
                            "crop": crop_id,
                            "editor": ed,
                            "preset": preset,
                            "category": cat,
                            "score": float(score),
                            "coverage": float(rng.uniform(0.3, 0.98)),
                            "lpips": float(lp),
                            "out": f"generated/{ed}/{p:03d}{k}{pi:02d}.png",
                            "checkpoint": "ck",
                        }
                    )
            by_crop[crop_id] = es
    return by_crop, info


@pytest.fixture(scope="module")
def universe70():
    by_crop, info = synthetic_universe(70)
    res = hss.allocate(by_crop, info)
    return by_crop, info, res


def edit(pid, editor="ed_a", preset="pre_noop_reemit", score=0.1, cov=0.9, lpips=0.1, crop="c"):
    return {
        "pair_id": pid,
        "crop": crop,
        "editor": editor,
        "preset": preset,
        "category": "x",
        "score": score,
        "coverage": cov,
        "lpips": lpips,
        "out": f"{pid}.png",
        "checkpoint": "ck",
    }


# geometry


@pytest.mark.parametrize("phi", [-1.6, -0.8, 0.8, 1.6])
@pytest.mark.parametrize("sign", [-1, 1])
def test_composite_rotation_ground_truth(phi, sign):
    """The field of a rung relative to the reference is the pure rotation, whatever phi is."""
    for rung in hss.RUNGS_R:
        deg = sign * hss.rotation_for(rung)["deg"]
        field = {"kind": "rotate", "deg": deg}
        mx, my = hss.sample_maps(field, phi)
        xs, ys = hss._grid()
        # the reference pixel y that the test pixel x copies: ref(y) = E(R_{-phi} y)
        a = np.deg2rad(phi)
        qx, qy = mx.astype(np.float64) - hss.CENTER, my.astype(np.float64) - hss.CENTER
        yx = qx * np.cos(a) - qy * np.sin(a) + hss.CENTER  # R_phi
        yy = qx * np.sin(a) + qy * np.cos(a) + hss.CENTER
        d_rel = (xs - yx, ys - yy)
        t = np.deg2rad(deg)
        rx, ry = xs - hss.CENTER, ys - hss.CENTER
        pure = (rx - (rx * np.cos(t) + ry * np.sin(t)), ry - (-rx * np.sin(t) + ry * np.cos(t)))
        assert np.abs(d_rel[0] - pure[0]).max() < 0.05
        assert np.abs(d_rel[1] - pure[1]).max() < 0.05
        # and the composite sample map is a rotation by phi + t
        comp = np.deg2rad(phi + deg)
        cx = rx * np.cos(comp) + ry * np.sin(comp) + hss.CENTER
        assert np.abs(mx - cx).max() < 0.05


def test_rendered_test_is_warped_reference():
    """Image level: test(x) = ref(x - d(x)) on the interior, for a rotation, a pan and a bump."""
    img = smooth_frame()
    fields = [
        {"kind": "rotate", "deg": hss.rotation_for(4.0)["deg"]},
        hss.pan_for(8.0, 0.7),
        {"kind": "bump", "level": 12.0, "theta": 2.0, "cx": 0.5, "cy": 0.45},
    ]
    for phi in (-1.3, 1.1):
        ref = hss.render(img, None, phi)
        for f in fields:
            test = hss.render(img, f, phi)
            dx, dy = hss.displacement(f)
            ax = np.arange(hss.OUT, dtype=np.float32)
            gx, gy = np.meshgrid(ax, ax)
            pred = cv2.remap(
                ref,
                gx - dx.astype(np.float32),
                gy - dy.astype(np.float32),
                cv2.INTER_LANCZOS4,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            inner = (slice(40, -40), slice(40, -40))
            err = np.abs(test[inner].astype(float) - pred[inner].astype(float)).mean()
            assert err < 1.5, (f["kind"], phi, err)


def test_rotation_for_hits_target_median():
    for target in (0.5, 2.0, 16.0, 32.0):
        p = hss.rotation_for(target)
        assert hss.injected_stats(p)["inj_med_refpx"] == pytest.approx(target, rel=2e-3)
    assert hss.rotation_for(2.0)["deg"] < hss.rotation_for(4.0)["deg"]
    # the 32 ref-px rung in the cropped frame is about 9 degrees
    assert hss.rotation_for(32.0)["deg"] == pytest.approx(8.98, abs=0.05)


def test_pan_and_bump_ground_truth_units():
    pan = hss.pan_for(32.0, 1.0)
    st = hss.injected_stats(pan)
    assert st["inj_med_refpx"] == pytest.approx(32.0, rel=1e-3)
    assert st["inj_max_refpx"] == pytest.approx(32.0, rel=1e-3)  # constant field
    assert pan["level"] == pytest.approx(32.0 * 416 / 512, abs=1e-3)
    bump = {"kind": "bump", "level": 64.0, "theta": 0.3, "cx": 0.5, "cy": 0.5}
    sb = hss.injected_stats(bump)
    assert set(sb) == {"inj_med_refpx", "inj_p90_refpx", "inj_max_refpx"}
    # the peak of the pre-crop field is 64 px of the 512 frame = 64 * 512/416 cropped ref-px
    assert sb["inj_max_refpx"] == pytest.approx(64.0 * 512 / 416, rel=0.01)
    assert sb["inj_med_refpx"] < sb["inj_p90_refpx"] < sb["inj_max_refpx"]


def _identical_under_both_borders(img, field, phi) -> bool:
    ref = hss.render(img, field, phi, cv2.BORDER_REFLECT_101)
    const = hss.render(img, field, phi, cv2.BORDER_CONSTANT)
    return bool(np.array_equal(ref, const))


def test_margin_sentinel_rotation_pan_bump():
    """No output pixel in the crop reads outside the source: the crop is identical under
    REFLECT_101 and CONSTANT (a 0 border, while the frame holds only values >= 1)."""
    img = noise_frame(3)
    rot32 = hss.rotation_for(32.0)["deg"]
    for phi in (-hss.PHI_MAX, -hss.PHI_MIN, hss.PHI_MIN, hss.PHI_MAX):
        for sg in (-1, 1):
            assert _identical_under_both_borders(img, {"kind": "rotate", "deg": sg * rot32}, phi)
        for theta in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            assert _identical_under_both_borders(img, hss.pan_for(32.0, float(theta)), phi)
        for cx in (0.3, 0.5, 0.7):  # the central 40% window of structure_center
            for cy in (0.3, 0.5, 0.7):
                for theta in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                    f = {
                        "kind": "bump",
                        "level": hss.CATCH_BEND_PEAK,
                        "theta": float(theta),
                        "cx": cx,
                        "cy": cy,
                    }
                    assert _identical_under_both_borders(img, f, phi)


def test_margin_sentinel_can_fail():
    """Control: a rotation far beyond the margin does read the border."""
    img = noise_frame(4)
    assert not _identical_under_both_borders(img, {"kind": "rotate", "deg": 40.0}, 1.6)


def test_one_pass_resampling_keeps_sharpness_matched():
    """Reference and test are resampled alike, so their Laplacian energies agree within a few
    percent at every rung; an unresampled crop would be far sharper than the rotated reference."""
    rng = np.random.default_rng(5)
    img = np.clip(128 + 40 * rng.normal(size=(512, 512, 3)), 1, 255).astype(np.uint8)

    def lap(a):
        g = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY).astype(np.float64)
        return float((cv2.Laplacian(g, cv2.CV_64F) ** 2).mean())

    for phi in (hss.PHI_MIN, -hss.PHI_MAX):
        ref = hss.rotate_by(img, phi)
        for rung in hss.RUNGS_R:
            deg = hss.rotation_for(rung)["deg"]
            for sg in (-1, 1):  # both signs: the range keeps every composite away from zero
                test = hss.render(img, {"kind": "rotate", "deg": sg * deg}, phi)
                assert abs(lap(test) / lap(ref) - 1) < 0.06, (phi, rung, sg)
        unresampled = hss.crop(img)
        assert lap(unresampled) / lap(ref) - 1 > 0.2


def test_render_rejects_wrong_frame_size():
    with pytest.raises(ValueError):
        hss.render(np.zeros((500, 500, 3), np.uint8), None, 1.0)


def test_phi_is_hashed_in_range():
    vals = [hss.phi_for(f"crop{i}") for i in range(200)]
    assert all(hss.PHI_MIN <= abs(v) <= hss.PHI_MAX for v in vals)
    assert hss.PHI_MIN == 3.0 and hss.PHI_MAX == 3.7  # the registered v5.1 range
    assert {v > 0 for v in vals} == {True, False}
    assert hss.phi_for("crop3") == hss.phi_for("crop3")


def test_structure_center_lands_on_structure():
    img = np.zeros((400, 400, 3), np.uint8)
    img[:, 230:, :] = 255  # one vertical edge at x=230, inside the central window
    cx, cy = hss.structure_center(img)
    assert 0.3 <= cx <= 0.7 and 0.3 <= cy <= 0.7
    assert abs(cx - 230 / 399) < 0.08


def test_no_edge_overlay_in_the_builder():
    # Outlines could suggest an edge-based metric to participants.
    assert not hasattr(hss, "edge_overlay")
    for text in hss.PRACTICE_CAPTIONS.values():
        assert "yellow" not in text and "the lines" not in text


# Latin rows, selection, signs


def synthetic_sel_items():
    items = []
    for s in range(14):
        for r in range(7):
            items.append(("R", hss.sel_r(s, r)))
    for s in range(8):
        for p in range(4):
            items.append(("L", hss.sel_l(s, p)))
    items += [("PAN", hss.sel_fixed()) for _ in range(len(hss.PAN_LEVELS))]
    items += [("CATCH", hss.sel_fixed()) for _ in range(hss.N_FOIL + hss.N_BEND)]
    for s in range(6):
        for c in range(6):
            items.append(("C", hss.sel_c(s, c)))
    items += [("S", hss.sel_s(i)) for i in range(12)]
    items += [("S", hss.sel_s(j)) for j in range(3)]  # null
    items += [("S", hss.sel_s(j)) for j in range(3)]  # positive
    items += [("B", hss.sel_b(i)) for i in range(8)]
    return items


def test_sel_rule_gives_50_trials_per_group_with_block_counts():
    assert sum(hss.EXPECTED_BLOCKS.values()) == hss.TRIALS_PER_RATER == 50
    assert hss.EXPECTED_BLOCKS == {"R": 14, "L": 8, "PAN": 2, "CATCH": 4, "C": 6, "S": 12, "B": 4}
    items = synthetic_sel_items()
    for g in range(hss.GROUPS):
        sel = [b for b, s in items if hss.selected(s, g)]
        assert len(sel) == 50
        assert dict(Counter(sel)) == hss.EXPECTED_BLOCKS


def test_sel_matches_the_stated_formulas():
    for g in range(hss.GROUPS):
        for s in range(14):
            rungs = [r for r in range(7) if hss.selected(hss.sel_r(s, r), g)]
            assert rungs == [(s + g) % 7]
        for s in range(8):
            assert [p for p in range(4) if hss.selected(hss.sel_l(s, p), g)] == [(s + g) % 4]
        for s in range(6):
            assert [c for c in range(6) if hss.selected(hss.sel_c(s, c), g)] == [(s + g) % 6]
        for i in range(12):
            assert hss.selected(hss.sel_s(i), g) == ((i + g) % 3 != 0)
        for i in range(8):
            assert hss.selected(hss.sel_b(i), g) == ((i + g) % 2 == 0)


def test_per_rater_cells_are_balanced():
    for g in range(hss.GROUPS):
        rungs = Counter(r for s in range(14) for r in range(7) if hss.selected(hss.sel_r(s, r), g))
        assert set(rungs.values()) == {2} and len(rungs) == 7
        peaks = Counter(p for s in range(8) for p in range(4) if hss.selected(hss.sel_l(s, p), g))
        assert set(peaks.values()) == {2} and len(peaks) == 4
        cells = Counter(c for s in range(6) for c in range(6) if hss.selected(hss.sel_c(s, c), g))
        assert set(cells.values()) == {1} and len(cells) == 6


def test_latin_signs_balanced_per_row():
    rec = [f"crop{i}" for i in range(14)]
    entries = [((s, r), (r - s) % 7, rec[s]) for s in range(14) for r in range(7)]
    signs = hss.latin_signs(entries, "R")
    rows = defaultdict(list)
    for (s, r), sg in signs.items():
        rows[(r - s) % 7].append(sg)
    assert len(rows) == 7
    assert all(len(v) == 14 and abs(sum(v)) <= 1 for v in rows.values())
    # deterministic, and the tag changes it
    assert signs == hss.latin_signs(entries, "R")
    assert signs != hss.latin_signs(entries, "other")


def test_latin_signs_forced_keys_and_balance():
    entries = [((s, 0), 0, f"c{s}") for s in range(12)]
    forced = {(0, 0): 1, (1, 0): 1, (2, 0): 1}
    signs = hss.latin_signs(entries, "t", forced=forced)
    assert all(signs[k] == v for k, v in forced.items())
    assert abs(sum(signs.values())) <= 1


def test_check_phi_range_guards_cancellation_and_chance():
    rot = {r: hss.rotation_for(r)["deg"] for r in set(hss.RUNGS_R) | set(hss.RUNGS_C) | {32.0}}
    degs = sorted(rot.values())
    chance = [rot[r] for r in hss.RUNGS_R[:-1]]
    hss.check_phi_range(degs, chance)  # the registered range passes
    with pytest.raises(ValueError):  # a rung angle inside the range cancels for one sign
        hss.check_phi_range([*degs, hss.PHI_MIN + 0.1], chance)
    with pytest.raises(ValueError):  # within the band below the range too
        hss.check_phi_range([*degs, hss.PHI_MIN - 0.3], chance)
    with pytest.raises(ValueError):  # a chance rung of 2 * PHI_MIN or more defeats the balance
        hss.check_phi_range(degs, [*chance, 2 * hss.PHI_MIN])


def test_relative_signs_balanced_per_row_level_and_level():
    # R geometry: 14 scenes x 7 rungs, row (r - s) % 7, 2 scenes per (row, rung)
    entries = [((s, r), (r - s) % 7, r, f"crop{s}") for s in range(14) for r in range(7)]
    rel = hss.relative_signs(entries, "R")
    assert set(rel.values()) == {-1, 1} and rel == hss.relative_signs(entries, "R")
    by_row_level, by_row, by_level = defaultdict(list), defaultdict(list), defaultdict(list)
    for (s, r), sg in rel.items():
        by_row_level[((r - s) % 7, r)].append(sg)
        by_row[(r - s) % 7].append(sg)
        by_level[r].append(sg)
    assert len(by_row_level) == 49 and len(by_row) == 7 and len(by_level) == 7
    # even counts: exact balance (|sum| <= 1 in general)
    assert all(len(v) == 2 and sum(v) == 0 for v in by_row_level.values())
    assert all(len(v) == 14 and sum(v) == 0 for v in by_row.values())
    assert all(len(v) == 14 and sum(v) == 0 for v in by_level.values())
    # C geometry: 6 scenes x 6 cells, row (c - s) % 6, one scene per (row, cell); the level is
    # (polarity, rung), not the cell index
    entries_c = [
        ((s, c), (c - s) % 6, hss.c_sign_level(c), f"crop{s}") for s in range(6) for c in range(6)
    ]
    pairs, rows_c, cells_c = defaultdict(list), defaultdict(list), defaultdict(list)
    for (s, c), sg in hss.relative_signs(entries_c, "C").items():
        pairs[((c - s) % 6, c)].append(sg)
        rows_c[(c - s) % 6].append(sg)
        cells_c[c].append(sg)
    assert len(pairs) == 36 and all(len(v) == 1 for v in pairs.values())
    assert all(len(v) == 6 and sum(v) == 0 for v in rows_c.values())
    assert all(len(v) == 6 and sum(v) == 0 for v in cells_c.values())
    # odd counts keep the |sum| <= 1 bound (3 scenes per cell and row)
    odd = [((s, r), (r - s) % 7, r, f"crop{s}") for s in range(21) for r in range(7)]
    by_rl = defaultdict(list)
    for (s, r), sg in hss.relative_signs(odd, "R").items():
        by_rl[((r - s) % 7, r)].append(sg)
    assert all(len(v) == 3 and abs(sum(v)) == 1 for v in by_rl.values())


def test_c_sign_level_orders_polarity_then_rung():
    levels = [hss.c_sign_level(c) for c in range(len(hss.CELLS_C))]
    assert sorted(levels) == list(range(6)) and len(set(levels)) == 6
    for c, (rung, pol) in enumerate(hss.CELLS_C):
        assert levels[c] == hss.POLARITIES.index(pol) * 3 + hss.RUNGS_C.index(rung)


def test_c_relative_sign_is_not_coupled_to_polarity(universe70):
    """Within every Latin row the forward items at rungs 4 and 16 carry opposite relative signs,
    and so do the reverse items: one 'away' and one 'towards' item per polarity, so a rater cannot
    read the polarity off the tilt direction."""
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    by_row = defaultdict(dict)
    for sp in specs:
        if sp["block"] == "C":
            m = sp["meta"]
            by_row[m["latin_row"]][(m["polarity"], m["rung"])] = m["sign_rel_phi"]
    assert len(by_row) == 6
    for row, d in by_row.items():
        assert len(d) == 6, row
        for pol in hss.POLARITIES:
            assert d[(pol, 4.0)] == -d[(pol, 16.0)], (row, pol)
            assert d[(pol, 32.0)] == d[(pol, 4.0)], (row, pol)  # alternation: 4 and 32 agree
        assert sum(d.values()) == 0
    # every cell is balanced over the 6 rows
    for rung, pol in hss.CELLS_C:
        assert sum(d[(pol, rung)] for d in by_row.values()) == 0, (rung, pol)


def test_builder_tilt_heuristic_at_chance(universe70):
    """The served sign is the relative sign times the sign of phi, and below the top rung the
    rotated side is more tilted from true vertical than the reference in half (+-1) of the items
    of every (block, row, rung): 'pick the straighter-looking edit' is at chance there."""
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    groups = defaultdict(list)
    for sp in specs:
        if sp["role"] != "trial" or sp["block"] not in ("R", "C"):
            continue
        m = sp["meta"]
        deg = sp["bad"]["field"]["deg"]
        assert m["sign"] == m["sign_rel_phi"] * (1 if sp["phi"] > 0 else -1)
        assert abs(deg) == pytest.approx(hss.rotation_for(m["rung"])["deg"])
        more_tilted = abs(sp["phi"] + deg) > abs(sp["phi"])
        if m["rung"] < 32.0:
            assert more_tilted == (m["sign_rel_phi"] == 1)
            groups[(sp["block"], m["latin_row"], m["rung"])].append(more_tilted)
    assert groups
    for (blk, row, rung), v in groups.items():
        assert abs(sum(v) - len(v) / 2) <= 0.5, (blk, row, rung, v)


def test_builder_signs_never_leave_a_near_zero_composite(universe70):
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    for sp in specs:
        if sp["block"] == "R" or (sp["block"] == "C" and sp["role"] == "trial"):
            field = sp["bad"]["field"]
            assert abs(sp["phi"] + field["deg"]) >= hss.CANCEL_BAND


# tokens, opacity


def test_token_determinism_and_salt_dependence():
    t = hss.token("R00_r0", "salt")
    assert t == hss.token("R00_r0", "salt") and len(t) == 12
    assert set(t) <= set("0123456789abcdef")
    assert t != hss.token("R00_r0", "salt2") and t != hss.token("R00_r1", "salt")
    assert t == hss.h("v5|R00_r0|salt")[:12]


def test_correct_side_hashed_and_both_placements_occur():
    sides = {hss.correct_side(f"R00_r{i}", "s") for i in range(20)}
    assert sides == {"a", "b"}
    assert hss.correct_side("x", "s") == hss.correct_side("x", "s")


def test_letters_are_distinct_per_block_and_per_salt():
    m = hss.letters_for("s1")
    assert list(m) == list(hss.BLOCK_ORDER) and len(set(m.values())) == len(m)
    assert all(len(v) == 1 for v in m.values())
    assert m != hss.letters_for("s2")


def test_items_json_opacity(universe70):
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    letters = hss.letters_for("s")
    items = []
    for sp in specs:
        pub = hss.public_item(sp, hss.token(sp["item_id"], "s"), letters[sp["block"]])
        if sp["role"] == "practice":
            pub["correct"] = hss.correct_side(sp["item_id"], "s")
        items.append(pub)
    assert hss.check_opacity(items) == []
    trial = next(i for i in items if i["role"] == "trial")
    assert set(trial) == {"tok", "stratum", "role", "sel", "pace"}
    assert all(isinstance(i["pace"], bool) for i in items if i["role"] == "trial")
    practice = [i for i in items if i["role"] == "practice"]
    assert len(practice) == 4
    assert all(
        set(p) == {"tok", "stratum", "role", "sel", "correct", "caption", "order"} for p in practice
    )
    assert sorted(p["order"] for p in practice) == [1, 2, 3, 4]
    blob = json.dumps(items)
    for needle in ("R00", "chg_", "flux", "ed_a", "rung", "editor", "preset"):
        assert needle not in blob


def test_check_opacity_flags_leaks():
    ok = {"tok": "a" * 12, "stratum": "Q", "role": "trial", "sel": {"mod": 1, "keep": [0]}}
    assert hss.check_opacity([ok]) == []
    assert hss.check_opacity([{**ok, "block": "R"}])
    assert hss.check_opacity([{**ok, "correct": "a"}])
    assert hss.check_opacity([{**ok, "stratum": "QQ"}])
    assert hss.check_opacity([ok, ok])  # duplicate token


def test_practice_captions_have_no_em_dash_and_cover_all_screens():
    assert set(hss.PRACTICE_CAPTIONS) == {"P1", "P2", "P3", "P4"}
    for text in hss.PRACTICE_CAPTIONS.values():
        assert chr(0x2014) not in text and chr(0x2013) not in text
    assert "turned relative to the original" in hss.PRACTICE_CAPTIONS["P1"]
    assert "slid sideways" in hss.PRACTICE_CAPTIONS["P2"]
    assert "moved, stretched or flattened" in hss.PRACTICE_CAPTIONS["P4"]
    p3 = hss.PRACTICE_CAPTIONS["P3"]
    assert "restyled" in p3 and "closer to the original" in p3
    assert "can go either way" in p3 and "only whether the outlines fit" in p3
    # every picture is tilted by the hidden phi: no caption speaks in absolute terms
    for text in hss.PRACTICE_CAPTIONS.values():
        assert "not tilted" not in text and "is tilted" not in text


def test_practice_captions_are_clean_sentences():
    import re

    for pid, text in hss.PRACTICE_CAPTIONS.items():
        assert text.endswith(".") and "  " not in text, pid
        sentences = re.split(r"(?<=\.) ", text)
        assert len(sentences) <= 3, pid  # two sentences plus, for P3, the rule sentence
        for sentence in sentences:
            assert sentence[0].isupper(), f"{pid}: sentence starts lowercase: {sentence[:30]!r}"


# ids and helpers


def test_panorama_yaw_parsing():
    p = "holicity/perspective/image-v1/2019-04/-53OI-EiQ3lMTA2tjciVkw_LD_133_05_imag.jpg"
    assert hss.pano_of(p) == "-53OI-EiQ3lMTA2tjciVkw"
    assert hss.yaw_pitch_of(p) == (133, 5)
    assert hss.pano_of(p.replace("/", "\\")) == "-53OI-EiQ3lMTA2tjciVkw"
    assert hss.yaw_diff(350, 10) == 20 and hss.yaw_diff(0, 180) == 180 and hss.yaw_diff(90, 90) == 0


# per-crop options


def test_base_options_thresholds_and_presets():
    es = [
        edit("a", preset="pre_noop_reemit", score=0.1, cov=0.9),
        edit("b", preset="pre_noop_reemit", score=0.25, cov=0.9),  # over 0.2, under 0.3
        edit("c", preset="pre_noop_reemit", score=0.1, cov=0.4),  # not covered
        edit("d", preset="chg_stretch_object", score=0.1, cov=0.9),  # not a preserving preset
        edit("e", preset="pre_style_cad_render", score=0.05, cov=0.5),
    ]
    assert {e["pair_id"] for e in hss.base_options(es, 0.2)} == {"a", "e"}
    assert {e["pair_id"] for e in hss.base_options(es, 0.3)} == {"a", "b", "e"}


def test_conflict_option_needs_the_lpips_gap_and_preserved_edits():
    es = [
        edit("x1", preset="pre_style_cad_render", lpips=0.5),
        edit("x2", preset="pre_monochrome_contrast", lpips=0.7),
        edit("y1", preset="pre_noop_reemit", lpips=0.15),
        edit("y2", preset="pre_relight_low_sun_hard", lpips=0.05),
    ]
    o = hss.conflict_option(es, 0.2)
    assert o["strong"]["pair_id"] == "x2" and o["mild"]["pair_id"] == "y2"  # most apart
    assert (
        hss.conflict_option([e for e in es if e["pair_id"] != "x2" and e["pair_id"] != "x1"], 0.2)
        is None
    )
    weak = [edit("x", preset="pre_style_cad_render", lpips=0.39), edit("y", lpips=0.1)]
    assert hss.conflict_option(weak, 0.2) is None  # strong side must reach 0.4
    mild_far = [edit("x", preset="pre_style_cad_render", lpips=0.5), edit("y", lpips=0.21)]
    assert hss.conflict_option(mild_far, 0.2) is None  # mild side must stay under 0.2
    moved = [edit("x", preset="pre_style_cad_render", lpips=0.5, score=0.25), edit("y", lpips=0.1)]
    assert hss.conflict_option(moved, 0.2) is None and hss.conflict_option(moved, 0.3)


def test_s_change_option_same_editor_noop_and_lpips_tiers():
    es = [
        edit("n_a", editor="ed_a", lpips=0.20),
        edit("n_b", editor="ed_b", lpips=0.10),
        edit("c_a", editor="ed_a", preset="chg_stretch_object", score=0.5, lpips=0.22),
        edit("c_b", editor="ed_b", preset="chg_stretch_object", score=0.5, lpips=0.30),
        edit("c_hi", editor="ed_c", preset="chg_stretch_object", score=2.0, lpips=0.1),  # not blind
    ]
    tight = hss.s_change_option(es, "chg_stretch_object", 0.05)
    assert tight["change"]["pair_id"] == "c_a" and tight["noop"]["pair_id"] == "n_a"
    assert tight["dlpips"] == pytest.approx(0.02)
    loose = hss.s_change_option(es[:2] + es[3:4], "chg_stretch_object", 0.05)
    assert loose is None  # c_b vs n_b differ by 0.20
    assert hss.s_change_option(es[:2] + es[3:4], "chg_stretch_object", 0.10) is None
    assert hss.s_change_option(es[:2] + es[3:4], "chg_stretch_object", math.inf) is not None
    assert hss.s_change_option(es, "chg_persp_flatten", math.inf) is None  # wrong preset


def test_s_change_option_requires_reading_and_coverage_gates():
    es = [
        edit("n", editor="ed_a"),
        edit("c", editor="ed_a", preset="chg_stretch_object", score=1.0),  # not under 1.0
    ]
    assert hss.s_change_option(es, "chg_stretch_object", math.inf) is None
    es[1] = edit("c", editor="ed_a", preset="chg_stretch_object", score=0.9, cov=0.4)
    assert hss.s_change_option(es, "chg_stretch_object", math.inf) is None
    es = [
        edit("n", editor="ed_a", score=0.35),
        edit("c", editor="ed_a", preset="chg_stretch_object", score=0.5),
    ]
    assert hss.s_change_option(es, "chg_stretch_object", math.inf) is None  # no-op over 0.3


def test_s_null_option_distinct_editors_and_reference_side():
    es = [
        edit("n_a", editor="ed_a", score=0.20, lpips=0.15),
        edit("n_b", editor="ed_b", score=0.05, lpips=0.17),
        edit("n_c", editor="ed_a", score=0.01, lpips=0.15),  # same editor as n_a
    ]
    o = hss.s_null_option(es, 0.05)
    assert {o["ref"]["editor"], o["other"]["editor"]} == {"ed_a", "ed_b"}
    assert o["ref"]["score"] < o["other"]["score"]  # designated reference = lower reading
    assert hss.s_null_option(es[:1] + es[2:], 0.05) is None  # only one editor
    far = [edit("a", editor="ed_a", lpips=0.1), edit("b", editor="ed_b", lpips=0.3)]
    assert hss.s_null_option(far, 0.05) is None and hss.s_null_option(far, 0.10) is None
    assert hss.s_null_option(far, math.inf) is not None


def test_s_pos_option_needs_clear_displacement_and_a_noop_of_the_same_editor():
    es = [
        edit("n_a", editor="ed_a"),
        edit("c_a", editor="ed_a", preset="chg_persp_flatten", score=12.0, cov=0.35),
        edit("c_b", editor="ed_b", preset="chg_persp_flatten", score=30.0),  # no ed_b no-op
        edit("c_c", editor="ed_a", preset="chg_stretch_object", score=7.9),  # under 8
    ]
    o = hss.s_pos_option(es, ("chg_stretch_object", "chg_persp_flatten"))
    assert o["change"]["pair_id"] == "c_a" and o["noop"]["pair_id"] == "n_a"
    assert hss.s_pos_option(es, ("chg_stretch_object",)) is None
    es[1]["coverage"] = 0.25
    assert hss.s_pos_option(es, ("chg_persp_flatten",)) is None


def test_b_candidates_bins_conflicts_and_exclusions():
    es = [
        edit("a", editor="ed_a", preset="chg_stretch_object", score=0.2, lpips=0.40),
        edit("b", editor="ed_b", preset="chg_stretch_object", score=2.0, lpips=0.10),  # gap 1.8
        edit("c", editor="ed_c", preset="chg_stretch_object", score=15.0, lpips=0.45),  # gap 14.8
        edit("d", editor="ed_a", preset="chg_fog_depth_heavy", score=0.1),
        edit("e", editor="ed_b", preset="chg_fog_depth_heavy", score=20.0),  # fog is excluded
        edit("f", editor="ed_d", preset="chg_stretch_object", score=9.0, cov=0.1),  # coverage gate
        edit(
            "g", editor="ed_e", preset="chg_stretch_object", score=0.3, lpips=0.1
        ),  # gap 0.1: no bin
    ]
    cs = {frozenset((c["A"]["pair_id"], c["B"]["pair_id"])): c for c in hss.b_candidates(es)}
    assert frozenset("ab") in cs and cs[frozenset("ab")]["bin"] == 0
    # a (score 0.2, looks far) is the metric-preferred side; b (looks close) is rejected: conflict
    assert cs[frozenset("ab")]["conflict"] and cs[frozenset("ab")]["margin"] == pytest.approx(0.30)
    assert cs[frozenset("ac")]["bin"] == 2 and not cs[frozenset("ac")]["conflict"]
    assert frozenset("bc") not in cs  # the better side (b, 2.0) is above 0.5
    assert not any("d" in k or "e" in k or "f" in k for k in cs)
    assert not any(k == frozenset("ag") for k in cs)  # a and g differ by only 0.1
    worse_better = [
        edit("p", editor="ed_a", score=0.9, preset="pre_noop_reemit"),
        edit("q", editor="ed_b", score=5.0, preset="pre_noop_reemit"),
    ]
    assert hss.b_candidates(worse_better) == []  # better side above 0.5


def test_anti_margin_sign_and_missing_lpips():
    a = edit("a", score=0.2, lpips=0.5)
    b = edit("b", editor="ed_b", score=2.0, lpips=0.1)
    assert hss.anti_margin(a, b) == pytest.approx(0.4) == pytest.approx(hss.anti_margin(b, a))
    flipped = edit("a", score=0.2, lpips=0.1), edit("b", editor="ed_b", score=2.0, lpips=0.5)
    assert hss.anti_margin(*flipped) == pytest.approx(-0.4)
    assert hss.anti_margin(edit("a", lpips=None), b) == 0.0


# allocator


def test_allocation_on_a_roomy_universe_is_strict(universe70):
    _, info, res = universe70
    assert res["stage"]["name"] == "strict" and res["stage"]["cap"] == 2
    alloc = res["alloc"]
    assert hss.check_allocation(alloc) == []
    assert len(alloc.role_of) == hss.CROPS_NEEDED == 64
    per = Counter(info[c]["pano"] for c in alloc.role_of)
    assert max(per.values()) <= 2  # at most 2 crops per panorama in the whole bundle
    by_block = defaultdict(list)
    for c, (blk, _role) in alloc.role_of.items():
        by_block[blk].append(info[c]["pano"])
    for blk, panos in by_block.items():  # never two crops of a panorama inside one block
        assert len(panos) == len(set(panos)), blk
    counts = Counter(blk for blk, _ in alloc.role_of.values())
    assert counts["S"] == 18 and counts["B"] == 8 and counts["C"] == 6
    assert counts["R"] == 14 and counts["L"] == 8 and counts["PRACTICE"] == 4
    assert counts["PAN"] == len(hss.PAN_LEVELS) == 2
    assert counts["CATCH"] == hss.N_BEND == 4 and hss.N_FOIL == 0  # four bends, no foils


def test_allocation_is_deterministic():
    by_crop, info = synthetic_universe(70)
    a = hss.allocate(by_crop, {k: dict(v) for k, v in info.items()})
    b = hss.allocate(by_crop, {k: dict(v) for k, v in info.items()})
    assert a["alloc"].role_of == b["alloc"].role_of


def test_allocation_relaxes_the_panorama_cap_when_it_must():
    """31 panoramas hold 62 crops at cap 2 but 64 are needed: stage cap3, logged, still valid."""
    by_crop, info = synthetic_universe(31)
    res = hss.allocate(by_crop, info)
    assert res["stage"]["name"] == "cap3" and res["stage"]["cap"] == 3
    tried = {t["stage"]: t for t in res["tried"]}
    assert not tried["strict"]["ok"] and "capacity" in tried["strict"]["why"]
    assert hss.check_allocation(res["alloc"]) == []
    st = hss.alloc_stats(res["alloc"])
    assert st["panoramas_with_3_crops"] >= 2  # at least 64 - 62 crops must be third crops


def test_v4_crops_are_excluded_first_and_admitted_only_to_b_and_s():
    by_crop, info = synthetic_universe(60)  # 180 crops, 90 flagged v4
    flagged = sorted(info)[:90]
    for c in flagged:
        info[c]["v4"] = True
    res = hss.allocate(by_crop, info)
    used = [c for c in res["alloc"].role_of if info[c]["v4"]]
    if used:
        assert all(res["alloc"].role_of[c][0] in ("S", "B") for c in used)
    assert hss.check_allocation(res["alloc"]) == []


def test_allocation_infeasible_everywhere_exits():
    by_crop, info = synthetic_universe(20)  # 60 crops < 64
    with pytest.raises(SystemExit):
        hss.allocate(by_crop, info)


def test_capacity_counts_panoramas_not_crops():
    _, info = synthetic_universe(51)
    assert hss.capacity(info, {"cap": 2, "v4_blocks": ()}) == 102
    assert hss.capacity(info, {"cap": 3, "v4_blocks": ()}) == 153


def test_check_allocation_flags_violations():
    _, info = synthetic_universe(5)
    alloc = hss.Allocator(info, cap=2, v4_blocks=())
    crops = sorted(info)
    alloc.take(crops[0], "R", "R")
    alloc.take(crops[1], "R", "R")  # same panorama, same block
    alloc.take(crops[2], "L", "L")  # third crop of the panorama, cap 2
    bad = hss.check_allocation(alloc)
    assert any("two crops of panorama" in b for b in bad) and any("cap 2" in b for b in bad)


def test_allocator_admissibility_and_preferences():
    _, info = synthetic_universe(3)
    info[sorted(info)[0]]["face"] = True
    alloc = hss.Allocator(info, cap=2, v4_blocks=())
    crops = sorted(info)
    alloc.take(crops[3], "R", "R")
    assert not alloc.admissible(crops[3], "L")  # one role per crop
    assert not alloc.admissible(crops[4], "R")  # same panorama, same block
    assert alloc.admissible(crops[4], "L")
    # a face crop and a crop of an already-used panorama rank behind a clean fresh one
    assert alloc.key(crops[6], "t") < alloc.key(crops[0], "t")  # crops[0] has a face
    assert alloc.key(crops[6], "t") < alloc.key(crops[4], "t")  # panorama of crops[3] is used


def test_allocation_feeds_a_valid_selection(universe70):
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    assert hss.verify_selection(specs) == []
    blocks = Counter(s["block"] for s in specs if s["role"] == "trial")
    # pools in the bundle: R 14 x 7, L 8 x 4, PAN 2, CATCH 4 bends, C 6 x 6, S 12 + 3 + 3
    assert blocks == {"R": 98, "L": 32, "PAN": 2, "CATCH": 4, "C": 36, "S": 18, "B": 8}
    assert sum(1 for s in specs if s["role"] == "practice") == hss.N_PRACTICE == 4
    assert len({s["item_id"] for s in specs}) == len(specs)
    ids = {s["item_id"] for s in specs if s["role"] == "practice"}
    assert ids == {"P1", "P2", "P3", "P4"}


def test_examples_p1_p2_are_mild_p3_is_forward_only_p4_is_the_real_pair(universe70):
    _, _, res = universe70
    specs = {s["item_id"]: s for s in hss.build_specs(res["roles"]) if s["role"] == "practice"}
    assert sorted(sp["order"] for sp in specs.values()) == [1, 2, 3, 4]
    assert [specs[k]["order"] for k in ("P1", "P2", "P3", "P4")] == [1, 2, 3, 4]
    for k in ("P1", "P2"):  # the overlay must read on a natural-looking photo
        assert specs[k]["good"]["edit"]["preset"] in hss.MILD_PRESETS, k
        assert specs[k]["good"]["edit"]["preset"] not in hss.STRONG_PRESETS, k
    assert specs["P1"]["kind"] == "rotation" and specs["P2"]["kind"] == "pan"
    assert abs(specs["P1"]["bad"]["field"]["deg"]) == pytest.approx(
        hss.rotation_for(hss.PRACTICE_LEVEL)["deg"]
    )
    assert specs["P2"]["bad"]["field"]["kind"] == "translate"
    theta = specs["P2"]["bad"]["field"]["theta"]  # horizontal: "slid sideways" is literally true
    assert min(abs(theta), abs(theta - math.pi)) < 1e-6
    p3 = specs["P3"]
    assert p3["kind"] == "conflict" and p3["meta"]["polarity"] == "forward"
    assert p3["good"]["edit"]["preset"] in hss.STRONG_PRESETS and p3["good"]["field"] is None
    assert p3["bad"]["edit"]["preset"] in hss.MILD_PRESETS
    assert p3["bad"]["field"]["kind"] == "rotate"
    p4 = specs["P4"]
    assert p4["kind"] == "real" and p4["correct_kind"] == "ground_truth_noop"
    assert p4["good"]["edit"]["preset"] == hss.NOOP
    assert p4["bad"]["edit"]["preset"] in hss.CHANGE3
    # all four examples sit on different crops, none of them inside a counted trial
    crops = [sp["crop"] for sp in specs.values()]
    assert len(set(crops)) == 4


def test_s_change_slots_cover_the_residues_with_counts_2_1_1(universe70):
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    chg = sorted((s for s in specs if s["kind"] == "change"), key=lambda s: s["meta"]["index"])
    assert [s["meta"]["index"] for s in chg] == list(range(hss.N_S_CHANGE))
    for k in range(hss.N_S_CHANGE // 3):  # each triple holds one item of every preset
        triple = {s["bad"]["edit"]["preset"] for s in chg[3 * k : 3 * k + 3]}
        assert triple == set(hss.CHANGE3)
    for r in range(3):  # a residue class holds the presets 2 / 1 / 1
        cls = Counter(s["bad"]["edit"]["preset"] for s in chg if s["meta"]["index"] % 3 == r)
        assert sorted(cls.values()) == [1, 1, 2]


def test_s_change_slots_keep_presets_balanced_for_every_group(universe70):
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    for g in range(hss.GROUPS):
        its = [s for s in hss.group_items(specs, g) if s["kind"] == "change"]
        assert len(its) == 8  # 2 of 3 residues, 4 items each
        assert sorted(Counter(s["bad"]["edit"]["preset"] for s in its).values()) == [2, 3, 3]


def test_b_items_respect_bins_quotas_and_pair_caps(universe70):
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    bs = [s for s in specs if s["block"] == "B"]
    assert Counter(s["meta"]["bin"] for s in bs) == {"1-3": 2, "3-10": 3, "10-inf": 3}
    conflicts = Counter(s["meta"]["bin"] for s in bs if s["meta"]["appearance_conflict"])
    assert conflicts["1-3"] >= 1 and conflicts["3-10"] >= 1 and conflicts["10-inf"] >= 1
    pairs = Counter(
        tuple(sorted((s["good"]["edit"]["editor"], s["bad"]["edit"]["editor"]))) for s in bs
    )
    assert max(pairs.values()) <= hss.B_MAX_PER_PAIR
    assert len({s["crop"] for s in bs}) == 8
    for s in bs:
        assert s["good"]["edit"]["score"] <= s["bad"]["edit"]["score"]  # designated = lower reading
        assert s["good"]["edit"]["preset"] == s["bad"]["edit"]["preset"] != "chg_fog_depth_heavy"
        assert s["good"]["edit"]["crop"] == s["bad"]["edit"]["crop"]
        assert s["meta"]["tags"] == []


def test_catches_are_four_strong_bends_on_four_scenes_and_no_foils(universe70):
    _, _, res = universe70
    assert hss.N_FOIL == 0 and hss.N_BEND == 4
    assert not res["roles"].get("CF")
    catches = [s for s in hss.build_specs(res["roles"]) if s["block"] == "CATCH"]
    assert len(catches) == 4 and all(s["kind"] == "bend" for s in catches)
    for s in catches:
        f = s["bad"]["field"]
        assert f["kind"] == "bump" and f["level"] == hss.CATCH_BEND_PEAK == 96.0
        assert s["good"]["field"] is None and s["sel"] == hss.sel_fixed()
    assert len({s["crop"] for s in catches}) == 4 and len({s["pano"] for s in catches}) == 4


def test_build_specs_survives_a_roles_dict_without_foils(universe70):
    """The CF loop runs zero times, so the allocator emits no 'CF' key; build_specs must cope."""
    _, _, res = universe70
    roles = {k: v for k, v in res["roles"].items() if k != "CF"}
    assert [s["item_id"] for s in hss.build_specs(roles)] == [
        s["item_id"] for s in hss.build_specs(res["roles"])
    ]


def test_pace_items_are_17_in_every_group_and_only_trials(universe70):
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    assert hss.verify_selection(specs) == []
    for g in range(hss.GROUPS):
        its = hss.group_items(specs, g)
        pace = [s for s in its if s["pace"]]
        assert len(pace) == 17 >= hss.PACE_MIN, g
        by_block = Counter(s["block"] for s in pace)
        assert by_block == {"R": 4, "L": 4, "CATCH": 4, "PAN": 1, "C": 2, "S": 2}, g
    assert all(s["pace"] is False for s in specs if s["role"] == "practice")
    for s in specs:
        if s["role"] != "trial" or not s["pace"]:
            continue
        m = s["meta"]
        assert (
            (s["block"] == "R" and m["rung"] in (16.0, 32.0))
            or (s["block"] == "L" and m["peak"] in (32.0, 64.0))
            or s["block"] == "CATCH"
            or (s["block"] == "PAN" and m["pan_target"] == 32.0)
            or (s["block"] == "C" and m["rung"] == 32.0)
            or (s["block"] == "S" and s["kind"] == "positive")
        )
    # the flag says nothing about the side: pace items sit on both correct placements
    assert {hss.correct_side(s["item_id"], "x") for s in specs if s["pace"]} == {"a", "b"}


def test_verify_selection_flags_a_missing_pace_flag(universe70):
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    for sp in specs:
        sp["pace"] = False
    assert any("pace" in b for b in hss.verify_selection(specs))


def test_conflict_cells_polarity_and_scene_geometry(universe70):
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    cs = [s for s in specs if s["block"] == "C"]
    assert Counter((s["meta"]["rung"], s["meta"]["polarity"]) for s in cs) == {
        (r, p): 6 for r in hss.RUNGS_C for p in hss.POLARITIES
    }
    for s in cs:
        strong = s["meta"]["x"]["preset"] in hss.STRONG_PRESETS
        assert strong and s["meta"]["y"]["preset"] in hss.MILD_PRESETS
        assert s["meta"]["x"]["lpips"] >= 0.4 and s["meta"]["y"]["lpips"] <= 0.2
        if s["meta"]["polarity"] == "forward":
            assert s["good"]["edit"]["preset"] in hss.STRONG_PRESETS  # strong aligned, correct
        else:
            assert s["good"]["edit"]["preset"] in hss.MILD_PRESETS  # mild aligned, correct
        assert s["good"]["field"] is None and s["bad"]["field"]["kind"] == "rotate"


# page, archive


def test_substitute_page_markers():
    tmpl = 'const C = "/*__COLLECTOR__*/"; const V = "v5.0"; const ITEMS = /*__ITEMS__*/;'
    out = hss.substitute_page(tmpl, '[{"tok":"x"}]', "https://c.example/r")
    assert out == 'const C = "https://c.example/r"; const V = "v5.0"; const ITEMS = [{"tok":"x"}];'
    legacy = hss.substitute_page('E="/*__ENDPOINT__*/"; I=/*__ITEMS__*/', "[]", "u")
    assert legacy == 'E="u"; I=[]'
    empty = hss.substitute_page('C="/*__COLLECTOR__*/"; I=/*__ITEMS__*/', "[]", "")
    assert empty == 'C=""; I=[]'  # no collector: the page falls back to the download path
    with pytest.raises(ValueError):
        hss.substitute_page("no markers", "[]", "u")
    assert "<\\/" in hss.substitute_page("I=/*__ITEMS__*/", '["</script>"]', "")


def test_bundle_kind_and_archive(tmp_path):
    root = tmp_path
    b, arch = root / "bundle", root / "bundle_v4_cue_confounded"
    assert hss.bundle_kind(b) == "absent" and hss.archive_existing(b, arch, False) is None
    b.mkdir()
    assert hss.bundle_kind(b) == "empty" and hss.archive_existing(b, arch, False) is None
    assert not b.exists()
    b.mkdir()
    (b / "items.json").write_text(json.dumps([{"id": "item_00", "kind": "real"}]), encoding="utf-8")
    (b / "study.html").write_text("old", encoding="utf-8")
    assert hss.bundle_kind(b) == "v4"
    assert hss.archive_existing(b, arch, False) == str(arch)
    assert not b.exists() and (arch / "study.html").read_text() == "old"
    # a second v4 bundle must not overwrite the archive
    b.mkdir()
    (b / "items.json").write_text(json.dumps([{"id": "item_00"}]), encoding="utf-8")
    with pytest.raises(SystemExit):
        hss.archive_existing(b, arch, False)
    # a v5 bundle needs --force and is moved aside, never deleted
    (b / "items.json").write_text(json.dumps([{"tok": "a" * 12}]), encoding="utf-8")
    assert hss.bundle_kind(b) == "v5"
    with pytest.raises(SystemExit):
        hss.archive_existing(b, arch, False)
    moved = hss.archive_existing(b, arch, True)
    assert moved and Path(moved).exists() and not b.exists()
    b.mkdir()
    (b / "junk.txt").write_text("x", encoding="utf-8")
    assert hss.bundle_kind(b) == "other"
    with pytest.raises(SystemExit):
        hss.archive_existing(b, arch, False)


def test_v4_crops_reads_the_pair_ids_of_v4_items(tmp_path, monkeypatch):
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    items = [
        {"meta": {"pair_id_A": "p1", "pair_id_B": "p2"}},
        {"meta": {"base": {"pair_id": "p3"}, "x": {"pair_id": "p4"}, "y": {"pair_id": "p5"}}},
        {"meta": {"explain": "text"}},
    ]
    (bundle / "items.json").write_text(json.dumps(items), encoding="utf-8")
    monkeypatch.setattr(hss, "BUNDLE", bundle)
    monkeypatch.setattr(hss, "BUNDLE_V4_ARCHIVE", tmp_path / "none")
    inputs = {"p1": "c1", "p2": "c2", "p3": "c3", "p4": "c3", "p5": "c4", "p9": "c9"}
    assert hss.v4_crops(inputs) == {"c1", "c2", "c3", "c4"}
    (bundle / "items.json").write_text(json.dumps([{"tok": "a" * 12}]), encoding="utf-8")
    assert hss.v4_crops(inputs) == set()  # a v5 items.json is not v4


# mini end-to-end build with a fake loader


class FakeLoader:
    def __init__(self, root=None, maxsize=0):
        self._cache = {}

    def frame(self, rel):
        if rel not in self._cache:
            self._cache[rel] = noise_frame(hss.hint(rel, 6))
        return self._cache[rel]


@pytest.fixture
def mini_build(tmp_path, universe70, monkeypatch):
    _, info, res = universe70
    specs = hss.build_specs(res["roles"])
    pick = []
    seen = set()
    for s in specs:
        k = (s["block"], s["kind"], s["role"], s["meta"].get("polarity"))
        if k not in seen:
            seen.add(k)
            pick.append(s)
    pick += [s for s in specs if s["role"] == "practice" and s not in pick]
    tmpl = tmp_path / "page.html"
    tmpl.write_text(
        'const COLLECTOR = "/*__COLLECTOR__*/"; const ITEMS = /*__ITEMS__*/;', encoding="utf-8"
    )
    monkeypatch.setattr(hss, "Loader", FakeLoader)
    monkeypatch.setattr(hss, "PAGE_TEMPLATE", tmpl)
    monkeypatch.setattr(hss, "PNG_LEVEL", 1)
    plan = {
        "specs": pick,
        "result": res,
        "stats": {"manifest_rows": 0, "scored": 0, "scored_square": 0, "checkpoint": "ck"},
        "v4": set(),
        "info": info,
    }
    out, key = tmp_path / "out" / "bundle", tmp_path / "out" / "key.json"
    hss.build(plan, "unit-salt", out, key, "https://c.example/r", force=False)
    return out, key, pick


def test_mini_build_writes_an_opaque_bundle_and_a_key(mini_build):
    out, key_path, pick = mini_build
    items = json.loads((out / "items.json").read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert len(items) == len(pick) == len(key["items"])
    assert hss.check_opacity(items) == []
    assert key_path.resolve() not in {p.resolve() for p in out.rglob("*")}
    assert not (out / "key_v5.json").exists()
    assert [i["tok"] for i in items] == sorted(i["tok"] for i in items)
    page = (out / "study.html").read_text(encoding="utf-8")
    assert "https://c.example/r" in page and items[0]["tok"] in page
    assert (out / "index.html").read_text(encoding="utf-8") == page
    assert (out / "robots.txt").read_text(encoding="utf-8").startswith("User-agent: *")
    assert key["build"]["salt"] == "unit-salt" and key["build"]["stratum_map"]
    for tok, rec in key["items"].items():
        assert tok == hss.token(rec["item_id"], "unit-salt")
        for name, rel in rec["files"].items():
            im = cv2.imread(str(out / rel), cv2.IMREAD_UNCHANGED)
            assert im.shape[:2] == (416, 416)
            assert key["build"]["md5"][rel] == hss.md5_file(out / rel)
            assert name in ("o", "a", "b")
        assert set(rec["files"]) == {"o", "a", "b"}  # no e.png overlay in the v5.2 final
        assert not (out / "t" / tok / "e.png").exists()
        assert rec["correct"] in ("a", "b") and rec["tags"] == []
        assert rec["served_score_a"] is None and rec["served_cov_b"] is None
    consts = key["build"]["constants"]
    assert consts["TRIALS_PER_RATER"] == 50 and consts["N_PRACTICE"] == 4
    assert consts["EXPECTED_BLOCKS"]["S"] == 12 and consts["EXPECTED_BLOCKS"]["B"] == 4
    assert consts["PAN_LEVELS"] == [16.0, 32.0]
    assert key["build"]["version"] == hss.BUILDER_VERSION == "v5.2"
    assert consts["N_FOIL"] == 0 and consts["N_BEND"] == 4 and consts["N_C"] == 6
    assert consts["N_S_CHANGE"] == 12 and consts["N_S_NULL"] == 3 and consts["N_S_POS"] == 3
    assert consts["S_PER_RATER"] == {"change": 8, "null": 2, "positive": 2}
    assert consts["PHI_RANGE"] == [3.0, 3.7]
    by_tok = {i["tok"]: i for i in items}
    for tok, rec in key["items"].items():  # the public pace flag equals the key's
        if rec["role"] == "trial":
            assert by_tok[tok]["pace"] is rec["pace"]
        else:
            assert "pace" not in by_tok[tok]
    assert key["build"]["md5"]["items.json"] == hss.md5_file(out / "items.json")


def test_mini_build_constructed_sides_match_the_recorded_truth(mini_build):
    out, key_path, _ = mini_build
    key = json.loads(key_path.read_text(encoding="utf-8"))
    loader = FakeLoader()
    checked = 0
    for rec in key["items"].values():
        if rec["kind"] != "rotation" or rec["block"] != "R":
            continue
        base = rec["base"]
        frame = loader.frame(base["out"])
        phi = rec["phi_deg"]
        good = cv2.imread(str(out / rec["files"][rec["correct"]]))[..., ::-1]
        other = "b" if rec["correct"] == "a" else "a"
        test = cv2.imread(str(out / rec["files"][other]))[..., ::-1]
        assert np.array_equal(good, hss.rotate_by(frame, phi))
        assert np.array_equal(test, hss.render(frame, rec["params"]["bad"], phi))
        assert rec["inj_med_refpx"] == pytest.approx(rec["rung"], rel=2e-3)
        assert rec["a_is"][rec["correct"]] == "reference"
        checked += 1
    assert checked >= 1


def test_mini_build_refuses_to_overwrite_a_key_or_a_bundle(mini_build, tmp_path):
    out, key_path, pick = mini_build
    plan = {"specs": pick[:1], "result": {"alloc": None}, "stats": {}, "v4": set(), "info": {}}
    with pytest.raises(SystemExit):
        hss.build(plan, "s2", tmp_path / "other" / "bundle", key_path, "u", force=False)
    with pytest.raises(SystemExit):
        hss.build(plan, "s2", out, tmp_path / "other" / "key.json", "u", force=False)


def test_page_only_rebuilds_only_the_pages(mini_build, tmp_path, monkeypatch):
    out, key_path, _ = mini_build
    before = {p: hss.md5_file(p) for p in (out / "t").rglob("*.png")}
    items_before = (out / "items.json").read_bytes()
    tmpl = tmp_path / "page2.html"
    tmpl.write_text('C="/*__COLLECTOR__*/"; I=/*__ITEMS__*/; V="v5.0b"', encoding="utf-8")
    monkeypatch.setattr(hss, "PAGE_TEMPLATE", tmpl)
    hss.page_only(out, key_path, "https://other.example/c")
    assert 'V="v5.0b"' in (out / "study.html").read_text(encoding="utf-8")
    assert "https://other.example/c" in (out / "index.html").read_text(encoding="utf-8")
    assert {p: hss.md5_file(p) for p in (out / "t").rglob("*.png")} == before
    assert (out / "items.json").read_bytes() == items_before
    key = json.loads(key_path.read_text(encoding="utf-8"))
    assert key["build"]["page_md5"]["study.html"] == hss.md5_file(out / "study.html")
    assert key["build"]["collector"] == "https://other.example/c"
    with pytest.raises(SystemExit):
        hss.page_only(out.parent / "missing", key_path, "u")


def test_build_is_deterministic_given_the_salt(tmp_path, universe70, monkeypatch):
    _, info, res = universe70
    specs = hss.build_specs(res["roles"])[:6]
    tmpl = tmp_path / "page.html"
    tmpl.write_text("I=/*__ITEMS__*/;", encoding="utf-8")
    monkeypatch.setattr(hss, "Loader", FakeLoader)
    monkeypatch.setattr(hss, "PAGE_TEMPLATE", tmpl)
    monkeypatch.setattr(hss, "PNG_LEVEL", 1)
    plan = {"specs": specs, "result": res, "stats": {}, "v4": set(), "info": info}
    outs = []
    for n in (1, 2):
        out, key = tmp_path / f"o{n}" / "bundle", tmp_path / f"o{n}" / "key.json"
        hss.build(plan, "same-salt", out, key, "", force=False)
        outs.append((out, json.loads(key.read_text(encoding="utf-8"))))
    assert outs[0][1]["build"]["md5"] == outs[1][1]["build"]["md5"]
    assert {k: v["correct"] for k, v in outs[0][1]["items"].items()} == {
        k: v["correct"] for k, v in outs[1][1]["items"].items()
    }


# size cue, bend balancing


def test_pad_png_keeps_the_pixels_and_grows_the_file():
    img = noise_frame(9)[:64, :64]
    data = hss.encode_png(img)
    for extra in (1, 17, 300, 5000):
        padded = hss.pad_png(data, extra, "seed")
        assert (
            len(padded) - len(data) >= min(extra, 17)
            if extra < 17
            else len(padded) - len(data) >= extra
        )
        back = cv2.imdecode(np.frombuffer(padded, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]
        assert np.array_equal(back, img)
    assert hss.pad_png(data, 0, "seed") == data
    assert hss.pad_png(data, 500, "a") != hss.pad_png(data, 500, "b")
    assert hss.pad_png(data, 500, "a") == hss.pad_png(data, 500, "a")
    with pytest.raises(ValueError):
        hss.pad_png(b"not a png at all, just bytes", 100, "s")


def test_encode_png_is_deterministic():
    img = noise_frame(1)[:32, :32]
    assert hss.encode_png(img) == hss.encode_png(img)


@pytest.mark.parametrize("good,bad", [(1000, 5000), (5000, 1000), (3000, 3100), (2000, 2000)])
@pytest.mark.parametrize("good_larger", [True, False])
def test_order_pads_force_the_wanted_order_by_the_margin(good, bad, good_larger):
    pg, pb = hss.order_pads(good, bad, good_larger, 400)
    assert pg >= 0 and pb >= 0 and (pg == 0 or pb == 0)
    diff = (good + pg) - (bad + pb)
    assert (diff >= 400) if good_larger else (diff <= -400)


def test_size_signs_are_balanced_in_every_latin_row(universe70):
    _, _, res = universe70
    specs = hss.build_specs(res["roles"])
    rows = defaultdict(list)
    for sp in specs:
        if sp["size_sign"]:
            rows[(sp["block"], sp["meta"].get("latin_row", 0))].append(sp["size_sign"])
    assert {k[0] for k in rows} == {"R", "L", "PAN", "CATCH"}
    assert all(abs(sum(v)) <= 1 for v in rows.values())
    assert sum(len(v) for v in rows.values()) == 98 + 32 + 2 + 4
    # every group sees exactly one R row and one L row, so its R and L trials are balanced too
    for g in range(hss.GROUPS):
        its = hss.group_items(specs, g)
        for blk in ("R", "L"):
            signs = [s["size_sign"] for s in its if s["block"] == blk]
            assert abs(sum(signs)) <= 1
    assert all(sp["size_sign"] is None for sp in specs if sp["block"] in ("C", "S", "B"))


def test_balance_bend_directions_is_deterministic_and_does_not_worsen(universe70):
    _, _, res = universe70
    reports = []
    fields = []
    for _ in range(2):
        specs = hss.build_specs(res["roles"])
        before = {sp["item_id"]: sp["bad"]["field"]["theta"] for sp in specs if sp["block"] == "L"}
        rep = hss.balance_bend_directions(specs, FakeLoader())
        reports.append(rep)
        fields.append(
            {sp["item_id"]: sp["bad"]["field"]["theta"] for sp in specs if sp["block"] == "L"}
        )
    assert reports[0] == reports[1] and fields[0] == fields[1]
    rep = reports[0]
    dev = lambda v: max(abs(x - 0.5) for x in v)  # noqa: E731
    assert dev(rep["sign_accuracy_after_balancing"]) <= dev(rep["sign_accuracy_before_balancing"])
    assert rep["scenes"] == 8 and len(rep["flips"]) == 8
    flipped = {iid for iid, th in fields[0].items() if th != before[iid]}
    assert len(flipped) == 4 * sum(rep["flips"])
    for iid in flipped:
        assert fields[0][iid] == pytest.approx(hss.flipped_theta(before[iid]))


def test_flipped_theta_is_pi_apart():
    for th in (0.0, 1.0, 3.0, 6.2):
        f = hss.flipped_theta(th)
        assert 0 <= f < 2 * math.pi
        assert abs(((f - th + math.pi) % (2 * math.pi)) - math.pi) < 1e-3 or abs(f - th) > 3.1


def test_mini_build_size_order_matches_the_assignment(mini_build):
    out, key_path, _pick = mini_build
    key = json.loads(key_path.read_text(encoding="utf-8"))
    checked = 0
    for rec in key["items"].values():
        if not rec["size_sign"]:
            continue
        other = "b" if rec["correct"] == "a" else "a"
        sg = (out / rec["files"][rec["correct"]]).stat().st_size
        sb = (out / rec["files"][other]).stat().st_size
        assert (sg - sb) * rec["size_sign"] >= 300
        assert set(rec["png_pad_bytes"]) == {"a", "b"}
        checked += 1
    assert checked >= 3
