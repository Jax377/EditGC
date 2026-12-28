"""Tests for the spike-in battery construction (scripts/geowarp_spikein.py).

CPU-only, synthetic fixtures: verify that the injected displacement fields are
exactly what the battery claims to inject (magnitudes in ref-px), that the
resampler actually moves content by those amounts, and that recolor spikes are
geometry-identical by construction. No model, no GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import geowarp_spikein as gs

W, H = 640, 480  # non-square on purpose: ref-px conversion is anisotropic


def spikes_by_id(pair_id: str) -> dict[str, gs.Spike]:
    return {s.spike_id: s for s in gs.battery(pair_id)}


def dot_image(x: int, y: int) -> np.ndarray:
    img = np.full((H, W, 3), 32, np.uint8)
    img[y - 2 : y + 3, x - 2 : x + 3] = 255
    return img


def dot_pos(img: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(img[..., 0] > 128)
    return float(xs.mean()), float(ys.mean())


def test_battery_deterministic_and_complete():
    a, b = gs.battery("18405f56b57ba596"), gs.battery("18405f56b57ba596")
    assert [s.spike_id for s in a] == [s.spike_id for s in b]
    assert all(x.params == y.params for x, y in zip(a, b, strict=True))
    ids = [s.spike_id for s in a]
    assert ids[0] == "baseline" and len(ids) == len(set(ids))
    fams = {s.family for s in a}
    assert fams == {"none", "global", "local", "recolor"}
    other = gs.battery("b8f915abae01c32b")
    t_a = next(s for s in a if s.spike_id.startswith("translate"))
    t_o = next(s for s in other if s.spike_id.startswith("translate"))
    assert t_a.params["theta"] != t_o.params["theta"]


def test_translation_field_stats_exact():
    s = spikes_by_id("aa")["translate_08.0"]
    dx, dy = gs.forward_field(s, W, H)
    st = gs.field_stats(dx, dy, W, H)
    # a translation of 8 ref-px has magnitude exactly 8 ref-px everywhere
    assert float(st["inj_med_refpx"]) == pytest.approx(8.0, abs=1e-3)
    assert float(st["inj_p90_refpx"]) == pytest.approx(8.0, abs=1e-3)
    assert float(st["inj_frac_gt1refpx"]) == 1.0
    assert float(st["inj_frac_gt3refpx"]) == 1.0
    lvl1 = spikes_by_id("aa")["translate_01.0"]
    st1 = gs.field_stats(*gs.forward_field(lvl1, W, H), W, H)
    assert float(st1["inj_frac_gt3refpx"]) == 0.0


def test_translate_remap_moves_content():
    s = spikes_by_id("aa")["translate_16.0"]
    th = s.params["theta"]
    exp_dx = 16.0 * np.cos(th) * W / gs.REFPX
    exp_dy = 16.0 * np.sin(th) * H / gs.REFPX
    out = gs.apply_spike(dot_image(W // 2, H // 2), s)
    x, y = dot_pos(out)
    assert x - W // 2 == pytest.approx(exp_dx, abs=0.75)
    assert y - H // 2 == pytest.approx(exp_dy, abs=0.75)


def test_rotation_inverse_is_exact():
    s = gs.Spike("rotate_2.0", "global", {"kind": "rotate", "deg": 2.0})
    a = np.deg2rad(2.0)
    x0, y0 = W // 2 + 150, H // 2 - 80
    cx, cy = (W - 1) / 2, (H - 1) / 2
    ex = cx + (x0 - cx) * np.cos(a) - (y0 - cy) * np.sin(a)
    ey = cy + (x0 - cx) * np.sin(a) + (y0 - cy) * np.cos(a)
    x, y = dot_pos(gs.apply_spike(dot_image(x0, y0), s))
    assert x == pytest.approx(ex, abs=0.75) and y == pytest.approx(ey, abs=0.75)
    # forward field agrees with the analytic displacement at that pixel
    dx, dy = gs.forward_field(s, W, H)
    assert dx[y0, x0] == pytest.approx(ex - x0, abs=0.05)
    assert dy[y0, x0] == pytest.approx(ey - y0, abs=0.05)


def test_scale_center_fixed_point():
    s = gs.Spike("scale_1.05", "global", {"kind": "scale", "s": 1.05})
    dx, dy = gs.forward_field(s, W, H)
    cx, cy = (W - 1) // 2, (H - 1) // 2
    assert abs(dx[cy, cx]) < 0.1 and abs(dy[cy, cx]) < 0.1
    x0 = W - 40
    assert dx[cy, x0] == pytest.approx((x0 - (W - 1) / 2) * 0.05, abs=0.05)


def test_local_bump_is_local():
    s = spikes_by_id("aa")["local_16.0"]
    dx, dy = gs.forward_field(s, W, H)
    st = gs.field_stats(dx, dy, W, H)
    # the bump moves its center by ~the peak level but leaves the median ~0
    assert float(st["inj_med_refpx"]) < 1.0
    assert 0.0 < float(st["inj_frac_gt1refpx"]) < 0.5
    bx, by = int(s.params["cx"] * (W - 1)), int(s.params["cy"] * (H - 1))
    peak = np.sqrt((dx[by, bx] * gs.REFPX / W) ** 2 + (dy[by, bx] * gs.REFPX / H) ** 2)
    assert peak == pytest.approx(16.0, rel=0.02)
    # corners untouched
    corner = np.sqrt(dx[0, 0] ** 2 + dy[0, 0] ** 2)
    assert corner < 0.05


def test_recolor_changes_pixels_not_geometry():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    for sid in ("recolor_hue120", "recolor_chanswap", "recolor_gammagain"):
        s = spikes_by_id("aa")[sid]
        out = gs.apply_spike(img, s)
        assert out.shape == img.shape
        assert np.abs(out.astype(int) - img.astype(int)).mean() > 10  # strong
        dx, dy = gs.forward_field(s, W, H)
        assert not dx.any() and not dy.any()
    swapped = gs.apply_spike(img, spikes_by_id("aa")["recolor_chanswap"])
    assert np.array_equal(swapped[..., 0], img[..., 1])
    assert np.array_equal(swapped[..., 2], img[..., 0])


def test_baseline_is_identity():
    img = dot_image(100, 100)
    s = spikes_by_id("aa")["baseline"]
    assert gs.apply_spike(img, s) is img
    st = gs.field_stats(*gs.forward_field(s, W, H), W, H)
    assert float(st["inj_med_refpx"]) == 0.0
