"""RoMa v2 backend of the GeoWarp sensitivity instruments (scripts/geowarp_sens_v2.py).

Part 1 (pure torch, fast): the converter from v2 ``match()`` outputs to the v1 layout on the
560 coarse grid, checked on synthetic tensors through ``geowarp_sens_common.maps_from_match``
so the convention the instruments consume is the one tested: displacement = matched minus
own grid in normalized [-1, 1] units (x then y), certainty in [0, 1], hole = cert <= 0.5.

Part 2 (slow, CPU): the real romav2 model through the isolated-venv bridge on a synthetic
textured image. Identity pair -> displacement ~0 and coverage ~1; B = A rolled right by
10 px -> A->B displacement +2*10/W in x and B->A -2*10/W, away from the wrap-around columns.
Skipped cleanly when the romav2 venv (external/venvs/romav2) or the weights are absent.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import geowarp_sens_common as common  # noqa: E402
import geowarp_sens_v2 as v2  # noqa: E402

N = 1280  # v2's native output grid for the default "precise" setting


def _v2_like(shift_x: float = 0.0, shift_y: float = 0.0, n: int = N, overlap: float = 1.0):
    """Synthetic v2 outputs: warp_AB = grid + shift, warp_BA = grid - shift, constant overlap."""
    g = v2.normalized_grid(n, n)
    s = torch.tensor([shift_x, shift_y])
    ov = torch.full((1, n, n, 1), overlap)
    return g + s, ov, g - s, ov.clone()


def _maps(*args, **kw):
    warp, cert = v2.v2_to_v1_layout(*args, **kw)
    assert warp.shape == (1, 560, 1120, 4) and cert.shape == (1, 560, 1120)
    return common.maps_from_match(warp, cert)


def test_identity_gives_zero_displacement_full_coverage():
    m = _maps(*_v2_like(0.0, 0.0))
    for h in ("ab", "ba"):
        assert np.abs(m[f"disp_{h}"]).max() < 1e-6
        assert (m[f"cert_{h}"] > 0.5).mean() == pytest.approx(1.0)


def test_shift_sign_and_magnitude_both_halves():
    # content moved right/down in B: A->B displacement is +shift, B->A is -shift
    m = _maps(*_v2_like(0.0133, -0.004), oob=False)
    for h, sign in (("ab", 1.0), ("ba", -1.0)):
        d = m[f"disp_{h}"]
        assert d[..., 0].mean() == pytest.approx(sign * 0.0133, abs=1e-6)
        assert d[..., 1].mean() == pytest.approx(sign * -0.004, abs=1e-6)


def test_cert_is_the_overlap_not_a_logit():
    m = _maps(*_v2_like(0.0, 0.0, overlap=0.3))
    assert m["cert_ab"].max() == pytest.approx(0.3, abs=1e-6)
    assert (m["cert_ab"] > 0.5).sum() == 0  # all hole


def test_hole_region_survives_resampling():
    warp_ab, ov_ab, warp_ba, ov_ba = _v2_like(0.0, 0.0)
    ov_ab[:, 320:640, 640:960, :] = 0.0  # 320x320 of 1280x1280 = 6.25% of the frame
    m = _maps(warp_ab, ov_ab, warp_ba, ov_ba)
    hole = (m["cert_ab"] <= 0.5).mean()
    assert hole == pytest.approx(0.25 * 0.25, abs=0.004)
    assert (m["cert_ba"] <= 0.5).sum() == 0


def test_oob_rule_matches_v1():
    # v1 sets certainty 0 where the warp leaves [-1, 1] and clamps the warp
    warp_ab, ov_ab, warp_ba, ov_ba = _v2_like(0.5, 0.0)
    on = _maps(warp_ab, ov_ab, warp_ba, ov_ba, oob=True)
    off = _maps(warp_ab, ov_ab, warp_ba, ov_ba, oob=False)
    # right quarter of A maps outside the frame in B (x + 0.5 > 1 for x > 0.5)
    assert (on["cert_ab"] <= 0.5).mean() == pytest.approx(0.25, abs=0.005)
    assert (off["cert_ab"] <= 0.5).mean() == 0.0
    assert on["disp_ab"][..., 0].max() <= 0.5 + 1e-6


def test_confident_displacement_not_polluted_by_unconfident_garbage():
    warp_ab, ov_ab, warp_ba, ov_ba = _v2_like(0.0, 0.0)
    warp_ab[:, :, 640:, 0] += 0.5  # right half: garbage warp ...
    ov_ab[:, :, 640:, :] = 0.0  # ... flagged unconfident
    m = _maps(warp_ab, ov_ab, warp_ba, ov_ba, oob=False)
    conf = m["cert_ab"] > 0.5
    assert np.abs(m["disp_ab"][..., 0][conf]).max() < 1e-4


# real model


def _romav2_importable() -> bool:
    py = v2.WORKER_PYTHON
    if not py.is_file():
        return False
    r = subprocess.run([str(py), "-c", "import romav2"], capture_output=True, timeout=120)
    return r.returncode == 0


def _textured(h: int = 768, w: int = 1024, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(140):  # coloured rectangles and discs give corners and edges
        c = rng.uniform(0, 255, 3)
        if rng.random() < 0.5:
            y0, x0 = rng.integers(0, h - 40), rng.integers(0, w - 40)
            img[y0 : y0 + rng.integers(20, 160), x0 : x0 + rng.integers(20, 200)] = c
        else:
            cy, cx, r = rng.integers(0, h), rng.integers(0, w), rng.integers(10, 80)
            img[(yy - cy) ** 2 + (xx - cx) ** 2 < r * r] = c
    img += rng.normal(0, 6, img.shape)  # fine texture so every patch is matchable
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


@pytest.mark.heavy
def test_real_v2_identity_and_roll_convention_cpu():
    if not _romav2_importable():
        pytest.skip("romav2 venv not available (external/venvs/romav2)")
    bridge = v2.V2Bridge("cpu")
    try:
        a = _textured()
        arr = np.asarray(a)
        w_px = arr.shape[1]
        shift = 10
        b = Image.fromarray(np.roll(arr, shift, axis=1))  # content moves right by 10 px

        warp, cert = bridge.match(a, a, "cpu")
        m = common.maps_from_match(warp, cert)
        for h in ("ab", "ba"):
            conf = m[f"cert_{h}"] > 0.5
            assert conf.mean() > 0.98
            assert (
                np.median(np.linalg.norm(m[f"disp_{h}"], axis=-1)[conf]) < 0.001
            )  # < 0.6 coarse px
        assert bridge.last_info["native"] == [N, N]

        warp, cert = bridge.match(a, b, "cpu")
        m = common.maps_from_match(warp, cert)
        want = 2.0 * shift / w_px  # normalized units
        for h, sign in (("ab", 1.0), ("ba", -1.0)):
            conf = m[f"cert_{h}"] > 0.5
            cols = np.zeros_like(conf)
            cols[:, 80:-80] = True  # away from the wrap-around band
            sel = conf & cols
            assert sel.mean() > 0.5
            assert np.median(m[f"disp_{h}"][..., 0][sel]) == pytest.approx(sign * want, abs=0.001)
            assert abs(np.median(m[f"disp_{h}"][..., 1][sel])) < 0.001
    finally:
        bridge.close()
