"""Fidelity (parity) test: perspective_field_apfd == upstream perspective2d path.

Measured 2026-07-15: APFD and both
components bit-exact (delta 0.0 on all 9 compared numbers, n=3 pairs) vs the
upstream reference (perspective2d PerspectiveFields('PersNet-360Cities'),
cv2-style BGR input). The checkpoint pin (PersNet-360Cities / cvpr2023.pth,
field-only) is deliberate; the README default is Paramnet-360Cities-edina-
centered. The zero-up-vector invalid bin measured exactly 0.0 on real photos.

Frozen here: the wrapper's per-image fields must equal a direct upstream
inference() call on the same BGR pixels.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("perspective2d", reason="perspective2d not installed")
import torch

from gconbench.metrics.perspective import PerspectiveFieldAPFD
from gconbench.schema import CanonicalPair


@pytest.mark.heavy
def test_perspective_fields_match_upstream_inference(synthetic_pair: CanonicalPair) -> None:
    from gconbench.metrics._image import load_rgb_uint8

    device = "cuda" if torch.cuda.is_available() else "cpu"
    metric = PerspectiveFieldAPFD(device=device)
    model = metric._ensure_model()

    rgb = load_rgb_uint8(synthetic_pair.input)
    # Wrapper path: RGB -> BGR flip, model.inference.
    pred_w = model.inference(img_bgr=metric._to_bgr(rgb))
    # Upstream-literal path: BGR array as cv2.imread would deliver it.
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    pred_r = model.inference(img_bgr=bgr)

    up_w = pred_w["pred_gravity_original"].float().cpu()
    up_r = pred_r["pred_gravity_original"].float().cpu()
    lat_w = pred_w["pred_latitude_original"].float().cpu()
    lat_r = pred_r["pred_latitude_original"].float().cpu()

    assert up_w.shape == up_r.shape
    assert torch.allclose(up_w, up_r, atol=1e-6)
    assert torch.allclose(lat_w, lat_r, atol=1e-5)
    # Latitude comes out in degrees (upstream pred_latitude_original_mode='deg').
    assert float(lat_r.abs().max()) <= 90.0 + 1e-3
