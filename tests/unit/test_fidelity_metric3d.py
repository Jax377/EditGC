"""Fidelity (parity) test: Metric3D _predict == upstream canonical protocol.

Upstream Metric3D v2 defines one inference
protocol (hubconf.py __main__ demo, same as mono/utils/do_test.py): keep-ratio
resize to fit inside (616, 1064) (cv2.INTER_LINEAR, may upscale), center-pad to
exactly (616, 1064) with the ImageNet mean, normalize, model.inference, un-pad,
bilinear-upsample depth to the original size. The old wrapper skipped all of it
(native resolution capped at 1064 long side), which additionally made the
backbone silently re-stretch non-multiple-of-14 inputs, a second resample the
canonical path never triggers.

Measured 2026-07-15 (vit_large, cuda, 2 multilum pairs): the protocol skip
moved metric3d_depth_consistency by -32% / +6% and metric3d_normal_consistency
by +2.5% / -0.1% vs the canonical-protocol reference. Audit A's "very
resize-sensitive" flag was this divergence.

This test pins the wrapper's per-image maps to an inline reference
implementation of the upstream protocol on the same pixels and the same loaded
backbone. Heavy + CUDA-only (Metric3D hub model builds CUDA buffers).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gconbench.metrics.metric3d import (
    _IMAGENET_MEAN,
    _IMAGENET_STD,
    Metric3DNormalConsistency,
)
from gconbench.schema import CanonicalPair

# Uses the surviving Metric3DNormalConsistency (panel); it shares _Metric3DBase.
# _predict verbatim with the removed depth-consistency class and the *_vs_gt
# tools, so this pins the canonical-protocol fix for the whole backbone.

_INPUT_SIZE = (616, 1064)  # upstream hubconf.py L157 (ViT models)


def _upstream_predict(model, rgb_origin: np.ndarray):
    """Upstream hubconf __main__ steps 2-8 (resize-fit, mean-pad, normalize,
    inference, un-pad, upsample depth to original size), on given RGB uint8."""
    import cv2

    h, w = rgb_origin.shape[:2]
    scale = min(_INPUT_SIZE[0] / h, _INPUT_SIZE[1] / w)
    rgb = cv2.resize(rgb_origin, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
    ph, pw = rgb.shape[:2]
    pad_h, pad_w = _INPUT_SIZE[0] - ph, _INPUT_SIZE[1] - pw
    pad_h_half, pad_w_half = pad_h // 2, pad_w // 2
    rgb = cv2.copyMakeBorder(
        rgb,
        pad_h_half,
        pad_h - pad_h_half,
        pad_w_half,
        pad_w - pad_w_half,
        cv2.BORDER_CONSTANT,
        value=list(_IMAGENET_MEAN),
    )
    pad_info = [pad_h_half, pad_h - pad_h_half, pad_w_half, pad_w - pad_w_half]

    mean = torch.tensor(_IMAGENET_MEAN).float()[:, None, None]
    std = torch.tensor(_IMAGENET_STD).float()[:, None, None]
    x = torch.from_numpy(rgb.transpose((2, 0, 1)).copy()).float()
    x = torch.div((x - mean), std)[None].cuda()

    with torch.no_grad():
        pred_depth, _conf, out = model.inference({"input": x})

    depth = pred_depth.squeeze()
    depth = depth[
        pad_info[0] : depth.shape[0] - pad_info[1],
        pad_info[2] : depth.shape[1] - pad_info[3],
    ]
    depth = torch.nn.functional.interpolate(depth[None, None], (h, w), mode="bilinear").squeeze()

    normal = out["prediction_normal"][:, :3].squeeze(0)
    normal = normal[
        :,
        pad_info[0] : normal.shape[1] - pad_info[1],
        pad_info[2] : normal.shape[2] - pad_info[3],
    ]
    return depth, normal


@pytest.mark.heavy
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Metric3D is CUDA-only")
def test_metric3d_predict_matches_upstream_protocol(synthetic_pair: CanonicalPair) -> None:
    from gconbench.metrics._image import load_rgb_uint8
    from gconbench.metrics.metric3d import _load_backbone

    metric = Metric3DNormalConsistency(device="cuda")
    depth_w, normal_w = metric._predict(synthetic_pair.input)

    rgb = load_rgb_uint8(synthetic_pair.input)
    model = _load_backbone(metric._variant, "cuda")
    depth_r, normal_r = _upstream_predict(model, rgb)

    assert depth_w.shape == depth_r.shape, (
        f"wrapper depth grid {tuple(depth_w.shape)} != upstream-protocol grid "
        f"{tuple(depth_r.shape)} (canonical resize/pad/un-pad/upsample skipped?)"
    )
    assert torch.allclose(depth_w.float(), depth_r.float(), rtol=1e-4, atol=1e-4)
    assert normal_w.shape == normal_r.shape
    assert torch.allclose(normal_w.float(), normal_r.float(), rtol=1e-4, atol=1e-4)
