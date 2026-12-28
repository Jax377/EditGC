"""Fidelity (parity) test: depth_anything_v2_consistency == HF model-card path.

The wrapper loads the OFFICIAL HF conversion
(depth-anything/Depth-Anything-V2-Large-hf) exactly as its model card documents
(AutoImageProcessor + AutoModelForDepthEstimation). Established 2026-07-15:
wrapper vs model-card-literal reference BIT-EXACT on 4/4 multilum pairs
(e.g. nRMSE 0.09307170659303665 on both paths).

The processor config pins the original repo's protocol (518 keep-aspect-ratio
resize, ensure_multiple_of=14, bicubic, ImageNet norm); HF's "scale as little
as possible" rule coincides with the repo's "lower_bound" rule for every image
with min side >= 518 (all benchmark data). The second hop (HF weight conversion
vs the original .pth) is asserted by the upstream org, not re-verified here.

This test freezes the per-image estimator parity so a wrapper-side
preprocessing change (resize cap, processor kwargs) cannot slip in silently.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gconbench.metrics.depth import DepthAnythingV2Consistency
from gconbench.schema import CanonicalPair

_MODEL_ID = "depth-anything/Depth-Anything-V2-Large-hf"


@pytest.mark.heavy
def test_depth_anything_predict_matches_model_card(synthetic_pair: CanonicalPair) -> None:
    from PIL import Image
    from transformers import AutoImageProcessor

    from gconbench.metrics._image import load_rgb_uint8
    from gconbench.utils.paths import resolve_in_data

    device = "cuda" if torch.cuda.is_available() else "cpu"
    metric = DepthAnythingV2Consistency(device=device)
    depth_w = metric._predict_depth(synthetic_pair.input)

    # Model-card reference path: independent processor instance, pixels loaded
    # directly from disk, the (shared) model called per the card.
    _proc, model = metric._ensure_model()
    proc_ref = AutoImageProcessor.from_pretrained(_MODEL_ID)
    img = Image.open(resolve_in_data(synthetic_pair.input.path)).convert("RGB")
    inputs = proc_ref(images=img, return_tensors="pt").to(device)
    with torch.no_grad():
        depth_r = model(**inputs).predicted_depth[0]

    assert depth_w.shape == depth_r.shape
    assert torch.allclose(depth_w.float(), depth_r.float(), rtol=1e-5, atol=1e-5)
    # Wrapper loading (PIL round-trip through uint8) must be pixel-lossless.
    assert np.array_equal(load_rgb_uint8(synthetic_pair.input), np.asarray(img))
