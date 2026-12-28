"""Fidelity (parity) test: pidinet_edge_consistency preprocessing == upstream.

Upstream (hellozhuo/pidinet) applies
ImageNet mean/std normalization after ToTensor in EVERY dataloader, including
the Custom_Loader the README's own-images command uses
(edge_dataloader.py:277-284). The edge maps of the paper are defined on
normalized inputs.

Measured 2026-07-15 (table5_pidinet, native res, cuda): feeding un-normalized
[0,1] instead shifts the per-image edge maps (mean edge prob 0.129 -> 0.102,
frac>0.5 0.122 -> 0.090 on a multilum frame) and moves the pair MAE by -10%
(real_real) to -23% (model_edit). Same divergence class as the met3r ablation
normalisation bug.

This test pins preprocessing parity: the wrapper's edge map must equal the map
produced by upstream's documented preprocessing on the same pixels and the same
loaded model. It FAILS while the wrapper feeds raw [0,1] and passes once the
wrapper applies the upstream normalization.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gconbench.metrics.edges import PiDiNetEdgeConsistency
from gconbench.schema import CanonicalPair


def _upstream_edge_map(model, rgb_uint8: np.ndarray, device: str) -> torch.Tensor:
    """Upstream Custom_Loader preprocessing (edge_dataloader.py:277-284):
    ToTensor ([0,1]) then Normalize(ImageNet mean/std); fused map = out[-1]."""
    import torchvision.transforms as transforms
    from PIL import Image

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    t = transform(Image.fromarray(rgb_uint8)).unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(t)
    return out[-1][0, 0]


@pytest.mark.heavy
def test_pidinet_preprocessing_matches_upstream(synthetic_pair: CanonicalPair) -> None:
    from gconbench.metrics._image import load_rgb_uint8

    metric = PiDiNetEdgeConsistency(device="cpu")
    model = metric._ensure_model()

    wrapper_map = metric._edge_map(synthetic_pair.input).float()
    rgb = load_rgb_uint8(synthetic_pair.input)
    upstream_map = _upstream_edge_map(model, rgb, metric._device).float()

    assert wrapper_map.shape == upstream_map.shape
    assert torch.allclose(wrapper_map, upstream_map, atol=1e-6), (
        f"wrapper edge map diverges from upstream-normalized protocol: "
        f"mean {wrapper_map.mean().item():.6f} vs {upstream_map.mean().item():.6f}, "
        f"max abs diff {(wrapper_map - upstream_map).abs().max().item():.6f}"
    )
