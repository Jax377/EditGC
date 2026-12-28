"""Fidelity (parity) test: clip_image_similarity == open_clip reference path.

Measured 2026-07-15: bit-exact (delta 0.0)
on 4/4 multilum pairs vs the open_clip reference (fp32, returned preprocess,
normalized encode_image cosine), including the equivalence of our
'ViT-B-32' + force_quick_gelu=True spelling with the upstream-native
'ViT-B-32-quickgelu' config.

Frozen here: an independently built open_clip model+preprocess (the
upstream-native quickgelu spelling) must reproduce the wrapper's cosine on the
same files.
"""

from __future__ import annotations

import pytest

pytest.importorskip("open_clip", reason="open-clip-torch not installed")
import torch

from gconbench.metrics.clip_image import CLIPImageSimilarity
from gconbench.schema import CanonicalPair


@pytest.mark.heavy
def test_clip_image_matches_openclip_reference(synthetic_pair: CanonicalPair) -> None:
    import open_clip
    from PIL import Image

    from gconbench.utils.paths import resolve_in_data

    device = "cuda" if torch.cuda.is_available() else "cpu"
    metric = CLIPImageSimilarity(device=device)
    res = metric(synthetic_pair)
    assert not res.skipped, res.skip_reason

    # Upstream-native spelling of the same checkpoint: pins that our
    # force_quick_gelu=True call builds the identical model.
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32-quickgelu", pretrained="openai"
    )
    model = model.to(device).eval()

    def embed(path: str) -> torch.Tensor:
        x = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
        with torch.no_grad():
            feat = model.encode_image(x)
        return feat / feat.norm(dim=-1, keepdim=True)

    f_a = embed(str(resolve_in_data(synthetic_pair.input.path)))
    f_b = embed(str(resolve_in_data(synthetic_pair.output.path)))
    ref_value = float(torch.sum(f_a * f_b).item())

    assert res.value == pytest.approx(ref_value, rel=1e-5, abs=1e-6)
