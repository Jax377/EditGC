"""Fidelity (parity) test: dreamsim wrapper == upstream README quickstart path.

Measured 2026-07-15: bit-exact (delta 0.0)
on 4/4 multilum pairs vs the upstream path (dreamsim factory + its returned
preprocess on Image.open, public forward), deterministic across reruns, no
missing/unexpected-key warnings from the ensemble LoRA load.

Frozen here in-process on the synthetic fixture: the wrapper's only code-path
difference is loading via load_rgb_uint8 -> Image.fromarray (pixel-lossless)
plus torch.no_grad(), so parity must be exact.
"""

from __future__ import annotations

import pytest

pytest.importorskip("dreamsim", reason="dreamsim not installed")
import torch

from gconbench.metrics.dreamsim_metric import DreamSimMetric
from gconbench.schema import CanonicalPair


@pytest.mark.heavy
def test_dreamsim_matches_upstream_quickstart(synthetic_pair: CanonicalPair) -> None:
    from PIL import Image

    from gconbench.utils.paths import resolve_in_data

    device = "cuda" if torch.cuda.is_available() else "cpu"
    metric = DreamSimMetric(device=device)
    res = metric(synthetic_pair)
    assert not res.skipped, res.skip_reason

    # Upstream README path: factory model + returned preprocess on PIL images
    # opened straight from disk. Reuse the wrapper's loaded model (parity target
    # is the preprocessing + call convention; checkpoint identity is fixed by
    # the upstream download URL).
    model, preprocess = metric._ensure_model()
    img_a = Image.open(resolve_in_data(synthetic_pair.input.path)).convert("RGB")
    img_b = Image.open(resolve_in_data(synthetic_pair.output.path)).convert("RGB")
    a = preprocess(img_a).to(device)
    b = preprocess(img_b).to(device)
    ref_value = float(model(a, b).detach().cpu().item())

    assert res.value == pytest.approx(ref_value, rel=1e-6, abs=1e-8)
