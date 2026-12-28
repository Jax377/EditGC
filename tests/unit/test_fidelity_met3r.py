"""Fidelity (parity) test: met3r_consistency wrapper == upstream met3r path.

The reference path uses ONLY the met3r
public API with every constructor argument spelled out at the upstream default
(met3r/met3r.py:77-88) and the forward() input contract ((B, 2, 3, H, W) in
[-1, 1], met3r/met3r.py:322-347). Upstream defines no image loader (its README
example feeds tensors), so file->tensor is the documented gconbench policy
(PIL RGB -> /255 -> bilinear square img_size -> *2-1), replicated here
independently of gconbench loaders.

Established 2026-07-15 on 4 multilum pairs: wrapper vs reference rel delta
2.7e-5..8.1e-5 (met3r 1.0.1; the residual is CPU-vs-GPU execution of the same
bilinear resize). Probes: feeding [0,1] instead of [-1,1] moved scores up to
-14 percent, antialias resize up to -10 percent, so this interface is
load-bearing (the met3r-ablation normalisation bug class).

Heavy + CUDA-only, like test_metric_met3r.py.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest

pytest.importorskip("pytorch3d", reason="pytorch3d not installed")
pytest.importorskip("met3r", reason="met3r not installed")
import torch
import torch.nn.functional as F  # noqa: N812

from gconbench.metrics.met3r import MEt3RConsistency
from gconbench.schema import CanonicalPair

_REL_TOL = 2e-4  # measured max cross-process delta 8.1e-5; headroom, still
# far below the >=1 percent moves the known bug classes cause

_UPSTREAM_DEFAULTS = {
    "img_size": 256,
    "use_norm": True,
    "backbone": "mast3r",
    "feature_backbone": "dino16",
    "feature_backbone_weights": "mhamilton723/FeatUp",
    "upsampler": "featup",
    "distance": "cosine",
    "freeze": True,
}


def test_upstream_constructor_defaults_pinned() -> None:
    """The wrapper passes only img_size/backbone and relies on upstream defaults
    for the rest; if a met3r upgrade moves any default, re-audit fidelity."""
    from met3r import MEt3R

    sig = inspect.signature(MEt3R.__init__)
    for name, expected in _UPSTREAM_DEFAULTS.items():
        assert sig.parameters[name].default == expected, name


def test_forward_range_contract_documented() -> None:
    """Tripwire for the input-range contract the wrapper depends on: upstream
    forward() documents [-1, 1] input (and remaps internally for features)."""
    from met3r import MEt3R

    assert "[-1, 1]" in MEt3R.forward.__doc__


def _load_minus1_1(path: str, img_size: int) -> torch.Tensor:
    from PIL import Image

    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    if t.shape[-2:] != (img_size, img_size):
        t = F.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return t * 2.0 - 1.0


@pytest.mark.heavy
@pytest.mark.skipif(not torch.cuda.is_available(), reason="MEt3R is CUDA-only")
def test_met3r_parity_vs_upstream(synthetic_pair: CanonicalPair) -> None:
    from met3r import MEt3R

    from gconbench.utils.paths import resolve_in_data

    # OUR path: the production wrapper.
    metric = MEt3RConsistency(device="cuda")
    res = metric(synthetic_pair)
    assert not res.skipped, res.skip_reason
    metric._model = None
    torch.cuda.empty_cache()

    # REFERENCE path: upstream public API, README-default args made explicit.
    # resolve_in_data locates the files only; pixels never touch gconbench code.
    ref = MEt3R(**_UPSTREAM_DEFAULTS).cuda()
    ref.eval()
    ta = _load_minus1_1(str(resolve_in_data(synthetic_pair.input.path)), 256).cuda()
    tb = _load_minus1_1(str(resolve_in_data(synthetic_pair.output.path)), 256).cuda()
    with torch.no_grad():
        score, *_ = ref(torch.stack([ta, tb], dim=1))
    ref_value = float(score.float().mean().item())

    assert res.value == pytest.approx(ref_value, rel=_REL_TOL)
