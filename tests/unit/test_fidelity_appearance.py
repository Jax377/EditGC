"""Check the SSIM and LPIPS wrappers against direct pyiqa calls on identical tensors."""

from __future__ import annotations

import pytest

pytest.importorskip("pyiqa", reason="pyiqa not installed")
pytest.importorskip("lpips", reason="lpips not installed")
import torch

from gconbench.metrics._image import load_rgb_tensor_aligned
from gconbench.metrics.appearance import PyiqaLPIPS, PyiqaSSIM
from gconbench.schema import CanonicalPair


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


@pytest.mark.heavy
@pytest.mark.parametrize("cls", [PyiqaSSIM, PyiqaLPIPS])
def test_pyiqa_wrapper_matches_direct_call(cls, synthetic_pair: CanonicalPair) -> None:
    """Wrapper == pyiqa.create_metric(name)(output, input) on the same tensors
    (pins the [0,1] contract and the (test, ref) argument order)."""
    import pyiqa

    device = _device()
    metric = cls(device=device)
    res = metric(synthetic_pair)
    assert not res.skipped, res.skip_reason

    ref_model = pyiqa.create_metric(cls.pyiqa_name, device=device)
    ref, x = load_rgb_tensor_aligned(synthetic_pair.input, synthetic_pair.output, device)
    with torch.no_grad():
        ref_value = float(ref_model(x, ref).detach().cpu().item())

    assert res.value == pytest.approx(ref_value, rel=1e-6, abs=1e-8)
