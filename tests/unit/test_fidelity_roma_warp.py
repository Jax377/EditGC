"""Fidelity (parity) test: roma_warp_consistency wrapper == upstream romatch path.

The wrapper must produce the number the
upstream package produces on the same input. The reference path below uses ONLY
the romatch public API (roma_indoor + model.match on file paths, so upstream
does its own loading: PIL open -> square 560 resize -> ImageNet norm,
romatch/models/matcher.py:806-816). The certainty-weighted mean-displacement
reduction is the gconbench metric construct; its formula is frozen here so a
silent change on either side of the interface fails this test.

Established 2026-07-15 on 4 multilum pairs: wrapper vs reference BIT-EXACT
(romatch 0.1.2, torch 2.5.1+cu121). Deliberate POLICY deviations from upstream
defaults, pinned below: upsample_preds=False (default True) and the indoor
checkpoint (README quick-start uses outdoor).

Heavy + CUDA-only, like test_metric_roma_warp.py.
"""

from __future__ import annotations

import inspect

import pytest

pytest.importorskip("romatch", reason="romatch not installed")
import torch

from gconbench.metrics.geowarp import GeoWarpConsistency, resolve_checkpoint
from gconbench.metrics.roma_warp import RoMaWarpConsistency
from gconbench.schema import CanonicalPair
from gconbench.utils import torch_state

_REL_TOL = 1e-4  # measured cross-process delta was 0.0; protocol tolerance


def _frozen_reduction(warp: torch.Tensor, cert: torch.Tensor) -> float:
    """The gconbench reduction, frozen: certainty-weighted mean displacement
    magnitude of the A->B half of the symmetric warp, normalized coords."""
    w = warp.shape[2] // 2
    ab = warp[0, :, :w, :]
    c = cert[0, :, :w]
    disp = ab[..., 2:] - ab[..., :2]
    mag = torch.linalg.norm(disp, dim=-1)
    return float((mag * c).sum() / (c.sum() + 1e-8))


def test_upstream_builder_defaults_pinned() -> None:
    """Our upsample_preds=False and indoor choice are deviations from THESE
    upstream defaults; if a romatch upgrade moves them, re-audit fidelity."""
    from romatch import roma_indoor

    sig = inspect.signature(roma_indoor)
    assert sig.parameters["upsample_preds"].default is True
    assert sig.parameters["coarse_res"].default == 560
    assert sig.parameters["upsample_res"].default == 864
    assert sig.parameters["symmetric"].default is True
    # DINOv2 uses fp16. Custom correlation selects a fused kernel on Linux
    # and the native fallback on Windows.
    assert sig.parameters["amp_dtype"].default is torch.float16
    assert sig.parameters["use_custom_corr"].default is True
    import importlib.metadata

    assert importlib.metadata.version("romatch") == "0.1.2"


# A common change in both paths can pass a direct comparison. The stored
# result for the synthetic pair provides an independent check.
_FIXTURE_GOLDEN = 0.0043299999088048935


@pytest.mark.heavy
@pytest.mark.skipif(not torch.cuda.is_available(), reason="RoMa is CUDA-only")
def test_roma_warp_parity_vs_upstream(synthetic_pair: CanonicalPair) -> None:
    from romatch import roma_indoor

    from gconbench.utils.paths import resolve_in_data

    # Both paths measured at torch's defaults, whatever ran earlier in this
    # process (the golden is defined there; the harness scores there).
    with torch_state.isolated():
        # OUR path: the production wrapper.
        metric = RoMaWarpConsistency(device="cuda")
        res = metric(synthetic_pair)
        assert not res.skipped, res.skip_reason
        # POLICY pins: the exact config the wrapper runs (deviations documented above).
        model = metric._ensure_model()
        assert model.upsample_preds is False
        assert model.symmetric is True
        assert (model.h_resized, model.w_resized) == (560, 560)
        # Audit D: attenuate_cert is upstream's builder default (roma_models.py:44),
        # not exposed by roma_indoor(), and it rewrites the certainty we weight by
        # (final logit = fine - 0.5*min(coarse, 0)); pinned so a flip is visible.
        assert model.attenuate_cert is True
        assert res.value == pytest.approx(_FIXTURE_GOLDEN, rel=1e-6)
        del metric, model
        torch.cuda.empty_cache()

        # REFERENCE path: upstream public API only (paths in, upstream loading).
        # resolve_in_data is used solely to locate the files, not to touch pixels.
        path_a = str(resolve_in_data(synthetic_pair.input.path))
        path_b = str(resolve_in_data(synthetic_pair.output.path))
        ref_model = roma_indoor(device="cuda")
        ref_model.upsample_preds = False
        with torch.no_grad():
            warp, cert = ref_model.match(path_a, path_b, device="cuda")
        ref_value = _frozen_reduction(warp, cert)

    assert res.value == pytest.approx(ref_value, rel=_REL_TOL)


@pytest.mark.heavy
@pytest.mark.skipif(not torch.cuda.is_available(), reason="RoMa is CUDA-only")
def test_roma_warp_immune_to_tf32_leak_in_the_harness(synthetic_pair: CanonicalPair) -> None:
    """Audit D: MEt3R's MASt3R backbone sets torch.backends.cuda.matmul.allow_tf32
    = True at import (mast3r/dust3r/croco/models/croco.py:13), which flips the
    process to matmul precision 'high'. Measured 2026-09-14: with that flag on,
    RoMa's value changes on 240/240 ladder cells (bit-exactly reproducing the
    shipped runs/hypersim_ladder_v2 column, median 0.03% on that subset, up to
    1.0% on negatives, 6.8% on one positive-control cell) and the fixture moves
    from 0.0043299999088048935 to 0.004324875306338072.

    The fence is the harness, not the wrapper: every runner scores metrics
    through ``IsolatedMetric``, which must reproduce the solo-process golden
    whatever ran earlier and leave the caller's flags untouched afterwards.
    """
    # the exact mutation the met3r wrapper triggers, without importing met3r
    torch.backends.cuda.matmul.allow_tf32 = True
    assert torch.get_float32_matmul_precision() == "high"
    leaked = torch_state.capture()

    res = torch_state.IsolatedMetric(RoMaWarpConsistency(device="cuda"))(synthetic_pair)
    assert not res.skipped, res.skip_reason
    assert res.value == pytest.approx(_FIXTURE_GOLDEN, rel=1e-6)
    assert torch_state.capture() == leaked  # the harness does not own the process


@pytest.mark.heavy
@pytest.mark.skipif(not torch.cuda.is_available(), reason="RoMa is CUDA-only")
def test_geowarp_immune_to_tf32_leak_in_the_harness(synthetic_pair: CanonicalPair) -> None:
    """The thesis metric goes through the same single ``_match`` call and the same
    harness fence. No golden is pinned (it would rot with every checkpoint
    promotion): the harness-scored value under the leak must equal the metric's
    own solo-process value, measured in this process at torch's defaults."""
    if not resolve_checkpoint().is_file():
        pytest.skip(f"GeoWarp checkpoint not on this machine: {resolve_checkpoint()}")

    with torch_state.isolated():
        solo = GeoWarpConsistency(device="cuda")(synthetic_pair)
    assert not solo.skipped, solo.skip_reason

    torch.backends.cuda.matmul.allow_tf32 = True
    harness = torch_state.IsolatedMetric(GeoWarpConsistency(device="cuda"))(synthetic_pair)
    assert not harness.skipped, harness.skip_reason
    # solo-process determinism is bit-exact (Audit D 5d); a TF32 scoring differs
    # from the solo value at ~1e-3 relative on this fixture (measured 0.144%).
    assert harness.value == pytest.approx(solo.value, rel=1e-9)
    assert harness.diagnostic["certainty_coverage"] == solo.diagnostic["certainty_coverage"]


@pytest.mark.heavy
@pytest.mark.skipif(not torch.cuda.is_available(), reason="RoMa is CUDA-only")
def test_roma_median_parity_vs_upstream(synthetic_pair: CanonicalPair) -> None:
    """Check loading and the forward median independently of the shared reducer."""
    from romatch import roma_indoor

    from gconbench.metrics.geowarp import RoMaMedianDisplacement
    from gconbench.utils.device import resolve_device
    from gconbench.utils.paths import resolve_in_data

    device = resolve_device()
    with torch_state.isolated():
        result = RoMaMedianDisplacement(device=device)(synthetic_pair)
        assert not result.skipped
        model = roma_indoor(device=device)
        model.upsample_preds = False
        with torch.no_grad():
            warp, cert = model.match(
                str(resolve_in_data(synthetic_pair.input.path)),
                str(resolve_in_data(synthetic_pair.output.path)),
                device=device,
            )
        assert tuple(warp.shape) == (1, 560, 1120, 4)
        forward = warp[0, :, :560][cert[0, :, :560] > 0.5]
        lengths = (forward[:, :2] - forward[:, 2:]).norm(dim=1).sort().values
        assert len(lengths)
        assert result.value == pytest.approx(float(lengths[(len(lengths) - 1) // 2]), rel=_REL_TOL)
