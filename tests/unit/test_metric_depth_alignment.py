"""Unit tests for the shared affine-invariant depth alignment (no backbones).

Regression for the negative-scale finding (audit M3): unconstrained least
squares permitted a negative scale, so a depth-INVERTED output (near/far
flipped) aligned almost perfectly and three depth metrics scored the inversion
as consistent. The fit now clamps scale to >= 0 and falls back to the constant
predictor, yielding nrmse ~= 1 (no shared structure).
"""

from __future__ import annotations

import pytest
import torch

from gconbench.metrics.depth import affine_invariant_consistency


def _ramp(h: int = 24, w: int = 32) -> torch.Tensor:
    y = torch.linspace(0.0, 1.0, h).unsqueeze(1).expand(h, w)
    x = torch.linspace(0.0, 2.0, w).unsqueeze(0).expand(h, w)
    return (y + x).contiguous()


def test_positive_affine_transform_scores_consistent() -> None:
    a = _ramp()
    stats = affine_invariant_consistency(a, 2.5 * a + 3.0)
    assert stats["nrmse"] == pytest.approx(0.0, abs=1e-4)
    assert stats["affine_scale"] > 0.0


def test_depth_inversion_does_not_score_consistent() -> None:
    a = _ramp()
    stats = affine_invariant_consistency(a, -a)
    # Pre-fix the fit chose scale=-1 and nrmse ~= 0; the inversion looked like
    # perfect consistency. Post-fix: constant predictor, nrmse ~= 1.
    assert stats["nrmse"] > 0.8
    assert stats["affine_scale"] == 0.0
    assert stats["pearson_r"] == pytest.approx(-1.0, abs=1e-4)


def test_anticorrelated_affine_with_noise_scores_near_one() -> None:
    g = torch.Generator().manual_seed(0)
    a = _ramp() + 0.05 * torch.randn(24, 32, generator=g)
    stats = affine_invariant_consistency(a, -1.7 * a + 4.0)
    assert stats["nrmse"] > 0.8


def test_resolution_mismatch_still_aligns() -> None:
    a = _ramp(24, 32)
    b = 2.0 * _ramp(48, 64) + 1.0  # same structure, double resolution
    stats = affine_invariant_consistency(a, b)
    assert stats["nrmse"] < 0.05
