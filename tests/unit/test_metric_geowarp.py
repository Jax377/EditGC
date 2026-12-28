"""Tests for the GeoWarp metric wrapper (pure parts, CPU-only, no model)."""

from __future__ import annotations

import math

import torch

from gconbench.metrics import load_all
from gconbench.metrics.geowarp import (
    _CKPT_DEFAULT,
    _CKPT_ENV,
    GeoWarpConsistency,
    GeoWarpR3Consistency,
    median_confident_readout,
    resolve_checkpoint,
)
from gconbench.metrics.registry import get
from gconbench.utils.paths import runs_root


def _warp_cert(h: int = 8, w: int = 6):
    """Symmetric-warp tensors (1, H, 2W, 4) / (1, H, 2W) with zero displacement."""
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    grid = torch.stack([xs, ys, xs, ys], dim=-1)
    warp = torch.cat([grid, grid], dim=1).unsqueeze(0)
    cert = torch.ones(1, h, 2 * w)
    return warp, cert


def test_registered():
    load_all()
    assert get("geowarp_r3_consistency") is GeoWarpR3Consistency
    assert GeoWarpR3Consistency.name == "geowarp_r3_consistency"


def test_legacy_alias_is_r3_and_the_registered_name_is_v2():
    """``geowarp_consistency`` is the RoMa v2 metric. The
    Python name ``GeoWarpConsistency`` survives only as a legacy alias of the r3 class."""
    from gconbench.metrics.geowarp_v2 import GeoWarpV2Consistency

    load_all()
    assert GeoWarpConsistency is GeoWarpR3Consistency
    assert get("geowarp_consistency") is GeoWarpV2Consistency
    assert get("geowarp_consistency") is not GeoWarpConsistency


def test_checkpoint_resolution(monkeypatch, tmp_path):
    monkeypatch.delenv(_CKPT_ENV, raising=False)
    assert resolve_checkpoint() == runs_root() / _CKPT_DEFAULT
    monkeypatch.setenv(_CKPT_ENV, "geowarp/other.pt")
    assert resolve_checkpoint() == runs_root() / "geowarp/other.pt"
    abs_p = str(tmp_path / "elsewhere" / "ckpt.pt")
    monkeypatch.setenv(_CKPT_ENV, abs_p)
    assert str(resolve_checkpoint()) == abs_p


def test_readout_identity_is_zero():
    warp, cert = _warp_cert()
    med, cov = median_confident_readout(warp, cert)
    assert med == 0.0
    assert cov == 1.0


def test_readout_is_median_over_confident_only():
    warp, cert = _warp_cert(h=4, w=4)
    # displace the A->B match of the TOP half by 0.5 in x; make only the top
    # half confident -> median must be 0.5, not the global median 0.25
    warp[0, :2, :4, 2] += 0.5
    cert[0] = 0.0
    cert[0, :2, :4] = 1.0
    med, cov = median_confident_readout(warp, cert)
    assert math.isclose(med, 0.5, rel_tol=1e-6)
    # coverage is over the A->B half only (probe convention): 8 of 16 pixels
    assert math.isclose(cov, 0.5, rel_tol=1e-6)


def test_readout_saturated_is_nan():
    warp, cert = _warp_cert()
    cert[:] = 0.0
    med, cov = median_confident_readout(warp, cert)
    assert math.isnan(med)
    assert cov == 0.0


def test_cpu_device_skips():
    m = GeoWarpConsistency(device="cpu")
    res = m.__call__.__wrapped__(m, None) if hasattr(m.__call__, "__wrapped__") else None
    # direct call path: unsupported device must produce a skip, not an attempt
    from gconbench.metrics.base import skip_if_unsupported_device

    skip = skip_if_unsupported_device(m.name, "cpu", m.supported_devices)
    assert skip is not None and skip.skipped
    assert res is None or res.skipped


def test_failed_checkpoint_load_does_not_cache_base_model(monkeypatch, tmp_path):
    """A failed checkpoint load must not leave
    the un-fine-tuned base RoMa cached in ``self._model``. Before the fix the
    parent ``_ensure_model`` assigned the base model before the child's
    ``load_state_dict`` ran, so pair 1 was skipped and every later pair was
    silently scored with base weights under the geowarp name."""
    from gconbench.metrics import roma_warp as rw

    def fake_base(self):
        # mimic the parent exactly: assign the cache, then return it
        self._model = object()
        return self._model

    monkeypatch.setattr(rw.RoMaWarpConsistency, "_ensure_model", fake_base)
    monkeypatch.setenv(_CKPT_ENV, str(tmp_path / "missing_checkpoint.pt"))
    m = GeoWarpConsistency(device="cpu")

    import pytest

    with pytest.raises(FileNotFoundError):
        m._ensure_model()
    assert m._model is None, "base RoMa must not stay cached after a failed load"
    with pytest.raises(FileNotFoundError):
        m._ensure_model()
