"""Tests for device resolution."""

from __future__ import annotations

import pytest

from gconbench.utils.device import is_supported, resolve_device


def test_resolve_device_returns_known_value() -> None:
    dev = resolve_device()
    assert dev in {"cuda", "mps", "cpu"}


def test_resolve_device_override_valid() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("CPU") == "cpu"


def test_resolve_device_override_invalid() -> None:
    with pytest.raises(ValueError):
        resolve_device("tpu")


def test_resolve_device_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GCONBENCH_DEVICE", "cpu")
    assert resolve_device() == "cpu"


def test_resolve_device_unavailable_override_raises() -> None:
    """An override naming an unavailable backend must fail fast: it would pass
    the per-metric supported_devices check and crash on every pair instead
    (audit M11)."""
    import torch

    if torch.cuda.is_available() and torch.backends.mps.is_available():
        pytest.skip("all backends available on this machine; nothing to probe")
    unavailable = "mps" if not torch.backends.mps.is_available() else "cuda"
    with pytest.raises(RuntimeError, match="not available"):
        resolve_device(unavailable)


def test_is_supported_none_means_all() -> None:
    assert is_supported("cuda", None) is True
    assert is_supported("mps", None) is True
    assert is_supported("cpu", None) is True


def test_is_supported_explicit_set() -> None:
    assert is_supported("cuda", {"cuda"}) is True
    assert is_supported("mps", {"cuda"}) is False
