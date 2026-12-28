"""Tests for the local OmniGen2 edit provider (isolated-venv subprocess bridge).

The hermetic tests (registration, factory, the not-provisioned skip, the worker
stdout parser, the unload no-op) run everywhere with no torch, no GPU, no
subprocess. The heavy load+edit test is gated behind CUDA AND the isolated venv
being provisioned (clone + venv Python present); it skips cleanly otherwise, so a
box without the OmniGen2 setup does not hard-fail.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import all_provider_ids, build_provider
from gconbench.generation.providers._base import EditError, EditResult
from gconbench.generation.providers.omnigen2 import (
    MODEL_OUTPUT_LICENSE_OMNIGEN2,
    OmniGen2EditProvider,
)
from gconbench.utils.device import resolve_device

_OMNI = "omnigen2"


def _cfg(**default_params) -> ProviderCfg:
    return ProviderCfg(id=_OMNI, default_params=default_params)


def test_provider_is_registered() -> None:
    assert _OMNI in all_provider_ids()


def test_factory_builds_provider() -> None:
    prov = build_provider(_cfg(), RetryCfg())
    assert isinstance(prov, OmniGen2EditProvider)
    assert prov.provider_id == _OMNI
    assert (
        prov.model_output_license_label == MODEL_OUTPUT_LICENSE_OMNIGEN2 == "model-output-omnigen2"
    )
    assert prov.model_id == "OmniGen2/OmniGen2"
    assert prov.provider_version == "omnigen2-worker/OmniGen2/OmniGen2/bf16"


def test_model_path_is_overridable() -> None:
    prov = build_provider(_cfg(model_path="local/omnigen2-snapshot"), RetryCfg())
    assert prov.model_id == "local/omnigen2-snapshot"
    assert prov.provider_version.endswith("/bf16")


def test_free_is_a_safe_noop() -> None:
    prov = build_provider(_cfg(), RetryCfg())
    prov._free()  # no resident state (fresh worker per edit); must not raise


def test_skips_cleanly_when_not_provisioned(tmp_path) -> None:
    # Point clone/venv at nonexistent paths: the env is unprovisioned, which is a
    # non-transient skip (a fresh checkout has neither the clone nor the venv).
    if resolve_device() == "cpu":
        pytest.skip("CPU box: the cpu-skip branch fires first, not the provisioning one")
    prov = build_provider(
        _cfg(
            clone_dir=str(tmp_path / "no_clone"),
            venv_python=str(tmp_path / "no_python.exe"),
        ),
        RetryCfg(),
    )
    with pytest.raises(EditError) as ei:
        prov.edit(Image.new("RGB", (64, 64)), "make it snow", {}, request_id="x")
    assert not ei.value.transient
    assert "not provisioned" in str(ei.value)


def test_worker_stdout_parser_picks_last_json_line() -> None:
    parse = OmniGen2EditProvider._parse_worker_stdout
    stdout = 'loading weights...\nsome noise\n{"ok": true, "output_size": "512x512"}\n'
    meta = parse(stdout)
    assert meta is not None and meta["ok"] is True and meta["output_size"] == "512x512"
    assert parse("no json here\njust logs") is None
    assert parse("") is None


def _provisioned() -> bool:
    prov = build_provider(_cfg(), RetryCfg())
    return prov._venv_python.exists() and (prov._clone_dir / "omnigen2").is_dir()


@pytest.mark.gpu
@pytest.mark.heavy
def test_omnigen2_edit_returns_rgb_image() -> None:
    if resolve_device() != "cuda":
        pytest.skip("omnigen2 targets CUDA; no CUDA device available")
    if not _provisioned():
        pytest.skip("omnigen2 isolated venv / clone not provisioned in this environment")
    prov = build_provider(_cfg(offload="model"), RetryCfg())
    yy, xx = np.mgrid[0:512, 0:512].astype(np.float32) / 512
    arr = np.stack([(xx * 255), (yy * 255), ((1 - xx) * 255)], axis=-1).astype(np.uint8)
    img = Image.fromarray(arr, "RGB")
    try:
        res = prov.edit(
            img,
            "turn it into a watercolour painting, keep every shape and position",
            {"num_inference_steps": 12, "image_guidance_scale": 2.0, "seed": 0, "max_side": 512},
            request_id=f"t-{_OMNI}",
        )
    except EditError as e:
        if e.transient or "not provisioned" in str(e).lower():
            pytest.skip(f"omnigen2 unavailable in this environment: {e}")
        raise
    assert isinstance(res, EditResult)
    assert res.image.mode == "RGB"
    assert res.response_metadata["precision"] == "bf16"
    assert res.response_metadata["seed"] == "0"
    in_arr = np.asarray(img, np.float32)
    out_arr = np.asarray(res.image.resize(img.size), np.float32)
    assert float(np.abs(in_arr - out_arr).mean()) > 1.0, "edit did not change the image"
