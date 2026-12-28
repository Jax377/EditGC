"""Tests for the local Qwen-Image-Edit-2509 (GGUF Q4_K_M) edit provider.

The hermetic tests (registration, factory, GGUF-precision provenance, config
validation, the RAM-preflight guard, the unload idiom) run everywhere with no
torch model load, no GPU, no network. The heavy load+edit test is gated behind
CUDA (mirrors test_provider_flux2_klein.py) and skips if the weights / gguf are
unavailable, so a GPU box without HF access does not hard-fail.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import all_provider_ids, build_provider
from gconbench.generation.providers._base import EditError, EditResult
from gconbench.generation.providers.qwen_image_edit import (
    MODEL_OUTPUT_LICENSE_QWEN,
    QwenImageEditProvider,
    _precision_from_gguf,
)
from gconbench.utils.device import resolve_device

_QWEN = "qwen_image_edit_2509"


def _cfg(**default_params) -> ProviderCfg:
    return ProviderCfg(id=_QWEN, default_params=default_params)


def test_provider_is_registered() -> None:
    assert _QWEN in all_provider_ids()


def test_factory_builds_provider() -> None:
    prov = build_provider(_cfg(), RetryCfg())
    assert isinstance(prov, QwenImageEditProvider)
    assert prov.provider_id == _QWEN
    # License label is the contract the pair builder composes into the row
    # license; it must match DATA_LICENSES.md.
    assert (
        prov.model_output_license_label
        == MODEL_OUTPUT_LICENSE_QWEN
        == "model-output-qwen-image-edit"
    )
    assert prov.model_id == "Qwen/Qwen-Image-Edit-2509"
    assert prov._gguf_repo == "QuantStack/Qwen-Image-Edit-2509-GGUF"
    assert prov._gguf_file == "Qwen-Image-Edit-2509-Q4_K_M.gguf"
    # The GGUF precision is recorded in provenance (quant-conditioned outputs).
    assert prov._precision == "gguf-q4_k_m"
    assert prov.provider_version.startswith("diffusers==")
    assert prov.provider_version.endswith("/gguf-q4_k_m")
    assert prov.model_id in prov.provider_version


def test_precision_parsed_from_gguf_filename() -> None:
    assert _precision_from_gguf("Qwen-Image-Edit-2509-Q4_K_M.gguf") == "gguf-q4_k_m"
    assert _precision_from_gguf("Qwen-Image-Edit-2509-Q8_0.gguf") == "gguf-q8_0"
    assert _precision_from_gguf("weird-name.gguf") == "gguf"


def test_gguf_file_is_overridable() -> None:
    prov = build_provider(_cfg(gguf_file="Qwen-Image-Edit-2509-Q5_K_M.gguf"), RetryCfg())
    assert prov._gguf_file == "Qwen-Image-Edit-2509-Q5_K_M.gguf"
    assert prov._precision == "gguf-q5_k_m"
    assert prov.provider_version.endswith("/gguf-q5_k_m")


def test_model_id_is_overridable() -> None:
    prov = build_provider(_cfg(model_id="local/qwen-edit-snapshot"), RetryCfg())
    assert prov.model_id == "local/qwen-edit-snapshot"


def test_free_is_safe_without_a_loaded_pipe() -> None:
    prov = build_provider(_cfg(), RetryCfg())
    prov._free()
    prov._free()
    assert prov._pipe is None


def test_ram_preflight_refuses_low_ram(monkeypatch) -> None:
    # The GGUF transformer + bf16 text encoder under CPU-offload hold ~28 GB in
    # system RAM; the shared preflight must refuse (retryably) when too little is
    # free, instead of an OS OOM-kill.
    import gconbench.generation.providers._local_common as c

    monkeypatch.setattr(c, "available_ram_gb", lambda: 8.0)
    with pytest.raises(EditError) as ei:
        c.preflight_ram(_QWEN, 32)
    assert ei.value.transient  # retryable: RAM may free later


def test_ram_preflight_passes_when_ample(monkeypatch) -> None:
    import gconbench.generation.providers._local_common as c

    monkeypatch.setattr(c, "available_ram_gb", lambda: 64.0)
    c.preflight_ram(_QWEN, 32)  # ample RAM -> no raise


def test_skips_cleanly_on_non_cuda_machine() -> None:
    if resolve_device() == "cuda":
        pytest.skip("CUDA is present; the non-CUDA skip path is not exercised here")
    prov = build_provider(_cfg(), RetryCfg())
    with pytest.raises(EditError) as ei:
        prov.edit(Image.new("RGB", (64, 64)), "make it snow", {}, request_id="no-cuda")
    assert not ei.value.transient  # the Qwen pipeline is CUDA-only here


def _textured_input(size: int = 512) -> Image.Image:
    # Non-flat input so the "edit changed the image" assertion is robust.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    arr = np.stack([(xx * 255), (yy * 255), ((1 - xx) * 255)], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


@pytest.mark.gpu
@pytest.mark.heavy
def test_qwen_edit_returns_rgb_image() -> None:
    if resolve_device() != "cuda":
        pytest.skip(f"{_QWEN} targets CUDA; no CUDA device available")
    prov = build_provider(_cfg(offload="model"), RetryCfg())
    img = _textured_input()
    try:
        res = prov.edit(
            img,
            "repaint as a loose watercolour, keep every shape and position",
            {"num_inference_steps": 20, "true_cfg_scale": 4.0, "seed": 0},
            request_id=f"t-{_QWEN}",
        )
    except EditError as e:
        if e.transient or any(
            k in str(e).lower() for k in ("gated", "token", "could not load", "gguf", "ram")
        ):
            pytest.skip(f"{_QWEN} weights/deps/RAM unavailable in this environment: {e}")
        raise
    assert isinstance(res, EditResult)
    assert res.image.mode == "RGB"
    # Quant-conditioned: the GGUF precision rode into provenance.
    assert res.response_metadata["precision"] == "gguf-q4_k_m"
    assert res.response_metadata["seed"] == "0"
    in_arr = np.asarray(img, np.float32)
    out_arr = np.asarray(res.image.resize(img.size), np.float32)
    assert float(np.abs(in_arr - out_arr).mean()) > 1.0, "edit did not change the image"
    prov._free()
    assert prov._pipe is None
