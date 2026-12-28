"""Tests for the local InstructPix2Pix edit provider (SD 1.5).

The hermetic tests (registration, factory, config validation, the unload
idiom) run everywhere with no torch model load, no GPU, no network. The heavy
load+edit tests are gated behind CUDA (mirrors test_provider_flux2_klein.py /
test_metric_metric3d.py) and additionally skip if the weights are unavailable,
so a GPU box without HF access does not hard-fail.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import all_provider_ids, build_provider
from gconbench.generation.providers._base import EditError, EditResult
from gconbench.generation.providers._local_common import validate_offload
from gconbench.generation.providers.instructpix2pix import (
    MODEL_OUTPUT_LICENSE_IP2P_SD15,
    InstructPix2PixEditProvider,
)
from gconbench.utils.device import resolve_device

_SD15 = "instructpix2pix_sd15"


def _cfg(provider_id: str, **default_params) -> ProviderCfg:
    return ProviderCfg(id=provider_id, default_params=default_params)


def test_sd15_provider_is_registered() -> None:
    ids = all_provider_ids()
    assert _SD15 in ids


def test_sd15_factory_builds_provider() -> None:
    prov = build_provider(_cfg(_SD15), RetryCfg())
    assert isinstance(prov, InstructPix2PixEditProvider)
    assert prov.provider_id == _SD15
    # License label is the contract the pair builder composes into the row
    # license; it must match DATA_LICENSES.md.
    assert (
        prov.model_output_license_label
        == MODEL_OUTPUT_LICENSE_IP2P_SD15
        == "model-output-instructpix2pix-sd15"
    )
    assert prov.model_id == "timbrooks/instruct-pix2pix"
    assert prov._pipeline_class == "StableDiffusionInstructPix2PixPipeline"
    assert prov._disable_safety_checker is True  # SD 1.5 ships an NSFW blanker
    assert prov.provider_version.startswith("diffusers==")
    assert prov.model_id in prov.provider_version


def test_model_id_is_overridable() -> None:
    prov = build_provider(_cfg(_SD15, model_id="custom/ip2p-snapshot"), RetryCfg())
    assert prov.model_id == "custom/ip2p-snapshot"


def test_validate_offload_accepts_known_and_rejects_unknown() -> None:
    assert validate_offload("none") == "none"
    assert validate_offload("Model") == "model"
    with pytest.raises(EditError) as ei:
        validate_offload("fp4")
    assert not ei.value.transient


def test_free_is_safe_without_a_loaded_pipe() -> None:
    prov = build_provider(_cfg(_SD15), RetryCfg())
    prov._free()
    prov._free()
    assert prov._pipe is None


def test_skips_cleanly_on_cpu_only_machine() -> None:
    if resolve_device() != "cpu":
        pytest.skip("a GPU is present; the CPU-skip path is not exercised here")
    prov = build_provider(_cfg(_SD15), RetryCfg())
    with pytest.raises(EditError) as ei:
        prov.edit(Image.new("RGB", (64, 64)), "make it blue", {}, request_id="cpu-skip")
    assert not ei.value.transient


def _textured_input(size: int = 384) -> Image.Image:
    # A non-flat input so the "edit changed the image" assertion is robust: a
    # diagonal RGB gradient gives the editor real structure to work on.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    arr = np.stack([(xx * 255), (yy * 255), ((1 - xx) * 255)], axis=-1).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def _gpu_edit_or_skip(provider_id: str, steps: int) -> EditResult:
    if resolve_device() != "cuda":
        pytest.skip(f"{provider_id} targets CUDA; no CUDA device available")
    prov = build_provider(_cfg(provider_id, offload="none"), RetryCfg())
    img = _textured_input()
    try:
        res = prov.edit(
            img,
            "turn it into a watercolour painting",
            {
                "num_inference_steps": steps,
                "guidance_scale": 7.5,
                "image_guidance_scale": 1.5,
                "seed": 0,
            },
            request_id=f"t-{provider_id}",
        )
    except EditError as e:
        if not e.transient and any(
            k in str(e).lower() for k in ("gated", "token", "could not load")
        ):
            pytest.skip(f"{provider_id} weights unavailable in this environment: {e}")
        raise
    # The edit must actually change the image (catch a passthrough/identity bug).
    in_arr = np.asarray(img, np.float32)
    out_arr = np.asarray(res.image.resize(img.size), np.float32)
    assert float(np.abs(in_arr - out_arr).mean()) > 1.0, "edit did not change the image"
    # image_guidance_scale rode into provenance so a sweep is reconstructable.
    assert res.response_metadata["image_guidance_scale"] == "1.5"
    prov._free()
    assert prov._pipe is None
    return res


@pytest.mark.gpu
@pytest.mark.heavy
def test_sd15_edit_returns_rgb_image() -> None:
    res = _gpu_edit_or_skip(_SD15, steps=10)  # few steps: assert shape, not quality
    assert isinstance(res, EditResult)
    assert res.image.mode == "RGB"
    assert res.response_metadata["seed"] == "0"
