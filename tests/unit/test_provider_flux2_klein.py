"""Tests for the local FLUX.2 edit providers (klein 4B + dev NF4).

The hermetic tests (registration, factories, config validation, the unload
idiom) run everywhere with no torch model load, no GPU, no network. The heavy
load+edit tests are gated behind CUDA (mirrors tests/unit/test_metric_metric3d.py)
and additionally skip if the weights / bitsandbytes are unavailable, so a GPU
box without HF access does not hard-fail.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import all_provider_ids, build_provider
from gconbench.generation.providers._base import EditError, EditResult
from gconbench.generation.providers.local_flux2 import (
    MODEL_OUTPUT_LICENSE_DEV,
    MODEL_OUTPUT_LICENSE_KLEIN,
    LocalFlux2EditProvider,
    _available_ram_gb,
    _validate_offload,
)
from gconbench.utils.device import resolve_device

_KLEIN = "flux2_klein_4b"
_DEV = "flux2_dev_nf4"


def _cfg(provider_id: str, **default_params) -> ProviderCfg:
    return ProviderCfg(id=provider_id, default_params=default_params)


def test_both_providers_are_registered() -> None:
    ids = all_provider_ids()
    assert _KLEIN in ids
    assert _DEV in ids


def test_klein_factory_builds_provider() -> None:
    prov = build_provider(_cfg(_KLEIN), RetryCfg())
    assert isinstance(prov, LocalFlux2EditProvider)
    assert prov.provider_id == _KLEIN
    # License label is the contract the pair builder composes into the row
    # license; it must match DATA_LICENSES.md.
    assert (
        prov.model_output_license_label == MODEL_OUTPUT_LICENSE_KLEIN == "model-output-flux2-klein"
    )
    assert "FLUX.2-klein-4B" in prov.model_id
    assert prov._pipeline_class == "Flux2KleinPipeline"
    assert prov._requires_bnb is False  # native bf16, no quant backend needed
    assert prov.provider_version.startswith("diffusers==")
    assert prov.model_id in prov.provider_version


def test_dev_factory_builds_provider() -> None:
    prov = build_provider(_cfg(_DEV), RetryCfg())
    assert isinstance(prov, LocalFlux2EditProvider)
    assert prov.provider_id == _DEV
    assert prov.model_output_license_label == MODEL_OUTPUT_LICENSE_DEV == "model-output-flux2-dev"
    # The ungated pre-quantized NF4 re-host, not the gated original.
    assert prov.model_id == "diffusers/FLUX.2-dev-bnb-4bit"
    assert prov._pipeline_class == "Flux2Pipeline"
    assert prov._requires_bnb is True  # NF4 checkpoint needs bitsandbytes at load


def test_model_id_is_overridable() -> None:
    prov = build_provider(_cfg(_KLEIN, model_id="black-forest-labs/FLUX.2-klein-9B"), RetryCfg())
    assert prov.model_id == "black-forest-labs/FLUX.2-klein-9B"


def test_validate_offload_accepts_known_modes() -> None:
    assert _validate_offload("model") == "model"
    assert _validate_offload("Sequential") == "sequential"
    assert _validate_offload("NONE") == "none"


def test_validate_offload_rejects_unknown_mode() -> None:
    with pytest.raises(EditError) as ei:
        _validate_offload("fp4")
    assert not ei.value.transient


def test_free_is_safe_without_a_loaded_pipe() -> None:
    # The unload idiom must be callable (and idempotent) even when nothing was
    # ever loaded -- the runner may construct a provider whose first edit fails
    # before a pipe exists.
    prov = build_provider(_cfg(_KLEIN), RetryCfg())
    prov._free()
    prov._free()
    assert prov._pipe is None


def test_skips_cleanly_on_cpu_only_machine() -> None:
    if resolve_device() != "cpu":
        pytest.skip("a GPU is present; the CPU-skip path is not exercised here")
    prov = build_provider(_cfg(_KLEIN), RetryCfg())
    with pytest.raises(EditError) as ei:
        prov.edit(Image.new("RGB", (64, 64)), "x", {}, request_id="cpu-skip")
    assert not ei.value.transient


def test_available_ram_gb_returns_sane_value() -> None:
    ram = _available_ram_gb()
    assert ram is None or ram > 0


def test_dev_ram_preflight_refuses_low_ram(monkeypatch) -> None:
    # The bnb + CPU-offload path holds ~30 GB in system RAM; the preflight must
    # refuse (retryably) when too little is free, instead of an OS OOM-kill.
    import gconbench.generation.providers.local_flux2 as m

    monkeypatch.setattr(m, "_available_ram_gb", lambda: 8.0)
    prov = build_provider(_cfg(_DEV), RetryCfg())
    with pytest.raises(EditError) as ei:
        prov._preflight_ram("model")
    assert ei.value.transient  # retryable: RAM may free later


def test_dev_ram_preflight_skipped_when_resident(monkeypatch) -> None:
    import gconbench.generation.providers.local_flux2 as m

    monkeypatch.setattr(m, "_available_ram_gb", lambda: 1.0)
    prov = build_provider(_cfg(_DEV), RetryCfg())
    prov._preflight_ram("none")  # offload='none' has no big CPU footprint -> no raise


def test_klein_ram_preflight_is_noop(monkeypatch) -> None:
    import gconbench.generation.providers.local_flux2 as m

    monkeypatch.setattr(m, "_available_ram_gb", lambda: 1.0)
    prov = build_provider(_cfg(_KLEIN), RetryCfg())
    prov._preflight_ram("model")  # klein is bf16, not the 30 GB-offload path


def _gpu_edit_or_skip(provider_id: str, steps: int) -> EditResult:
    if resolve_device() != "cuda":
        pytest.skip(f"{provider_id} targets CUDA; no CUDA device available")
    prov = build_provider(_cfg(provider_id, offload="model"), RetryCfg())
    img = Image.new("RGB", (512, 512), (120, 90, 60))
    try:
        res = prov.edit(
            img,
            "repaint as a loose watercolour, keep every shape and position",
            {"num_inference_steps": steps, "guidance_scale": 4.0, "seed": 0},
            request_id=f"t-{provider_id}",
        )
    except EditError as e:
        if not e.transient and any(
            k in str(e).lower() for k in ("gated", "token", "could not load", "bitsandbytes")
        ):
            pytest.skip(f"{provider_id} weights/deps unavailable in this environment: {e}")
        raise
    # The edit must actually change the image (catch a passthrough/identity bug).
    in_arr = np.asarray(img, np.float32)
    out_arr = np.asarray(res.image.resize(img.size), np.float32)
    assert float(np.abs(in_arr - out_arr).mean()) > 1.0, "edit did not change the image"
    # Unload reclaims the reference so a co-tenant CUDA job can use the GPU.
    prov._free()
    assert prov._pipe is None
    return res


@pytest.mark.gpu
@pytest.mark.heavy
def test_flux2_klein_edit_returns_rgb_image() -> None:
    res = _gpu_edit_or_skip(_KLEIN, steps=4)  # 4 steps: fast; assert shape, not quality
    assert isinstance(res, EditResult)
    assert res.image.mode == "RGB"
    assert res.image.size == (512, 512)  # default output dims match the input
    assert res.response_metadata["seed"] == "0"


@pytest.mark.gpu
@pytest.mark.heavy
def test_flux2_dev_nf4_edit_returns_rgb_image() -> None:
    res = _gpu_edit_or_skip(_DEV, steps=8)
    assert isinstance(res, EditResult)
    assert res.image.mode == "RGB"
    assert res.image.size == (512, 512)


# presize: make the pipeline's own resize + centre-crop of the condition image
# a no-op. Hermetic: pure PIL arithmetic, no model.


from gconbench.generation.providers._local_common import apply_presize, fit_to_grid  # noqa: E402


def _flux2_condition_dims(w: int, h: int, *, max_area: int = 1024 * 1024, mult: int = 16):
    """Mirror of diffusers 0.37.1 pipeline_flux2_klein.py lines 766-777: the size the
    pipeline resizes+crops a condition image to. Kept here so the test fails if the
    helper and the pipeline arithmetic ever disagree."""
    import math

    if w * h > max_area:
        s = math.sqrt(max_area / (w * h))
        w, h = int(w * s), int(h * s)
    return (w // mult) * mult, (h // mult) * mult


@pytest.mark.parametrize(
    "size,expected",
    [
        ((1500, 1000), (1248, 832)),  # multilum: over 1 MP -> 1254x836 -> floor16 (3:2 exact)
        ((1024, 768), (1024, 768)),  # hypersim: already on the grid, untouched
        ((512, 512), (512, 512)),  # holicity: untouched
        ((1000, 700), (992, 688)),  # under 1 MP but off-grid: floor16 by stretch
        (
            (4000, 3000),
            (1168, 880),
        ),  # big 4:3 -> 1 MP area -> 1182x886 -> floor16 (ratio off by 0.45 %, same as the pipeline's crop)
    ],
)
def test_fit_to_grid_matches_pipeline_condition_dims(size, expected) -> None:
    img = Image.new("RGB", size, (10, 20, 30))
    out = fit_to_grid(img)
    assert out.size == expected
    assert out.size == _flux2_condition_dims(*size)
    # The pipeline must have nothing left to do: on-grid and under the area cap.
    assert out.size[0] % 16 == 0 and out.size[1] % 16 == 0
    assert out.size[0] * out.size[1] <= 1024 * 1024
    assert _flux2_condition_dims(*out.size) == out.size


def test_fit_to_grid_returns_same_object_when_already_fitting() -> None:
    img = Image.new("RGB", (1024, 768))
    assert fit_to_grid(img) is img


def test_fit_to_grid_keeps_all_content_as_a_stretch_not_a_crop() -> None:
    # A 2 px black border on white must survive (a crop would remove it).
    a = np.full((1000, 1500, 3), 255, dtype=np.uint8)
    a[:2, :] = 0
    a[-2:, :] = 0
    a[:, :2] = 0
    a[:, -2:] = 0
    out = np.asarray(fit_to_grid(Image.fromarray(a)))
    assert out.shape[:2] == (832, 1248)
    for edge in (out[0], out[-1], out[:, 0], out[:, -1]):
        assert edge.mean() < 128


def test_apply_presize_modes() -> None:
    img = Image.new("RGB", (1500, 1000))
    assert apply_presize(img, None) == (img, "")
    assert apply_presize(img, "") == (img, "")
    out, tag = apply_presize(img, "grid")
    assert out.size == (1248, 832) and tag == "1248x832"
    out, tag = apply_presize(img, "1264x848")
    assert out.size == (1264, 848) and tag == "1264x848"
    out, tag = apply_presize(img, "1500x1000")  # explicit size equal to input: no-op
    assert out is img and tag == ""


@pytest.mark.parametrize("bad", ["1248", "ax832", "0x832", "grid16", "1248x-5"])
def test_apply_presize_rejects_malformed(bad) -> None:
    with pytest.raises(EditError):
        apply_presize(Image.new("RGB", (64, 64)), bad)
