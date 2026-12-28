"""OpenAI GPT Image 2 provider unit tests with a faked SDK (no network, no
``openai`` install required).

Covers the ported dimension math (must match the webapp's
``computeGptImage2Dimensions``), aspect-ratio parsing, client construction
(api key / timeout / base_url / max_retries=0), error classification +
key redaction, fail-fast param validation, and the end-to-end ``edit`` call
shape against a fake ``images.edit``.
"""

from __future__ import annotations

import base64
import io

import pytest
from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import openai_gptimage as og
from gconbench.generation.providers._base import EditError

# ── dimension math ──────────────────────────────────────────────────────────


def test_round_half_up_rounds_toward_positive_infinity() -> None:
    # JS Math.round semantics, NOT Python's banker's rounding.
    assert og._round_half_up(0.5) == 1
    assert og._round_half_up(1.5) == 2
    assert og._round_half_up(2.5) == 3
    assert og._round_half_up(2.4) == 2


@pytest.mark.parametrize("tier", ["FullHD", "2K", "4K"])
def test_dimensions_satisfy_constraints(tier: str) -> None:
    for w_in, h_in in [(1920, 1080), (1080, 1920), (1024, 1024), (3000, 1000), (800, 600)]:
        w, h = og.compute_gptimage2_dimensions(w_in, h_in, tier)
        assert w % 16 == 0 and h % 16 == 0, (w, h)
        assert w <= og._DIM_MAX_EDGE and h <= og._DIM_MAX_EDGE
        assert og._DIM_MIN_PIXELS <= w * h <= og._DIM_MAX_PIXELS
        long, short = max(w, h), min(w, h)
        assert long / short <= og._DIM_MAX_RATIO + 1e-9


def test_dimensions_preserve_aspect_ratio_within_rounding() -> None:
    # 16:9 input should yield ~16:9 output (within /16 rounding, well under 2%).
    w, h = og.compute_gptimage2_dimensions(1920, 1080, "FullHD")
    assert abs((w / h) - (1920 / 1080)) / (1920 / 1080) < 0.02


def test_dimensions_extreme_ratio_is_clamped_to_3to1() -> None:
    # 10:1 input clamps to 3:1.
    w, h = og.compute_gptimage2_dimensions(5000, 500, "FullHD")
    assert max(w, h) / min(w, h) <= og._DIM_MAX_RATIO + 1e-9


def test_dimensions_default_three_two_when_no_input_dims() -> None:
    w0, h0 = og.compute_gptimage2_dimensions(None, None, "FullHD")
    w1, h1 = og.compute_gptimage2_dimensions(3, 2, "FullHD")
    assert (w0, h0) == (w1, h1)


def test_dimensions_known_fullhd_16x9_value() -> None:
    # Locks the exact ported value so future refactors that drift from the
    # webapp's output are caught (1888x1056 at the time of porting).
    assert og.compute_gptimage2_dimensions(1920, 1080, "FullHD") == (1888, 1056)


# ── aspect-ratio parsing ─────────────────────────────────────────────────────


def test_parse_aspect_ratio() -> None:
    assert og.parse_aspect_ratio("16:9") == pytest.approx(16 / 9)
    assert og.parse_aspect_ratio("1:1") == 1.0
    assert og.parse_aspect_ratio("match_input_image") is None
    assert og.parse_aspect_ratio(None) is None
    assert og.parse_aspect_ratio("16:0") is None  # zero denominator
    assert og.parse_aspect_ratio("garbage") is None
    assert og.parse_aspect_ratio("1:2:3") is None


# ── fake SDK plumbing ────────────────────────────────────────────────────────


def _png_b64(size: tuple[int, int] = (10, 10)) -> str:
    img = Image.new("RGB", size, (123, 200, 50))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _make_fake_openai(capture: dict, *, b64: str | None = None, usage=None):
    """Return a fake ``openai`` module whose OpenAI() captures kwargs and
    whose ``images.edit`` captures kwargs and returns a canned response."""

    class _Item:
        def __init__(self, b: str) -> None:
            self.b64_json = b

    class _Resp:
        def __init__(self, b: str) -> None:
            self.data = [_Item(b)]
            self.usage = usage

    class _Images:
        def edit(self, **kwargs):
            capture["edit_kwargs"] = kwargs
            return _Resp(b64 if b64 is not None else _png_b64())

    class _Client:
        def __init__(self, **kwargs) -> None:
            capture["client_kwargs"] = kwargs
            self.images = _Images()

    class _Module:
        OpenAI = _Client
        __version__ = "1.99.0-fake"

    return _Module


def _provider(cfg: ProviderCfg | None = None) -> og.OpenAIGptImageEditProvider:
    return og.OpenAIGptImageEditProvider(
        provider_id="openai_gpt_image_2",
        model_id="gpt-image-2",
        cfg=cfg or ProviderCfg(id="openai_gpt_image_2"),
        retry=RetryCfg(),
    )


# ── client construction ──────────────────────────────────────────────────────


def test_client_carries_key_timeout_and_no_sdk_retries(monkeypatch) -> None:
    capture: dict = {}
    monkeypatch.setattr(og, "_import_sdk", lambda: _make_fake_openai(capture))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-abcdef123456")

    provider = _provider(ProviderCfg(id="openai_gpt_image_2", request_timeout_s=42.0))
    provider._get_client()
    ck = capture["client_kwargs"]
    assert ck["api_key"] == "sk-test-abcdef123456"
    assert ck["timeout"] == 42.0
    assert ck["max_retries"] == 0  # provider/runner own retries, not the SDK
    assert "base_url" not in ck  # default endpoint


def test_client_honours_base_url_and_custom_key_env(monkeypatch) -> None:
    capture: dict = {}
    monkeypatch.setattr(og, "_import_sdk", lambda: _make_fake_openai(capture))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("MY_OPENAI_KEY", "sk-custom-9988776655")

    cfg = ProviderCfg(
        id="openai_gpt_image_2",
        api_key_env="MY_OPENAI_KEY",
        base_url="https://gateway.example/v1",
    )
    _provider(cfg)._get_client()
    assert capture["client_kwargs"]["api_key"] == "sk-custom-9988776655"
    assert capture["client_kwargs"]["base_url"] == "https://gateway.example/v1"


def test_missing_key_raises_fatal(monkeypatch) -> None:
    monkeypatch.setattr(og, "_import_sdk", lambda: _make_fake_openai({}))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(EditError) as ei:
        _provider()._get_client()
    assert ei.value.transient is False
    assert "OPENAI_API_KEY" in str(ei.value)


# ── error classification ─────────────────────────────────────────────────────


def test_classify_status_mapping() -> None:
    def err(status):
        e = Exception(f"boom {status}")
        e.status_code = status
        return og.OpenAIGptImageEditProvider._classify(e)

    assert err(400).transient is False
    assert err(401).transient is False
    assert err(429).transient is True
    assert err(503).transient is True
    # No status (connection/timeout) -> transient so retry tiers engage.
    assert og.OpenAIGptImageEditProvider._classify(Exception("conn reset")).transient is True


def test_classify_redacts_api_key() -> None:
    e = og.OpenAIGptImageEditProvider._classify(
        Exception("auth failed for key sk-proj-AbC123dEf456GhI789")
    )
    assert "sk-proj-AbC123dEf456GhI789" not in str(e)
    assert "sk-<redacted>" in str(e)


# ── edit() call shape ────────────────────────────────────────────────────────


def test_edit_match_input_sends_computed_size(monkeypatch) -> None:
    capture: dict = {}
    monkeypatch.setattr(og, "_import_sdk", lambda: _make_fake_openai(capture))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-abcdef123456")

    img = Image.new("RGB", (1920, 1080), (200, 200, 200))
    result = _provider().edit(
        img,
        "keep geometry, change material",
        {"quality": "high", "size": "FullHD", "aspect_ratio": "match_input_image"},
        request_id="req-1",
    )
    ek = capture["edit_kwargs"]
    assert ek["model"] == "gpt-image-2"
    assert ek["quality"] == "high"
    assert ek["background"] == "opaque"
    assert ek["n"] == 1
    assert ek["output_format"] == "png"
    assert "moderation" not in ek and "response_format" not in ek
    exp_w, exp_h = og.compute_gptimage2_dimensions(1920, 1080, "FullHD")
    assert ek["size"] == f"{exp_w}x{exp_h}"
    # image is passed as a (filename, bytes, content_type) tuple.
    assert isinstance(ek["image"], tuple) and ek["image"][2] == "image/png"
    assert result.image.mode == "RGB"
    assert result.response_metadata["model_id"] == "gpt-image-2"
    assert result.response_metadata["requested_size"] == f"{exp_w}x{exp_h}"


def test_edit_explicit_aspect_override(monkeypatch) -> None:
    capture: dict = {}
    monkeypatch.setattr(og, "_import_sdk", lambda: _make_fake_openai(capture))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-abcdef123456")

    img = Image.new("RGB", (1920, 1080), (10, 10, 10))  # 16:9 input...
    _provider().edit(img, "x", {"size": "2K", "aspect_ratio": "1:1"}, request_id="req-2")
    # ...but a 1:1 override should win -> square output.
    w, h = (int(v) for v in capture["edit_kwargs"]["size"].split("x"))
    assert w == h


def test_edit_decodes_returned_image(monkeypatch) -> None:
    capture: dict = {}
    monkeypatch.setattr(
        og, "_import_sdk", lambda: _make_fake_openai(capture, b64=_png_b64((24, 16)))
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-abcdef123456")
    result = _provider().edit(Image.new("RGB", (48, 32)), "p", {}, request_id="r")
    assert result.image.size == (24, 16)
    assert result.response_metadata["output_size"] == "24x16"


def test_edit_ignores_unknown_params(monkeypatch) -> None:
    # Presets shared with the Vertex providers may carry image_size; the GPT
    # provider must ignore keys it does not read instead of erroring.
    capture: dict = {}
    monkeypatch.setattr(og, "_import_sdk", lambda: _make_fake_openai(capture))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-abcdef123456")
    _provider().edit(Image.new("RGB", (64, 64)), "p", {"image_size": "2K"}, request_id="r")
    assert capture["edit_kwargs"]["quality"] == "high"  # fell back to default


@pytest.mark.parametrize(
    "bad",
    [
        {"quality": "ultra"},
        {"size": "8K"},
        {"background": "transparent"},
    ],
)
def test_edit_rejects_invalid_params(monkeypatch, bad: dict) -> None:
    monkeypatch.setattr(og, "_import_sdk", lambda: _make_fake_openai({}))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-abcdef123456")
    with pytest.raises(EditError) as ei:
        _provider().edit(Image.new("RGB", (64, 64)), "p", bad, request_id="r")
    assert ei.value.transient is False


def test_provider_registered() -> None:
    from gconbench.generation.providers import all_provider_ids

    assert "openai_gpt_image_2" in all_provider_ids()


# ── gpt-image-2.5 (flare): same call, wider quality ladder ──────────────────


def _provider_25() -> og.OpenAIGptImageEditProvider:
    from gconbench.generation.providers import build_provider

    return build_provider(ProviderCfg(id="openai_gpt_image_2_5_flare"), RetryCfg())


@pytest.mark.parametrize("quality", ["low", "medium", "high", "xhigh", "max"])
def test_gpt25_accepts_its_quality_ladder(monkeypatch, quality: str) -> None:
    capture: dict = {}
    monkeypatch.setattr(og, "_import_sdk", lambda: _make_fake_openai(capture))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-abcdef123456")
    _provider_25().edit(Image.new("RGB", (64, 64)), "p", {"quality": quality}, request_id="r")
    assert capture["edit_kwargs"]["model"] == "gpt-image-2.5-flare"
    assert capture["edit_kwargs"]["quality"] == quality


@pytest.mark.parametrize("quality", ["xhigh", "max"])
def test_gpt2_rejects_25_only_rungs(monkeypatch, quality: str) -> None:
    monkeypatch.setattr(og, "_import_sdk", lambda: _make_fake_openai({}))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-abcdef123456")
    with pytest.raises(EditError) as ei:
        _provider().edit(Image.new("RGB", (64, 64)), "p", {"quality": quality}, request_id="r")
    assert ei.value.transient is False


def test_gpt25_registered() -> None:
    from gconbench.generation.providers import all_provider_ids

    assert "openai_gpt_image_2_5_flare" in all_provider_ids()


def test_usage_token_counts_are_recorded(monkeypatch) -> None:
    # Spend is reported per editor from these counts.
    from types import SimpleNamespace

    usage = SimpleNamespace(
        input_tokens=900,
        output_tokens=272,
        total_tokens=1172,
        input_tokens_details=SimpleNamespace(image_tokens=850, text_tokens=50),
    )
    monkeypatch.setattr(og, "_import_sdk", lambda: _make_fake_openai({}, usage=usage))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-abcdef123456")
    md = _provider_25().edit(Image.new("RGB", (64, 64)), "p", {}, request_id="r").response_metadata
    assert md["input_tokens"] == "900"
    assert md["output_tokens"] == "272"
    assert md["input_image_tokens"] == "850"
    assert md["input_text_tokens"] == "50"

    monkeypatch.setattr(og, "_import_sdk", lambda: _make_fake_openai({}))
    bare = _provider_25().edit(Image.new("RGB", (64, 64)), "p", {}, request_id="r")
    assert "input_tokens" not in bare.response_metadata
