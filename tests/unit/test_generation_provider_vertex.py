"""Vertex provider unit tests with a faked SDK (no network, no google-genai).

Covers audit G2 (request_timeout_s was never applied to the HTTP client),
G9 (repeatable --filter), G11 (project id redaction in error messages), and
the Provisioned Throughput routing + verification work:

- the order's base model id is what the pro provider sends,
- the spillover-tier header is omitted on the normal path and escalated to
  ``priority`` only on a saturation 429 (and eagerly when ``priority_tier``),
- ``usageMetadata.trafficType`` is read, logged, and surfaced so GSU
  consumption is provable (``UNKNOWN`` when the field is absent).
"""

from __future__ import annotations

import io

from PIL import Image

from gconbench.generation.cli import _parse_filter_args
from gconbench.generation.config import PresetFilter, ProviderCfg, RetryCfg
from gconbench.generation.presets import PromptPreset
from gconbench.generation.providers import vertex_gemini as vg
from gconbench.generation.runner import _filter_presets

_SHARED_HEADER = "X-Vertex-AI-LLM-Shared-Request-Type"
_ROUTING_HEADER = "X-Vertex-AI-LLM-Request-Type"


# fake google-genai surface


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


class _InlineData:
    def __init__(self, data: bytes) -> None:
        self.data = data


class _Part:
    def __init__(self, *, data: bytes | None = None, text: str | None = None) -> None:
        self.inline_data = _InlineData(data) if data is not None else None
        self.text = text


class _Content:
    def __init__(self, parts: list[_Part]) -> None:
        self.parts = parts


class _Candidate:
    def __init__(self, parts: list[_Part], finish_reason: str = "STOP") -> None:
        self.content = _Content(parts)
        self.finish_reason = finish_reason


class _Usage:
    def __init__(self, traffic_type) -> None:
        self.traffic_type = traffic_type


class _Resp:
    """A fake GenerateContentResponse carrying an image part + usage metadata.

    ``traffic_type=...`` sets ``usage_metadata.traffic_type``; passing
    ``usage_metadata=None`` (via ``with_usage=False``) models the field being
    absent entirely.
    """

    def __init__(self, *, traffic_type="PROVISIONED_THROUGHPUT", with_usage: bool = True) -> None:
        self.candidates = [_Candidate([_Part(data=_png_bytes())])]
        self.usage_metadata = _Usage(traffic_type) if with_usage else None
        self.prompt_feedback = None


class _Saturation429Error(Exception):
    code = 429  # _classify reads .code -> status_code=429 -> transient


class FakeHttpOptions:
    def __init__(self, **kw) -> None:
        self.kw = kw
        self.headers = kw.get("headers")


class FakeConfig:
    def __init__(self, **kw) -> None:
        self.kw = kw


class _FakePartFactory:
    @staticmethod
    def from_bytes(*, data: bytes, mime_type: str):
        return ("img", mime_type)


class FakeTypes:
    HttpOptions = FakeHttpOptions
    GenerateContentConfig = FakeConfig
    Part = _FakePartFactory


class FakeModels:
    """Pops one scripted response (or exception) per generate_content call."""

    def __init__(self, script: list) -> None:
        self._script = list(script)
        self.calls: list[tuple[str, FakeConfig]] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, config))
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeClient:
    def __init__(self, models: FakeModels) -> None:
        self.models = models


def _provider(
    monkeypatch,
    *,
    priority_tier: bool = False,
    routing: str | None = None,
    default_routing: str = "pt_first",
    pt_wait_max_retries: int | None = None,
) -> vg.VertexGeminiEditProvider:
    monkeypatch.setattr(vg, "_import_sdk", lambda: (object(), FakeTypes))
    cfg = ProviderCfg(
        id="vertex_gemini_nano_banana_pro",
        priority_tier=priority_tier,
        routing=routing,
        pt_wait_max_retries=pt_wait_max_retries,
        pt_wait_cap_s=0.001,  # near-zero so the wait loop does not actually sleep
    )
    # Tiny backoff so the 429-retry test does not actually sleep.
    retry = RetryCfg(max_attempts=3, base_ms=1, cap_ms=1)
    return vg.VertexGeminiEditProvider(
        provider_id="vertex_gemini_nano_banana_pro",
        model_id="gemini-3-pro-image",
        cfg=cfg,
        retry=retry,
        default_routing=default_routing,
    )


def _request_type(config) -> str | None:
    http = config.kw.get("http_options")
    return http.headers.get(_ROUTING_HEADER) if http else None


def _shared_type(config) -> str | None:
    http = config.kw.get("http_options")
    return http.headers.get(_SHARED_HEADER) if http else None


def _run_edit(provider: vg.VertexGeminiEditProvider, script: list) -> tuple:
    models = FakeModels(script)
    provider._client = FakeClient(models)  # skip the real genai.Client build
    result = provider.edit(
        Image.new("RGB", (8, 8), (5, 5, 5)),
        "preserve the geometry",
        {"image_size": "1K", "aspect_ratio": "match_input_image"},
        request_id="r1",
    )
    return result, models


# client construction


def test_client_carries_timeout_and_no_routing_headers(monkeypatch) -> None:
    captured: dict = {}

    class CapHttpOptions:
        def __init__(self, **kw):
            captured["http"] = kw

    class CapTypes:
        HttpOptions = CapHttpOptions

    class CapClient:
        def __init__(self, **kw):
            captured["client"] = kw

    class CapGenai:
        Client = CapClient

    monkeypatch.setattr(vg, "_import_sdk", lambda: (CapGenai, CapTypes))
    monkeypatch.setenv("GCONBENCH_VERTEX_PROJECT", "proj-x")

    cfg = ProviderCfg(id="vertex_gemini_nano_banana_pro", request_timeout_s=42.0)
    provider = vg.VertexGeminiEditProvider(provider_id="p", model_id="m", cfg=cfg, retry=RetryCfg())
    provider._get_client()
    assert captured["http"]["timeout"] == 42000  # google-genai expects ms
    assert "headers" not in captured["http"]  # routing lives per-call, not on the client

    # priority_tier no longer touches the shared client: the spillover-tier header
    # is attached per request in edit(), so a 429 can escalate without a rebuild.
    captured.clear()
    cfg2 = ProviderCfg(id="x", request_timeout_s=10.0, priority_tier=True)
    provider2 = vg.VertexGeminiEditProvider(
        provider_id="p", model_id="m", cfg=cfg2, retry=RetryCfg()
    )
    provider2._get_client()
    assert captured["http"]["timeout"] == 10000
    assert "headers" not in captured["http"]


# model id / region binding


def test_pro_provider_sends_order_base_model() -> None:
    # PT binds to the EXACT base model id; the pro registry entry must send the
    # order's id. The GA model is gemini-3-pro-image (the -preview id retired and
    # now 404s), and the PT order is on the GA model.
    provider = vg._build_pro(ProviderCfg(id="vertex_gemini_nano_banana_pro"), RetryCfg())
    assert provider.model_id == "gemini-3-pro-image"


def test_default_location_matches_order_region() -> None:
    assert ProviderCfg(id="vertex_gemini_nano_banana_pro").location == "global"


# PT routing: header omission + 429 escalation


def test_no_spillover_header_on_normal_path(monkeypatch) -> None:
    provider = _provider(monkeypatch)
    _result, models = _run_edit(provider, [_Resp()])
    assert len(models.calls) == 1
    config = models.calls[0][1]
    # Header #1 (PT switch) is never set; header #2 (spillover tier) is absent.
    assert "http_options" not in config.kw
    assert provider._cfg.priority_tier is False


def test_escalates_to_priority_on_saturation_429(monkeypatch) -> None:
    provider = _provider(monkeypatch)
    _result, models = _run_edit(provider, [_Saturation429Error("429 RESOURCE_EXHAUSTED"), _Resp()])
    assert len(models.calls) == 2

    first_cfg = models.calls[0][1]
    second_cfg = models.calls[1][1]
    assert "http_options" not in first_cfg.kw  # standard spillover first
    headers = second_cfg.kw["http_options"].headers
    assert headers[_SHARED_HEADER] == "priority"  # escalated on retry
    assert _ROUTING_HEADER not in headers  # PT still retried first


def test_priority_tier_sets_header_from_first_attempt(monkeypatch) -> None:
    provider = _provider(monkeypatch, priority_tier=True)
    _result, models = _run_edit(provider, [_Resp()])
    headers = models.calls[0][1].kw["http_options"].headers
    assert headers[_SHARED_HEADER] == "priority"
    assert _ROUTING_HEADER not in headers


# PT-only routing: dedicated header + wait-for-capacity


def test_pro_defaults_to_pt_only() -> None:
    # The PT order is for the Pro model, so its generations must be PT-only by
    # default even when a run YAML omits `routing`.
    provider = vg._build_pro(ProviderCfg(id="vertex_gemini_nano_banana_pro"), RetryCfg())
    assert provider._routing == "pt_only"


def test_pro_accepts_explicit_payg_but_never_pt_first() -> None:
    import pytest

    # The PT order lapsed (2026-10-14), so a run YAML may opt Pro into pure
    # pay-as-you-go explicitly. pt_first stays rejected: it would mix PT and
    # on-demand billing silently within one run.
    with pytest.raises(ValueError, match="pt_first"):
        vg._build_pro(
            ProviderCfg(id="vertex_gemini_nano_banana_pro", routing="pt_first"), RetryCfg()
        )
    payg = vg._build_pro(
        ProviderCfg(id="vertex_gemini_nano_banana_pro", routing="payg"), RetryCfg()
    )
    assert payg._routing == "payg"
    ok = vg._build_pro(
        ProviderCfg(id="vertex_gemini_nano_banana_pro", routing="pt_only"), RetryCfg()
    )
    assert ok._routing == "pt_only"


def test_nano_banana_2_1_is_registered_on_its_ga_model() -> None:
    from gconbench.generation.providers import build_provider

    provider = build_provider(ProviderCfg(id="vertex_gemini_nano_banana_2_1"), RetryCfg())
    assert isinstance(provider, vg.VertexGeminiEditProvider)
    assert provider.model_id == "gemini-nano-banana-2.1"
    assert provider.provider_version.endswith("/gemini-nano-banana-2.1")
    # No PT order exists for this model: pure pay-as-you-go, and a PT routing
    # (which would wait forever or spill silently) is rejected at build time.
    assert provider._routing == "payg"
    import pytest

    for bad in ("pt_only", "pt_first"):
        with pytest.raises(ValueError, match="does not allow"):
            build_provider(ProviderCfg(id="vertex_gemini_nano_banana_2_1", routing=bad), RetryCfg())


def test_nano_banana_2_1_payg_sends_shared_header(monkeypatch) -> None:
    monkeypatch.setattr(vg, "_import_sdk", lambda: (object(), FakeTypes))
    provider = vg._build_nano_banana_2_1(
        ProviderCfg(id="vertex_gemini_nano_banana_2_1", pt_wait_cap_s=0.001),
        RetryCfg(max_attempts=3, base_ms=1, cap_ms=1),
    )
    result, models = _run_edit(provider, [_Resp(traffic_type="ON_DEMAND")])
    assert models.calls[0][0] == "gemini-nano-banana-2.1"
    assert _request_type(models.calls[0][1]) == "shared"
    assert result.response_metadata["traffic_type"] == "ON_DEMAND"


def test_usage_token_counts_are_recorded(monkeypatch) -> None:
    # Spend is reported per editor from these counts, so every
    # response carries them; absent fields are omitted, never invented.
    provider = _provider(monkeypatch, routing="payg")
    resp = _Resp(traffic_type="ON_DEMAND")
    resp.usage_metadata.prompt_token_count = 1290
    resp.usage_metadata.candidates_token_count = 1120
    resp.usage_metadata.thoughts_token_count = 250
    result, _ = _run_edit(provider, [resp])
    md = result.response_metadata
    assert md["prompt_token_count"] == "1290"
    assert md["candidates_token_count"] == "1120"
    assert md["thoughts_token_count"] == "250"

    bare, _ = _run_edit(_provider(monkeypatch, routing="payg"), [_Resp(traffic_type="ON_DEMAND")])
    assert "prompt_token_count" not in bare.response_metadata


def test_pt_only_sends_dedicated_header(monkeypatch) -> None:
    provider = _provider(monkeypatch, routing="pt_only")
    result, models = _run_edit(provider, [_Resp()])
    assert _request_type(models.calls[0][1]) == "dedicated"
    assert _shared_type(models.calls[0][1]) is None  # priority is on-demand, never set
    assert result.response_metadata["routing"] == "pt_only"


def test_pt_only_waits_then_succeeds_on_pt(monkeypatch) -> None:
    provider = _provider(monkeypatch, routing="pt_only", pt_wait_max_retries=5)
    result, models = _run_edit(
        provider,
        [_Saturation429Error("429 RESOURCE_EXHAUSTED"), _Saturation429Error("429"), _Resp()],
    )
    assert len(models.calls) == 3  # waited twice, then PT served it
    # Every attempt stayed on dedicated PT routing; nothing ever spilled.
    assert all(_request_type(c) == "dedicated" for _m, c in models.calls)
    assert all(_shared_type(c) is None for _m, c in models.calls)
    assert result.response_metadata["traffic_type"] == "PROVISIONED_THROUGHPUT"


def test_pt_only_waits_indefinitely_by_default(monkeypatch) -> None:
    # The Pro default (pt_wait_max_retries=None) must never give up on PT: it keeps
    # waiting past any finite budget until a GSU frees.
    provider = _provider(monkeypatch, routing="pt_only")
    assert provider._cfg.pt_wait_max_retries is None
    script = [_Saturation429Error("429")] * 25 + [_Resp()]
    result, models = _run_edit(provider, script)
    assert len(models.calls) == 26  # 25 saturations waited out, never gave up
    assert all(_request_type(c) == "dedicated" for _m, c in models.calls)
    assert result.response_metadata["traffic_type"] == "PROVISIONED_THROUGHPUT"


def test_pt_only_never_escalates_to_priority(monkeypatch) -> None:
    # Even with priority_tier set, pt_only must not attach the spillover header
    # (priority IS on-demand, which would defeat PT-only).
    provider = _provider(monkeypatch, routing="pt_only", priority_tier=True)
    _result, models = _run_edit(provider, [_Saturation429Error("429"), _Resp()])
    assert all(_shared_type(c) is None for _m, c in models.calls)
    assert all(_request_type(c) == "dedicated" for _m, c in models.calls)


def test_pt_only_gives_up_after_wait_budget_without_spilling(monkeypatch) -> None:
    import pytest

    from gconbench.generation.providers._base import EditError

    provider = _provider(monkeypatch, routing="pt_only", pt_wait_max_retries=2)
    models = FakeModels([_Saturation429Error("429")] * 5)
    provider._client = FakeClient(models)
    with pytest.raises(EditError) as exc:
        provider.edit(
            Image.new("RGB", (8, 8)),
            "p",
            {"image_size": "1K"},
            request_id="r1",
        )
    # initial attempt + 2 waits = 3 dedicated calls, then surfaced (transient) so
    # the runner can requeue; it never switched to shared/priority.
    assert len(models.calls) == 3
    assert all(_request_type(c) == "dedicated" for _m, c in models.calls)
    assert exc.value.transient is True


def test_payg_sends_shared_header(monkeypatch) -> None:
    provider = _provider(monkeypatch, routing="payg")
    _result, models = _run_edit(provider, [_Resp()])
    assert _request_type(models.calls[0][1]) == "shared"


# PT verification: trafficType read + surfaced


def test_traffic_type_surfaced_from_usage_metadata(monkeypatch) -> None:
    provider = _provider(monkeypatch)
    result, _models = _run_edit(provider, [_Resp(traffic_type="PROVISIONED_THROUGHPUT")])
    assert result.response_metadata["traffic_type"] == "PROVISIONED_THROUGHPUT"


def test_traffic_type_on_demand_surfaced(monkeypatch) -> None:
    provider = _provider(monkeypatch)
    result, _models = _run_edit(provider, [_Resp(traffic_type="ON_DEMAND")])
    assert result.response_metadata["traffic_type"] == "ON_DEMAND"


def test_traffic_type_unknown_when_absent(monkeypatch) -> None:
    provider = _provider(monkeypatch)
    result, _models = _run_edit(provider, [_Resp(with_usage=False)])
    # Absent field -> UNKNOWN, never silently assumed on-demand.
    assert result.response_metadata["traffic_type"] == "UNKNOWN"


def test_traffic_type_name_handles_enum_string_and_none() -> None:
    class _EnumLike:
        name = "PROVISIONED_THROUGHPUT"

    assert vg._traffic_type_name(_EnumLike()) == "PROVISIONED_THROUGHPUT"
    assert vg._traffic_type_name("ON_DEMAND") == "ON_DEMAND"
    assert vg._traffic_type_name(None) is None


def test_is_saturation_detects_429_and_resource_exhausted() -> None:
    from gconbench.generation.providers._base import EditError

    assert vg.VertexGeminiEditProvider._is_saturation(
        EditError("x", transient=True, status_code=429)
    )
    assert vg.VertexGeminiEditProvider._is_saturation(
        EditError("503 RESOURCE_EXHAUSTED", transient=True)
    )
    assert not vg.VertexGeminiEditProvider._is_saturation(
        EditError("500 internal", transient=True, status_code=500)
    )
    assert not vg.VertexGeminiEditProvider._is_saturation(None)


# existing coverage (unchanged)


def test_classify_redacts_project_id() -> None:
    err = vg.VertexGeminiEditProvider._classify(
        Exception("404 projects/secret-proj-123/locations/global not found")
    )
    assert "secret-proj-123" not in str(err)
    assert "projects/<redacted>" in str(err)


def _preset(name: str, category: str = "preserving") -> PromptPreset:
    return PromptPreset(
        name=name,
        category=category,
        prompt_text="x",
        intensity="low",
        expected_geometric_change_band="none",
    )


def test_parse_filter_accumulates_repeated_keys() -> None:
    out = _parse_filter_args(["name=a", "name=b", "category=preserving"])
    assert out == {"name": {"a", "b"}, "category": {"preserving"}}


def test_filter_presets_selects_multiple_names() -> None:
    presets = [_preset("a"), _preset("b"), _preset("c")]
    out = _filter_presets(presets, PresetFilter(), {"name": {"a", "c"}})
    assert sorted(p.name for p in out) == ["a", "c"]
