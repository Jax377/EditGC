"""Vertex AI Gemini image-edit provider (Nano Banana Pro and Nano Banana 2).

Wraps ``google-genai`` in ``vertexai=True`` mode. Two registry entries:

    vertex_gemini_nano_banana_pro -> gemini-3-pro-image
    vertex_gemini_nano_banana_2_1 -> gemini-nano-banana-2.1   (pay-as-you-go)

Auth: Application Default Credentials. Run ``gcloud auth application-default
login`` once per machine. Set ``GCONBENCH_VERTEX_PROJECT`` to your GCP
project id (or override per-provider via ``ProviderCfg.project_env``).

Provisioned Throughput (PT) depends on the base model ID and region.
The benchmark used ``gemini-3-pro-image`` at ``location: global``. A regional
endpoint can bypass that order and bill on demand (python-genai#2113).

Routing is set per call via ``X-Vertex-AI-LLM-Request-Type`` and selected by
``ProviderCfg.routing`` (``cfg.routing or default_routing``):

- ``pt_only`` (``dedicated``): PT only. A 429/RESOURCE_EXHAUSTED means the GSUs
  are momentarily full, so we WAIT (``pt_wait_max_retries`` / ``pt_wait_cap_s``)
  and retry on PT instead of spilling. The default for Nano Banana Pro; a run
  YAML may switch Pro to ``payg`` explicitly,
  while ``pt_first`` is rejected for Pro at build time.
- ``pt_first`` (header omitted): PT first, auto-spillover to pay-as-you-go. The
  spillover *tier* is chosen by ``X-Vertex-AI-LLM-Shared-Request-Type`` (omitted
  = standard, escalated to ``priority`` on a saturation 429 or eagerly via
  ``priority_tier``). The constructor default.
- ``payg`` (``shared``): skip PT entirely (pure pay-as-you-go). Nano Banana 2.1 default.

Every response's ``usageMetadata.trafficType`` is logged as
``[PT] <model> served via <type>`` and recorded in ``response_metadata``
(alongside ``routing``) so GSU consumption is verifiable
(``PROVISIONED_THROUGHPUT`` = GSUs hit; ``ON_DEMAND*`` = spilled to PAYG;
``UNKNOWN`` = field absent, never assumed on-demand). Under ``pt_only`` a
successful response is therefore always ``PROVISIONED_THROUGHPUT``.

No seed parameter is exposed by the SDK: sample diversity comes from
repeated calls. The provider records ``request_id`` and response metadata
for provenance instead of promising bitwise reproducibility.
"""

from __future__ import annotations

import io
import os
import random
import re
import threading
import time

from loguru import logger
from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import register
from gconbench.generation.providers._base import EditError, EditProvider, EditResult

MODEL_OUTPUT_LICENSE = "model-output-vertexai"

_DEFAULT_PROJECT_ENV = "GCONBENCH_VERTEX_PROJECT"

_SAFETY_CATEGORIES = (
    "HARM_CATEGORY_HARASSMENT",
    "HARM_CATEGORY_HATE_SPEECH",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT",
    "HARM_CATEGORY_DANGEROUS_CONTENT",
)

# usageMetadata counts copied into response_metadata (spend = tokens x list price).
_TOKEN_COUNT_FIELDS = (
    "prompt_token_count",
    "candidates_token_count",
    "thoughts_token_count",
    "total_token_count",
)

_TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})
_FATAL_STATUS = frozenset({400, 401, 403, 404})


def _import_sdk():
    try:
        from google import genai
        from google.genai import types
    except ImportError as e:
        raise EditError(
            "google-genai is not installed; run `uv sync --extra cloud`. "
            "See docs/setup.md for the Vertex AI setup section.",
            transient=False,
        ) from e
    return genai, types


def _sdk_version() -> str:
    try:
        import google.genai as g

        return getattr(g, "__version__", "unknown")
    except ImportError:
        return "missing"


def _traffic_type_name(raw) -> str | None:
    """Normalize a ``usageMetadata.traffic_type`` value to its enum-name string.

    google-genai returns a ``TrafficType`` (a str-subclass enum, e.g.
    ``PROVISIONED_THROUGHPUT`` / ``ON_DEMAND``); a different SDK or a raw
    transport may hand back a plain string. Returns ``None`` only when the field
    is genuinely absent, so the caller can log ``UNKNOWN`` instead of silently
    assuming on-demand.
    """
    if raw is None:
        return None
    name = getattr(raw, "name", None)
    if isinstance(name, str) and name:
        return name
    value = getattr(raw, "value", None)
    if isinstance(value, str) and value:
        return value
    text = str(raw)
    return text or None


class VertexGeminiEditProvider:
    model_output_license_label = MODEL_OUTPUT_LICENSE

    def __init__(
        self,
        *,
        provider_id: str,
        model_id: str,
        cfg: ProviderCfg,
        retry: RetryCfg,
        default_routing: str = "pt_first",
        allowed_routings: frozenset[str] | None = None,
    ) -> None:
        self.provider_id = provider_id
        self.model_id = model_id
        self.provider_version = f"google-genai=={_sdk_version()}/{model_id}"
        self._cfg = cfg
        self._retry = retry
        # default_routing is what a run YAML gets when it omits `routing`.
        # allowed_routings (Nano Banana Pro -> pt_only or payg) rejects a mode at
        # build time instead of billing it silently: Pro never runs pt_first, which
        # would mix PT and on-demand calls within one run.
        routing = cfg.routing or default_routing
        if allowed_routings is not None and routing not in allowed_routings:
            raise ValueError(
                f"{provider_id} does not allow routing={routing!r}; "
                f"allowed: {sorted(allowed_routings)}."
            )
        self._routing = routing
        self._client = None
        self._client_lock = threading.Lock()

    def _get_client(self):
        if self._client is not None:
            return self._client
        # The runner shares one provider instance across worker threads; the
        # lock keeps concurrent first calls from building duplicate clients.
        with self._client_lock:
            if self._client is not None:
                return self._client
            genai, types = _import_sdk()
            project_env = self._cfg.project_env or _DEFAULT_PROJECT_ENV
            project = os.environ.get(project_env)
            if not project:
                raise EditError(
                    f"{project_env} is not set; export your GCP project id and run "
                    f"`gcloud auth application-default login`. See docs/setup.md.",
                    transient=False,
                )
            if self._routing == "pt_only" and self._cfg.location != "global":
                # A regional endpoint never reaches the PT order, so "pt_only"
                # would still bill on-demand (python-genai#2113). Warn loudly
                # rather than silently defeating the whole point of pt_only.
                logger.warning(
                    f"[PT] {self.model_id}: routing=pt_only but location="
                    f"{self._cfg.location!r}. Regional endpoints bypass Provisioned "
                    f"Throughput and bill on-demand; the order is in region 'global'. "
                    f"Set location: global."
                )
            # Always apply the configured per-request timeout (google-genai
            # expects milliseconds). request_timeout_s was previously never
            # read, so a hung HTTP request blocked a worker forever while the
            # YAML promised a 60/90 s deadline.
            #
            # Provisioned Throughput routing is deliberately NOT baked into the
            # client. We never set X-Vertex-AI-LLM-Request-Type, so every call
            # hits the PT order first and auto-spills to pay-as-you-go when the
            # GSUs are saturated. The spillover *tier* header
            # (X-Vertex-AI-LLM-Shared-Request-Type) is attached per call in
            # edit() so a saturation 429 can escalate standard -> priority
            # spillover without rebuilding the shared client.
            http_kwargs: dict = {"timeout": int(self._cfg.request_timeout_s * 1000)}
            self._client = genai.Client(
                vertexai=True,
                project=project,
                location=self._cfg.location,
                http_options=types.HttpOptions(**http_kwargs),
            )
        return self._client

    def edit(
        self,
        image: Image.Image,
        prompt: str,
        params: dict,
        *,
        request_id: str,
    ) -> EditResult:
        _, types = _import_sdk()
        client = self._get_client()

        buf = io.BytesIO()
        image.convert("RGB").save(buf, format="PNG")
        contents = [
            types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"),
            prompt,
        ]
        image_size = params.get("image_size", "2K")
        aspect_ratio = params.get("aspect_ratio", "match_input_image")
        ic_dict: dict = {"image_size": image_size}
        if aspect_ratio != "match_input_image":
            ic_dict["aspect_ratio"] = aspect_ratio

        routing = self._routing
        # The spillover tier (X-Vertex-AI-LLM-Shared-Request-Type) only matters
        # when pay-as-you-go is actually allowed. Under pt_only, priority IS
        # on-demand, so it is forced off.
        use_priority = self._cfg.priority_tier and routing != "pt_only"

        attempt = 0  # normal transient budget: timeouts, 5xx, pt_first/payg 429s
        pt_waits = 0  # pt_only only: waits for a free GSU; not failures
        while True:
            config = self._build_config(types, ic_dict, routing=routing, priority=use_priority)
            try:
                resp = client.models.generate_content(
                    model=self.model_id,
                    contents=contents,
                    config=config,
                )
                return self._decode_response(resp, request_id)
            except EditError as e:
                err, cause = e, None
            except Exception as e:
                err, cause = self._classify(e), e

            if not err.transient:
                raise err from cause

            saturated = self._is_saturation(err)

            # PT-only: a 429 means the GSUs are momentarily full. Wait for capacity
            # and retry on the SAME dedicated routing; never spill to on-demand.
            if routing == "pt_only" and saturated:
                max_waits = self._cfg.pt_wait_max_retries
                if max_waits is not None and pt_waits >= max_waits:
                    # Finite budget exhausted: surface a transient error so the
                    # runner may requeue or record it. Never a silent PAYG spill.
                    # The default max_waits is None (wait indefinitely), so Pro
                    # never reaches here and never gives up on PT.
                    raise err from cause
                pt_waits += 1
                # Cap the exponent before min() so an unbounded wait never computes
                # an astronomically large power.
                delay = random.uniform(
                    0,
                    min(
                        self._retry.base_ms / 1000.0 * (2 ** min(pt_waits - 1, 30)),
                        self._cfg.pt_wait_cap_s,
                    ),
                )
                budget = "inf" if max_waits is None else str(max_waits)
                logger.info(
                    f"[PT] {self.model_id} dedicated capacity full (429); waiting "
                    f"{delay:.1f}s for a GSU (wait {pt_waits}/{budget})"
                )
                time.sleep(delay)
                continue

            # Normal transient retry budget (timeouts, 5xx, and pt_first/payg 429s).
            if attempt >= self._retry.max_attempts - 1:
                raise err from cause
            if routing == "pt_first" and not use_priority and saturated:
                use_priority = True
                logger.info(
                    f"[PT] {self.model_id} hit 429/RESOURCE_EXHAUSTED; escalating "
                    f"pay-as-you-go spillover to priority for the retry"
                )
            attempt += 1
            backoff_ms = random.uniform(
                0, min(self._retry.base_ms * (2 ** (attempt - 1)), self._retry.cap_ms)
            )
            time.sleep(backoff_ms / 1000.0)

    def _build_config(self, types, ic_dict: dict, *, routing: str, priority: bool):
        headers: dict[str, str] = {}
        # Header #1 (the PT switch): "dedicated" = PT only (429 on saturation),
        # "shared" = pure pay-as-you-go, omitted = PT first then auto-spillover.
        if routing == "pt_only":
            headers["X-Vertex-AI-LLM-Request-Type"] = "dedicated"
        elif routing == "payg":
            headers["X-Vertex-AI-LLM-Request-Type"] = "shared"
        # Header #2 (spillover tier): only picks WHICH pay-as-you-go tier absorbs
        # the spillover; never a PT on/off switch. Not set under pt_only.
        if priority:
            headers["X-Vertex-AI-LLM-Shared-Request-Type"] = "priority"
        kwargs: dict = {
            "response_modalities": ["TEXT", "IMAGE"],
            "image_config": ic_dict,
            "safety_settings": [
                {"category": c, "threshold": "BLOCK_ONLY_HIGH"} for c in _SAFETY_CATEGORIES
            ],
        }
        if headers:
            kwargs["http_options"] = types.HttpOptions(headers=headers)
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _is_saturation(err: EditError | None) -> bool:
        """True for a PT/quota saturation 429 (RESOURCE_EXHAUSTED)."""
        if err is None:
            return False
        if err.status_code == 429:
            return True
        return "RESOURCE_EXHAUSTED" in str(err)

    def _decode_response(self, resp, request_id: str) -> EditResult:
        # Provisioned Throughput verification: read usageMetadata.trafficType so we
        # can PROVE the GSUs were consumed. PROVISIONED_THROUGHPUT = PT hit;
        # ON_DEMAND* = spilled to pay-as-you-go; absent => UNKNOWN (never silently
        # assume on-demand). Logged for every response, including content blocks.
        usage = getattr(resp, "usage_metadata", None)
        raw_traffic = getattr(usage, "traffic_type", None) if usage is not None else None
        traffic_type = _traffic_type_name(raw_traffic) or "UNKNOWN"
        logger.info(f"[PT] {self.model_id} served via {traffic_type}")
        # Token counts are the spend record (price x tokens); only those present.
        token_counts = {
            name: str(n)
            for name in _TOKEN_COUNT_FIELDS
            if isinstance(n := getattr(usage, name, None), int)
        }

        candidates = getattr(resp, "candidates", None) or []
        if not candidates:
            # Surface the block reason: a content-policy block and a plain
            # empty response were previously indistinguishable in
            # failures.jsonl.
            block = getattr(getattr(resp, "prompt_feedback", None), "block_reason", None)
            raise EditError(f"response has no candidates (block_reason={block})", transient=False)
        cand = candidates[0]
        finish_reason = str(getattr(cand, "finish_reason", "unknown"))
        content = getattr(cand, "content", None)
        parts = getattr(content, "parts", None) or [] if content is not None else []
        img_part = next((p for p in parts if getattr(p, "inline_data", None)), None)
        if img_part is None:
            text = next((getattr(p, "text", None) for p in parts if getattr(p, "text", None)), None)
            snippet = f"; text={text[:120]!r}" if text else ""
            raise EditError(
                f"no image in response; finish_reason={finish_reason}{snippet}",
                transient=False,
            )
        data = img_part.inline_data.data
        out = Image.open(io.BytesIO(data)).convert("RGB")
        return EditResult(
            image=out,
            response_metadata={
                "model_id": self.model_id,
                "finish_reason": finish_reason,
                "candidate_count": str(len(candidates)),
                "routing": self._routing,
                "traffic_type": traffic_type,
                **token_counts,
            },
            request_id=request_id,
        )

    @staticmethod
    def _classify(exc: Exception) -> EditError:
        # API error bodies embed the request resource name including the GCP
        # project id; redact before the message lands in failures.jsonl/logs
        # (the id is deliberately kept in an env var, not in artifacts).
        msg = re.sub(r"projects/[^/\s'\"]+", "projects/<redacted>", str(exc))
        status: int | None = None
        for attr in ("status_code", "code", "http_status"):
            v = getattr(exc, attr, None)
            if isinstance(v, int):
                status = v
                break
        if status in _FATAL_STATUS:
            transient = False
        elif status in _TRANSIENT_STATUS:
            transient = True
        else:
            transient = True
        return EditError(msg, transient=transient, status_code=status)


@register("vertex_gemini_nano_banana_pro")
def _build_pro(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    return VertexGeminiEditProvider(
        provider_id="vertex_gemini_nano_banana_pro",
        model_id="gemini-3-pro-image",  # GA model; the -preview id retired (404)
        cfg=cfg,
        retry=retry,
        # Keep dedicated and on-demand billing separate. Require the caller
        # to request pay-as-you-go explicitly for this provider.
        default_routing="pt_only",
        allowed_routings=frozenset({"pt_only", "payg"}),
    )


@register("vertex_gemini_nano_banana_2_1")
def _build_nano_banana_2_1(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    # The benchmark used pay-as-you-go routing for Nano Banana 2.1.
    return VertexGeminiEditProvider(
        provider_id="vertex_gemini_nano_banana_2_1",
        model_id="gemini-nano-banana-2.1",
        cfg=cfg,
        retry=retry,
        default_routing="payg",
        allowed_routings=frozenset({"payg"}),
    )
