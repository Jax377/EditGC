"""OpenAI image editing with gpt-image-2 and gpt-image-2.5-flare.

The ``images.edit`` call sends one input image and a prompt. Configure
``default_params`` or the preset's ``params_override`` in the generation YAML
(``docs/generation.md``).

- ``quality``: ``low`` | ``medium`` | ``high`` | ``auto`` (default ``high``).
  The 2.5 variant also accepts ``xhigh`` and ``max``.
- ``size``: a pixel-budget *tier* ``FullHD`` | ``2K`` | ``4K``
  (default ``FullHD``). Unlike the Gemini providers' literal ``image_size``
  preset, GPT Image takes an explicit ``"WxH"`` string, so the tier is
  converted to concrete dimensions that preserve the input aspect ratio,
  subject to the size constraints (edges multiple of 16,
  max edge < 3840, 655_360 <= pixels <= 8_294_400, long:short <= 3:1).
- ``aspect_ratio``: ``match_input_image`` (default) reads the input image's
  real dimensions; an explicit ``"W:H"`` (e.g. ``"16:9"``) overrides it.
- ``background``: ``opaque`` (default) | ``auto``.

Auth: ``OPENAI_API_KEY`` in the environment (override the var name per
provider via ``ProviderCfg.api_key_env``; override the endpoint via
``ProviderCfg.base_url``). See ``docs/setup.md`` for the OpenAI section.

No seed parameter is exposed by the API: sample diversity comes from
repeated calls, exactly like the Vertex providers. The provider records
``request_id`` and response metadata for provenance.
"""

from __future__ import annotations

import base64
import io
import math
import os
import random
import re
import threading
import time

from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import register
from gconbench.generation.providers._base import EditError, EditProvider, EditResult

MODEL_OUTPUT_LICENSE = "model-output-openai"

_DEFAULT_API_KEY_ENV = "OPENAI_API_KEY"

# Validate the YAML values before making a billed request.
_ALLOWED_QUALITY = frozenset({"low", "medium", "high", "auto"})
# The 2.5 variant accepts two additional quality settings.
_ALLOWED_QUALITY_25 = frozenset({"low", "medium", "high", "xhigh", "max", "auto"})
_ALLOWED_BACKGROUND = frozenset({"auto", "opaque"})

# Pixel-budget per size tier (from GPTImage2Adapter.js SIZE_TIERS). Chosen so
# the output stays within gpt-image-2's constraints while giving predictable
# resolution options.
SIZE_TIERS: dict[str, int] = {
    "FullHD": 2_000_000,  # safe default, below the ~3.69M experimental threshold
    "2K": 3_600_000,  # at the experimental threshold
    "4K": 7_800_000,  # below 8.29M max, leaves /16 rounding margin
}

_DIM_MULT = 16
_DIM_MAX_EDGE = 3824  # strictly < 3840, rounded to /16
_DIM_MIN_PIXELS = 655_360
_DIM_MAX_PIXELS = 8_294_400
_DIM_MAX_RATIO = 3

_TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})
_FATAL_STATUS = frozenset({400, 401, 403, 404})

# OpenAI keys look like ``sk-...`` / ``sk-proj-...``; redact before any error
# string lands in failures.jsonl or logs, matching the Vertex provider's
# project-id redaction.
_KEY_RE = re.compile(r"sk-[A-Za-z0-9_-]{8,}")


def _round_half_up(x: float) -> int:
    """Match JavaScript Math.round at exact halves by rounding toward +inf."""
    return math.floor(x + 0.5)


def compute_gptimage2_dimensions(
    input_width: int | float | None,
    input_height: int | float | None,
    size_tier: str = "FullHD",
) -> tuple[int, int]:
    """Constraint-satisfying ``(width, height)`` preserving the input AR.

    Direct port of ``computeGptImage2Dimensions`` in
    ``functions/src/ai/adapters/GPTImage2Adapter.js``. Targets the tier's
    pixel budget, scales the input AR onto it, then clamps to the gpt-image-2
    constraints (max edge, min/max pixels, 3:1 ratio). Falls back to a 3:2
    ratio when no input dimensions are supplied.
    """
    raw_ratio = input_width / input_height if input_width and input_height else 3 / 2
    ratio = max(1 / _DIM_MAX_RATIO, min(_DIM_MAX_RATIO, raw_ratio))
    target = SIZE_TIERS.get(size_tier, SIZE_TIERS["FullHD"])

    # pixels = w*h = w^2 / ratio  ->  w = sqrt(pixels * ratio)
    w = _round_half_up(math.sqrt(target * ratio) / _DIM_MULT) * _DIM_MULT
    h = _round_half_up((w / ratio) / _DIM_MULT) * _DIM_MULT

    # Clamp max edge (preserving AR within /16 rounding).
    if w > _DIM_MAX_EDGE:
        h = _round_half_up((h * _DIM_MAX_EDGE / w) / _DIM_MULT) * _DIM_MULT
        w = _DIM_MAX_EDGE
    if h > _DIM_MAX_EDGE:
        w = _round_half_up((w * _DIM_MAX_EDGE / h) / _DIM_MULT) * _DIM_MULT
        h = _DIM_MAX_EDGE

    # Floor minimum edge at one /16 unit.
    if w < _DIM_MULT:
        w = _DIM_MULT
    if h < _DIM_MULT:
        h = _DIM_MULT

    # Enforce min-pixel floor: grow the smaller edge to keep AR close.
    while w * h < _DIM_MIN_PIXELS:
        if w <= h:
            w += _DIM_MULT
        else:
            h += _DIM_MULT
        if w > _DIM_MAX_EDGE or h > _DIM_MAX_EDGE:
            break  # safety
    # Enforce max-pixel cap: shrink the larger edge.
    while w * h > _DIM_MAX_PIXELS:
        if w >= h:
            w -= _DIM_MULT
        else:
            h -= _DIM_MULT
        if w < _DIM_MULT or h < _DIM_MULT:
            break

    # Rounding to multiples of 16 can put a 3:1 input over the API limit
    # (e.g. 3000x1000 at 2K becomes 3280x1088). Trim the long edge to fit.
    while w != h and max(w, h) / min(w, h) > _DIM_MAX_RATIO:
        if w >= h:
            w -= _DIM_MULT
        else:
            h -= _DIM_MULT
        if w < _DIM_MULT or h < _DIM_MULT:
            break

    return w, h


def parse_aspect_ratio(ar: str | None) -> float | None:
    """Parse ``"3:2"`` / ``"16:9"`` into a numeric ratio.

    Returns ``None`` for ``match_input_image`` / empty / malformed input
    (the caller then reads the source image's real dimensions).
    """
    if not ar or ar == "match_input_image":
        return None
    parts = ar.split(":")
    if len(parts) != 2:
        return None
    try:
        num, den = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    if den == 0 or not math.isfinite(num) or not math.isfinite(den):
        return None
    return num / den


def _import_sdk():
    try:
        import openai
    except ImportError as e:
        raise EditError(
            "openai is not installed; run `uv sync --extra cloud`. "
            "See docs/setup.md for the OpenAI setup section.",
            transient=False,
        ) from e
    return openai


def _sdk_version() -> str:
    try:
        import openai

        return getattr(openai, "__version__", "unknown")
    except ImportError:
        return "missing"


class OpenAIGptImageEditProvider:
    model_output_license_label = MODEL_OUTPUT_LICENSE

    def __init__(
        self,
        *,
        provider_id: str,
        model_id: str,
        cfg: ProviderCfg,
        retry: RetryCfg,
        allowed_quality: frozenset[str] = _ALLOWED_QUALITY,
    ) -> None:
        self.provider_id = provider_id
        self.model_id = model_id
        self._allowed_quality = allowed_quality
        self.provider_version = f"openai=={_sdk_version()}/{model_id}"
        self._cfg = cfg
        self._retry = retry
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
            openai = _import_sdk()
            key_env = self._cfg.api_key_env or _DEFAULT_API_KEY_ENV
            api_key = os.environ.get(key_env)
            if not api_key:
                raise EditError(
                    f"{key_env} is not set; export your OpenAI API key. "
                    f"See docs/setup.md for the OpenAI setup section.",
                    transient=False,
                )
            client_kwargs: dict = {
                "api_key": api_key,
                # The runner + this provider own retry/backoff; disable the
                # SDK's own retry so a transient error is not retried twice
                # with compounding backoff.
                "max_retries": 0,
                "timeout": self._cfg.request_timeout_s,
            }
            if self._cfg.base_url:
                client_kwargs["base_url"] = self._cfg.base_url
            self._client = openai.OpenAI(**client_kwargs)
        return self._client

    def edit(
        self,
        image: Image.Image,
        prompt: str,
        params: dict,
        *,
        request_id: str,
    ) -> EditResult:
        client = self._get_client()

        quality = params.get("quality", "high")
        size_tier = params.get("size", "FullHD")
        background = params.get("background", "opaque")
        aspect_ratio = params.get("aspect_ratio", "match_input_image")

        if quality not in self._allowed_quality:
            raise EditError(
                f"invalid quality {quality!r}; allowed: {sorted(self._allowed_quality)}",
                transient=False,
            )
        if size_tier not in SIZE_TIERS:
            raise EditError(
                f"invalid size tier {size_tier!r}; allowed: {sorted(SIZE_TIERS)}",
                transient=False,
            )
        if background not in _ALLOWED_BACKGROUND:
            raise EditError(
                f"invalid background {background!r}; allowed: {sorted(_ALLOWED_BACKGROUND)}",
                transient=False,
            )

        # Determine the target aspect ratio, then concrete output dims.
        # Priority: explicit "W:H" override, else the source image's real
        # dimensions (mirrors GPTImage2Adapter.prepareInput).
        override = parse_aspect_ratio(aspect_ratio)
        if override is not None:
            ar_w: float | int = override
            ar_h: float | int = 1
        else:
            ar_w, ar_h = image.size
        out_w, out_h = compute_gptimage2_dimensions(ar_w, ar_h, size_tier)
        size_str = f"{out_w}x{out_h}"

        rgb = image if image.mode == "RGB" else image.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="PNG")
        # The SDK accepts a (filename, bytes, content_type) tuple as a file.
        image_file = ("input.png", buf.getvalue(), "image/png")

        # Request lossless PNG so the bytes we decode are exact; the pair
        # builder re-saves PNG anyway. PNG forbids output_compression, so it
        # is not sent. /edits also rejects `moderation` and `response_format`,
        # so neither is passed.
        last_error: EditError | None = None
        for attempt in range(self._retry.max_attempts):
            try:
                resp = client.images.edit(
                    model=self.model_id,
                    image=image_file,
                    prompt=prompt,
                    size=size_str,
                    quality=quality,
                    background=background,
                    n=1,
                    output_format="png",
                )
                return self._decode_response(
                    resp,
                    request_id,
                    size_str=size_str,
                    quality=quality,
                    background=background,
                )
            except EditError as e:
                if not e.transient or attempt == self._retry.max_attempts - 1:
                    raise
                last_error = e
            except Exception as e:
                err = self._classify(e)
                if not err.transient or attempt == self._retry.max_attempts - 1:
                    raise err from e
                last_error = err
            backoff_ms = random.uniform(
                0, min(self._retry.base_ms * (2**attempt), self._retry.cap_ms)
            )
            time.sleep(backoff_ms / 1000.0)
        if last_error is None:  # unreachable with RetryCfg.max_attempts >= 1
            raise EditError("retry loop made no attempt (max_attempts < 1?)", transient=False)
        raise last_error

    def _decode_response(
        self,
        resp,
        request_id: str,
        *,
        size_str: str,
        quality: str,
        background: str,
    ) -> EditResult:
        data = getattr(resp, "data", None) or []
        if not data:
            raise EditError("response has no image data", transient=False)
        b64 = getattr(data[0], "b64_json", None)
        if not b64:
            raise EditError("response image missing b64_json", transient=False)
        out = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        # Token counts are the spend record (price x tokens); only those present.
        usage = getattr(resp, "usage", None)
        details = getattr(usage, "input_tokens_details", None)
        counts = {
            "input_tokens": getattr(usage, "input_tokens", None),
            "output_tokens": getattr(usage, "output_tokens", None),
            "input_image_tokens": getattr(details, "image_tokens", None),
            "input_text_tokens": getattr(details, "text_tokens", None),
        }
        token_counts = {k: str(v) for k, v in counts.items() if isinstance(v, int)}
        return EditResult(
            image=out,
            response_metadata={
                "model_id": self.model_id,
                "requested_size": size_str,
                "quality": quality,
                "background": background,
                "output_size": f"{out.size[0]}x{out.size[1]}",
                "candidate_count": str(len(data)),
                **token_counts,
            },
            request_id=request_id,
        )

    @classmethod
    def _classify(cls, exc: Exception) -> EditError:
        msg = _KEY_RE.sub("sk-<redacted>", str(exc))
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
            # No HTTP status: connection errors, timeouts, SDK-internal
            # failures. Treat as transient so the retry/requeue tiers get a
            # chance; a genuinely fatal config error surfaces as a 4xx.
            transient = True
        return EditError(msg, transient=transient, status_code=status)


@register("openai_gpt_image_2")
def _build_gpt_image_2(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    return OpenAIGptImageEditProvider(
        provider_id="openai_gpt_image_2",
        model_id="gpt-image-2",
        cfg=cfg,
        retry=retry,
    )


@register("openai_gpt_image_2_5_flare")
def _build_gpt_image_25_flare(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    return OpenAIGptImageEditProvider(
        provider_id="openai_gpt_image_2_5_flare",
        model_id="gpt-image-2.5-flare",
        cfg=cfg,
        retry=retry,
        allowed_quality=_ALLOWED_QUALITY_25,
    )
