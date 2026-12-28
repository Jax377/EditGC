"""Deterministic mock providers for tests and offline dry runs.

``mock_deterministic`` always succeeds; output bytes are seeded by
``sha256(prompt + request_id)``.

``mock_transient_once`` raises ``EditError(transient=True)`` the first time
it sees a given ``request_id``, then succeeds on subsequent calls. Used to
exercise runner-level requeue behaviour without a network.
"""

from __future__ import annotations

import hashlib
import random
import threading

from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import register
from gconbench.generation.providers._base import EditError, EditProvider, EditResult


def _deterministic_image(prompt: str, request_id: str) -> tuple[Image.Image, int]:
    seed = int.from_bytes(
        hashlib.sha256(f"{prompt}|{request_id}".encode()).digest()[:8],
        "big",
    )
    rng = random.Random(seed)
    size = 64
    out = Image.new("RGB", (size, size))
    out.putdata(
        [
            (rng.randint(0, 255), rng.randint(0, 255), rng.randint(0, 255))
            for _ in range(size * size)
        ]
    )
    return out, seed


class MockEditProvider:
    provider_id = "mock_deterministic"
    provider_version = "mock/0.1.0"
    model_output_license_label = "model-output-mock"

    def __init__(self, cfg: ProviderCfg, retry: RetryCfg) -> None:
        self._cfg = cfg
        self._retry = retry

    def edit(
        self,
        image: Image.Image,
        prompt: str,
        params: dict,
        *,
        request_id: str,
    ) -> EditResult:
        out, seed = _deterministic_image(prompt, request_id)
        return EditResult(
            image=out,
            response_metadata={
                "mock_seed": str(seed),
                "input_size": f"{image.size[0]}x{image.size[1]}",
                "params_keys": ",".join(sorted(params)),
            },
            request_id=request_id,
        )


class MockTransientOnceProvider:
    """Fails first call per request_id (transient), succeeds thereafter."""

    provider_id = "mock_transient_once"
    provider_version = "mock-transient-once/0.1.0"
    model_output_license_label = "model-output-mock"

    def __init__(self, cfg: ProviderCfg, retry: RetryCfg) -> None:
        self._cfg = cfg
        self._retry = retry
        self._seen: set[str] = set()
        self._lock = threading.Lock()

    def edit(
        self,
        image: Image.Image,
        prompt: str,
        params: dict,
        *,
        request_id: str,
    ) -> EditResult:
        with self._lock:
            first = request_id not in self._seen
            self._seen.add(request_id)
        if first:
            raise EditError(
                f"flaky transient failure for {request_id}",
                transient=True,
                status_code=503,
            )
        out, seed = _deterministic_image(prompt, request_id)
        return EditResult(
            image=out,
            response_metadata={"mock_seed": str(seed), "retried": "true"},
            request_id=request_id,
        )


@register("mock_deterministic")
def _build_det(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    return MockEditProvider(cfg=cfg, retry=retry)


@register("mock_transient_once")
def _build_flaky(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    return MockTransientOnceProvider(cfg=cfg, retry=retry)
