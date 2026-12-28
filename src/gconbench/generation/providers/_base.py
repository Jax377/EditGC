"""EditProvider Protocol + EditResult / EditError.

A provider wraps a single image-edit model API. From the runner's perspective
it is stateless: ``edit(image, prompt, params, request_id)`` returns an
``EditResult`` or raises ``EditError``. Retry-on-transient is the provider's
responsibility, not the runner's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from PIL import Image


@dataclass(frozen=True)
class EditResult:
    image: Image.Image
    response_metadata: dict[str, str]
    request_id: str


class EditError(Exception):
    """Provider failure. ``transient=True`` means a future call may succeed."""

    def __init__(
        self,
        message: str,
        *,
        transient: bool,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.transient = transient
        self.status_code = status_code


@runtime_checkable
class EditProvider(Protocol):
    provider_id: str
    provider_version: str
    model_output_license_label: str

    def edit(
        self,
        image: Image.Image,
        prompt: str,
        params: dict,
        *,
        request_id: str,
    ) -> EditResult: ...


__all__ = ["EditError", "EditProvider", "EditResult"]
