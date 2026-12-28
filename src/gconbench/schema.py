"""Canonical pair schema.

Every dataset adapter must emit ``CanonicalPair``. Every metric reads
``CanonicalPair``. The schema is the contract. Changes require a schema-aware
test and a note in ``docs/schema.md``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    field_validator,
    model_serializer,
    model_validator,
)

Colorspace = Literal["sRGB", "linear", "gray", "depth_metric"]
PairKind = Literal[
    "real_real",
    "synth_synth",
    "real_cad",
    "photo_render",
    "modality",
    "model_edit",
]

SHA256_LEN = 64
_HEX = set("0123456789abcdef")


def _validate_sha256(value: str) -> str:
    if len(value) != SHA256_LEN or not set(value).issubset(_HEX):
        raise ValueError("sha256 must be 64 lowercase hex characters")
    return value


class ImageRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., description="Path relative to GCONBENCH_DATA_ROOT.")
    sha256: str
    height: int = Field(..., gt=0)
    width: int = Field(..., gt=0)
    channels: int = Field(..., gt=0)
    colorspace: Colorspace
    crop: tuple[int, int, int, int] | None = Field(
        default=None,
        description=(
            "Whole-pixel box (x0, y0, x1, y1) of this file that the pair compares; None = the "
            "whole file. Set only on an aligned input (docs/editor_alignment.md, ADR 0002)."
        ),
    )
    resample_box: tuple[float, float, float, float] | None = Field(
        default=None,
        description=(
            "Sub-pixel box (x0, y0, x1, y1), in pixel-edge coordinates of this file, that the "
            "pair compares: the loader resamples it back to (width, height) in one Lanczos "
            "step. None = the whole file. Set only on the output of an exactly aligned row, "
            "whose input carries the matching whole-pixel crop (ADR 0002, amendment 2026-11-16)."
        ),
    )

    @field_validator("sha256")
    @classmethod
    def _hex(cls, v: str) -> str:
        return _validate_sha256(v)

    @model_validator(mode="after")
    def _crop_inside(self) -> ImageRef:
        if self.crop is not None:
            x0, y0, x1, y1 = self.crop
            if not (0 <= x0 < x1 <= self.width and 0 <= y0 < y1 <= self.height):
                raise ValueError(
                    f"crop {self.crop} is not a non-empty box inside {self.width}x{self.height}"
                )
        if self.resample_box is not None:
            if self.crop is not None:
                raise ValueError("a ref carries a crop or a resample_box, not both")
            x0, y0, x1, y1 = self.resample_box
            if not (0 <= x0 < x1 <= self.width and 0 <= y0 < y1 <= self.height):
                raise ValueError(
                    f"resample_box {self.resample_box} is not a non-empty box inside "
                    f"{self.width}x{self.height}"
                )
        return self

    @model_serializer(mode="wrap")
    def _omit_absent_crop(self, handler: SerializerFunctionWrapHandler) -> dict:
        # Rows without a crop serialise exactly as before the field existed, so a
        # manifest rewrite (dedupe, regeneration) does not touch unaligned rows.
        data = handler(self)
        for key in ("crop", "resample_box"):
            if data.get(key) is None:
                data.pop(key, None)
        return data


class ArrayRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    sha256: str
    shape: tuple[int, ...]
    dtype: str
    unit: str | None = None

    @field_validator("sha256")
    @classmethod
    def _hex(cls, v: str) -> str:
        return _validate_sha256(v)


class CameraIntrinsicsExtrinsics(BaseModel):
    """Pinhole camera in OpenCV convention.

    ``K`` is 3x3 intrinsics. ``Rt`` is 3x4 world-to-camera extrinsics
    ``[R | t]``. Both are row-major float lists for JSON round-trip.
    """

    model_config = ConfigDict(extra="forbid")

    K: list[list[float]]
    Rt: list[list[float]]
    image_height: int = Field(..., gt=0)
    image_width: int = Field(..., gt=0)

    @field_validator("K")
    @classmethod
    def _check_intrinsics(cls, v: list[list[float]]) -> list[list[float]]:
        if len(v) != 3 or any(len(row) != 3 for row in v):
            raise ValueError("K must be 3x3")
        return v

    @field_validator("Rt")
    @classmethod
    def _check_extrinsics(cls, v: list[list[float]]) -> list[list[float]]:
        if len(v) != 3 or any(len(row) != 4 for row in v):
            raise ValueError("Rt must be 3x4")
        return v


class Geometry(BaseModel):
    """Optional geometry ground truth. Fields are predeclared, never silently absent."""

    model_config = ConfigDict(extra="forbid")

    depth_gt: ArrayRef | None = None
    normals_gt: ArrayRef | None = None
    perspective_field_gt: ArrayRef | None = None
    camera: CameraIntrinsicsExtrinsics | None = None
    mask_fg: ArrayRef | None = None


class CanonicalPair(BaseModel):
    """One (input, output) pair plus optional geometry ground truth.

    The fundamental record processed by gconbench metrics.
    """

    model_config = ConfigDict(extra="forbid")

    pair_id: str = Field(..., min_length=1)
    source_id: str = Field(..., min_length=1)
    source_version: str
    pair_kind: PairKind
    input: ImageRef
    output: ImageRef
    geometry: Geometry = Field(default_factory=Geometry)
    license: str
    provenance: dict[str, str] = Field(default_factory=dict)
    notes: str | None = None

    @model_validator(mode="after")
    def _crop_contract(self) -> CanonicalPair:
        if self.output.crop is not None:
            raise ValueError(
                "only the input may carry a crop; the output is whole or carries a resample_box"
            )
        if self.input.resample_box is not None:
            raise ValueError(
                "only the output may carry a resample_box; the input is never resampled"
            )
        if self.output.resample_box is not None and self.input.crop is None:
            raise ValueError(
                "an output resample_box needs the matching whole-pixel crop on the input "
                "(gconbench.data.alignment.exact_alignment)"
            )
        if self.input.crop is not None:
            g = self.geometry
            if any(
                v is not None
                for v in (g.depth_gt, g.normals_gt, g.perspective_field_gt, g.camera, g.mask_fg)
            ):
                raise ValueError(
                    "a cropped input cannot carry geometry ground truth yet: it lives in the "
                    "uncropped frame (crop it and shift the principal point first)"
                )
        return self
