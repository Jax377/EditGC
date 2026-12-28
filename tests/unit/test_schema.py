"""Tests for the canonical pair schema."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from gconbench.schema import (
    ArrayRef,
    CameraIntrinsicsExtrinsics,
    CanonicalPair,
    Geometry,
    ImageRef,
)

_HEX64 = "a" * 64


def test_image_ref_valid(image_ref: ImageRef) -> None:
    assert image_ref.height > 0
    assert len(image_ref.sha256) == 64


def test_image_ref_rejects_uppercase_hex() -> None:
    with pytest.raises(ValidationError):
        ImageRef(
            path="x.png",
            sha256="A" * 64,
            height=1,
            width=1,
            channels=3,
            colorspace="sRGB",
        )


def test_image_ref_rejects_wrong_length() -> None:
    with pytest.raises(ValidationError):
        ImageRef(
            path="x.png",
            sha256="a" * 63,
            height=1,
            width=1,
            channels=3,
            colorspace="sRGB",
        )


def test_canonical_pair_extra_fields_forbidden(canonical_pair: CanonicalPair) -> None:
    """Adding an unknown field must error at validation time."""
    payload = canonical_pair.model_dump()
    payload["surprise"] = "boom"
    with pytest.raises(ValidationError):
        CanonicalPair.model_validate(payload)


def test_canonical_pair_round_trip_json(canonical_pair: CanonicalPair) -> None:
    raw = canonical_pair.model_dump_json()
    parsed = CanonicalPair.model_validate_json(raw)
    assert parsed == canonical_pair


def test_canonical_pair_with_geometry(image_ref: ImageRef, image_ref_b: ImageRef) -> None:
    geom = Geometry(
        depth_gt=ArrayRef(
            path="hypersim/scene_0001/depth_0000.npz",
            sha256=_HEX64,
            shape=(768, 1024),
            dtype="float32",
            unit="meters",
        ),
        camera=CameraIntrinsicsExtrinsics(
            K=[[800.0, 0.0, 512.0], [0.0, 800.0, 384.0], [0.0, 0.0, 1.0]],
            Rt=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            image_height=768,
            image_width=1024,
        ),
    )
    pair = CanonicalPair(
        pair_id="hs_0001_geom",
        source_id="hypersim",
        source_version="v1",
        pair_kind="modality",
        input=image_ref,
        output=image_ref_b,
        geometry=geom,
        license="CC-BY-4.0",
    )
    assert pair.geometry.depth_gt is not None
    assert pair.geometry.camera is not None


def test_camera_rejects_wrong_k_shape() -> None:
    with pytest.raises(ValidationError):
        CameraIntrinsicsExtrinsics(
            K=[[1.0, 2.0], [3.0, 4.0]],
            Rt=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            image_height=1,
            image_width=1,
        )


def test_canonical_pair_rejects_bad_pair_kind(image_ref: ImageRef, image_ref_b: ImageRef) -> None:
    with pytest.raises(ValidationError):
        CanonicalPair(
            pair_id="x",
            source_id="hypersim",
            source_version="v1",
            pair_kind="not_a_kind",  # type: ignore[arg-type]
            input=image_ref,
            output=image_ref_b,
            license="CC-BY-4.0",
        )


def test_canonical_pair_accepts_model_edit_kind(image_ref: ImageRef, image_ref_b: ImageRef) -> None:
    """``model_edit`` is the kind emitted by the generation pipeline."""
    pair = CanonicalPair(
        pair_id="gen_0001",
        source_id="hypersim",
        source_version="v1",
        pair_kind="model_edit",
        input=image_ref,
        output=image_ref_b,
        license="model-output-vertexai|input:CC-BY-4.0",
        provenance={
            "provider_id": "vertex_gemini_nano_banana_pro",
            "preset_name": "repaint_ceramic",
        },
    )
    assert pair.pair_kind == "model_edit"
    parsed = CanonicalPair.model_validate_json(pair.model_dump_json())
    assert parsed == pair
