"""Construct ``CanonicalPair`` rows from generation results.

Two helpers are exported beyond ``build_pair``:

- ``cell_pair_id`` so the runner can compute the pair id BEFORE running the
  call, used for resume bookkeeping.
- ``compose_license`` so other code can reproduce the composite license
  format ``"<model-output-label>|input:<input-license>"``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from gconbench.generation.loaders._base import InputItem
from gconbench.generation.presets import PromptPreset
from gconbench.generation.providers._base import EditProvider, EditResult
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils.hashing import sha256_bytes, stable_pair_id
from gconbench.utils.paths import resolve_in_data

PIPELINE_VERSION = "generation/0.1.0"


def compose_license(input_license: str, model_output_label: str) -> str:
    """Composite license: ``"<model-output-label>|input:<input-license>"``.

    Downstream redistribution checks split on ``|input:`` and verify both
    halves; the stricter side wins.
    """
    return f"{model_output_label}|input:{input_license}"


def cell_pair_id(
    *,
    item: InputItem,
    provider: EditProvider,
    preset: PromptPreset,
    sample_idx: int,
) -> str:
    return stable_pair_id(
        "model_edit",
        item.source_id,
        item.item_id,
        provider.provider_id,
        provider.provider_version,
        preset.name,
        str(sample_idx),
    )


def _image_meta(img: Image.Image) -> tuple[int, int, int]:
    width, height = img.size
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    channels = len(rgb.getbands())
    return height, width, channels


def write_output_png(image: Image.Image, abs_path: Path) -> bytes:
    """Save the edited image to disk and return the bytes that were written."""
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    rgb = image.convert("RGB")
    rgb.save(abs_path, format="PNG")
    return abs_path.read_bytes()


@dataclass(frozen=True)
class BuiltPair:
    pair: CanonicalPair
    output_abs_path: Path


def build_pair(
    *,
    item: InputItem,
    preset: PromptPreset,
    provider: EditProvider,
    sample_idx: int,
    edit_result: EditResult,
    output_rel: str,
    run_id: str,
    effective_params: dict,
    loader_id: str,
    model_output_license_label: str,
) -> BuiltPair:
    """Persist the edited image and construct the matching CanonicalPair row."""
    output_abs = resolve_in_data(output_rel)
    output_bytes = write_output_png(edit_result.image, output_abs)
    out_h, out_w, out_c = _image_meta(edit_result.image)

    provenance = {
        "generation_run_id": run_id,
        "provider_id": provider.provider_id,
        "provider_version": provider.provider_version,
        "preset_name": preset.name,
        "preset_category": preset.category,
        "preset_intensity": preset.intensity,
        "preset_expected_band": preset.expected_geometric_change_band,
        "prompt_text": preset.prompt_text,
        "sample_idx": str(sample_idx),
        "effective_params_json": json.dumps(effective_params, sort_keys=True),
        "response_metadata_json": json.dumps(edit_result.response_metadata, sort_keys=True),
        "request_id": edit_result.request_id,
        "loader_id": loader_id,
        "pipeline_version": PIPELINE_VERSION,
    }
    # Inherit the source capture's fixed-geometry scene id (set by the manifest
    # loader when generating edits of an ingested GT / real-variant pair) so the
    # edit groups into the same scene. Flat-seed runs carry none and fall back to
    # the input path in gconbench.data.scene.
    scene_key = item.source_metadata.get("scene_key")
    if scene_key:
        provenance["scene_key"] = scene_key

    pair = CanonicalPair(
        pair_id=cell_pair_id(item=item, provider=provider, preset=preset, sample_idx=sample_idx),
        source_id=item.source_id,
        source_version=item.source_version,
        pair_kind="model_edit",
        input=item.image_ref,
        output=ImageRef(
            path=output_rel,
            sha256=sha256_bytes(output_bytes),
            height=out_h,
            width=out_w,
            channels=out_c,
            colorspace="sRGB",
        ),
        geometry=Geometry(),
        license=compose_license(item.license, model_output_license_label),
        provenance=provenance,
    )
    return BuiltPair(pair=pair, output_abs_path=output_abs)


__all__ = [
    "PIPELINE_VERSION",
    "BuiltPair",
    "build_pair",
    "cell_pair_id",
    "compose_license",
    "write_output_png",
]
