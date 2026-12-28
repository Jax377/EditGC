"""Prompt-preset dataclass + YAML loader.

A preset is a (name, category, prompt_text, intensity, expected band) tuple
plus optional per-preset provider param overrides. Loader globs ``*.yaml``
under a directory; preset names must be globally unique across all files in
the directory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from loguru import logger

PresetCategory = Literal["preserving", "changing", "calibration"]
PresetIntensity = Literal["low", "medium", "high"]
ExpectedBand = Literal["none", "small", "moderate", "large"]

_VALID_CATEGORIES: frozenset[str] = frozenset(("preserving", "changing", "calibration"))
_VALID_INTENSITIES: frozenset[str] = frozenset(("low", "medium", "high"))
_VALID_BANDS: frozenset[str] = frozenset(("none", "small", "moderate", "large"))


@dataclass(frozen=True)
class PromptPreset:
    name: str
    category: PresetCategory
    prompt_text: str
    intensity: PresetIntensity
    expected_geometric_change_band: ExpectedBand
    params_override: dict = field(default_factory=dict)
    enabled: bool = True


def _parse_preset(raw: dict, source: Path) -> PromptPreset:
    required = {
        "name",
        "category",
        "prompt_text",
        "intensity",
        "expected_geometric_change_band",
    }
    missing = required - raw.keys()
    if missing:
        raise ValueError(f"{source.name}: preset missing fields {sorted(missing)}: {raw!r}")
    name = raw["name"]
    category = raw["category"]
    if category not in _VALID_CATEGORIES:
        raise ValueError(f"{source.name}:{name}: bad category {category!r}")
    intensity = raw["intensity"]
    if intensity not in _VALID_INTENSITIES:
        raise ValueError(f"{source.name}:{name}: bad intensity {intensity!r}")
    band = raw["expected_geometric_change_band"]
    if band not in _VALID_BANDS:
        raise ValueError(f"{source.name}:{name}: bad expected_geometric_change_band {band!r}")
    extra = set(raw) - (required | {"params_override", "enabled"})
    if extra:
        raise ValueError(f"{source.name}:{name}: unknown fields {sorted(extra)}")
    return PromptPreset(
        name=name,
        category=category,  # type: ignore[arg-type]
        prompt_text=raw["prompt_text"],
        intensity=intensity,  # type: ignore[arg-type]
        expected_geometric_change_band=band,  # type: ignore[arg-type]
        params_override=dict(raw.get("params_override", {})),
        enabled=bool(raw.get("enabled", True)),
    )


def load_presets_dir(path: str | Path) -> list[PromptPreset]:
    """Load every ``*.yaml`` under ``path``. Returns enabled presets only.

    Presets with ``enabled: false`` are silently dropped here and logged at
    INFO level. Names must be globally unique even across enabled and
    disabled presets, so you can re-enable later without touching anything
    else.
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"presets dir does not exist: {root}")
    files = sorted(root.glob("*.yaml"))
    if not files:
        raise FileNotFoundError(f"no preset YAMLs under {root}")
    enabled_out: list[PromptPreset] = []
    disabled: list[str] = []
    seen: dict[str, Path] = {}
    for src in files:
        with open(src, encoding="utf-8") as f:
            doc = yaml.safe_load(f)
        if not isinstance(doc, dict) or "presets" not in doc:
            raise ValueError(f"{src.name}: missing top-level 'presets' list")
        items = doc["presets"]
        if not isinstance(items, list):
            raise ValueError(f"{src.name}: 'presets' must be a list")
        for raw in items:
            preset = _parse_preset(raw, src)
            if preset.name in seen:
                raise ValueError(
                    f"duplicate preset name {preset.name!r} in {src.name} "
                    f"and {seen[preset.name].name}"
                )
            seen[preset.name] = src
            if preset.enabled:
                enabled_out.append(preset)
            else:
                disabled.append(preset.name)
    if disabled:
        logger.info(f"skipped {len(disabled)} disabled preset(s): {sorted(disabled)}")
    return enabled_out


__all__ = [
    "ExpectedBand",
    "PresetCategory",
    "PresetIntensity",
    "PromptPreset",
    "load_presets_dir",
]
