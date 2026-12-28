"""Existing-manifest loader.

Reads an upstream JSONL ``CanonicalPair`` manifest under ``runs_root()`` and
yields one ``InputItem`` per row. ``use_field`` selects whether the new
pipeline input is the upstream ``input`` or ``output`` ImageRef. ``item_id``
is derived from the upstream ``pair_id`` so re-runs are stable.
"""

from __future__ import annotations

from collections.abc import Iterator

from gconbench.data.manifest import read_manifest
from gconbench.generation.config import InputCfg, ManifestInputCfg
from gconbench.generation.loaders import register
from gconbench.generation.loaders._base import InputItem, InputLoader
from gconbench.utils.paths import runs_root


class ManifestInputLoader:
    loader_id = "manifest"

    def __init__(self, cfg: ManifestInputCfg) -> None:
        self._cfg = cfg
        manifest_abs = runs_root() / cfg.manifest_rel
        if not manifest_abs.exists():
            raise FileNotFoundError(
                f"upstream manifest not found: {manifest_abs} (manifest_rel={cfg.manifest_rel!r})"
            )
        pairs = list(read_manifest(manifest_abs))
        if cfg.limit is not None:
            pairs = pairs[: cfg.limit]
        if not pairs:
            raise ValueError(f"upstream manifest is empty: {manifest_abs}")
        if cfg.use_field == "input":
            cropped = [p.pair_id for p in pairs if p.input.crop is not None]
            if cropped:
                # The provider would open the whole file while the new row inherited
                # the crop (schema.ImageRef.crop): seed from uncropped rows only.
                raise ValueError(
                    f"{len(cropped)} upstream rows carry an aligned input crop (e.g. "
                    f"{cropped[0]}); a generation cannot be seeded from them: {manifest_abs}"
                )
        else:
            boxed = [p.pair_id for p in pairs if p.output.resample_box is not None]
            if boxed:
                # Same reason on the output side (schema.ImageRef.resample_box).
                raise ValueError(
                    f"{len(boxed)} upstream rows carry an output resample box (e.g. "
                    f"{boxed[0]}); a generation cannot be seeded from them: {manifest_abs}"
                )
        self._pairs = pairs

    def __len__(self) -> int:
        return len(self._pairs)

    def __iter__(self) -> Iterator[InputItem]:
        use_field = self._cfg.use_field
        for pair in self._pairs:
            ref = pair.input if use_field == "input" else pair.output
            meta = {
                "loader_kind": "manifest",
                "upstream_pair_id": pair.pair_id,
                "upstream_pair_kind": pair.pair_kind,
                "upstream_use_field": use_field,
            }
            # Carry the source capture's fixed-geometry scene id so edits
            # generated from it group into the same scene as the GT / real-variant
            # pair they were seeded from (see gconbench.data.scene).
            scene_key = pair.provenance.get("scene_key")
            if scene_key:
                meta["scene_key"] = scene_key
            yield InputItem(
                item_id=f"{pair.pair_id}/{use_field}",
                image_ref=ref,
                source_id=pair.source_id,
                source_version=pair.source_version,
                license=pair.license,
                source_metadata=meta,
            )


@register("manifest")
def _build(cfg: InputCfg) -> InputLoader:
    if not isinstance(cfg, ManifestInputCfg):
        raise TypeError(f"expected ManifestInputCfg, got {type(cfg).__name__}")
    return ManifestInputLoader(cfg)
