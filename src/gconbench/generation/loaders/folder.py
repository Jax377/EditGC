"""Folder-of-images loader.

Yields one ``InputItem`` per file matching ``glob`` under ``root_rel``
(resolved through ``GCONBENCH_DATA_ROOT``). Image dimensions and SHA-256
are computed eagerly during iteration; iteration order is sorted-by-path
so re-runs produce stable item ids.
"""

from __future__ import annotations

from collections.abc import Iterator

from PIL import Image

from gconbench.generation.config import FolderInputCfg, InputCfg
from gconbench.generation.loaders import register
from gconbench.generation.loaders._base import InputItem, InputLoader
from gconbench.schema import ImageRef
from gconbench.utils.hashing import sha256_file
from gconbench.utils.paths import data_root


class FolderInputLoader:
    loader_id = "folder"

    def __init__(self, cfg: FolderInputCfg) -> None:
        self._cfg = cfg
        root_abs = data_root() / cfg.root_rel
        if not root_abs.exists():
            raise FileNotFoundError(
                f"input root does not exist: {root_abs} (root_rel={cfg.root_rel!r})"
            )
        files = sorted(p for p in root_abs.rglob(cfg.glob) if p.is_file())
        if cfg.limit is not None:
            files = files[: cfg.limit]
        if not files:
            raise FileNotFoundError(f"no files matched {cfg.glob!r} under {root_abs}")
        self._files = files

    def __len__(self) -> int:
        return len(self._files)

    def __iter__(self) -> Iterator[InputItem]:
        data_abs = data_root()
        for f in self._files:
            rel = f.relative_to(data_abs).as_posix()
            with Image.open(f) as img:
                width, height = img.size
                channels = len(img.getbands())
            yield InputItem(
                item_id=rel,
                image_ref=ImageRef(
                    path=rel,
                    sha256=sha256_file(f),
                    height=height,
                    width=width,
                    channels=channels,
                    colorspace="sRGB",
                ),
                source_id=self._cfg.source_id,
                source_version=self._cfg.source_version,
                license=self._cfg.license,
                source_metadata={
                    "loader_kind": "folder",
                    "root_rel": self._cfg.root_rel,
                },
            )


@register("folder")
def _build(cfg: InputCfg) -> InputLoader:
    if not isinstance(cfg, FolderInputCfg):
        raise TypeError(f"expected FolderInputCfg, got {type(cfg).__name__}")
    return FolderInputLoader(cfg)
