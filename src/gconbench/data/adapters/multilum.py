"""Multi-Illumination adapter: same-camera relighting positive controls.

Multi-Illumination (Murmann et al. ICCV 2019) photographs each indoor scene from
a fixed camera under 25 different flash directions. The benchmark uses these
pairs as lighting controls. Some scenes also contain motion. The recorded exceptions are in
``configs/multilum_drift.json``.

No depth/normal/camera GT exists, so ``geometry`` is empty. Pair kind:
``real_real``. To keep the manifest bounded, one reference frame (``dir_0``) is
paired against an evenly-spaced sample of the other lighting directions.

Verified on disk: each scene has 25 ``dir_N_mip2.jpg`` (1500x1000 sRGB, the same
camera), plus ``probes/``, ``materials_mip2.png``, ``meta.json``. ``test/`` scenes
additionally ship HDR ``.exr`` (ignored here; LDR jpg is the input).
License: CC-BY (see DATA_LICENSES.md).
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

from gconbench.data.adapters._gt_io import imageref_for_existing
from gconbench.schema import CanonicalPair, Geometry
from gconbench.utils.hashing import stable_pair_id
from gconbench.utils.paths import data_root

SOURCE_ID = "multilum"
SOURCE_VERSION = "v1"
LICENSE = "CC-BY"  # label from DATA_LICENSES.md
_DIR_RE = re.compile(r"dir_(\d+)_mip2\.jpg$")


def _dir_index(path: Path) -> int:
    m = _DIR_RE.search(path.name)
    return int(m.group(1)) if m else -1


class MultiLumAdapter:
    """Emit within-scene relit ``real_real`` positive-control pairs."""

    source_id = SOURCE_ID
    source_version = SOURCE_VERSION
    license = LICENSE

    def __init__(self, root: Path, lighting_pairs_per_scene: int = 4) -> None:
        self.root = Path(root)
        self._rel_prefix = self.root.resolve().relative_to(data_root()).as_posix()
        self._n = max(1, lighting_pairs_per_scene)

    def _rel(self, *parts: str) -> str:
        return "/".join([self._rel_prefix, *parts])

    def pairs(self) -> Iterator[CanonicalPair]:
        for split in ("train", "test"):
            split_dir = self.root / split
            if not split_dir.is_dir():
                continue
            for scene_dir in sorted(d for d in split_dir.iterdir() if d.is_dir()):
                frames = sorted(scene_dir.glob("dir_*_mip2.jpg"), key=_dir_index)
                frames = [f for f in frames if _dir_index(f) >= 0]
                if len(frames) < 2:
                    continue
                ref = frames[0]  # dir_0 reference
                others = frames[1:]
                step = max(1, len(others) // self._n)
                sampled = others[::step][: self._n]
                scene = scene_dir.name
                ref_rel = self._rel(split, scene, ref.name)
                input_ref = imageref_for_existing(ref_rel)
                for out_f in sampled:
                    yield CanonicalPair(
                        pair_id=stable_pair_id(SOURCE_ID, scene, ref.name, out_f.name),
                        source_id=SOURCE_ID,
                        source_version=SOURCE_VERSION,
                        pair_kind="real_real",
                        input=input_ref,
                        output=imageref_for_existing(self._rel(split, scene, out_f.name)),
                        geometry=Geometry(),
                        license=LICENSE,
                        provenance={
                            "role": "positive_control",
                            "control_polarity": "positive",
                            "expected_band": "none",
                            # Fixed-geometry scene unit (one fixed camera, 25
                            # relightings); all dir_i/dir_j pairs share it.
                            "scene_key": f"{SOURCE_ID}/{split}/{scene}",
                            "scene": scene,
                            "split": split,
                            "ref_dir": str(_dir_index(ref)),
                            "var_dir": str(_dir_index(out_f)),
                        },
                    )
