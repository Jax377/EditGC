"""AlignedImages adapter: fixed-webcam time-lapse positive controls.

Each numbered folder is one fixed outdoor camera photographed at many times of
day and across seasons, so geometry is constant and only appearance (light,
weather, season) changes: the flagship real-world POSITIVE control. A reference
frame is paired against an evenly-spaced sample of other times; a
geometry-consistency metric must stay at its noise floor across the swing.

No depth/normal/camera GT, so ``geometry`` is empty. Pair kind ``real_real``.

Verified on disk (and the gotchas this adapter guards):
  - Resolution is constant within a folder but varies across folders; pairs are
    always within a folder, so both sides share a grid.
  - The literal ``test`` folder is NOT a scene (mixed resolutions/naming); skip.
  - A minority of folders drift (not perfectly stationary); those are QC-gated
    out so they are not treated as geometry-preserved.
  - Filenames are a sparse integer index (no EXIF timestamps), so the reference
    is chosen by edge energy (a clear, in-focus frame), not by time.

License: source unconfirmed, treated as Unknown/restricted (see DATA_LICENSES.md);
publication code must block redistribution until confirmed.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from PIL import Image

from gconbench.data.adapters._gt_io import imageref_for_existing
from gconbench.schema import CanonicalPair, Geometry
from gconbench.utils.hashing import stable_pair_id
from gconbench.utils.paths import data_root, resolve_in_data

SOURCE_ID = "aligned_images"
SOURCE_VERSION = "v1"
LICENSE = "Unknown/restricted (verify)"  # label from DATA_LICENSES.md
# Folders whose camera drifts (measured): not geometry-preserved, so excluded.
# NOTE (QC coverage gap): this list was produced by the offline stationarity QC
# (ECC re-warp + best-shift on a 256px downsample) over the INTEGER-named folders
# only, which were the only ones the adapter could see before the frame parser was
# fixed to also read AMOS ``YYYYMMDD_HHMMSS`` filenames. All 5 entries are
# integer-named. The timestamp-named folders (the majority on disk) are now
# ingested but have NOT been individually drift-QC'd, so a follow-up pass should
# re-run the original QC over the full set and extend this list. Raw edge
# cross-correlation is NOT a valid substitute (it conflates day/night/seasonal
# appearance swings with camera motion).
# 00017632 (timestamp-named) was added 2026-11-14 from the GT audit of 2026-10-11: its
# pair 20120216_205711 -> 20120319_215710 moves 19.9 px (SIFT, phase correlation and ECC
# agree, confirmed visually). The other timestamp folders are still not drift-QC'd as
# folders, so each pair still needs a shift check.
DRIFT_FOLDERS = frozenset({"00017613", "90000005", "90000012", "00018347", "00000398", "00017632"})
_SKIP_FOLDERS = DRIFT_FOLDERS | {"test"}


# AMOS-style capture timestamp, e.g. "20120624_091006.jpg".
_TS_RE = re.compile(r"^(\d{8})_(\d{6})$")


def _frame_index(path: Path) -> int:
    """Sortable frame index, or -1 if the stem is not a recognized frame id.

    Two on-disk naming schemes share the dataset: a bare integer index
    (``101.jpg``) and an AMOS-style ``YYYYMMDD_HHMMSS`` capture timestamp
    (``20120624_091006.jpg``). The timestamp scheme is the majority on disk;
    accepting only pure-digit stems silently drops those whole folders (~75% of
    the dataset). Both are accepted and give a stable within-folder ordering
    (integers numerically, timestamps chronologically). A folder uses one scheme,
    and integer indices (~1e2) never collide with timestamps (~1e13), so a single
    integer key never interleaves the two.
    """
    stem = path.stem
    if stem.isdigit():
        return int(stem)
    m = _TS_RE.match(stem)
    if m:
        return int(m.group(1) + m.group(2))  # YYYYMMDDHHMMSS
    return -1


def _edge_energy(path: Path) -> float:
    """Mean gradient magnitude of a small grayscale thumbnail (sharpness proxy)."""
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((96, 96)), dtype=np.float64)
    gy, gx = np.gradient(g)
    return float(np.hypot(gx, gy).mean())


class AlignedImagesAdapter:
    """Emit within-folder fixed-camera ``real_real`` positive-control pairs."""

    source_id = SOURCE_ID
    source_version = SOURCE_VERSION
    license = LICENSE

    def __init__(self, root: Path, variants_per_scene: int = 4, ref_candidates: int = 16) -> None:
        self.root = Path(root)
        self._rel_prefix = self.root.resolve().relative_to(data_root()).as_posix()
        self._n = max(1, variants_per_scene)
        self._ref_candidates = max(1, ref_candidates)

    def _rel(self, *parts: str) -> str:
        return "/".join([self._rel_prefix, *parts])

    def _pick_reference(self, frames: list[Path]) -> Path:
        # Score an evenly-spaced subset (not every frame) for speed; pick the
        # sharpest as a clean, in-focus daytime reference.
        step = max(1, len(frames) // self._ref_candidates)
        candidates = frames[::step][: self._ref_candidates] or frames[:1]
        return max(candidates, key=_edge_energy)

    def pairs(self) -> Iterator[CanonicalPair]:
        for folder in sorted(d for d in self.root.iterdir() if d.is_dir()):
            if folder.name in _SKIP_FOLDERS:
                continue
            frames = sorted(
                (f for f in folder.glob("*.jpg") if _frame_index(f) >= 0), key=_frame_index
            )
            if len(frames) < 2:
                continue
            ref = self._pick_reference(frames)
            ref_size = Image.open(resolve_in_data(self._rel(folder.name, ref.name))).size
            others = [f for f in frames if f != ref]
            step = max(1, len(others) // self._n)
            sampled = others[::step][: self._n]
            input_ref = imageref_for_existing(self._rel(folder.name, ref.name))
            for out_f in sampled:
                # Skip a rare odd-sized frame so both sides share the camera grid.
                if Image.open(resolve_in_data(self._rel(folder.name, out_f.name))).size != ref_size:
                    continue
                yield CanonicalPair(
                    pair_id=stable_pair_id(SOURCE_ID, folder.name, ref.name, out_f.name),
                    source_id=SOURCE_ID,
                    source_version=SOURCE_VERSION,
                    pair_kind="real_real",
                    input=input_ref,
                    output=imageref_for_existing(self._rel(folder.name, out_f.name)),
                    geometry=Geometry(),
                    license=LICENSE,
                    provenance={
                        "role": "positive_control",
                        "control_polarity": "positive",
                        "expected_band": "none",
                        # Fixed-geometry scene unit (one fixed webcam, many times).
                        "scene_key": f"{SOURCE_ID}/{folder.name}",
                        "scene": folder.name,
                        "ref_frame": ref.stem,
                        "var_frame": out_f.stem,
                    },
                )
