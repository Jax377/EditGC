"""Measured camera drift of multilum train scenes, as training labels.

The zero-motion label of the multilum cells assumes a fixed camera. In five train
scenes the camera drifts 2 to 4 native px across the 25 illuminations (audit
2026-10-11, G5), so those scenes were excluded (configs/training_exclusions.json).
scripts/gt_audit/multilum_drift_fit.py fits one 2D offset per illumination from
pairwise SIFT translations, validates it against held-out SIFT pairs and a
second-motion check, and writes configs/multilum_drift.json. A scene whose fit
validates (verdict "relabel") re-enters training with the drift as its label:

  mm_zero     the pair (a, b) is labelled with the translation p_b - p_a instead of
              the identity (constant depth, T_1to2 a pure translation, so the
              depth+pose machinery reproduces the shift exactly);
  homography  the relit source b is sampled at H^-1(v) + (p_b - p_a), so im_B is the
              homography warp of a frame registered to A and the label stays H.

Offsets are native pixels of the dir_*_mip2.jpg frames (content of b sits at
x + p_b - p_a in b when it sits at x in a); ``shift_px`` scales them per axis to the
training grid, as the loaders resize the frames. Scenes with verdict "exclude" stay
excluded; only the offsets' illuminations are used. No randomness: a drift is a pure
function of (scene, illumination pair), so the keyed item streams keep
their draws.
"""

from __future__ import annotations

import json
from pathlib import Path

DRIFT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "multilum_drift.json"


def load_drift(path: Path | str | None = None) -> dict:
    """{scene: {"replaces", "native_wh": (W, H), "offsets": {file: (dx, dy)}}} for every
    scene of the drift config whose verdict is "relabel"; path None =
    configs/multilum_drift.json. "replaces" is the exclusion reason the fit was made
    for: a loader readmits the scene only when it is excluded for exactly that reason."""
    cfg = json.loads(Path(path or DRIFT_CONFIG).read_text(encoding="utf-8"))
    return {
        s: {
            "replaces": e.get("replaces_exclusion"),
            "native_wh": tuple(int(v) for v in e["native_wh"]),
            "offsets": {f: (float(o[0]), float(o[1])) for f, o in e["offsets_px"].items()},
        }
        for s, e in cfg["scenes"].items()
        if e["verdict"] == "relabel"
    }


def shift_px(entry: dict, file_a: str, file_b: str, ht: int, wt: int) -> tuple[float, float]:
    """Drift from illumination a to b, in pixels of the (ht, wt) training grid."""
    (ax, ay), (bx, by) = entry["offsets"][file_a], entry["offsets"][file_b]
    w, h = entry["native_wh"]
    return (bx - ax) * wt / w, (by - ay) * ht / h
