"""Image check of the multilum drift labels: does the drift register the images?

For every target scene of configs/multilum_drift.json whose fit passed the rule
(rule_verdict relabel, overridden or not), relit homography items are built twice with the
same draws: with the scene's drift (the homography cell reads the relit source where A's
content sits) and without it (the original cell). For each item the high-pass ZNCC
of A at every pixel with B at the item's own label says how well the label registers the
pair. A real camera drift raises it on (almost) every item; a scene whose "drift" is the
motion of only part of the frame does not. This is the evidence behind the
kingston_storage8 override in scripts/gt_audit/multilum_drift_fit.py.

Run (CPU, repo root; reads the romatch clone like the trainers):
  .venv/Scripts/python.exe scripts/gt_audit/multilum_drift_registration.py
Output: runs/gt_audit/multilum_drift/registration.json
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

if not os.environ.get("CUDA_VISIBLE_DEVICES"):  # CPU only
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "training"))
sys.path.insert(0, str(REPO / "external" / "clones" / "roma_v1"))
sys.path.insert(0, str(REPO / "src"))

import extra_cells as ec  # noqa: E402
import label_fixes as lf  # noqa: E402
from multilum_drift import shift_px  # noqa: E402
from romatch.utils.utils import get_gt_warp  # noqa: E402

R = 560


def zncc_along_label(item: dict, h: int, w: int) -> float:
    """High-pass (7 px box) ZNCC of A at every pixel with B sampled at the item's own
    label, over labels that are valid and not on pasted content."""
    x2, p = get_gt_warp(
        item["im_A_depth"][None],
        item["im_B_depth"][None],
        item["T_1to2"][None],
        item["K1"][None],
        item["K2"][None],
        H=h,
        W=w,
    )
    xy, valid = (x2[0] + 1) * torch.tensor([w / 2, h / 2]), p[0] > 0
    iy = xy[..., 1].long().clamp(0, h - 1)
    ix = xy[..., 0].long().clamp(0, w - 1)
    valid &= item["nomatch_B"].bool().logical_not()[iy, ix]

    def hp(g):
        return g - F.avg_pool2d(g[None, None], 7, 1, 3)[0, 0]

    grid = torch.stack([2 * xy[..., 0] / w - 1, 2 * xy[..., 1] / h - 1], -1).float()
    b_at = F.grid_sample(hp(item["im_B"].mean(0))[None, None], grid[None], align_corners=False)
    a, b = hp(item["im_A"].mean(0))[valid].double(), b_at[0, 0][valid].double()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def registration(
    root: Path, scene: str, entry: dict, min_shift_px: float = 0.7, ht: int = R, wt: int = R
) -> dict:
    """Relit homography items of one scene with and without its drift (same draws);
    only items whose drift on the (ht, wt) grid is at least min_shift_px count."""
    drift = {
        scene: {
            "replaces": None,
            "native_wh": tuple(entry["native_wh"]),
            "offsets": {f: tuple(o) for f, o in entry["offsets_px"].items()},
        }
    }
    with tempfile.TemporaryDirectory() as tmp:
        none = Path(tmp) / "no_exclusions.json"
        none.write_text(json.dumps({"multilum": []}), encoding="utf-8")
        kw = dict(ht=ht, wt=wt, paste_p=0.0, relight_p=1.0, exclusions=none)
        fixed = ec.HomographyPlanarPairs(root, scenes=[scene], drift=drift, **kw)
        before = ec.HomographyPlanarPairs(root, scenes=[scene], **kw)
        zf, zb, sh = [], [], []
        for i in range(fixed.pairs_per_scene):
            it, it0 = fixed[i], before[i]
            fa, fb = (
                it[k][len(scene) + 1 :].rsplit("_homog", 1)[0]
                for k in ("im_A_identifier", "im_B_identifier")
            )
            d = shift_px(drift[scene], fa, fb, ht, wt)
            if np.hypot(*d) < min_shift_px:
                continue
            sh.append(float(np.hypot(*d)))
            zf.append(zncc_along_label(lf.rescale_item(it), ht, wt))
            zb.append(zncc_along_label(lf.rescale_item(it0), ht, wt))
    return dict(
        n_items=len(zf),
        shift_mean_px=float(np.mean(sh)) if sh else None,
        zncc_fixed_mean=float(np.mean(zf)) if zf else None,
        zncc_before_mean=float(np.mean(zb)) if zb else None,
        fixed_better=int(sum(a > b for a, b in zip(zf, zb, strict=True))),
    )


def main() -> int:
    from gconbench.utils.paths import data_root, runs_root

    torch.set_num_threads(8)
    cfg = json.loads((REPO / "configs" / "multilum_drift.json").read_text(encoding="utf-8"))
    root = data_root() / "multilum" / "train"
    out = {}
    for scene, entry in sorted(cfg["scenes"].items()):
        if entry.get("rule_verdict", entry["verdict"]) != "relabel":
            continue
        out[scene] = dict(verdict=entry["verdict"], **registration(root, scene, entry))
        print(scene, json.dumps(out[scene]), flush=True)
    path = runs_root() / "gt_audit" / "multilum_drift" / "registration.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
