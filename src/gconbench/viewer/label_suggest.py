"""Pre-filled label suggestions from a matcher's two-direction maps.

Input: the four 560x560 maps of one pair (``disp_ab``, ``cert_ab`` on A's grid,
``disp_ba``, ``cert_ba`` on B's grid; displacements in RoMa's normalized units,
as written by scripts/geowarp_sens_common.py::maps_from_match), plus the
certainty of A matched with A and of B matched with B. Textureless areas such as
sky have no certainty even then; a hole there is not a suggestion.

Rules (an aid for the labeller, not an instrument; the audit's anchoring check
measures how much it steers):
- whole picture: fit a homography to the A->B field. Suggest "moved"
  when its mean displacement reaches the human
  threshold for a rigid move, t_R = 10.32 ref-px
  (runs/human_study/diagnostics/report_v5_interim_20261010_2142.txt, section 1).
- "moved" boxes: confident A pixels whose displacement departs from that
  homography by more than 3 grid px.
- "removed" boxes: A->B holes (A content without counterpart); "added": B->A
  holes (B content without origin). An added and a removed box at the same
  place become one "added" box.
- components smaller than 0.25% of the frame are dropped, and so are boxes
  covering more than a quarter of it (not local: fog, parallax, redraw); at most
  4 boxes, largest first.

Boxes are normalized to the frame (0..1); B is shown stretched into A's frame,
so one box addresses the same place in both images.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

CERT_T = 0.5
GRID = 560
REF_PX = 256.0  # ref-px per normalized unit (value x 256)
WHOLE_MOVED_REFPX = 10.32
RESID_GRID_PX = 3.0
MIN_AREA_FRAC = 0.0025
MAX_BOXES = 4
MAX_BOX_FRAC = 0.25
MERGE_IOU = 0.3


def _grid(n: int) -> tuple[np.ndarray, np.ndarray]:
    c = (np.arange(n, dtype=np.float32) + 0.5) / n * 2 - 1
    return np.meshgrid(c, c)


def _homography(disp: np.ndarray, conf: np.ndarray) -> np.ndarray | None:
    n = disp.shape[0]
    gx, gy = _grid(n)
    idx = np.flatnonzero(conf.ravel())
    if idx.size < 50:
        return None
    rng = np.random.default_rng(0)
    if idx.size > 20000:
        idx = rng.choice(idx, 20000, replace=False)
    src = np.stack([gx.ravel()[idx], gy.ravel()[idx]], 1).astype(np.float32)
    dst = src + disp.reshape(-1, 2)[idx]
    h, _ = cv2.findHomography(src, dst, cv2.RANSAC, RESID_GRID_PX * 2 / n)
    return h


def _apply(h: np.ndarray, n: int) -> np.ndarray:
    gx, gy = _grid(n)
    pts = np.stack([gx, gy, np.ones_like(gx)], -1) @ h.T
    out = pts[..., :2] / pts[..., 2:3]
    return out - np.stack([gx, gy], -1)


def _boxes(mask: np.ndarray, kind: str, *, skip_border: bool) -> list[dict]:
    n = mask.shape[0]
    mask = ndimage.binary_opening(mask, structure=np.ones((3, 3), bool))
    lab, _ = ndimage.label(mask)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        area = int((lab[sl] == i).sum())
        if area < MIN_AREA_FRAC * n * n:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        if skip_border and (x0 == 0 or y0 == 0 or x1 == n or y1 == n):
            continue
        if (x1 - x0) * (y1 - y0) > MAX_BOX_FRAC * n * n:
            continue
        out.append(
            {
                "x0": round(x0 / n, 4),
                "y0": round(y0 / n, 4),
                "x1": round(x1 / n, 4),
                "y1": round(y1 / n, 4),
                "type": kind,
                "_area": area,
            }
        )
    return out


def _iou(a: dict, b: dict) -> float:
    ix = max(0.0, min(a["x1"], b["x1"]) - max(a["x0"], b["x0"]))
    iy = max(0.0, min(a["y1"], b["y1"]) - max(a["y0"], b["y0"]))
    inter = ix * iy
    ua = (a["x1"] - a["x0"]) * (a["y1"] - a["y0"]) + (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])
    return inter / (ua - inter) if ua > inter else 0.0


def suggest(maps: dict[str, np.ndarray], self_cert_a: np.ndarray, self_cert_b: np.ndarray) -> dict:
    """{"whole": "unchanged"|"moved", "boxes": [{x0, y0, x1, y1, type}]}."""
    n = maps["cert_ab"].shape[0]
    seen_a = self_cert_a > CERT_T
    seen_b = self_cert_b > CERT_T
    conf_ab = (maps["cert_ab"] > CERT_T) & seen_a

    whole = "unchanged"
    resid = np.zeros((n, n), bool)
    h = _homography(maps["disp_ab"], conf_ab)
    if h is not None:
        fit = _apply(h, n)
        if float(np.linalg.norm(fit, axis=-1).mean()) * REF_PX >= WHOLE_MOVED_REFPX:
            whole = "moved"
        dev = np.linalg.norm(maps["disp_ab"] - fit, axis=-1)
        resid = conf_ab & (dev > RESID_GRID_PX * 2 / n)

    moved_whole = whole == "moved"
    removed = _boxes((maps["cert_ab"] <= CERT_T) & seen_a, "removed", skip_border=moved_whole)
    added = _boxes((maps["cert_ba"] <= CERT_T) & seen_b, "added", skip_border=moved_whole)
    moved = _boxes(resid, "moved", skip_border=False)

    removed = [r for r in removed if not any(_iou(r, a) > MERGE_IOU for a in added)]
    boxes = moved + added + removed
    boxes = [
        b for b in boxes if b["type"] == "moved" or not any(_iou(b, m) > MERGE_IOU for m in moved)
    ]
    boxes.sort(key=lambda b: -b["_area"])
    boxes = [{k: v for k, v in b.items() if k != "_area"} for b in boxes[:MAX_BOXES]]
    return {"whole": whole, "boxes": boxes}
