"""Whole-frame alignment of an output against its input (docs/editor_alignment.md).

Fits one affine A -> B with B stretched into A's frame, the way the metrics compare
them: SIFT keypoints, ratio-test matches, RANSAC. The readout is the x and y scale
(> 1 means B is zoomed in, so A's border is missing in B) and the shift of A's
centre pixel. Noise floor on the 192 real multilum relights (same camera, new
lighting): scale 1.0000 (p10 to p90 0.9997 to 1.0001), shift 0.1 to 0.2 px.

The service-crop aligner uses this fit to check alignment.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

N_FEATURES = 6000
RATIO = 0.75
RANSAC_PX = 2.0
MIN_MATCHES = 12


@dataclass(frozen=True)
class FrameFit:
    sx: float
    sy: float
    dx: float  # shift of A's centre, A px
    dy: float
    inliers: int


def frame_fit(a: Image.Image, b: Image.Image) -> FrameFit | None:
    """The affine A -> B fit, or None when too few features match."""
    w, h = a.size
    ga = np.asarray(a.convert("L"))
    gb = np.asarray(b.convert("L").resize((w, h), Image.Resampling.LANCZOS))
    sift = cv2.SIFT_create(nfeatures=N_FEATURES)
    ka, da = sift.detectAndCompute(ga, None)
    kb, db = sift.detectAndCompute(gb, None)
    if da is None or db is None or len(ka) < 20 or len(kb) < 20:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < RATIO * p[1].distance]
    if len(good) < MIN_MATCHES:
        return None
    pa = np.float32([ka[g.queryIdx].pt for g in good])
    pb = np.float32([kb[g.trainIdx].pt for g in good])
    m, inl = cv2.estimateAffine2D(
        pa, pb, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX, maxIters=5000, confidence=0.999
    )
    if m is None:
        return None
    c = np.array([w / 2, h / 2])
    c2 = m[:, :2] @ c + m[:, 2]
    return FrameFit(
        sx=float(np.hypot(m[0, 0], m[1, 0])),
        sy=float(np.hypot(m[0, 1], m[1, 1])),
        dx=float(c2[0] - c[0]),
        dy=float(c2[1] - c[1]),
        inliers=int(inl.sum()),
    )


__all__ = ["FrameFit", "frame_fit"]
