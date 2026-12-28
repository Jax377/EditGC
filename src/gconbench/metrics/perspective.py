"""Perspective-field consistency metric (Jin et al. 2023, Perspective Fields).

A Perspective Field is a per-pixel description of camera geometry: an up-vector
(projected gravity direction) and a latitude angle at every pixel. A
geometry-preserving edit should leave that field almost unchanged. This metric
predicts the field on ``input`` and ``output`` and reports their discrepancy
(an APFD-style score): mean per-pixel up-vector angular error and mean latitude
absolute error, both in degrees. Lower = more geometrically consistent.

Backbone: ``perspective2d`` (PersNet, CVPR 2023). Detectron2-free for inference.
Adobe Research License Terms apply to the separately obtained Perspective Fields
materials. They permit noncommercial research and prohibit redistribution.
"""

from __future__ import annotations

import logging
import math
from typing import ClassVar

import numpy as np

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device

_log = logging.getLogger(__name__)
_EPS = 1e-8


def up_field_overlay(up: np.ndarray, n: int = 18) -> dict:
    """Sample a ``(2, H, W)`` up-vector field into an arrow-quiver overlay.

    Returns ``{"arrows": [[x, y, dx, dy], ...], "width": W, "height": H}`` in
    image pixel coordinates, for the frontend to draw on top of the RGB image.
    """
    up = np.asarray(up, dtype=np.float32)
    _, h, w = up.shape
    step = max(w, h) / n
    length = step * 0.45
    xs = np.linspace(step / 2, w - step / 2, max(1, int(w / step))).astype(int)
    ys = np.linspace(step / 2, h - step / 2, max(1, int(h / step))).astype(int)
    arrows: list[list[float]] = []
    for gy in ys:
        for gx in xs:
            ux, uy = float(up[0, gy, gx]), float(up[1, gy, gx])
            # A non-finite sample would poison the overlay JSON (NaN is not
            # valid JSON and the whole payload becomes unparseable).
            if not (math.isfinite(ux) and math.isfinite(uy)):
                continue
            norm = (ux * ux + uy * uy) ** 0.5 + _EPS
            arrows.append([float(gx), float(gy), ux / norm * length, uy / norm * length])
    return {"arrows": arrows, "width": int(w), "height": int(h)}


@register("perspective_field_apfd")
class PerspectiveFieldAPFD:
    """Average Perspective-Field Discrepancy between a pair's input and output."""

    name: ClassVar[str] = "perspective_field_apfd"
    requires: ClassVar[frozenset[str]] = frozenset()  # predicts on both images, no GT
    supported_devices: ClassVar[frozenset[str] | None] = None  # CPU works (slow)
    backbone_repo: ClassVar[str] = "https://github.com/jinlinyi/PerspectiveFields"
    backbone_license: ClassVar[str] = (
        "Adobe Research License Terms (noncommercial, no redistribution)"
    )

    def __init__(self, device: str | None = None, version: str = "PersNet-360Cities") -> None:
        self._device = resolve_device(device)
        self._version = version
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from perspective2d import PerspectiveFields

            self._model = PerspectiveFields(self._version).eval().to(self._device)
        return self._model

    @staticmethod
    def _to_bgr(rgb: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(rgb[:, :, ::-1])

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        import torch
        import torch.nn.functional as F  # noqa: N812

        model = self._ensure_model()
        pred_a = model.inference(img_bgr=self._to_bgr(load_rgb_uint8(pair.input)))
        pred_b = model.inference(img_bgr=self._to_bgr(load_rgb_uint8(pair.output)))

        up_a = pred_a["pred_gravity_original"].float()  # (2, H, W)
        up_b = pred_b["pred_gravity_original"].float()
        lat_a = pred_a["pred_latitude_original"].float()  # (H, W), degrees
        lat_b = pred_b["pred_latitude_original"].float()

        # Align output fields to the input grid if the edit changed resolution.
        if up_b.shape != up_a.shape:
            up_b = F.interpolate(
                up_b.unsqueeze(0), size=up_a.shape[-2:], mode="bilinear", align_corners=False
            ).squeeze(0)
            lat_b = F.interpolate(
                lat_b[None, None], size=lat_a.shape[-2:], mode="bilinear", align_corners=False
            ).squeeze()

        up_a = up_a / (up_a.norm(dim=0, keepdim=True) + _EPS)
        up_b = up_b / (up_b.norm(dim=0, keepdim=True) + _EPS)
        cos = (up_a * up_b).sum(dim=0).clamp(-1.0, 1.0)
        up_err_deg = float(torch.rad2deg(torch.arccos(cos)).mean().item())
        lat_mae_deg = float((lat_a - lat_b).abs().mean().item())
        apfd = 0.5 * (up_err_deg + lat_mae_deg)

        return MetricResult(
            name=self.name,
            value=apfd,
            diagnostic={
                "up_vector_angular_error_deg": up_err_deg,
                "latitude_mae_deg": lat_mae_deg,
                "version": self._version,
                "lower_better": True,
                "device": self._device,
            },
        )

    def render_diagnostics(self, pair: CanonicalPair):
        """Expose the latitude field (heatmap) and the up-vector field (quiver).

        Same ``model.inference`` the score uses. Latitude is an absolute angle,
        so input/output share one colour range (equal latitude = equal colour);
        the up-vector quiver is drawn as arrows over the RGB image.
        """
        from gconbench.metrics.diagnostics import (
            HEATMAP,
            NORM_ROBUST,
            OVERLAY,
            DiagnosticBundle,
            DiagnosticLayer,
            to_float_map,
        )

        model = self._ensure_model()
        pred_a = model.inference(img_bgr=self._to_bgr(load_rgb_uint8(pair.input)))
        pred_b = model.inference(img_bgr=self._to_bgr(load_rgb_uint8(pair.output)))
        up_a = pred_a["pred_gravity_original"].detach().cpu().numpy()
        up_b = pred_b["pred_gravity_original"].detach().cpu().numpy()
        return DiagnosticBundle(
            layers=[
                DiagnosticLayer(
                    name="latitude",
                    kind=HEATMAP,
                    input=to_float_map(pred_a["pred_latitude_original"]),
                    output=to_float_map(pred_b["pred_latitude_original"]),
                    normalize=NORM_ROBUST,
                    label="Latitude",
                ),
                DiagnosticLayer(
                    name="up_field",
                    kind=OVERLAY,
                    input=up_field_overlay(up_a),
                    output=up_field_overlay(up_b),
                    label="Up field",
                ),
            ]
        )
