"""Camera-calibration drift metric (Veicht et al. 2024, GeoCalib).

GeoCalib estimates single-image camera calibration: vertical field of view plus
gravity (roll, pitch). A geometry-preserving edit should leave the implied
camera unchanged. This metric runs GeoCalib on ``input`` and ``output`` and
reports the drift in (vFoV, roll, pitch), averaged in degrees. Lower = more
consistent camera geometry.

Backbone: ``geocalib`` (CVG/ETH). The code is Apache-2.0 and the weights are CC BY 4.0.
"""

from __future__ import annotations

import logging
import math
from typing import ClassVar

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device

_log = logging.getLogger(__name__)

# GeoCalib's calibrate() runs a stochastic Levenberg-Marquardt optimisation that
# draws from the global RNG, so repeated calibration of one image drifts ~0.1-0.3
# deg: the metric is not reproducible and even metric(X, X) reports nonzero drift
# (identity floor != 0). Pin a fixed seed per calibration so every call is
# deterministic. The value is arbitrary; the optimiser converges to the same
# small neighbourhood regardless, fixing the seed just picks one consistent point.
_SEED = 0


def horizon_overlay(
    vfov_deg: float, roll_deg: float, pitch_deg: float, width: int, height: int
) -> dict:
    """Project a pinhole camera's horizon line into the image as an overlay.

    Focal length in pixels is ``f = (H/2) / tan(vfov/2)``; the horizon sits at
    ``y = H/2 + f*tan(pitch)`` (below centre when pitched up) and is tilted by
    ``roll``. Returns ``{"lines": [[x1, y1, x2, y2]], "width", "height"}`` in
    image pixel coordinates. Drawing it on input vs output makes camera drift
    (the thing GeoCalib scores) directly visible.
    """
    # Non-finite calibration (a degenerate image) must not reach the overlay
    # JSON: NaN is not valid JSON and the payload would never parse client-side.
    if not all(math.isfinite(v) for v in (vfov_deg, roll_deg, pitch_deg)):
        return {"lines": [], "width": int(width), "height": int(height)}
    f = (height / 2.0) / math.tan(math.radians(vfov_deg) / 2.0 + 1e-6)
    y_h = height / 2.0 + f * math.tan(math.radians(pitch_deg))
    rr = math.radians(roll_deg)
    dx, dy = math.cos(rr), math.sin(rr)
    span = float(width)  # extend past both edges; the frontend clips
    cx, cy = width / 2.0, y_h
    lines = [[cx - span * dx, cy - span * dy, cx + span * dx, cy + span * dy]]
    lines = [ln for ln in lines if all(math.isfinite(c) for c in ln)]
    return {
        "lines": lines,
        "width": int(width),
        "height": int(height),
    }


def vfov_from_intrinsics(fy: float, height: int) -> float:
    """Vertical field of view in degrees from focal-y (px) and image height (px)."""
    return math.degrees(2.0 * math.atan((height / 2.0) / fy))


@register("geocalib_camera_drift")
class GeoCalibCameraDrift:
    """Drift in GeoCalib-estimated (vFoV, roll, pitch) between input and output."""

    name: ClassVar[str] = "geocalib_camera_drift"
    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = None  # runs on CPU
    backbone_repo: ClassVar[str] = "https://github.com/cvg/GeoCalib"
    backbone_license: ClassVar[str] = "Apache-2.0 (code), CC BY 4.0 (weights)"

    def __init__(
        self,
        device: str | None = None,
        weights: str = "pinhole",
        camera_model: str = "pinhole",
    ) -> None:
        self._device = resolve_device(device)
        self._weights = weights
        self._camera_model = camera_model
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            import torch
            from geocalib import GeoCalib

            self._model = GeoCalib(weights=self._weights).eval().to(self._device)
            # The very first calibrate() triggers one-time lazy init (and cuDNN
            # autotune) that perturbs an otherwise-seeded call, so without this
            # the first real pair still drifts. Warm it once on a small dummy
            # (shape-independent); best-effort, a warmup failure is non-fatal.
            dummy = torch.rand(3, 256, 256, generator=torch.Generator().manual_seed(_SEED)).to(
                self._device
            )
            try:
                self._seeded_calibrate(dummy)
            except Exception as exc:  # warmup must never break load
                _log.debug("GeoCalib warmup failed (non-fatal): %r", exc)
        return self._model

    def _seeded_calibrate(self, img):
        """Run GeoCalib's stochastic calibration deterministically.

        Seeds inside a forked RNG so the result is reproducible without
        perturbing the global RNG state other metrics rely on (rule: a metric
        must not have hidden side effects on the run).
        """
        import torch

        devices = [torch.cuda.current_device()] if self._device == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(_SEED)
            if self._device == "cuda":
                torch.cuda.manual_seed_all(_SEED)
            return self._model.calibrate(img, camera_model=self._camera_model)

    def _calibrate(self, ref) -> tuple[float, float, float]:
        import torch

        self._ensure_model()
        rgb = load_rgb_uint8(ref)
        img = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255.0).to(self._device)
        res = self._seeded_calibrate(img)
        cam, grav = res["camera"], res["gravity"]
        vfov = float(torch.rad2deg(cam.vfov).flatten()[0].item())
        roll = float(torch.rad2deg(grav.roll).flatten()[0].item())
        pitch = float(torch.rad2deg(grav.pitch).flatten()[0].item())
        return vfov, roll, pitch

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        vfov_a, roll_a, pitch_a = self._calibrate(pair.input)
        vfov_b, roll_b, pitch_b = self._calibrate(pair.output)
        vfov_drift = abs(vfov_a - vfov_b)
        roll_drift = abs(roll_a - roll_b)
        pitch_drift = abs(pitch_a - pitch_b)
        value = (vfov_drift + roll_drift + pitch_drift) / 3.0

        return MetricResult(
            name=self.name,
            value=value,
            diagnostic={
                "vfov_drift_deg": vfov_drift,
                "roll_drift_deg": roll_drift,
                "pitch_drift_deg": pitch_drift,
                "vfov_in_deg": vfov_a,
                "vfov_out_deg": vfov_b,
                "weights": self._weights,
                "device": self._device,
                "lower_better": True,
            },
        )

    def render_diagnostics(self, pair: CanonicalPair):
        """Expose the estimated horizon line as an overlay on each image.

        GeoCalib has no per-pixel map; instead we project the (vFoV, roll,
        pitch) it estimates into a horizon line. Reuses the same ``_calibrate``
        the score is built from.
        """
        from gconbench.metrics.diagnostics import OVERLAY, DiagnosticBundle, DiagnosticLayer

        def one(ref) -> dict:
            h, w = load_rgb_uint8(ref).shape[:2]
            vfov, roll, pitch = self._calibrate(ref)
            return horizon_overlay(vfov, roll, pitch, w, h)

        return DiagnosticBundle(
            layers=[
                DiagnosticLayer(
                    name="horizon",
                    kind=OVERLAY,
                    input=one(pair.input),
                    output=one(pair.output),
                    label="Horizon",
                )
            ]
        )


def gt_gravity_roll_pitch(rt, world_up) -> tuple[float, float]:
    """GT (roll, pitch) in degrees from a world->cam Rt (OpenCV) and world-up axis.

    ``world_up`` is the sky direction in the same world frame as ``Rt``. The
    gravity (sky) axis in the camera frame is ``g = R_w2c @ u``; roll and pitch
    are read through GeoCalib's own ``Gravity`` class so the branch logic matches
    the predicted side bit for bit. Needs ``geocalib`` + ``torch`` installed.
    """
    import numpy as np
    import torch
    from geocalib.gravity import Gravity

    u = np.asarray(world_up, dtype=float)
    u = u / (np.linalg.norm(u) + 1e-12)
    r_w2c = np.asarray(rt, dtype=float)[:, :3]
    g = r_w2c @ u
    grav = Gravity(torch.tensor(g, dtype=torch.float32))
    roll = float(torch.rad2deg(grav.roll).flatten()[0].item())
    pitch = float(torch.rad2deg(grav.pitch).flatten()[0].item())
    return roll, pitch


@register("geocalib_gravity_vs_gt")
class GeoCalibGravityVsGT(GeoCalibCameraDrift):
    """GeoCalib gravity (roll, pitch) error against GT camera + per-dataset world-up.

    Calibrates ``pair.input`` and compares the predicted gravity (roll, pitch) to
    GT derived from ``pair.geometry.camera.Rt`` and the dataset world-up axis (the
    sky direction, same world frame as Rt) recorded in
    ``pair.provenance["world_up"]``. GT gravity = ``R_w2c @ u`` read through
    GeoCalib's own ``Gravity`` class, so the roll/pitch branch logic matches the
    predicted side bit for bit (verified to 0.006 deg). Skips honestly when
    ``world_up`` is absent: the up-axis is not yet confirmed for that dataset, and
    ``requires`` cannot encode it (the runner only checks Geometry fields), so the
    gate is an in-call skip. Fills the roll/pitch gap ``geocalib_fov_vs_gt`` defers.
    """

    name: ClassVar[str] = "geocalib_gravity_vs_gt"
    requires: ClassVar[frozenset[str]] = frozenset({"camera"})

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        # Gate on world-up BEFORE importing/loading GeoCalib, so a dataset whose
        # up-axis is unconfirmed skips without paying the backbone import.
        up_raw = pair.provenance.get("world_up")
        if not up_raw:
            return MetricResult(
                name=self.name,
                value=float("nan"),
                skipped=True,
                skip_reason=(
                    "no world_up in provenance; gravity-vs-GT needs the dataset up-axis "
                    "(same world frame as Rt). The adapter must record it."
                ),
            )

        up = [float(c) for c in up_raw.split(",")]
        gt_roll, gt_pitch = gt_gravity_roll_pitch(pair.geometry.camera.Rt, up)
        _, pred_roll, pred_pitch = self._calibrate(pair.input)
        roll_err = abs((pred_roll - gt_roll + 180.0) % 360.0 - 180.0)  # roll is circular
        pitch_err = abs(pred_pitch - gt_pitch)
        return MetricResult(
            name=self.name,
            value=(roll_err + pitch_err) / 2.0,
            diagnostic={
                "roll_err_deg": roll_err,
                "pitch_err_deg": pitch_err,
                "gt_roll_deg": gt_roll,
                "gt_pitch_deg": gt_pitch,
                "pred_roll_deg": pred_roll,
                "pred_pitch_deg": pred_pitch,
                "world_up": up_raw,
                "weights": self._weights,
                "device": self._device,
                "lower_better": True,
            },
        )

    def render_diagnostics(self, pair: CanonicalPair):
        """Expose the GT horizon next to the predicted horizon as an overlay.

        ``input`` is the GT horizon (GT vFoV from the camera intrinsics; GT roll/pitch
        from ``gt_gravity_roll_pitch(camera.Rt, world_up)``). ``output`` is the horizon
        predicted by ``_calibrate`` on ``pair.input``, the same calibration the score is
        built from. Guards on the camera GT and, like ``__call__``, on the world-up axis:
        without it the GT gravity is undefined, so we return an empty bundle rather than
        raise. Reuses ``horizon_overlay`` so the JSON shape matches the consistency
        metric's overlay.
        """
        from gconbench.metrics.diagnostics import OVERLAY, DiagnosticBundle, DiagnosticLayer

        # vs-GT diagnostic: nothing to show without GT camera, and gravity GT is
        # undefined without the dataset up-axis. Return an empty bundle (the
        # diagnostics CLI reads ``bundle.layers`` outside its try/except, so
        # returning ``None`` would crash the whole run).
        if pair.geometry is None or pair.geometry.camera is None:
            return DiagnosticBundle(layers=[])
        up_raw = pair.provenance.get("world_up")
        if not up_raw:
            return DiagnosticBundle(layers=[])

        cam = pair.geometry.camera
        h, w = load_rgb_uint8(pair.input).shape[:2]
        gt_vfov = vfov_from_intrinsics(cam.K[1][1], cam.image_height)
        up = [float(c) for c in up_raw.split(",")]
        gt_roll, gt_pitch = gt_gravity_roll_pitch(cam.Rt, up)
        pred_vfov, pred_roll, pred_pitch = self._calibrate(pair.input)
        return DiagnosticBundle(
            layers=[
                DiagnosticLayer(
                    name="horizon",
                    kind=OVERLAY,
                    input=horizon_overlay(gt_vfov, gt_roll, gt_pitch, w, h),
                    output=horizon_overlay(pred_vfov, pred_roll, pred_pitch, w, h),
                    label="Horizon: GT vs pred",
                    input_label="GT",
                    output_label="pred",
                )
            ]
        )


@register("geocalib_fov_vs_gt")
class GeoCalibFovVsGT(GeoCalibCameraDrift):
    """GeoCalib vertical-FoV error against ground-truth camera intrinsics.

    Estimator-vs-GT diagnostic: calibrates ``pair.input`` and compares the
    predicted vFoV to the GT vFoV derived from ``pair.geometry.camera`` (fy +
    image height). vFoV is the convention-free part of the calibration (it needs
    only the intrinsics, no world-up axis), so this is correct across datasets;
    gravity (roll/pitch) vs GT is deferred until the per-dataset up-axis is
    confirmed. Reuses the seeded ``_calibrate`` of the drift metric.
    """

    name: ClassVar[str] = "geocalib_fov_vs_gt"
    requires: ClassVar[frozenset[str]] = frozenset({"camera"})

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        cam = pair.geometry.camera
        gt_vfov = vfov_from_intrinsics(cam.K[1][1], cam.image_height)
        pred_vfov, roll, pitch = self._calibrate(pair.input)
        err = abs(pred_vfov - gt_vfov)
        return MetricResult(
            name=self.name,
            value=err,
            diagnostic={
                "fov_err_deg": err,
                "fov_err_pct": (100.0 * err / gt_vfov) if gt_vfov else float("nan"),
                "gt_vfov_deg": gt_vfov,
                "pred_vfov_deg": pred_vfov,
                "pred_roll_deg": roll,
                "pred_pitch_deg": pitch,
                "weights": self._weights,
                "device": self._device,
                "lower_better": True,
            },
        )

    def render_diagnostics(self, pair: CanonicalPair):
        """No visual layer: the single horizon lives on ``geocalib_gravity_vs_gt``.

        The horizon line shows vFoV and roll/pitch together, and on a world-up dataset
        this metric's overlay was pixel-identical to the gravity metric's, so it owns
        the one horizon layer. Override (not inherit ``GeoCalibCameraDrift``'s drift
        overlay, which is degenerate on an input==output self-comparison) to emit
        nothing; this metric's vFoV error still shows in the metrics dock.
        """
        from gconbench.metrics.diagnostics import DiagnosticBundle

        return DiagnosticBundle(layers=[])
