"""RoMa v1 displacement baselines and shared readouts.

``geowarp_r3_consistency`` uses the fine-tuned indoor model at
``geowarp/geowarp_r3/ckpt_step002000.pt`` under the runs directory. Override
the default with ``GCONBENCH_GEOWARP_CKPT``. The metric reports the median
displacement over matches with certainty above 0.5. It returns NaN with
``saturated=True`` if none qualify. Compare noise floors at matched coverage.

Since 2026-11-14, ``geowarp_consistency`` selects the RoMa v2 metric in
:mod:`gconbench.metrics.geowarp_v2`. Earlier CSVs use that name for RoMa v1
in ``eval_geowarp.csv`` (r2) and ``eval_geowarp_r3.csv`` (r3).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import ClassVar

from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.metrics.roma_warp import _CERT_THRESH, RoMaWarpConsistency
from gconbench.schema import CanonicalPair
from gconbench.utils.paths import runs_root

_log = logging.getLogger(__name__)

_CKPT_ENV = "GCONBENCH_GEOWARP_CKPT"
_CKPT_DEFAULT = "geowarp/geowarp_r3/ckpt_step002000.pt"  # relative to runs root


def resolve_checkpoint() -> Path:
    raw = os.environ.get(_CKPT_ENV) or _CKPT_DEFAULT
    p = Path(raw)
    return p if p.is_absolute() else runs_root() / p


def median_confident_readout(warp, cert) -> tuple[float, float]:
    """(median displacement over confident A->B pixels, confident coverage).

    Median is NaN when no pixel clears the certainty threshold (saturated).
    """
    import torch

    w = warp.shape[2] // 2
    ab = warp[0, :, :w, :]
    c = cert[0, :, :w]
    mag = torch.linalg.norm(ab[..., 2:] - ab[..., :2], dim=-1)
    conf = c > _CERT_THRESH
    coverage = float(conf.float().mean())
    med = float(mag[conf].median()) if bool(conf.any()) else float("nan")
    return med, coverage


def reverse_coverage(cert) -> float:
    """Confident fraction of the B->A half (certainty > 0.5 on B's grid).

    1 - this is the B->A hole: the share of output pixels with no origin in the
    input, the second number of the GeoWarp pair. The symmetric
    match computes this half in every call; reading it costs nothing.
    """
    w = cert.shape[2] // 2
    return float((cert[0, :, w:] > _CERT_THRESH).float().mean())


@register("geowarp_r3_consistency")
class GeoWarpR3Consistency(RoMaWarpConsistency):
    """Median confident displacement under the fine-tuned RoMa v1 GeoWarp checkpoint (r3)."""

    name: ClassVar[str] = "geowarp_r3_consistency"
    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = frozenset({"cuda"})
    backbone_repo: ClassVar[str] = "https://github.com/Parskatt/RoMa"
    backbone_license: ClassVar[str] = "MIT (romatch); DINOv2 Apache-2.0; fine-tune: thesis"

    def _ensure_model(self):
        if self._model is None:
            import torch

            # The parent caches the base roma_indoor in self._model before
            # returning. If anything below fails, that cache must be cleared:
            # otherwise pair 1 is skipped and every later pair is silently
            # scored with un-fine-tuned base weights under the geowarp name
            # (Audit D, docs/metric_fidelity.md; fenced by
            # test_failed_checkpoint_load_does_not_cache_base_model).
            model = super()._ensure_model()
            try:
                ckpt = resolve_checkpoint()
                if not ckpt.is_file():
                    raise FileNotFoundError(
                        f"GeoWarp checkpoint not found: {ckpt} (set {_CKPT_ENV} to override)"
                    )
                ck = torch.load(ckpt, map_location=self._device, weights_only=True)
                sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
                model.load_state_dict(sd, strict=True)
                model.eval()
            except Exception:
                self._model = None
                raise
            _log.info("geowarp checkpoint loaded: %s", ckpt)
            self._model = model
        return self._model

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip
        try:
            warp, cert = self._match(pair.input, pair.output)
            med, coverage = median_confident_readout(warp, cert)
            coverage_ba = reverse_coverage(cert)
        except Exception as exc:
            reason = (
                f"GeoWarp unavailable ({type(exc).__name__}: {str(exc)[:150]}). "
                f"Needs romatch + the frozen checkpoint ({_CKPT_ENV}), CUDA."
            )
            _log.warning(reason)
            return MetricResult(
                name=self.name, value=float("nan"), skipped=True, skip_reason=reason
            )
        return MetricResult(
            name=self.name,
            value=med,
            diagnostic={
                "median_confident_displacement": med,
                "certainty_coverage": coverage,
                "certainty_coverage_ba": coverage_ba,
                "saturated": coverage == 0.0,
                "checkpoint": str(resolve_checkpoint()),
                "device": self._device,
                "lower_better": True,
            },
        )


# Legacy alias of the r3 (v1) class; the registered geowarp_consistency is the v2 metric in
# geowarp_v2.py. Kept so the human-study scripts and test_fidelity_roma_warp, which mean r3,
# keep importing it unchanged.
GeoWarpConsistency = GeoWarpR3Consistency


@register("roma_median_displacement")
class RoMaMedianDisplacement(RoMaWarpConsistency):
    """Published indoor RoMa at 560 with the same forward median as EditGC.

    Values are normalized image coordinates, as in geowarp_consistency.
    This leaves roma_warp_consistency and its historical results unchanged.
    """

    name: ClassVar[str] = "roma_median_displacement"

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip
        warp, cert = self._match(pair.input, pair.output)
        med, coverage = median_confident_readout(warp, cert)
        return MetricResult(
            name=self.name,
            value=med,
            diagnostic={
                "median_confident_displacement": med,
                "certainty_coverage": coverage,
                "saturated": coverage == 0.0,
                "device": self._device,
                "lower_better": True,
            },
        )
