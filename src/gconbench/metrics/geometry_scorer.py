"""EditGC local violated area and whole-picture move.

The registered metric ``geometry_scorer`` returns the area a as a percentage of the
frame. The diagnostic ``whole_picture_move_refpx`` gives w, the mean displacement
of the homography fitted to confident input-to-output matches. One reference
pixel is 1/512 of the frame width or height.

The matcher runs at 640 x 640 in a separate CUDA process. Its displacement
and certainty maps are pooled to 560 x 560 for the head. The diagnostic
``scorer_median_refpx`` uses these pooled maps. To obtain D on the native grid,
use ``geowarp_consistency`` instead. Both diagnostics have their own CSV columns.

Set ``GCONBENCH_GEOWARP_V2_CKPT`` and ``GCONBENCH_GEOWARP_V2_SHA256`` for the
matcher, ``GCONBENCH_SCORER_HEAD`` and ``GCONBENCH_SCORER_HEAD_SHA256`` for the
head. Paths may be absolute or relative to the runs directory. The first hash
covers the matcher weights, the second the head file. The head must have been
trained on the selected matcher. Checks run on the first pair.

For valid maps a is finite. The value of w is NaN if the homography cannot
be fitted or its horizon crosses the frame. The pooled median is NaN if
no input cell is confident. These rows remain in the evaluation. Missing
checkpoints, incompatible models and invalid maps raise
:class:`GeometryScorerUnavailableError` so the runner can retry the pair.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.geowarp_v2 import (
    CKPT_ENV,
    CheckpointSpec,
    _short,
    resolve_checkpoint,
    tag_info,
)
from gconbench.metrics.registry import register
from gconbench.metrics.roma_warp import RoMaWarpConsistency
from gconbench.schema import CanonicalPair
from gconbench.scorer.grid import GRID
from gconbench.scorer.maps import (
    MAP_KEYS,
    V2_INFO,
    V2_RAW_TAG,
    V2_RES,
    V2TagInfo,
    check_matcher,
    load_matcher,
    match_maps,
    register_v2_finetune,
)
from gconbench.scorer.paths import runs_path
from gconbench.utils.device import resolve_device
from gconbench.utils.hashing import sha256_file
from gconbench.utils.torch_state import DEFAULTS, TorchGlobals

_log = logging.getLogger(__name__)

METRIC_NAME = "geometry_scorer"
HEAD_ENV = "GCONBENCH_SCORER_HEAD"
HEAD_SHA_ENV = "GCONBENCH_SCORER_HEAD_SHA256"
EXTRA_COLUMNS = ("whole_picture_move_refpx", "scorer_median_refpx")
_HEX = frozenset("0123456789abcdef")

__all__ = [
    "EXTRA_COLUMNS",
    "HEAD_ENV",
    "HEAD_SHA_ENV",
    "METRIC_NAME",
    "GeometryScorer",
    "GeometryScorerUnavailableError",
    "GeometryScorerV1Raw",
    "HeadPin",
    "ScorerSetup",
    "check_maps_finite",
    "resolve_head_pin",
    "resolve_setup",
]


class GeometryScorerUnavailableError(RuntimeError):
    """An infrastructure error that the eval runner can retry.

    The stored reason fits in 150 characters. The original exception
    is available through ``__cause__``.
    """

    @classmethod
    def wrap(cls, exc: BaseException) -> GeometryScorerUnavailableError:
        name = type(exc).__name__
        return cls(f"{name}: {_short(str(exc), 50, 145 - 50 - len(name) - 7)}")


def check_maps_finite(maps: dict) -> None:
    """Raise unless all four maps are finite. A NaN in a confident cell would read as no
    violation (NaN > cut is False), a value row with a = 0; the 640 -> 560 pooling never
    divides by zero (geowarp_sens_v2._half), so a non-finite map is a producer failure."""
    import numpy as np

    bad = [k for k in MAP_KEYS if not np.isfinite(maps[k]).all()]
    if bad:
        raise RuntimeError(f"producer maps {bad} are not finite")


@dataclass(frozen=True)
class HeadPin:
    """What the environment selects: the head file as given, resolved, and its pinned hash."""

    label: str
    path: Path
    expected_sha256: str


def resolve_head_pin() -> HeadPin:
    """The head pin, or ValueError: both variables are required, there is no default."""
    raw = os.environ.get(HEAD_ENV, "").strip()
    sha = os.environ.get(HEAD_SHA_ENV, "").strip()
    if not raw:
        raise ValueError(f"{HEAD_ENV} is not set: the scorer has no default head")
    if not sha:
        raise ValueError(f"{HEAD_ENV} names a head ({raw}) but {HEAD_SHA_ENV} is unset")
    if len(sha) != 64 or not set(sha) <= _HEX:
        raise ValueError(f"{HEAD_SHA_ENV} must be 64 lowercase hex characters, got {sha!r}")
    return HeadPin(raw, runs_path(raw), sha)


@dataclass(frozen=True)
class ScorerSetup:
    """Matcher and head verified on the CPU by ``scripts/scorer_preflight.py``."""

    checkpoint: CheckpointSpec
    checkpoint_label: str  # GCONBENCH_GEOWARP_V2_CKPT as given (a path, or untrained-2.0.1)
    info: V2TagInfo  # Matcher checkpoint selected by geowarp_consistency.
    tag: str  # the scorer's matcher tag of the same weights
    head: HeadPin
    head_sha256: str

    def record(self) -> dict:
        """The fields a sidecar holds (no value of any pair)."""
        return {
            "metric": METRIC_NAME,
            "checkpoint": self.checkpoint_label,
            "weights_sha256": self.info.weights_sha256 or "",
            "matcher": self.tag,
            "head": self.head.label,
            "head_sha256": self.head_sha256,
        }


def resolve_setup():
    """Check both weight hashes and the head's matcher tag on the CPU.

    Return the setup and the loaded head before starting a worker.
    """
    from gconbench.scorer.head import load_head

    spec = resolve_checkpoint()
    label = os.environ.get(CKPT_ENV, "").strip()  # as resolve_checkpoint read it
    info = tag_info(spec)  # base, EMA, train_res 640, weights hash vs the pin (CPU)
    if spec.path is None:
        tag = V2_RAW_TAG
    else:
        tag = register_v2_finetune(spec.path)  # the tag the scorer's caches and heads carry
        sha = V2_INFO[tag].weights_sha256
        if sha != spec.expected_sha256 or tag != info.tag:
            raise ValueError(
                f"the scorer tag of {spec.path} ({tag}, weights {sha}) is not the shipped "
                f"metric's ({info.tag}, pin {spec.expected_sha256})"
            )
    head = resolve_head_pin()
    if not head.path.is_file():
        raise FileNotFoundError(f"scorer head not found: {head.path} ({HEAD_ENV})")
    got = sha256_file(head.path)
    if got != head.expected_sha256:
        raise ValueError(
            f"head sha256 mismatch: {head.path} hashes to {got}, {HEAD_SHA_ENV} pins "
            f"{head.expected_sha256}"
        )
    ck = load_head(head.path, device="cpu")
    check_matcher(tag, ck.matcher, f"scorer head {head.path}")  # ValueError on a mix
    return ScorerSetup(spec, label, info, tag, head, got), ck


@register(METRIC_NAME)
class GeometryScorer:
    """Estimate local violated area with the EditGC head on frozen RoMa v2 maps."""

    name: ClassVar[str] = METRIC_NAME
    requires: ClassVar[frozenset[str]] = frozenset()  # reads the two images only
    supported_devices: ClassVar[frozenset[str] | None] = frozenset({"cuda"})
    torch_globals: ClassVar[TorchGlobals] = DEFAULTS
    extra_csv_columns: ClassVar[tuple[str, ...]] = EXTRA_COLUMNS
    backbone_repo: ClassVar[str] = "https://github.com/Parskatt/RoMaV2"
    backbone_license: ClassVar[str] = (
        "MIT (romav2 code); DINOv3 License (vendored vit code and the encoder weights "
        "inside romav2.pt); romav2.pt weights: licence not stated upstream; fine-tune and "
        "scorer head: thesis"
    )

    def __init__(self, device: str | None = None) -> None:
        self._device = resolve_device(device)
        self._producer = None
        self._head = None
        self._setup: ScorerSetup | None = None

    def _ensure(self):
        """(producer, head). Nothing is kept unless every check passed."""
        if self._producer is None or self._head is None:
            self.close()
            setup, ck = resolve_setup()  # every pin, on the CPU, before a worker exists
            producer = load_matcher(setup.tag, self._device)
            try:
                worker = str(getattr(producer, "device", ""))
                if str(self._device).startswith("cuda") and not worker.startswith("cuda"):
                    raise RuntimeError(
                        f"the romav2 worker runs on {worker!r} while the metric runs on "
                        f"{self._device!r}; refusing a silent CPU fallback"
                    )
                ck.head.to(self._device).eval()
            except Exception:
                producer.close()
                raise
            self._producer, self._head, self._setup = producer, ck, setup
        return self._producer, self._head

    def close(self) -> None:
        """Release the producer's worker process (and drop the head)."""
        if self._producer is not None:
            try:
                self._producer.close()
            except Exception as exc:  # a dead worker may fail to close; it is dropped anyway
                _log.warning("closing the romav2 worker failed: %s", exc)
        self._producer = None
        self._head = None

    def maps(self, pair: CanonicalPair) -> dict:
        """The scorer's maps of the pair: the eval runner's images, the scorer's producer."""
        producer, _ = self._ensure()
        maps = match_maps(
            producer, load_rgb_uint8(pair.input), load_rgb_uint8(pair.output), self._device
        )
        shapes = {k: tuple(maps[k].shape) for k in MAP_KEYS}
        want = {"disp_ab": (GRID, GRID, 2), "cert_ab": (GRID, GRID)}
        want.update(disp_ba=want["disp_ab"], cert_ba=want["cert_ab"])
        if shapes != want:
            raise RuntimeError(f"producer maps {shapes}, expected the scorer's {GRID} grid")
        check_maps_finite(maps)
        return maps

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip
        from gconbench.scorer.head import score_maps

        try:
            maps = self.maps(pair)
            r = score_maps(self._head.head, maps, self._device)
            area = float(r.local_area_pct)
            if not 0.0 <= area <= 100.0:  # NaN fails too; the readout never gives one
                raise RuntimeError(f"local area {area!r} outside [0, 100]")
        except Exception as exc:
            # A skip is final. Raise so the runner can retry with a fresh worker
            # and the same checkpoint and head pins.
            self.close()
            _log.warning(
                "geometry_scorer failed on %s: %s: %s", pair.pair_id, type(exc).__name__, exc
            )
            raise GeometryScorerUnavailableError.wrap(exc) from exc
        setup, cfg = self._setup, self._head.head.cfg
        ready = getattr(self._producer, "ready", None) or {}
        return MetricResult(
            name=self.name,
            value=area,
            diagnostic={
                "certainty_coverage": r.coverage_ab,
                "whole_picture_move_refpx": r.whole_picture_move_refpx,
                "scorer_median_refpx": r.median_refpx,
                "scorer_coverage_ba": r.coverage_ba,
                "local_area_ab_pct": r.local_area_ab_pct,
                "local_area_ba_pct": r.local_area_ba_pct,
                "head": setup.head.label,
                "head_path": str(setup.head.path),
                "head_sha256": setup.head_sha256,
                "matcher": setup.tag,
                "checkpoint": setup.checkpoint_label,
                "weights_sha256": setup.info.weights_sha256,
                "run_id": setup.info.run_id,
                "step": setup.info.step,
                "arm": cfg.arm,
                "cut": cfg.cut,
                "kind": cfg.kind,
                "res": V2_RES,
                "grid": GRID,
                "worker_device": str(getattr(self._producer, "device", "")),
                "worker_torch_flags": ready.get("torch_flags"),
                "device": self._device,
                "lower_better": True,
            },
        )


# ----------------------------------------------------------------------------- development
class _GeometryScorer(RoMaWarpConsistency):
    """Shared wrapper of the development metric; a subclass fixes the matcher and its head."""

    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = frozenset({"cuda"})
    torch_globals: ClassVar[TorchGlobals] = DEFAULTS
    matcher_tag: ClassVar[str]
    head_env: ClassVar[str]
    head_default: ClassVar[str]  # relative to the runs root

    def __init__(self, device: str | None = None) -> None:
        super().__init__(device)
        self._head = None

    @classmethod
    def resolve_head(cls) -> Path:
        return runs_path(os.environ.get(cls.head_env) or cls.head_default)

    def _ensure_model(self):
        """The matcher of ``matcher_tag``, through the loader the map cache uses."""
        if self._model is None:
            self._model = load_matcher(self.matcher_tag, self._device)
        return self._model

    def _ensure_head(self):
        if self._head is None:
            from gconbench.scorer.head import load_head

            ck = load_head(self.resolve_head(), device=self._device)
            if ck.matcher != self.matcher_tag:
                raise ValueError(
                    f"head {self.resolve_head()} was trained on matcher {ck.matcher!r}, "
                    f"this metric runs {self.matcher_tag!r}"
                )
            self._head = ck
        return self._head

    def score(self, pair: CanonicalPair):
        from gconbench.scorer.head import score_maps
        from gconbench.scorer.maps import maps_from_match

        ck = self._ensure_head()
        warp, cert = self._match(pair.input, pair.output)
        maps = maps_from_match(warp, cert)
        check_maps_finite(maps)  # the same guard as geometry_scorer's map step
        return score_maps(ck.head, maps, self._device)

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip
        r = self.score(pair)
        ck = self._head
        return MetricResult(
            name=self.name,
            value=r.local_area_pct,
            diagnostic={
                **r.as_dict(),
                "median_confident_displacement": r.median_norm,
                "certainty_coverage": r.coverage_ab,
                "saturated": r.coverage_ab == 0.0,
                "head": str(self.resolve_head()),
                "matcher": self.matcher_tag,
                "arm": ck.head.cfg.arm,
                "cut": ck.head.cfg.cut,
                "device": self._device,
                "lower_better": True,
            },
        )


@register("geometry_scorer_v1raw")
class GeometryScorerV1Raw(_GeometryScorer):
    """Development baseline on the original RoMa v1 indoor weights.

    This variant uses a default head path without checkpoint or head pins.
    EditGC uses ``geometry_scorer``.
    """

    name: ClassVar[str] = "geometry_scorer_v1raw"
    matcher_tag: ClassVar[str] = "romav1_raw"
    head_env: ClassVar[str] = "GCONBENCH_SCORER_V1RAW_HEAD"
    head_default: ClassVar[str] = "scorer/tracer_v1raw/head.pt"
    backbone_repo: ClassVar[str] = "https://github.com/Parskatt/RoMa"
    backbone_license: ClassVar[str] = "MIT (romatch); DINOv2 Apache-2.0; scorer head: thesis"
