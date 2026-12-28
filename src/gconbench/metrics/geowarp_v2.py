"""EditGC median displacement on the native 640 x 640 RoMa v2 grid.

``geowarp_consistency`` reports the median displacement of input pixels
whose matches have certainty above 0.5. Both axes run from -1 to 1.
Multiply the returned value by 256 to obtain D in reference pixels.
If no input pixel qualifies, the value is NaN and ``saturated`` is true.

The diagnostics include the reverse median and the fraction of confident
pixels in each direction. One minus ``certainty_coverage_ba`` is the share of
output pixels without a confident match in the input.

``GCONBENCH_GEOWARP_V2_CKPT`` selects an EMA checkpoint, absolute or relative
to the runs directory. Set ``GCONBENCH_GEOWARP_V2_SHA256`` to the hash of
its model weights. Both this process and the CUDA worker check the hash.
The published RoMa v2 reference requires an explicit ``untrained-2.0.1``
selection with no hash. A missing or invalid checkpoint raises an error.

The worker uses RoMa v2 2.0.1 with the same out-of-bounds rule and torch
settings as the checkpoint probes. The main process computes the medians
and coverage at torch defaults. The separate ``geometry_scorer`` uses maps
pooled to 560 x 560 for its learned head.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.geowarp import median_confident_readout, reverse_coverage
from gconbench.metrics.registry import register
from gconbench.metrics.roma_warp import _CERT_THRESH, RoMaWarpConsistency
from gconbench.schema import CanonicalPair
from gconbench.scorer.maps import (
    ROMAV2_BASE_SHA256,
    ROMAV2_BASE_TAG,
    V2_INFO,
    V2_RAW_TAG,
    V2TagInfo,
    state_dict_sha256,
    v2_finetune_tag,
)
from gconbench.utils.device import resolve_device
from gconbench.utils.paths import runs_root
from gconbench.utils.torch_state import DEFAULTS, TorchGlobals

_log = logging.getLogger(__name__)

METRIC_NAME = "geowarp_consistency"
CKPT_ENV = "GCONBENCH_GEOWARP_V2_CKPT"
SHA_ENV = "GCONBENCH_GEOWARP_V2_SHA256"
UNTRAINED = "untrained-2.0.1"
RES = 640  # Native matching and readout resolution.
_HEX = frozenset("0123456789abcdef")

__all__ = [
    "CKPT_ENV",
    "RES",
    "SHA_ENV",
    "UNTRAINED",
    "CheckpointSpec",
    "GeoWarpV2Consistency",
    "GeoWarpV2UnavailableError",
    "median_confident_readout",
    "open_producer",
    "resolve_checkpoint",
    "reverse_coverage",
    "reverse_median_readout",
    "tag_info",
]


@dataclass(frozen=True)
class CheckpointSpec:
    """What the environment selects: a fine-tune file and its pinned weights hash, or
    untrained 2.0.1 (``path`` None, no hash)."""

    path: Path | None
    expected_sha256: str | None


def resolve_checkpoint() -> CheckpointSpec:
    raw = os.environ.get(CKPT_ENV, "").strip()
    sha = os.environ.get(SHA_ENV, "").strip()
    if not raw:
        raise ValueError(
            f"{CKPT_ENV} is not set: the v2 metric has no default checkpoint (set a "
            f"checkpoint and {SHA_ENV}, or {CKPT_ENV}={UNTRAINED})"
        )
    if raw == UNTRAINED:
        if sha:
            raise ValueError(
                f"{SHA_ENV} is set with {CKPT_ENV}={UNTRAINED}: untrained 2.0.1 has no weights hash"
            )
        return CheckpointSpec(None, None)
    if not sha:
        raise ValueError(f"{CKPT_ENV} names a fine-tune ({raw}) but {SHA_ENV} is unset")
    if len(sha) != 64 or not set(sha) <= _HEX:
        raise ValueError(f"{SHA_ENV} must be 64 lowercase hex characters, got {sha!r}")
    p = Path(raw)
    return CheckpointSpec(p if p.is_absolute() else runs_root() / p, sha)


def tag_info(spec: CheckpointSpec) -> V2TagInfo:
    """The producer's description of the matcher. For a fine-tune: the file's metadata is
    checked and its ``model`` weights are hashed against the pin, on the CPU, before any
    worker exists. The tag is the learned scorer's (``v2_finetune_tag``), so one set of
    weights has one name everywhere."""
    if spec.path is None:
        return V2_INFO[V2_RAW_TAG]
    import torch

    path = spec.path
    if not path.is_file():
        raise FileNotFoundError(f"GeoWarp v2 checkpoint not found: {path} ({CKPT_ENV})")
    # no mmap: an open mapping would block os.replace on this file (trainer slimming,
    # the cluster copy loop) on Windows for as long as it lives
    ck = torch.load(path, map_location="cpu", weights_only=True)
    try:
        if ck.get("base") != ROMAV2_BASE_TAG or ck.get("base_sha256") != ROMAV2_BASE_SHA256:
            raise ValueError(
                f"checkpoint base {ck.get('base')!r} / base sha256 is not RoMa v2 2.0.1 "
                f"({ROMAV2_BASE_TAG}): {path}"
            )
        if ck.get("model_kind") != "ema":
            raise ValueError(
                f"checkpoint model_kind {ck.get('model_kind')!r}: the metric reads the EMA "
                f"weights of an EMA run (model_kind 'ema'): {path}"
            )
        train_res = ck.get("train_res")
        if train_res is not None and tuple(int(x) for x in train_res) != (RES, RES):
            # The probe allows other training resolutions. EditGC uses 640 throughout.
            raise ValueError(
                f"checkpoint train_res {list(train_res)}: the v2 metric runs at {RES}: {path}"
            )
        run_id = ck.get("run_id")
        step = ck.get("steps", ck.get("step"))
        if "model" not in ck or run_id is None or step is None:
            raise ValueError(f"checkpoint needs model, run_id and steps to be attributed: {path}")
        sha = state_dict_sha256(ck["model"])
    finally:
        del ck
    if sha != spec.expected_sha256:
        raise ValueError(
            f"weights sha256 mismatch: {path} holds {sha}, {SHA_ENV} pins {spec.expected_sha256}"
        )
    return V2TagInfo(
        v2_finetune_tag(sha, str(run_id), int(step), RES),
        "finetune",
        RES,
        checkpoint=str(path),
        weights_sha256=sha,
        run_id=str(run_id),
        step=int(step),
        model_kind="ema",
    )


def open_producer(info: V2TagInfo, device: str):
    """Start a worker and check its weights, grid and device before inference."""
    from gconbench.metrics.romav2_native import RomaV2NativeProducer

    return RomaV2NativeProducer(info, device)


def _short(msg: str, head: int, tail: int) -> str:
    """Head and tail of a long message: a worker start failure carries the stderr tail,
    where the actual error line sits, after a long prefix."""
    return msg if len(msg) <= head + tail + 5 else f"{msg[:head]} ... {msg[-tail:]}"


class GeoWarpV2UnavailableError(RuntimeError):
    """Checkpoint or worker failure. The eval runner retries on relaunch.

    The message preserves the end of long errors within a 150-character
    limit. The original exception is available through ``__cause__``.
    """

    @classmethod
    def wrap(cls, exc: BaseException) -> GeoWarpV2UnavailableError:
        name = type(exc).__name__
        return cls(f"{name}: {_short(str(exc), 50, 145 - 50 - len(name) - 7)}")


def reverse_median_readout(warp, cert) -> float:
    """Median displacement of confident B->A matches, or NaN if none qualify."""
    import torch

    w = warp.shape[2] // 2
    ba = warp[0, :, w:, :]
    c = cert[0, :, w:]
    mag = torch.linalg.norm(ba[..., 2:] - ba[..., :2], dim=-1)
    conf = c > _CERT_THRESH
    return float(mag[conf].median()) if bool(conf.any()) else float("nan")


@register(METRIC_NAME)
class GeoWarpV2Consistency(RoMaWarpConsistency):
    """Median confident displacement and B->A hole under a RoMa v2 checkpoint at 640."""

    name: ClassVar[str] = METRIC_NAME
    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = frozenset({"cuda"})
    torch_globals: ClassVar[TorchGlobals] = DEFAULTS
    backbone_repo: ClassVar[str] = "https://github.com/Parskatt/RoMaV2"
    # See DATA_LICENSES.md for the base weights and the frozen DINOv3 encoder.
    backbone_license: ClassVar[str] = (
        "MIT (romav2 code); DINOv3 License (vendored vit code and the encoder weights "
        "inside romav2.pt); romav2.pt weights: licence not stated upstream; fine-tune: "
        "thesis (checkpoint holds no DINOv3 tensors)"
    )

    def __init__(self, device: str | None = None) -> None:
        self._device = resolve_device(device)
        self._model = None
        self._info: V2TagInfo | None = None

    def _ensure_model(self):
        """The producer of the selected checkpoint. Nothing is cached unless every check
        passed, and no branch opens another checkpoint than the one selected."""
        if self._model is None:
            info = tag_info(resolve_checkpoint())
            producer = open_producer(info, self._device)
            try:
                worker = str(getattr(producer, "device", ""))
                if str(self._device).startswith("cuda") and not worker.startswith("cuda"):
                    raise RuntimeError(
                        f"the romav2 worker runs on {worker!r} while the metric runs on "
                        f"{self._device!r}; refusing a silent CPU fallback"
                    )
            except Exception:
                producer.close()
                raise
            self._model, self._info = producer, info
        return self._model

    def close(self) -> None:
        if self._model is not None:
            try:
                self._model.close()
            except Exception as exc:  # a dead worker may fail to close; it is dropped anyway
                _log.warning("closing the romav2 worker failed: %s", exc)
            finally:
                self._model = None

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip
        try:
            warp, cert = self._match(pair.input, pair.output)
            if tuple(cert.shape) != (1, RES, 2 * RES) or tuple(warp.shape) != (1, RES, 2 * RES, 4):
                raise RuntimeError(
                    f"producer grid warp {tuple(warp.shape)} / cert {tuple(cert.shape)}, "
                    f"expected the native {RES} grid"
                )
            med, coverage = median_confident_readout(warp, cert)
            med_ba = reverse_median_readout(warp, cert)
            coverage_ba = reverse_coverage(cert)
        except Exception as exc:
            # Drop a failed worker to clear CUDA and pipe errors. A retry starts
            # a new worker only after checking the same checkpoint again.
            self.close()
            _log.warning("GeoWarp v2 failed on %s: %s: %s", pair.pair_id, type(exc).__name__, exc)
            raise GeoWarpV2UnavailableError.wrap(exc) from exc
        info = self._info
        ready = getattr(self._model, "ready", None) or {}
        return MetricResult(
            name=self.name,
            value=med,
            diagnostic={
                "median_confident_displacement": med,
                "certainty_coverage": coverage,
                "median_confident_displacement_ba": med_ba,
                "certainty_coverage_ba": coverage_ba,
                "saturated": coverage == 0.0,
                "matcher": info.tag,
                "checkpoint": info.checkpoint or UNTRAINED,
                "weights_sha256": info.weights_sha256,
                "run_id": info.run_id,
                "step": info.step,
                "model_kind": info.model_kind,
                "res": RES,
                "worker_device": str(getattr(self._model, "device", "")),
                "worker_torch_flags": ready.get("torch_flags"),
                "device": self._device,
                "lower_better": True,
            },
        )
