"""RoMa v2 worker at the NATIVE operating grid (640), for gconbench.metrics.romav2_native.

Runs in the ISOLATED romav2 venv (external/venvs/romav2: romav2, no gconbench, no cv2),
started by ``gconbench.metrics.romav2_native.RomaV2NativeProducer``. One model per process.

Why it exists next to scripts/scorer_v2_worker.py: that worker pools v2's 640 output to the
scorer's 560 grid (geowarp_sens_v2.v2_to_v1_layout). The EPE readout and the shipped v2 metric read the warp on v2's own grid,
which is what the probe scores: ``geowarp_v2_lib.v1_layout`` at native resolution with v1's
out-of-bounds rule on (scripts/geowarp_probe_v2.V2AsV1Matcher, v1_oob default True).

Loading is scorer_v2_worker.load_model's, unchanged (imported, not copied): base weights
hash-verified, RoMaV2 built once, a checkpoint's ``model`` state-dict sha256 compared to
``--expect-sha256`` before the strict load, the probe's operating point (lr --res, no hr,
bidirectional, threshold None) and its torch flags. On top of that this worker checks the
checkpoint's ``model_kind`` against ``--expect-model-kind`` before loading ("base" for
untrained 2.0.1, which has no checkpoint; a checkpoint without the key reads "raw", as in
the probe). The main side checks both again on the ready frame.

Protocol: framed binary on stdin/stdout (geowarp_sens_v2._send/_recv). First frame:
{"ready": true, "device", "base_sha256", "weights_sha256", "checkpoint_step", "run_id",
"setting", "torch_flags", "model_kind", "v1_oob": true, "grid": "native"}; then per request
{"ha","wa","hb","wb"} + two uint8 RGB images in, {"ok": true, "info": {"native": [h, w]}} +
float32 warp (1, h, 2w, 4) and cert (1, h, 2w) out; {"ok": false, "error"} on a failure.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # Windows: no triton
os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parents[1] / "external" / "cache"))

import numpy as np
import torch

_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(_SCRIPTS))
sys.path.insert(0, str(_SCRIPTS / "training"))

import scorer_v2_worker as base_worker  # noqa: E402  (load_model, configure_operating_point)

bridge = base_worker.bridge  # geowarp_sens_v2: the framing (_send/_recv)

DEFAULT_RES = 640
RAW_MODEL_KIND = "base"  # untrained 2.0.1 (gconbench.scorer.maps.V2_INFO's raw tag)
CKPT_DEFAULT_KIND = "raw"  # a checkpoint without "model_kind" (the probe's reading)


def checkpoint_model_kind(checkpoint: str | None) -> str:
    """model_kind of a checkpoint (``ck.get("model_kind", "raw")``), or "base" without one.

    Read memory-mapped so the weights are not loaded twice (load_model loads them)."""
    if not checkpoint:
        return RAW_MODEL_KIND
    try:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError:  # a legacy (non-zip) file cannot be mapped
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return str(ck.get("model_kind", CKPT_DEFAULT_KIND))


def check_model_kind(found: str, expected: str | None) -> None:
    """Worker-side model_kind check; the main side repeats it on the ready frame."""
    if expected is None:
        raise SystemExit("--expect-model-kind is required (the model_kind the tag carries)")
    if found != expected:
        raise SystemExit(f"model_kind {found!r} != the tag's {expected!r}")


def native_layout(preds: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """v2 ``match()`` predictions -> v1 layout at v2's own grid, v1_oob on (the probe's path:
    geowarp_probe_v2.V2AsV1Matcher.match). No resampling."""
    import geowarp_v2_lib as lib

    return lib.v1_layout(
        preds["warp_AB"], preds["overlap_AB"], preds["warp_BA"], preds["overlap_BA"], v1_oob=True
    )


def serve(model, ready: dict, binin, binout) -> int:
    bridge._send(binout, ready)
    while True:
        header, payload = bridge._recv(binin)
        if header is None or header.get("quit"):
            return 0
        try:
            ha, wa, hb, wb = header["ha"], header["wa"], header["hb"], header["wb"]
            na = ha * wa * 3
            ia = np.frombuffer(payload[:na], np.uint8).reshape(ha, wa, 3).copy()
            ib = np.frombuffer(payload[na:], np.uint8).reshape(hb, wb, 3).copy()
            with torch.no_grad():
                preds = model.match(ia, ib)
                warp, cert = native_layout(preds)
            h, w = int(warp.shape[1]), int(warp.shape[2]) // 2
            body = (
                warp.cpu().numpy().astype("<f4").tobytes()
                + cert.cpu().numpy().astype("<f4").tobytes()
            )
            bridge._send(binout, {"ok": True, "info": {"native": [h, w]}}, body)
        except Exception as exc:  # report, keep serving
            import traceback

            traceback.print_exc()
            bridge._send(binout, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="fine-tune ckpt; default = untrained 2.0.1")
    ap.add_argument("--expect-sha256", default=None, help="sha256 of ckpt['model'] (the tag's)")
    ap.add_argument("--expect-model-kind", default=None, help="the tag's model_kind")
    ap.add_argument("--res", type=int, default=DEFAULT_RES)
    a = ap.parse_args(argv)
    binout, binin = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr  # library prints (also while loading) must not corrupt the protocol
    kind = checkpoint_model_kind(a.checkpoint)
    check_model_kind(kind, a.expect_model_kind)
    model, prov = base_worker.load_model(a.checkpoint, a.expect_sha256, a.res, False)
    dev = next(model.parameters()).device
    ready = dict(prov, ready=True, device=str(dev), model_kind=kind, v1_oob=True, grid="native")
    return serve(model, ready, binin, binout)


if __name__ == "__main__":
    raise SystemExit(main())
