"""RoMa v2 map producer worker for the learned geometry scorer (spec: Map producer).

Runs in the ISOLATED romav2 venv (external/venvs/romav2: romav2, no gconbench, no cv2),
started by gconbench.scorer.v2_maps.V2MapProducer. One model per process: it loads untrained
2.0.1 or the ``model`` weights (EMA on an EMA run) of one fine-tune checkpoint, strictly,
and answers pair requests with the symmetric warp (1, 560, 2*560, 4) and certainty
(1, 560, 2*560) of the v1 layout, so gconbench.scorer.maps.maps_from_match turns them into
the four scorer maps.

Operating point: lr 640, no high-res stage, bidirectional, no threshold: the
setting of geowarp_probe_v2.V2AsV1Matcher at 640. The native output grid is then 640 and
is pooled to the 560 grid by geowarp_sens_v2.v2_to_v1_layout, the existing bridge's own
function (overlap-weighted displacement, v1 out-of-bounds rule at native resolution). The
head and the targets stay on the 560 grid. ``--precise`` (800/1280, the bridge's setting)
exists only for the parity check against the bridge (tests/unit/test_scorer_v2_maps.py).

Loading is the probe's: base weights hash-verified (geowarp_v2_lib.verify_base_weights),
RoMaV2 built once (lib.build_romav2), a checkpoint loaded with load_v2_weights (strict on
everything but the frozen DINOv3 ``f.*``) after its ``model`` state dict hash was compared to
``--expect-sha256`` (the hash inside the matcher tag). Local correlation is the pure-torch
path and torch flags are pinned as the probe pins them.

Protocol: framed binary on stdin/stdout (geowarp_sens_v2._send/_recv). The first frame is
{"ready": true, ...provenance}; then one {"ha","wa","hb","wb"} + two uint8 RGB images in,
{"ok": true, "info": {"native": [h, w]}} + float32 warp and cert out.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "training"))

import geowarp_sens_v2 as bridge

GRID = bridge.GRID  # 560, the scorer's grid
DEFAULT_RES = 640


def to_v1_layout(preds: dict, oob: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """v2 ``match()`` predictions -> the v1 layout on the 560 grid (the bridge's pooling)."""
    return bridge.v2_to_v1_layout(
        preds["warp_AB"], preds["overlap_AB"], preds["warp_BA"], preds["overlap_BA"], GRID, oob
    )


def configure_operating_point(model, res: int = DEFAULT_RES, precise: bool = False) -> dict:
    """Same settings as geowarp_probe_v2.V2AsV1Matcher (re-stated, that file is a CLI)."""
    if precise:
        model.apply_setting("precise")
    else:
        model.apply_setting("base")
        model.H_lr = model.W_lr = res
        model.H_hr = model.W_hr = None
        model.bidirectional = True
        model.threshold = None
    return {
        "H_lr": model.H_lr,
        "W_lr": model.W_lr,
        "H_hr": model.H_hr,
        "W_hr": model.W_hr,
        "bidirectional": model.bidirectional,
        "threshold": model.threshold,
    }


def load_model(checkpoint: str | None, expect_sha256: str | None, res: int, precise: bool):
    """(model, provenance). The ONLY construction path of the worker."""
    import geowarp_v2_lib as lib

    lib.verify_base_weights()
    lib.set_local_corr("native")
    flags = lib.pin_torch_flags(cudnn_tf32=True)
    model = lib.build_romav2(setting="base", compile=False)
    sha = None
    if checkpoint:
        if not expect_sha256:
            raise SystemExit("--checkpoint needs --expect-sha256 (the hash in the matcher tag)")
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        sha = lib.state_dict_sha256(ck["model"])
        if sha != expect_sha256:
            raise SystemExit(
                f"{checkpoint}: model weights sha256 {sha} != the tag's {expect_sha256}"
            )
        lib.load_v2_weights(model, ck)  # strict on everything but f.*
    elif expect_sha256:
        raise SystemExit("--expect-sha256 without --checkpoint: raw 2.0.1 has no weights hash")
    model.eval()
    setting = configure_operating_point(model, res, precise)
    prov = {
        "base_sha256": lib.ROMAV2_SHA256,
        "weights_sha256": sha,
        "checkpoint_step": None if not checkpoint else ck.get("steps"),
        "run_id": None if not checkpoint else ck.get("run_id"),
        "setting": setting,
        "torch_flags": flags,
    }
    return model, prov


def serve(model, prov: dict, oob: bool = True) -> int:
    binout = sys.__stdout__.buffer
    binin = sys.stdin.buffer
    dev = next(model.parameters()).device
    bridge._send(binout, dict(prov, ready=True, device=str(dev)))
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
                native = [int(preds["warp_AB"].shape[1]), int(preds["warp_AB"].shape[2])]
                warp, cert = to_v1_layout(preds, oob)
            body = (
                warp.cpu().numpy().astype("<f4").tobytes()
                + cert.cpu().numpy().astype("<f4").tobytes()
            )
            bridge._send(binout, {"ok": True, "info": {"native": native}}, body)
        except Exception as exc:  # report, keep serving
            import traceback

            traceback.print_exc()
            bridge._send(binout, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--checkpoint", default=None, help="fine-tune ckpt; default = untrained 2.0.1")
    ap.add_argument("--expect-sha256", default=None, help="sha256 of ckpt['model'] (the tag's)")
    ap.add_argument("--res", type=int, default=DEFAULT_RES)
    ap.add_argument("--precise", action="store_true", help="800/1280, bridge parity check only")
    a = ap.parse_args(argv)
    sys.stdout = sys.stderr  # library prints (also while loading) must not corrupt the protocol
    model, prov = load_model(a.checkpoint, a.expect_sha256, a.res, a.precise)
    return serve(model, prov)


if __name__ == "__main__":
    raise SystemExit(main())
