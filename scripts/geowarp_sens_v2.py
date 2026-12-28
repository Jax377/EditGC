"""RoMa v2 backend for the GeoWarp sensitivity instruments (2026-10-12).

The worker converts a RoMa v2 prediction into a symmetric warp (1, 560, 2*560, 4)
and certainty (1, 560, 2*560) compatible with the original match statistics.

Two halves in one file:

* ``v2_to_v1_layout`` is pure torch (no romav2). It converts v2's ``match()``
  outputs to the v1 layout on the 560 coarse grid. Unit-tested on CPU in
  tests/unit/test_geowarp_sens_v2.py.
* ``V2Bridge`` starts ``--worker`` (this same file) in the ISOLATED romav2 venv
  (external/venvs/romav2: romav2 wheel, no gconbench, no romatch, no cv2) and
  exchanges raw bytes over pipes. The instruments keep running in the main venv
  with their cv2 / gconbench imports; nothing is installed into the main venv.

Conventions:

* Model: ``RoMaV2()`` default, i.e. setting "precise" (800x800 low-res, 1280x1280
  high-res, bidirectional). Native
  output grid is 1280 x 1280 per direction (measured, see ``--selfcheck``).
  v2 squashes both images to a square like v1 does, so the normalized frame
  ([-1, 1] over the whole image, x then y) is the same as v1's.
* Certainty = ``overlap = sigmoid(confidence[..., 0])`` (not a raw logit). A hole = certainty <= 0.5 downstream.
* v1 out-of-bounds rule applied at native resolution before pooling: where
  either warp coordinate leaves [-1, 1] the certainty is set to 0 and the warp
  clamped (V1 models/matcher.py:930-933; the same rule as
  scripts/training/geowarp_v2_lib.py::apply_v1_oob). v1 does this, so content
  leaving the frame counts as a hole in both. Set GEOWARP_V2_NO_OOB=1 for the
  original readout.
* Resampling 1280 -> 560: displacement (warp minus the native pixel-centre grid)
  is overlap-weighted area-pooled (adaptive_avg_pool2d) so unconfident garbage
  warp does not leak into confident cells; certainty is plain area-pooled. The
  560 maps then get the v1 layout with the 560 pixel-centre grid.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

REPO = Path(__file__).resolve().parents[1]
GRID = 560
_VENV = REPO / "external" / "venvs" / "romav2"
WORKER_PYTHON = Path(
    os.environ.get("GCONBENCH_V2_PYTHON")
    or _VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
)


# ----------------------------------------------------------------------------- conversion
def normalized_grid(h: int, w: int, device=None) -> torch.Tensor:
    """(1, h, w, 2) pixel-centre grid in [-1, 1], x then y (romav2 get_normalized_grid,
    romatch get_gt_warp)."""
    ys = torch.linspace(-1 + 1 / h, 1 - 1 / h, h, device=device, dtype=torch.float32)
    xs = torch.linspace(-1 + 1 / w, 1 - 1 / w, w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack((gx, gy), dim=-1)[None]


def _half(warp: torch.Tensor, overlap: torch.Tensor, grid: int, oob: bool):
    """One direction: warp (1,h,w,2), overlap (1,h,w) or (1,h,w,1) -> disp (1,grid,grid,2),
    cert (1,grid,grid), both on the 560 pixel-centre grid."""
    warp = warp.float()
    ov = (overlap[..., 0] if overlap.dim() == 4 else overlap).float()
    if oob:
        bad = (warp.abs() > 1).any(dim=-1)
        warp = warp.clamp(-1, 1)
        ov = ov.masked_fill(bad, 0.0)
    h, w = warp.shape[1:3]
    disp = warp - normalized_grid(h, w, device=warp.device)
    if (h, w) == (grid, grid):
        return disp, ov
    d = disp.permute(0, 3, 1, 2)  # (1,2,h,w)
    o = ov[:, None]  # (1,1,h,w)
    if h >= grid and w >= grid:
        pool = lambda t: F.adaptive_avg_pool2d(t, (grid, grid))  # noqa: E731
        cw = pool(o)
        dw = pool(d * o)
        plain = pool(d)
        # overlap-weighted displacement, plain mean where the cell has no confident mass
        d_out = torch.where(cw > 1e-6, dw / cw.clamp(min=1e-6), plain)
        c_out = cw
    else:
        d_out = F.interpolate(d, size=(grid, grid), mode="bilinear", align_corners=False)
        c_out = F.interpolate(o, size=(grid, grid), mode="bilinear", align_corners=False)
    return d_out.permute(0, 2, 3, 1), c_out[:, 0]


def v2_to_v1_layout(
    warp_ab: torch.Tensor,
    overlap_ab: torch.Tensor,
    warp_ba: torch.Tensor,
    overlap_ba: torch.Tensor,
    grid: int = GRID,
    oob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """v2 match() outputs -> romatch's symmetric layout at ``grid``.

    Returns warp (1, grid, 2*grid, 4) = [A half: (A-grid, matched-B) | B half: (matched-A,
    B-grid)] and cert (1, grid, 2*grid) = [overlap_AB | overlap_BA], so
    ``maps_from_match`` gives disp_ab = matched-B minus A-grid and disp_ba = matched-A
    minus B-grid in normalized [-1, 1] units, and ``pair_stats`` runs unchanged.
    """
    d_ab, c_ab = _half(warp_ab, overlap_ab, grid, oob)
    d_ba, c_ba = _half(warp_ba, overlap_ba, grid, oob)
    g = normalized_grid(grid, grid, device=d_ab.device)
    a_half = torch.cat((g, g + d_ab), dim=-1)
    b_half = torch.cat((g + d_ba, g), dim=-1)
    return torch.cat((a_half, b_half), dim=2), torch.cat((c_ab, c_ba), dim=2)


# ----------------------------------------------------------------------------- worker
_MAGIC = b"V2BR"


def _send(fh, header: dict, payload: bytes = b"") -> None:
    h = json.dumps(header).encode()
    fh.write(_MAGIC + struct.pack("<II", len(h), len(payload)) + h + payload)
    fh.flush()


def _recv(fh):
    head = fh.read(12)
    if len(head) < 12:
        return None, b""
    if head[:4] != _MAGIC:
        raise RuntimeError(f"bad frame magic {head[:4]!r}")
    nh, npay = struct.unpack("<II", head[4:])
    header = json.loads(fh.read(nh))
    return header, fh.read(npay) if npay else b""


def _worker() -> int:
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # Windows: no triton
    binout = sys.stdout.buffer
    sys.stdout = sys.stderr  # library prints must not corrupt the binary protocol
    binin = sys.stdin.buffer
    from romav2 import RoMaV2

    model = RoMaV2()
    dev = next(model.parameters()).device
    _send(binout, {"ready": True, "device": str(dev)})
    oob = os.environ.get("GEOWARP_V2_NO_OOB", "") != "1"
    while True:
        header, payload = _recv(binin)
        if header is None or header.get("quit"):
            return 0
        try:
            ha, wa, hb, wb = header["ha"], header["wa"], header["hb"], header["wb"]
            na = ha * wa * 3
            ia = np.frombuffer(payload[:na], np.uint8).reshape(ha, wa, 3).copy()
            ib = np.frombuffer(payload[na:], np.uint8).reshape(hb, wb, 3).copy()
            with torch.no_grad():
                preds = model.match(ia, ib)
                w_ab, o_ab = preds["warp_AB"], preds["overlap_AB"]
                w_ba, o_ba = preds["warp_BA"], preds["overlap_BA"]
                nat = int(w_ab.shape[1]), int(w_ab.shape[2])
                warp, cert = v2_to_v1_layout(w_ab, o_ab, w_ba, o_ba, GRID, oob)
                # native-grid coverage (no resampling), for the convention note
                ov_ab = (o_ab[..., 0] if o_ab.dim() == 4 else o_ab).float()
                ov_ba = (o_ba[..., 0] if o_ba.dim() == 4 else o_ba).float()
                info = {
                    "native": nat,
                    "native_cov_ab_bare": float((ov_ab > 0.5).float().mean()),
                    "native_cov_ba_bare": float((ov_ba > 0.5).float().mean()),
                }
            body = (
                warp.cpu().numpy().astype("<f4").tobytes()
                + cert.cpu().numpy().astype("<f4").tobytes()
            )
            _send(binout, {"ok": True, "info": info}, body)
        except Exception as exc:  # report, keep serving
            import traceback

            traceback.print_exc()
            _send(binout, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})


# ----------------------------------------------------------------------------- bridge
class V2Bridge:
    """Main-venv handle on the romav2 worker. ``match`` mirrors the single romatch call
    used by geowarp_sens_common.match: (warp (1,560,1120,4), cert (1,560,1120)) CPU tensors."""

    def __init__(self, device: str = "cuda", python: Path | None = None) -> None:
        py = Path(python or os.environ.get("GEOWARP_V2_PYTHON", WORKER_PYTHON))
        if not py.is_file():
            raise FileNotFoundError(f"romav2 venv python not found: {py}")
        env = dict(os.environ)
        env["TORCHDYNAMO_DISABLE"] = "1"
        if not str(device).startswith("cuda"):
            env["CUDA_VISIBLE_DEVICES"] = "-1"  # an empty value would be dropped on Windows
        self._log = tempfile.TemporaryFile()  # noqa: SIM115 (lives as long as the worker)
        self.proc = subprocess.Popen(
            [str(py), str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            env=env,
        )
        head, _ = _recv(self.proc.stdout)
        if not head or not head.get("ready"):
            raise RuntimeError(f"romav2 worker failed to start:\n{self._stderr()}")
        self.device = head["device"]
        self.last_info: dict = {}
        print(f"romav2 worker ready on {self.device} (python {py})", flush=True)

    def _stderr(self) -> str:
        self._log.seek(0)
        return self._log.read().decode(errors="replace")[-4000:]

    def match(self, im_a, im_b, device: str | None = None):
        a = np.ascontiguousarray(np.asarray(im_a.convert("RGB")))
        b = np.ascontiguousarray(np.asarray(im_b.convert("RGB")))
        _send(
            self.proc.stdin,
            {"ha": a.shape[0], "wa": a.shape[1], "hb": b.shape[0], "wb": b.shape[1]},
            a.tobytes() + b.tobytes(),
        )
        head, body = _recv(self.proc.stdout)
        if head is None:
            raise RuntimeError(f"romav2 worker died:\n{self._stderr()}")
        if not head.get("ok"):
            raise RuntimeError(f"romav2 worker error: {head.get('error')}\n{self._stderr()}")
        self.last_info = head["info"]
        nw = GRID * 2 * GRID * 4
        warp = np.frombuffer(body[: nw * 4], "<f4").reshape(1, GRID, 2 * GRID, 4)
        cert = np.frombuffer(body[nw * 4 :], "<f4").reshape(1, GRID, 2 * GRID)
        return torch.from_numpy(warp.copy()), torch.from_numpy(cert.copy())

    def close(self) -> None:
        try:
            _send(self.proc.stdin, {"quit": True})
            self.proc.stdin.close()
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()

    def __del__(self) -> None:  # best effort
        try:
            if self.proc.poll() is None:
                self.close()
        except Exception:
            pass


if __name__ == "__main__":
    if "--worker" in sys.argv:
        raise SystemExit(_worker())
    raise SystemExit("run via the instruments (--tag v2) or the tests; --worker is internal")
