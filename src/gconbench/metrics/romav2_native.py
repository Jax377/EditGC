"""RoMa v2 worker interface for median displacement and endpoint error.

The worker keeps the native 640 grid. The scorer worker pools maps to 560.
Both apply the same out-of-bounds rule as the checkpoint probes.

``RomaV2NativeProducer(info, device)`` starts the worker in the isolated romav2 venv for ONE
``gconbench.scorer.maps.V2TagInfo`` (untrained 2.0.1: ``V2_INFO[V2_RAW_TAG]``; a fine-tune:
``register_v2_finetune(path)``) and checks on the ready frame what the worker loaded:
base and weights sha256 and the operating point (``v2_maps.check_ready``), the model_kind,
v1_oob on and the native grid. The worker checks the weights sha256 and the model_kind too,
before it loads anything. Any failure raises; there is no fallback path.

``match(im_a, im_b)`` returns ``(warp (1, R, 2R, 4), cert (1, R, 2R))`` CPU float32 tensors,
R = ``info.res``. ``submit`` / ``collect`` split one match so the caller can work (ground
truth, statistics) while the GPU runs.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from gconbench.scorer.maps import V2_RES, V2TagInfo
from gconbench.scorer.v2_maps import _scripts_module, check_ready, worker_command, worker_python

REPO = Path(__file__).resolve().parents[3]
WORKER = REPO / "scripts" / "romav2_native_worker.py"


def native_worker_command(
    info: V2TagInfo, python: Path | None = None, worker: Path | None = None
) -> list[str]:
    """v2_maps.worker_command for this worker, plus the model_kind the tag carries."""
    if not info.model_kind:
        raise ValueError(f"{info.tag}: the tag carries no model_kind")
    cmd = worker_command(info, python or worker_python(), worker or WORKER)
    return [*cmd, "--expect-model-kind", info.model_kind]


def check_native_ready(info: V2TagInfo, head: dict, device: str) -> None:
    """The ready frame describes the tag's weights, model_kind and the native operating
    point, on the requested device type."""
    check_ready(info, head)  # base + weights sha256, lr res, no hr
    if head.get("model_kind") != info.model_kind:
        raise RuntimeError(
            f"{info.tag}: worker model_kind {head.get('model_kind')!r} != tag {info.model_kind!r}"
        )
    if head.get("v1_oob") is not True or head.get("grid") != "native":
        raise RuntimeError(
            f"{info.tag}: worker is not the native-grid v1_oob worker "
            f"(v1_oob={head.get('v1_oob')!r}, grid={head.get('grid')!r})"
        )
    want = str(device).split(":")[0]
    got = str(head.get("device", "")).split(":")[0]
    if want != got:
        raise RuntimeError(f"{info.tag}: worker runs on {head.get('device')!r}, asked for {device}")


class RomaV2NativeProducer:
    """One romav2 worker for one tag; ``match`` returns the v1 layout at the native grid."""

    def __init__(
        self,
        info: V2TagInfo,
        device: str | None = None,
        python: Path | None = None,
        worker: Path | None = None,
    ) -> None:
        if info.res != V2_RES:
            raise ValueError(f"{info.tag}: the v2 metric runs at {V2_RES}, not {info.res}")
        from gconbench.utils.device import resolve_device

        device = resolve_device(device)
        if device not in ("cuda", "cpu"):
            raise ValueError(f"romav2 worker runs on cuda or cpu, not {device}")
        self._bridge = _scripts_module("geowarp_sens_v2")
        cmd = native_worker_command(info, python, worker)
        if not Path(cmd[0]).is_file():
            raise FileNotFoundError(f"romav2 venv python not found: {cmd[0]}")
        env = dict(os.environ)
        env["TORCHDYNAMO_DISABLE"] = "1"
        if device != "cuda":
            env["CUDA_VISIBLE_DEVICES"] = "-1"  # an empty value would be dropped on Windows
        self.info = info
        self._pending = False
        self._log = tempfile.TemporaryFile()  # noqa: SIM115 (lives as long as the worker)
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, env=env
        )
        head, _ = self._bridge._recv(self.proc.stdout)
        if not head or not head.get("ready"):
            raise RuntimeError(f"romav2 native worker failed to start:\n{self._stderr()}")
        try:
            check_native_ready(info, head, device)
        except Exception:
            self.close()
            raise
        self.device = head["device"]
        self.ready = head

    def _stderr(self) -> str:
        self._log.seek(0)
        return self._log.read().decode(errors="replace")[-4000:]

    def submit(self, im_a, im_b) -> None:
        """Send one pair (PIL images); ``collect`` returns its result."""
        if self._pending:
            raise RuntimeError("submit called twice without collect")
        a = np.ascontiguousarray(np.asarray(im_a.convert("RGB")))
        b = np.ascontiguousarray(np.asarray(im_b.convert("RGB")))
        self._bridge._send(
            self.proc.stdin,
            {"ha": a.shape[0], "wa": a.shape[1], "hb": b.shape[0], "wb": b.shape[1]},
            a.tobytes() + b.tobytes(),
        )
        self._pending = True

    def collect(self):
        import torch

        if not self._pending:
            raise RuntimeError("collect called without submit")
        self._pending = False
        head, body = self._bridge._recv(self.proc.stdout)
        if head is None:
            raise RuntimeError(f"romav2 native worker died:\n{self._stderr()}")
        if not head.get("ok"):
            raise RuntimeError(f"romav2 native worker error: {head.get('error')}\n{self._stderr()}")
        h, w = (int(x) for x in head["info"]["native"])
        r = self.info.res
        if (h, w) != (r, r):
            raise RuntimeError(f"{self.info.tag}: native grid {(h, w)}, expected {(r, r)}")
        nw = h * 2 * w * 4
        if len(body) != (nw + h * 2 * w) * 4:
            raise RuntimeError(f"{self.info.tag}: reply of {len(body)} bytes for grid {(h, w)}")
        warp = np.frombuffer(body[: nw * 4], "<f4").reshape(1, h, 2 * w, 4)
        cert = np.frombuffer(body[nw * 4 :], "<f4").reshape(1, h, 2 * w)
        return torch.from_numpy(warp.copy()), torch.from_numpy(cert.copy())

    def match(self, im_a, im_b, device: str | None = None):
        """(warp (1, R, 2R, 4), cert (1, R, 2R)); ``device`` is accepted for the romatch
        call signature and ignored (the worker's device is fixed at start)."""
        self.submit(im_a, im_b)
        return self.collect()

    def close(self) -> None:
        try:
            self._bridge._send(self.proc.stdin, {"quit": True})
            self.proc.stdin.close()
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()

    def __enter__(self) -> RomaV2NativeProducer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:  # best effort
        try:
            if self.proc.poll() is None:
                self.close()
        except Exception:
            pass
