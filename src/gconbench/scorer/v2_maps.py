"""Main-venv handle on the RoMa v2 map producer (scripts/scorer_v2_worker.py).

``V2MapProducer`` starts the worker in the isolated romav2 venv (no gconbench, no cv2 there;
nothing is installed into the main venv) for ONE matcher tag, checks what the worker reports
against the tag (weights sha256, run, step, native grid), and answers ``match(im_a, im_b,
device)`` with the same CPU (warp, cert) tensors a RoMa v1 model returns, so
:func:`gconbench.scorer.maps.match_maps` and the cache builder run unchanged. One model per
process: a producer owns one worker, and a worker owns one RoMaV2.

The framing is geowarp_sens_v2's (loaded from scripts/, the one definition of it).
"""

from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from gconbench.scorer.grid import GRID
from gconbench.scorer.maps import ROMAV2_BASE_SHA256, V2_RES, V2TagInfo

REPO = Path(__file__).resolve().parents[3]
WORKER = REPO / "scripts" / "scorer_v2_worker.py"


def _scripts_module(name: str):
    d = str(REPO / "scripts")
    if d not in sys.path:
        sys.path.insert(0, d)
    return importlib.import_module(name)


def worker_python() -> Path:
    """The romav2 venv's interpreter (``GCONBENCH_V2_PYTHON`` overrides)."""
    env = os.environ.get("GCONBENCH_V2_PYTHON")
    if env:
        return Path(env)
    venv = REPO / "external" / "venvs" / "romav2"
    return venv / "Scripts" / "python.exe" if os.name == "nt" else venv / "bin" / "python"


def worker_command(
    info: V2TagInfo, python: Path | None = None, worker: Path | None = None
) -> list[str]:
    """argv of the worker for ``info``: raw 2.0.1, or the checkpoint plus the hash of its
    ``model`` weights that the tag carries (the worker refuses a file that hashes otherwise)."""
    cmd = [str(python or worker_python()), str(worker or WORKER), "--res", str(info.res)]
    if info.kind == "finetune":
        if not info.checkpoint or not info.weights_sha256:
            raise ValueError(f"{info.tag}: a fine-tune tag needs its checkpoint and weights hash")
        cmd += ["--checkpoint", info.checkpoint, "--expect-sha256", info.weights_sha256]
    elif info.kind != "raw":
        raise ValueError(f"unknown v2 tag kind {info.kind!r}")
    return cmd


def check_ready(info: V2TagInfo, head: dict) -> None:
    """The worker's first frame must describe the tag it was started for."""
    if head.get("base_sha256") != ROMAV2_BASE_SHA256:
        raise RuntimeError(f"{info.tag}: worker base weights {head.get('base_sha256')}")
    if head.get("weights_sha256") != info.weights_sha256:
        raise RuntimeError(
            f"{info.tag}: worker weights {head.get('weights_sha256')} != tag {info.weights_sha256}"
        )
    s = head.get("setting", {})
    if (s.get("H_lr"), s.get("W_lr"), s.get("H_hr")) != (info.res, info.res, None):
        raise RuntimeError(f"{info.tag}: worker operating point {s} is not lr {info.res}, no hr")


class V2MapProducer:
    """``match`` mirrors the single romatch call of the v1 wrappers: ``(warp (1,560,1120,4),
    cert (1,560,1120))`` CPU float32 tensors, in the v1 layout (maps_from_match reads both)."""

    def __init__(
        self,
        info: V2TagInfo,
        device: str = "cuda",
        python: Path | None = None,
        worker: Path | None = None,
    ) -> None:
        if info.res != V2_RES:
            raise ValueError(f"{info.tag}: the scorer runs v2 at {V2_RES}, not {info.res}")
        self._bridge = _scripts_module("geowarp_sens_v2")
        cmd = worker_command(info, python, worker)
        if not Path(cmd[0]).is_file():
            raise FileNotFoundError(f"romav2 venv python not found: {cmd[0]}")
        env = dict(os.environ)
        env["TORCHDYNAMO_DISABLE"] = "1"
        if not str(device).startswith("cuda"):
            env["CUDA_VISIBLE_DEVICES"] = "-1"  # an empty value would be dropped on Windows
        self.info = info
        self._log = tempfile.TemporaryFile()  # noqa: SIM115 (lives as long as the worker)
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, env=env
        )
        head, _ = self._bridge._recv(self.proc.stdout)
        if not head or not head.get("ready"):
            raise RuntimeError(f"romav2 worker failed to start:\n{self._stderr()}")
        try:
            check_ready(info, head)
        except Exception:
            self.close()
            raise
        self.device = head["device"]
        self.ready = head

    def _stderr(self) -> str:
        self._log.seek(0)
        return self._log.read().decode(errors="replace")[-4000:]

    def match(self, im_a, im_b, device: str | None = None):
        import torch

        a = np.ascontiguousarray(np.asarray(im_a.convert("RGB")))
        b = np.ascontiguousarray(np.asarray(im_b.convert("RGB")))
        self._bridge._send(
            self.proc.stdin,
            {"ha": a.shape[0], "wa": a.shape[1], "hb": b.shape[0], "wb": b.shape[1]},
            a.tobytes() + b.tobytes(),
        )
        head, body = self._bridge._recv(self.proc.stdout)
        if head is None:
            raise RuntimeError(f"romav2 worker died:\n{self._stderr()}")
        if not head.get("ok"):
            raise RuntimeError(f"romav2 worker error: {head.get('error')}\n{self._stderr()}")
        native = tuple(head["info"]["native"])
        if native != (self.info.res, self.info.res):
            raise RuntimeError(f"{self.info.tag}: native grid {native}, expected {self.info.res}")
        nw = GRID * 2 * GRID * 4
        warp = np.frombuffer(body[: nw * 4], "<f4").reshape(1, GRID, 2 * GRID, 4)
        cert = np.frombuffer(body[nw * 4 :], "<f4").reshape(1, GRID, 2 * GRID)
        return torch.from_numpy(warp.copy()), torch.from_numpy(cert.copy())

    def close(self) -> None:
        try:
            self._bridge._send(self.proc.stdin, {"quit": True})
            self.proc.stdin.close()
            self.proc.wait(timeout=20)
        except Exception:
            self.proc.kill()

    def __enter__(self) -> V2MapProducer:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:  # best effort
        try:
            if self.proc.poll() is None:
                self.close()
        except Exception:
            pass
