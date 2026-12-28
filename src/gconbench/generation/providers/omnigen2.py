"""Local OmniGen2 image-edit provider (open-weight, on-GPU) via an isolated venv.

OmniGen2 (BAAI, Apache-2.0) is a diffusion transformer conditioned by
Qwen2.5-VL. We run the model in bf16 (about 18 GB). The upstream code
requires torch 2.6.0 and transformers 4.51.3. To keep those versions
separate from the other editors, the provider launches ``_omnigen2_worker.py``
in a dedicated environment. Flash attention and Triton are optional.

Setup::

  1. Clone:   git clone https://github.com/VectorSpaceLab/OmniGen2 \
                  $GCONBENCH_EXTERNAL_ROOT/clones/OmniGen2
  2. Venv:    uv venv $GCONBENCH_EXTERNAL_ROOT/venvs/omnigen2 --python 3.11
  3. Deps:    uv pip install --python <that venv> torch==2.6.0 torchvision==0.21.0 \
                  --index-url https://download.pytorch.org/whl/cu124
              uv pip install --python <that venv> transformers==4.51.3 diffusers \
                  accelerate timm einops omegaconf opencv-python-headless scipy \
                  huggingface_hub safetensors pillow
  4. Weights: cached on first edit to $HF_HOME (repo ``OmniGen2/OmniGen2``, ~18 GB).

Paths resolve through :func:`gconbench.utils.paths.external_root`; the
clone dir and venv Python are overridable via ``default_params``. Outputs are
precision-clean bf16; the worker's torch/transformers versions ride into
provenance. Because each ``edit`` spawns a fresh worker that reloads the model,
this is throughput-light by design (run with ``workers: 1`` on a small corpus);
a persistent worker is a future optimization.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import register
from gconbench.generation.providers._base import EditError, EditProvider, EditResult
from gconbench.utils.device import resolve_device
from gconbench.utils.paths import external_root

# License label for the composite manifest license; see DATA_LICENSES.md.
MODEL_OUTPUT_LICENSE_OMNIGEN2 = "model-output-omnigen2"  # Apache-2.0 weights

_OMNIGEN2_MODEL_ID = "OmniGen2/OmniGen2"
_WORKER = Path(__file__).with_name("_omnigen2_worker.py")


def _default_venv_python(root: Path) -> Path:
    """Isolated-venv interpreter under external_root, per-OS layout."""
    if sys.platform == "win32":
        return root / "venvs" / "omnigen2" / "Scripts" / "python.exe"
    return root / "venvs" / "omnigen2" / "bin" / "python"


class OmniGen2EditProvider:
    """OmniGen2 behind the EditProvider contract, via an isolated-venv worker."""

    def __init__(self, *, cfg: ProviderCfg, retry: RetryCfg) -> None:
        self.provider_id = "omnigen2"
        dp = cfg.default_params
        self.model_id = str(dp.get("model_path") or _OMNIGEN2_MODEL_ID)
        self.model_output_license_label = MODEL_OUTPUT_LICENSE_OMNIGEN2
        # bf16 precision-clean; the worker reports the real torch/transformers it
        # ran (folded into response_metadata) for full provenance.
        self.provider_version = f"omnigen2-worker/{self.model_id}/bf16"
        self._cfg = cfg
        self._retry = retry
        root = external_root()
        self._clone_dir = (
            Path(dp["clone_dir"]) if dp.get("clone_dir") else root / "clones" / "OmniGen2"
        )
        self._venv_python = (
            Path(dp["venv_python"]) if dp.get("venv_python") else _default_venv_python(root)
        )

    def _check_env(self) -> None:
        """Fail with a clear, non-transient error if the isolated env is absent.

        This is the "skip cleanly until provisioned" path: a fresh checkout has no
        OmniGen2 clone or venv, and that is not a transient condition.
        """
        if resolve_device(self._cfg.default_params.get("device")) == "cpu":
            raise EditError(
                "omnigen2 needs a GPU but resolve_device() returned 'cpu'; skipping.",
                transient=False,
            )
        missing = []
        if not self._venv_python.exists():
            missing.append(f"isolated venv Python ({self._venv_python})")
        if not (self._clone_dir / "omnigen2").is_dir():
            missing.append(f"OmniGen2 clone ({self._clone_dir})")
        if not _WORKER.exists():
            missing.append(f"worker script ({_WORKER})")
        if missing:
            raise EditError(
                "omnigen2 is not provisioned: missing " + "; ".join(missing) + ". OmniGen2 "
                "pins torch==2.6.0 / transformers==4.51.3, incompatible with the shared venv, "
                "so it runs in an isolated venv. See the setup steps in "
                "src/gconbench/generation/providers/omnigen2.py (and docs/generation.md).",
                transient=False,
            )

    def edit(
        self,
        image: Image.Image,
        prompt: str,
        params: dict,
        *,
        request_id: str,
    ) -> EditResult:
        self._check_env()

        steps = int(params.get("num_inference_steps", 50))
        text_guidance = float(params.get("text_guidance_scale", 5.0))
        # image_guidance_scale is the edit-strength knob (~1.2-2.0); OmniGen2's
        # default is 2.0. Recorded in response_metadata so a sweep is reconstructable.
        image_guidance = float(params.get("image_guidance_scale", 2.0))
        neg = str(params.get("negative_prompt", ""))
        seed = int(params.get("seed", 0))
        max_side = int(params.get("max_side", 1024))
        max_seq = int(params.get("max_sequence_length", 1024))
        offload = str(params.get("offload", "model")).lower()
        dtype = str(params.get("dtype", "bf16")).lower()
        timeout_s = float(
            params.get("worker_timeout_s", self._cfg.default_params.get("worker_timeout_s", 1800))
        )

        rgb = image if image.mode == "RGB" else image.convert("RGB")
        with tempfile.TemporaryDirectory(prefix="omnigen2_") as td:
            in_path = Path(td) / "in.png"
            out_path = Path(td) / "out.png"
            rgb.save(in_path, format="PNG")
            cmd = [
                str(self._venv_python),
                str(_WORKER),
                "--clone_dir",
                str(self._clone_dir),
                "--model_path",
                str(self.model_id),
                "--input_image",
                str(in_path),
                "--output_image",
                str(out_path),
                "--prompt",
                prompt,
                "--negative_prompt",
                neg,
                "--steps",
                str(steps),
                "--text_guidance_scale",
                str(text_guidance),
                "--image_guidance_scale",
                str(image_guidance),
                "--seed",
                str(seed),
                "--max_side",
                str(max_side),
                "--max_sequence_length",
                str(max_seq),
                "--offload",
                offload,
                "--dtype",
                dtype,
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                    env=os.environ.copy(),  # propagate HF_HOME / CUDA / PATH
                )
            except subprocess.TimeoutExpired as e:
                raise EditError(
                    f"omnigen2 worker timed out after {timeout_s:.0f}s (model load + edit). "
                    f"Raise worker_timeout_s / per_call_timeout_s.",
                    transient=True,
                ) from e

            meta = self._parse_worker_stdout(proc.stdout)
            if proc.returncode != 0 or not (meta and meta.get("ok")):
                err = (meta or {}).get("error") or (proc.stderr or "")[-400:]
                is_oom = (
                    bool((meta or {}).get("oom")) or "out of memory" in (proc.stderr or "").lower()
                )
                raise EditError(
                    f"omnigen2 worker failed (rc={proc.returncode}): {str(err)[:300]}",
                    transient=is_oom,
                )
            if not out_path.exists():
                raise EditError(
                    "omnigen2 worker reported ok but wrote no output image", transient=False
                )
            out = Image.open(out_path).convert("RGB")
            out.load()  # read before the temp dir is removed

        return EditResult(
            image=out,
            response_metadata={
                "model_id": self.model_id,
                "device": "cuda",
                "precision": dtype,
                "num_inference_steps": str(steps),
                "text_guidance_scale": f"{text_guidance:g}",
                "image_guidance_scale": f"{image_guidance:g}",
                "seed": str(seed),
                "output_size": str(meta.get("output_size", f"{out.size[0]}x{out.size[1]}")),
                "worker_torch": str(meta.get("torch", "")),
                "worker_transformers": str(meta.get("transformers", "")),
            },
            request_id=request_id,
        )

    @staticmethod
    def _parse_worker_stdout(stdout: str) -> dict | None:
        """Return the last JSON object the worker printed, or None."""
        for line in reversed((stdout or "").strip().splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
        return None

    def _free(self) -> None:
        """No resident state: each edit is a fresh worker subprocess. No-op."""
        return


@register("omnigen2")
def _build_omnigen2(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    return OmniGen2EditProvider(cfg=cfg, retry=retry)
