"""Local Qwen-Image-Edit-2509 provider with a 4-bit transformer.

``qwen_image_edit_2509`` loads the Q4_K_M transformer from
``QuantStack/Qwen-Image-Edit-2509-GGUF`` and the bf16 Qwen2.5-VL text
encoder and VAE from ``Qwen/Qwen-Image-Edit-2509`` (Apache-2.0).

The 20B transformer exceeds 24 GB in bf16. NF4 produced visible noise
with diffusers 0.37.1 and bitsandbytes 0.49 even when the VAE decoded
in fp32. The GGUF transformer uses about 12 GB. CPU offloading requires
about 28 GB of host memory including the text encoder. The provider
checks available memory and records model ID and precision.

The Plus pipeline takes a one-element image list for a single edit.
Set ``true_cfg_scale`` to control text guidance. Use one local provider
per run with ``workers: 1``.
"""

from __future__ import annotations

import inspect
import re
import threading

from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import register
from gconbench.generation.providers._base import EditError, EditProvider, EditResult
from gconbench.generation.providers._local_common import (
    apply_offload,
    classify_load_error,
    diffusers_version,
    empty_cuda_cache,
    import_diffusers_attr,
    import_torch,
    is_oom,
    make_generator,
    preflight_ram,
    resolve_dtype,
    validate_offload,
)
from gconbench.utils.device import resolve_device

# License label for the composite manifest license; see DATA_LICENSES.md.
MODEL_OUTPUT_LICENSE_QWEN = "model-output-qwen-image-edit"  # Apache-2.0 weights

_QWEN_BASE_MODEL_ID = "Qwen/Qwen-Image-Edit-2509"  # text encoder + vae + config
_QWEN_GGUF_REPO = "QuantStack/Qwen-Image-Edit-2509-GGUF"  # transformer requant
_QWEN_GGUF_FILE = "Qwen-Image-Edit-2509-Q4_K_M.gguf"

# The GGUF transformer (~12 GB) + the bf16 Qwen2.5-VL text encoder (~16 GB) are
# held in SYSTEM RAM under model CPU-offload. Refuse to load below this floor so
# we fail with a clear, retryable error instead of an OS OOM-kill. Matches the
# flux2_dev_nf4 guard.
_QWEN_MIN_FREE_RAM_GB = 32


def _precision_from_gguf(filename: str) -> str:
    """``Qwen-Image-Edit-2509-Q4_K_M.gguf`` -> ``gguf-q4_k_m`` for provenance."""
    m = re.search(r"(Q[0-9][_A-Za-z0-9]*?)\.gguf$", filename)
    return f"gguf-{m.group(1).lower()}" if m else "gguf"


class QwenImageEditProvider:
    """Qwen-Image-Edit-2509 (GGUF transformer) behind the EditProvider contract.

    Loads the 20B transformer from a GGUF Q4_K_M requant of the Apache-2.0
    weights, assembles the QwenImageEditPlus pipeline (bf16 text encoder + VAE)
    around it, and runs with accelerate model CPU-offload.
    """

    def __init__(
        self,
        *,
        provider_id: str,
        base_model_id: str,
        gguf_repo: str,
        gguf_file: str,
        license_label: str,
        cfg: ProviderCfg,
        retry: RetryCfg,
    ) -> None:
        self.provider_id = provider_id
        self.model_id = base_model_id
        self._gguf_repo = gguf_repo
        self._gguf_file = gguf_file
        self.model_output_license_label = license_label
        self._precision = _precision_from_gguf(gguf_file)
        # Pin diffusers version + base repo + the GGUF precision into provenance:
        # the quantization is not in the base model id, so it must be recorded
        # explicitly or the quant artefacts get read as model behaviour.
        self.provider_version = (
            f"diffusers=={diffusers_version()}/{base_model_id}/{self._precision}"
        )
        self._cfg = cfg
        self._retry = retry
        self._pipe = None
        self._device: str | None = None
        self._call_params: set[str] | None = None
        self._lock = threading.Lock()

    def _require_gguf(self) -> None:
        try:
            import gguf  # noqa: F401
        except ImportError as e:
            raise EditError(
                f"{self.provider_id} loads a GGUF transformer and needs the gguf package; "
                "install it (e.g. `uv pip install gguf`). See docs/generation.md.",
                transient=False,
            ) from e

    def _get_pipe(self):
        if self._pipe is not None:
            return self._pipe
        with self._lock:
            if self._pipe is not None:
                return self._pipe
            from huggingface_hub import hf_hub_download

            torch = import_torch()
            transformer_cls = import_diffusers_attr("QwenImageTransformer2DModel")
            pipeline_cls = import_diffusers_attr("QwenImageEditPlusPipeline")
            gguf_config_cls = import_diffusers_attr("GGUFQuantizationConfig")
            self._require_gguf()
            # Validate config before any heavy work so a typo fails fast.
            offload = validate_offload(self._cfg.default_params.get("offload", "model"))
            device = resolve_device(self._cfg.default_params.get("device"))
            if device != "cuda":
                raise EditError(
                    f"{self.provider_id} needs a CUDA GPU but resolve_device() returned "
                    f"{device!r}; skipping this provider.",
                    transient=False,
                )
            # ~28 GB lands in system RAM under model offload; refuse below the floor.
            preflight_ram(self.provider_id, _QWEN_MIN_FREE_RAM_GB, footprint_gb=28)
            dtype = resolve_dtype(torch, device)  # bf16 on the 3090; fp16 fallback
            try:
                gguf_path = hf_hub_download(self._gguf_repo, self._gguf_file)
                transformer = transformer_cls.from_single_file(
                    gguf_path,
                    quantization_config=gguf_config_cls(compute_dtype=dtype),
                    config=self.model_id,
                    subfolder="transformer",
                    torch_dtype=dtype,
                )
                pipe = pipeline_cls.from_pretrained(
                    self.model_id, transformer=transformer, torch_dtype=dtype
                )
            except Exception as e:  # re-classified into EditError
                if is_oom(e, torch):
                    self._free()
                    raise EditError(
                        f"CUDA OOM loading {self.provider_id}: {str(e)[:200]}", transient=True
                    ) from e
                raise classify_load_error(self._gguf_repo, e) from e
            apply_offload(pipe, offload, device)
            self._call_params = set(inspect.signature(type(pipe).__call__).parameters)
            self._pipe = pipe
            self._device = device
        return self._pipe

    def edit(
        self,
        image: Image.Image,
        prompt: str,
        params: dict,
        *,
        request_id: str,
    ) -> EditResult:
        torch = import_torch()
        pipe = self._get_pipe()

        steps = int(params.get("num_inference_steps", 40))
        # true_cfg_scale is Qwen-Image-Edit's real classifier-free guidance knob
        # (the pipeline's `guidance_scale` is a separate embedded-guidance value).
        true_cfg = float(params.get("true_cfg_scale", 4.0))
        # Qwen's recipe uses a single-space negative prompt by default.
        neg = str(params.get("negative_prompt", " "))
        max_seq = int(params.get("max_sequence_length", 512))
        generator, seed_used = make_generator(torch, params.get("seed"))

        rgb = image if image.mode == "RGB" else image.convert("RGB")
        call_kwargs: dict = {
            # image is a LIST: the 2509 "Plus" pipeline is multi-image capable;
            # a single-image edit is a one-element list.
            "image": [rgb],
            "prompt": prompt,
            "negative_prompt": neg,
            "true_cfg_scale": true_cfg,
            "num_inference_steps": steps,
            "max_sequence_length": max_seq,
            "generator": generator,
        }
        height = params.get("height")
        width = params.get("width")
        if height is not None:
            call_kwargs["height"] = int(height)
        if width is not None:
            call_kwargs["width"] = int(width)
        # Drop any kwarg this diffusers build's pipeline does not accept, so a
        # future signature change degrades gracefully (image/prompt always present).
        if self._call_params is not None:
            call_kwargs = {k: v for k, v in call_kwargs.items() if k in self._call_params}

        try:
            result = pipe(**call_kwargs)
        except Exception as e:  # re-classified into EditError
            msg = str(e)
            if is_oom(e, torch):
                # Free so a smaller-config rerun (or a co-tenant job) can proceed;
                # transient so the runner may requeue once.
                self._free()
                raise EditError(
                    f"CUDA OOM during {self.provider_id} edit: {msg[:200]}", transient=True
                ) from e
            raise EditError(f"{self.provider_id} edit failed: {msg[:300]}", transient=False) from e

        out = result.images[0]
        out = out if out.mode == "RGB" else out.convert("RGB")
        return EditResult(
            image=out,
            response_metadata={
                "model_id": self.model_id,
                "transformer_gguf": f"{self._gguf_repo}/{self._gguf_file}",
                "precision": self._precision,  # quant-conditioned: see provider docstring
                "device": str(self._device),
                "num_inference_steps": str(steps),
                "true_cfg_scale": f"{true_cfg:g}",
                "seed": seed_used,
                "output_size": f"{out.size[0]}x{out.size[1]}",
            },
            request_id=request_id,
        )

    def _free(self) -> None:
        """Drop the pipeline and reclaim VRAM. Safe to call with nothing loaded."""
        self._pipe = None
        empty_cuda_cache()


@register("qwen_image_edit_2509")
def _build_qwen_image_edit_2509(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    # Alibaba Qwen-Image-Edit-2509, 20B MMDiT + Qwen2.5-VL. Transformer loaded
    # from a GGUF Q4_K_M requant (bnb-NF4 corrupts this model's denoising in the
    # pinned stack); base repo + GGUF file overridable via default_params.
    dp = cfg.default_params
    return QwenImageEditProvider(
        provider_id="qwen_image_edit_2509",
        base_model_id=str(dp.get("model_id") or _QWEN_BASE_MODEL_ID),
        gguf_repo=str(dp.get("gguf_repo") or _QWEN_GGUF_REPO),
        gguf_file=str(dp.get("gguf_file") or _QWEN_GGUF_FILE),
        license_label=MODEL_OUTPUT_LICENSE_QWEN,
        cfg=cfg,
        retry=retry,
    )
