"""Local InstructPix2Pix image-edit providers (open-weight, run on the local GPU).

``instructpix2pix_sd15`` loads ``timbrooks/instruct-pix2pix`` (MIT)
through the diffusers Stable Diffusion 1.5 pipeline. The U-Net receives
the input image by latent concatenation. Two parameters control guidance.
``guidance_scale`` determines how strongly the text conditions generation.
A higher ``image_guidance_scale`` favours fidelity to the input image.
The manifest records both settings.

The model runs at native bf16 on CUDA and uses about 2 GB for weights.
The default ``offload`` setting is ``none``.

Shared mechanics live in ``_local_common`` (device/dtype, offload, seeding,
OOM->transient classification, unload). Weights cache to ``$HF_HOME``.
As with all resident-pipeline local providers, run ONE per run config with
``workers: 1`` and sequence around any CUDA eval sharing the GPU.
"""

from __future__ import annotations

import inspect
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
    resolve_dtype,
    validate_offload,
)
from gconbench.utils.device import resolve_device

# License label for the composite manifest license; see DATA_LICENSES.md.
MODEL_OUTPUT_LICENSE_IP2P_SD15 = "model-output-instructpix2pix-sd15"  # MIT

_SD15_MODEL_ID = "timbrooks/instruct-pix2pix"


class InstructPix2PixEditProvider:
    """A diffusers InstructPix2Pix pipeline behind the EditProvider contract.

    Parameterised by pipeline class + repo + license so the checkpoint is not
    hard-coded (reuses the ``_local_common`` helpers, not a shared base class:
    the call contract differs from the DiT editors).
    """

    def __init__(
        self,
        *,
        provider_id: str,
        model_id: str,
        pipeline_class: str,
        license_label: str,
        disable_safety_checker: bool,
        cfg: ProviderCfg,
        retry: RetryCfg,
    ) -> None:
        self.provider_id = provider_id
        self.model_id = model_id
        self.model_output_license_label = license_label
        self._pipeline_class = pipeline_class
        self._disable_safety_checker = disable_safety_checker
        # Pin the resolved diffusers version + repo into provenance so a later
        # diffusers bump is visible (unpinned diffusers is the code-equivalent of
        # silent schema drift).
        self.provider_version = f"diffusers=={diffusers_version()}/{model_id}"
        self._cfg = cfg
        self._retry = retry
        self._pipe = None
        self._device: str | None = None
        # Kwarg names this pipeline's __call__ accepts, cached at load so edit()
        # can drop anything a future diffusers build renames/removes.
        self._call_params: set[str] | None = None
        self._lock = threading.Lock()

    def _get_pipe(self):
        if self._pipe is not None:
            return self._pipe
        with self._lock:
            if self._pipe is not None:
                return self._pipe
            torch = import_torch()
            pipeline_cls = import_diffusers_attr(self._pipeline_class)
            # Validate config before any heavy work so a typo fails fast.
            offload = validate_offload(self._cfg.default_params.get("offload", "none"))
            device = resolve_device(self._cfg.default_params.get("device"))
            if device == "cpu":
                raise EditError(
                    f"{self.provider_id} needs a GPU but resolve_device() returned 'cpu'; "
                    "skipping this provider. Run on a CUDA (or MPS) machine, or set "
                    "GCONBENCH_DEVICE.",
                    transient=False,
                )
            dtype = resolve_dtype(torch, device)
            load_kwargs: dict = {"torch_dtype": dtype}
            if self._disable_safety_checker:
                # The SD 1.5 pipeline ships an NSFW safety checker that blanks the
                # image on a false positive; for a benchmark we keep raw outputs
                # (and avoid a spurious all-black "edit" failing the change check).
                load_kwargs["safety_checker"] = None
                load_kwargs["requires_safety_checker"] = False
            try:
                pipe = pipeline_cls.from_pretrained(self.model_id, **load_kwargs)
            except Exception as e:  # re-classified into EditError
                raise classify_load_error(self.model_id, e) from e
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

        steps = int(params.get("num_inference_steps", 50))
        # Text-instruction CFG (default 7.5, the InstructPix2Pix canonical).
        guidance = float(params.get("guidance_scale", 7.5))
        # Image CFG: the edit-strength knob. >1 keeps the output close to the
        # input; the InstructPix2Pix default is 1.5.
        image_guidance = float(params.get("image_guidance_scale", 1.5))
        generator, seed_used = make_generator(torch, params.get("seed"))

        rgb = image if image.mode == "RGB" else image.convert("RGB")
        call_kwargs: dict = {
            "image": rgb,
            "prompt": prompt,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "image_guidance_scale": image_guidance,
            "generator": generator,
        }
        # Drop any kwarg this diffusers build's pipeline does not accept, so a
        # future signature change degrades gracefully (image/prompt always present).
        # SD 1.5 InstructPix2Pix has no height/width in its signature and sizes the
        # output from the input itself.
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
                "device": str(self._device),
                "num_inference_steps": str(steps),
                "guidance_scale": f"{guidance:g}",
                "image_guidance_scale": f"{image_guidance:g}",
                "seed": seed_used,
                "output_size": f"{out.size[0]}x{out.size[1]}",
            },
            request_id=request_id,
        )

    def _free(self) -> None:
        """Drop the pipeline and reclaim VRAM. Safe to call with nothing loaded."""
        self._pipe = None
        empty_cuda_cache()


@register("instructpix2pix_sd15")
def _build_instructpix2pix_sd15(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    # Brooks et al. CVPR 2023, the original SD 1.5 checkpoint (MIT weights).
    return InstructPix2PixEditProvider(
        provider_id="instructpix2pix_sd15",
        model_id=str(cfg.default_params.get("model_id") or _SD15_MODEL_ID),
        pipeline_class="StableDiffusionInstructPix2PixPipeline",
        license_label=MODEL_OUTPUT_LICENSE_IP2P_SD15,
        disable_safety_checker=True,
        cfg=cfg,
        retry=retry,
    )
