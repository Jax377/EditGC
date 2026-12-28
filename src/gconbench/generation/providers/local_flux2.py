"""Local FLUX.2 image-edit providers (open-weight, run on the local GPU).

The two registered providers use diffusers pipelines.

* ``flux2_klein_4b`` uses ``black-forest-labs/FLUX.2-klein-4B`` (Apache-2.0).
  The distilled model fits in about 13 GB at bf16. It ignores ``guidance_scale``.
* ``flux2_dev_nf4`` uses ``diffusers/FLUX.2-dev-bnb-4bit`` under the FLUX.2-dev
  non-commercial license. Quantization with bitsandbytes reduces the memory
  requirement of the 32B model to about 16 to 20 GB. The manifest records
  the model ID and precision. Quantization can affect the generated image.

The model loads on the first edit. A GPU is required. Set ``params.offload``
for CPU offloading and ``params.seed`` for a fixed seed. Unloading removes
the offload hooks and releases pinned memory. Weights are cached under
``$HF_HOME``.

Note: each provider holds one resident pipeline, so do NOT list two local GPU
providers in one run config (both would stay resident and OOM the card). Run one
local provider per run, sequenced around any CUDA eval sharing the GPU.
"""

from __future__ import annotations

import gc
import inspect
import sys
import threading

from PIL import Image

from gconbench.generation.config import ProviderCfg, RetryCfg
from gconbench.generation.providers import register
from gconbench.generation.providers._base import EditError, EditProvider, EditResult
from gconbench.generation.providers._local_common import apply_presize
from gconbench.utils.device import resolve_device

# License labels for the composite manifest license; see DATA_LICENSES.md.
MODEL_OUTPUT_LICENSE_KLEIN = "model-output-flux2-klein"  # klein 4B weights are Apache-2.0
MODEL_OUTPUT_LICENSE_DEV = "model-output-flux2-dev"  # FLUX.2 [dev] is non-commercial

_KLEIN_4B_MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
_DEV_NF4_MODEL_ID = "diffusers/FLUX.2-dev-bnb-4bit"

# Package-free VRAM strategies (accelerate only): "model" offloads whole
# components to CPU and streams the active one to GPU (bounded peak, safe
# default for the shared GPU); "sequential" offloads at submodule granularity
# (lowest VRAM, slowest); "none" keeps the whole pipeline resident (fastest).
_VALID_OFFLOAD = frozenset({"model", "sequential", "none"})

# A 4-bit dev pipeline with CPU offload holds ~30 GB of weights in SYSTEM RAM
# (not just VRAM). Loading it with less free RAM (e.g. while a GPU eval is also
# running) gets the process OS-OOM-killed: a hard exit with no Python traceback.
# Refuse to load below this and surface a clear, retryable error instead.
_BNB_MIN_FREE_RAM_GB = 32


def _validate_offload(name: object) -> str:
    n = str(name).lower()
    if n not in _VALID_OFFLOAD:
        raise EditError(
            f"invalid offload {name!r}; expected one of {sorted(_VALID_OFFLOAD)}",
            transient=False,
        )
    return n


def _available_ram_gb() -> float | None:
    """Best-effort available system RAM in GB, or ``None`` if it cannot be read.

    Used only to fail fast before a CPU-offloaded 4-bit load that would otherwise
    OOM-kill the process. Windows via ``GlobalMemoryStatusEx``, Linux via
    ``/proc/meminfo``; unknown elsewhere (then the preflight is skipped).
    """
    try:
        if sys.platform == "win32":
            import ctypes

            class _MS(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_uint32),
                    ("dwMemoryLoad", ctypes.c_uint32),
                    ("ullTotalPhys", ctypes.c_uint64),
                    ("ullAvailPhys", ctypes.c_uint64),
                    ("ullTotalPageFile", ctypes.c_uint64),
                    ("ullAvailPageFile", ctypes.c_uint64),
                    ("ullTotalVirtual", ctypes.c_uint64),
                    ("ullAvailVirtual", ctypes.c_uint64),
                    ("ullAvailExtendedVirtual", ctypes.c_uint64),
                ]

            m = _MS()
            m.dwLength = ctypes.sizeof(_MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return m.ullAvailPhys / 1e9
        elif sys.platform.startswith("linux"):
            with open("/proc/meminfo", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) / 1e6  # kB -> GB
    except Exception:  # best-effort; never let the preflight itself fail a load
        return None
    return None


def _import_torch():
    try:
        import torch
    except ImportError as e:
        raise EditError(
            "torch not available for the local FLUX.2 provider; install the 'gen' "
            "extra. See docs/generation.md.",
            transient=False,
        ) from e
    return torch


def _import_pipeline(class_name: str):
    try:
        import diffusers
    except ImportError as e:
        raise EditError(
            "diffusers not available for the local FLUX.2 provider; install the 'gen' "
            "extra (diffusers, transformers, accelerate, safetensors). See "
            "docs/generation.md.",
            transient=False,
        ) from e
    cls = getattr(diffusers, class_name, None)
    if cls is None:
        raise EditError(
            f"diffusers {getattr(diffusers, '__version__', '?')} has no {class_name}; "
            "a newer diffusers is required for this model.",
            transient=False,
        )
    return cls


def _diffusers_version() -> str:
    try:
        import diffusers

        return getattr(diffusers, "__version__", "unknown")
    except ImportError:
        return "missing"


class LocalFlux2EditProvider:
    """A diffusers FLUX.2 pipeline behind the EditProvider contract.

    Parameterised by pipeline class + repo so klein (native bf16) and dev
    (pre-quantized NF4) share one implementation.
    """

    def __init__(
        self,
        *,
        provider_id: str,
        model_id: str,
        pipeline_class: str,
        license_label: str,
        requires_bitsandbytes: bool,
        cfg: ProviderCfg,
        retry: RetryCfg,
    ) -> None:
        self.provider_id = provider_id
        self.model_id = model_id
        self.model_output_license_label = license_label
        self._pipeline_class = pipeline_class
        self._requires_bnb = requires_bitsandbytes
        # Pin the resolved diffusers version + repo into provenance so a later
        # diffusers bump is visible (the research flagged unpinned diffusers as
        # the literature-equivalent of silent schema drift).
        self.provider_version = f"diffusers=={_diffusers_version()}/{model_id}"
        self._cfg = cfg
        self._retry = retry
        self._pipe = None
        self._device: str | None = None
        # Kwarg names this pipeline's __call__ accepts, cached at load so edit()
        # can drop anything a future diffusers build renames/removes.
        self._call_params: set[str] | None = None
        # The runner shares one provider instance across worker threads; the lock
        # keeps concurrent first calls from building duplicate pipelines. (Local
        # runs use workers=1, but the contract allows more.)
        self._lock = threading.Lock()

    def _get_pipe(self):
        if self._pipe is not None:
            return self._pipe
        with self._lock:
            if self._pipe is not None:
                return self._pipe
            torch = _import_torch()
            pipeline_cls = _import_pipeline(self._pipeline_class)
            if self._requires_bnb:
                self._require_bitsandbytes()
            # Validate config before any heavy work so a typo fails fast.
            offload = _validate_offload(self._cfg.default_params.get("offload", "model"))
            device = resolve_device(self._cfg.default_params.get("device"))
            if device == "cpu":
                raise EditError(
                    f"{self.provider_id} needs a GPU but resolve_device() returned "
                    "'cpu'; skipping this provider. Run on a CUDA (or MPS) machine, or "
                    "set GCONBENCH_DEVICE.",
                    transient=False,
                )
            self._preflight_ram(offload)
            # FLUX.2 compute dtype is bf16 (native on the 3090); fall back to fp16
            # where bf16 is unavailable (e.g. MPS). For the NF4 repo this is the
            # dequantization/compute dtype; storage stays 4-bit.
            dtype = (
                torch.bfloat16
                if device == "cuda" and torch.cuda.is_bf16_supported()
                else torch.float16
            )
            try:
                pipe = pipeline_cls.from_pretrained(self.model_id, torch_dtype=dtype)
            except Exception as e:  # re-classified into EditError
                raise self._classify_load_error(e) from e
            if offload == "model":
                pipe.enable_model_cpu_offload(device=device)
            elif offload == "sequential":
                pipe.enable_sequential_cpu_offload(device=device)
            else:  # "none": keep the whole pipeline resident on the GPU
                pipe.to(device)
            self._call_params = set(inspect.signature(type(pipe).__call__).parameters)
            self._pipe = pipe
            self._device = device
        return self._pipe

    def _preflight_ram(self, offload: str) -> None:
        # CPU offload of a 4-bit dev pipeline holds ~30 GB in system RAM; refuse
        # to load below the floor so we fail with a clear, retryable message
        # instead of a silent OS OOM-kill (transient: a later run may have RAM).
        if not (self._requires_bnb and offload != "none"):
            return
        ram = _available_ram_gb()
        if ram is not None and ram < _BNB_MIN_FREE_RAM_GB:
            raise EditError(
                f"{self.provider_id} needs ~30 GB of system RAM for CPU offload but "
                f"only {ram:.0f} GB is available (is a GPU eval also running?). Free "
                f"RAM and retry, or set offload='none' if it fits VRAM. Refusing to "
                f"load to avoid an OS OOM-kill (a hard exit with no traceback).",
                transient=True,
            )

    def _require_bitsandbytes(self) -> None:
        try:
            import bitsandbytes  # noqa: F401
        except ImportError as e:
            raise EditError(
                f"{self.provider_id} loads a 4-bit (NF4) checkpoint and needs "
                "bitsandbytes; install it (e.g. `uv pip install bitsandbytes`). See "
                "docs/generation.md.",
                transient=False,
            ) from e

    def edit(
        self,
        image: Image.Image,
        prompt: str,
        params: dict,
        *,
        request_id: str,
    ) -> EditResult:
        torch = _import_torch()
        pipe = self._get_pipe()

        steps = int(params.get("num_inference_steps", 50))
        guidance = float(params.get("guidance_scale", 4.0))
        max_seq = int(params.get("max_sequence_length", 512))
        seed = params.get("seed")
        generator = None
        seed_used = ""
        if seed is not None and str(seed) != "":
            # A CPU generator is portable across cuda/mps and makes the edit
            # reproducible (the cloud providers cannot offer this).
            generator = torch.Generator(device="cpu").manual_seed(int(seed))
            seed_used = str(int(seed))

        rgb = image if image.mode == "RGB" else image.convert("RGB")
        # Optional pre-size so the pipeline's own resize + centre-crop of the
        # condition image are no-ops ("grid" or "WxH"; docs/editor_alignment.md).
        # Measured: without it a 1500x1000 input loses 0.48 % of its frame on
        # every side; with it Klein and dev re-emit the frame to < 0.1 px.
        rgb, presized_to = apply_presize(rgb, params.get("presize"))
        call_kwargs: dict = {
            "image": rgb,
            "prompt": prompt,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "max_sequence_length": max_seq,
            "generator": generator,
        }
        # Default output dims match the (pre-sized) input image; allow an explicit
        # override. Do NOT set these to a size other than the condition grid: a
        # forced 1152x768 output against a 1248x832 condition made Klein reframe
        # by 6-12 px per cell (docs/editor_alignment.md).
        height = params.get("height")
        width = params.get("width")
        if height is not None:
            call_kwargs["height"] = int(height)
        if width is not None:
            call_kwargs["width"] = int(width)
        # Drop any kwarg this diffusers build's pipeline does not accept, so a
        # future signature change degrades gracefully instead of erroring on
        # every edit (image/prompt are always present in the signature).
        if self._call_params is not None:
            call_kwargs = {k: v for k, v in call_kwargs.items() if k in self._call_params}

        try:
            result = pipe(**call_kwargs)
        except Exception as e:  # re-classified into EditError
            msg = str(e)
            is_oom = isinstance(e, getattr(torch, "OutOfMemoryError", ())) or (
                "out of memory" in msg.lower()
            )
            if is_oom:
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
                "seed": seed_used,
                "presized_to": presized_to,
                "output_size": f"{out.size[0]}x{out.size[1]}",
            },
            request_id=request_id,
        )

    def _classify_load_error(self, exc: Exception) -> EditError:
        msg = str(exc)
        low = msg.lower()
        if any(k in low for k in ("gated", "401", "403", "restricted")) or (
            "access" in low and "token" in low
        ):
            return EditError(
                f"could not load {self.model_id} (looks HF access-gated): set HF_TOKEN "
                f"and accept the license at https://huggingface.co/{self.model_id} . "
                f"Original: {msg[:200]}",
                transient=False,
            )
        if any(k in low for k in ("connection", "timeout", "temporarily", "503", "rate limit")):
            return EditError(
                f"transient error loading {self.model_id}: {msg[:200]}", transient=True
            )
        return EditError(f"could not load {self.model_id}: {msg[:300]}", transient=False)

    def _free(self) -> None:
        """Drop the pipeline and reclaim VRAM.

        diffusers has no built-in unload, and accelerate offload hooks + pinned
        CPU memory linger after a plain ``del`` (the research flagged this as a
        footgun that starves the next sequential job). Null the reference, force a
        GC, then empty the CUDA cache. Safe to call with nothing loaded.
        """
        self._pipe = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # best-effort cleanup
            pass


@register("flux2_klein_4b")
def _build_flux2_klein_4b(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    # model_id is overridable via default_params (e.g. a local snapshot),
    # defaulting to the Apache-2.0 4B repo.
    return LocalFlux2EditProvider(
        provider_id="flux2_klein_4b",
        model_id=str(cfg.default_params.get("model_id") or _KLEIN_4B_MODEL_ID),
        pipeline_class="Flux2KleinPipeline",
        license_label=MODEL_OUTPUT_LICENSE_KLEIN,
        requires_bitsandbytes=False,
        cfg=cfg,
        retry=retry,
    )


@register("flux2_dev_nf4")
def _build_flux2_dev_nf4(cfg: ProviderCfg, retry: RetryCfg) -> EditProvider:
    # 32B FLUX.2 [dev], 4-bit NF4 via the ungated pre-quantized re-host. Needs
    # bitsandbytes at load; non-commercial license (see DATA_LICENSES.md).
    return LocalFlux2EditProvider(
        provider_id="flux2_dev_nf4",
        model_id=str(cfg.default_params.get("model_id") or _DEV_NF4_MODEL_ID),
        pipeline_class="Flux2Pipeline",
        license_label=MODEL_OUTPUT_LICENSE_DEV,
        requires_bitsandbytes=True,
        cfg=cfg,
        retry=retry,
    )
