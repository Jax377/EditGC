"""Shared mechanics for the LOCAL (on-GPU, open-weight) diffusers edit providers.

``local_flux2`` introduced these patterns inline; the InstructPix2Pix and
Qwen-Image-Edit providers reuse them WITHOUT subclassing (each model has a
different ``__call__`` contract, so the class is not shared, only the helpers):

- ``import_torch`` / ``import_diffusers_attr`` -- lazy, with a clean
  non-transient :class:`EditError` if the ``gen`` extra is missing.
- ``resolve_dtype`` -- bf16 on a bf16-capable CUDA card (native on the 3090,
  and bf16 has fp32 range so an fp16-fragile VAE does not overflow to black),
  else fp16.
- ``validate_offload`` / ``apply_offload`` -- package-free VRAM levers via
  accelerate (``model`` bounds peak VRAM, the safe default on the shared GPU;
  ``sequential`` is lowest/slowest; ``none`` keeps the pipeline resident).
- ``make_generator`` -- reproducible CPU seeding (portable across cuda/mps).
- ``available_ram_gb`` / ``preflight_ram`` -- refuse a big CPU-offloaded
  quantized load below a RAM floor, so we fail with a clear transient error
  instead of a silent OS OOM-kill (a hard exit with no Python traceback).
- ``is_oom`` / ``classify_load_error`` / ``empty_cuda_cache`` -- map raw
  exceptions onto the transient/non-transient :class:`EditError` split and the
  unload idiom (diffusers has no built-in unload; offload hooks + pinned CPU
  memory linger after a bare ``del``).

Devices resolve through :func:`gconbench.utils.device.resolve_device`.
Weights are cached under ``$HF_HOME``.
"""

from __future__ import annotations

import gc
import sys

from gconbench.generation.providers._base import EditError

# Package-free VRAM strategies (accelerate only): "model" offloads whole
# components to CPU and streams the active one to GPU (bounded peak, safe
# default for the shared GPU); "sequential" offloads at submodule granularity
# (lowest VRAM, slowest); "none" keeps the whole pipeline resident (fastest).
VALID_OFFLOAD = frozenset({"model", "sequential", "none"})


def validate_offload(name: object) -> str:
    n = str(name).lower()
    if n not in VALID_OFFLOAD:
        raise EditError(
            f"invalid offload {name!r}; expected one of {sorted(VALID_OFFLOAD)}",
            transient=False,
        )
    return n


def available_ram_gb() -> float | None:
    """Best-effort available system RAM in GB, or ``None`` if it cannot be read.

    Used only to fail fast before a CPU-offloaded quantized load that would
    otherwise OOM-kill the process. Windows via ``GlobalMemoryStatusEx``, Linux
    via ``/proc/meminfo``; unknown elsewhere (then the preflight is skipped).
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


def preflight_ram(provider_id: str, min_free_gb: float, *, footprint_gb: int = 30) -> None:
    """Refuse a CPU-offloaded quantized load when too little system RAM is free.

    A 4-bit pipeline with ``enable_model_cpu_offload`` holds tens of GB of
    weights in SYSTEM RAM (not just VRAM). Loading it with less free RAM (e.g.
    while a GPU eval also runs) gets the process OS-OOM-killed: a hard exit with
    no traceback. Raise a clear, retryable error instead. ``transient=True``:
    RAM may free later.
    """
    ram = available_ram_gb()
    if ram is not None and ram < min_free_gb:
        raise EditError(
            f"{provider_id} needs ~{footprint_gb} GB of system RAM for CPU offload but "
            f"only {ram:.0f} GB is available (is a GPU eval also running?). Free RAM and "
            f"retry, or set offload='none' if it fits VRAM. Refusing to load to avoid an "
            f"OS OOM-kill (a hard exit with no traceback).",
            transient=True,
        )


def fit_to_grid(image, *, max_area: int = 1024 * 1024, multiple: int = 16):
    """Stretch ``image`` to the size a diffusers FLUX.2 pipeline would otherwise reach
    by resizing and centre-cropping its condition image.

    The Flux2 pipelines (diffusers 0.37.1, ``pipeline_flux2_klein.py`` lines 766-777)
    resize any input over ``max_area`` to that area, floor both sides to
    ``multiple`` (vae_scale_factor * 2 = 16) and then centre-CROP to those dims.
    For a 1500x1000 input that cuts 0.48 % of the frame on every side, which a
    geometry metric then charges to the editor (docs/editor_alignment.md). Doing
    the same size arithmetic here but with a stretch instead of a crop makes the
    pipeline's own resize and crop no-ops, keeps every input pixel, and the
    metrics' output-into-input resampling undoes the stretch exactly. Returns the
    image unchanged when it already fits (area <= max_area, sides multiples).
    """
    import math

    w, h = image.size
    if w * h > max_area:
        s = math.sqrt(max_area / (w * h))
        w, h = int(w * s), int(h * s)
    w, h = max(multiple, (w // multiple) * multiple), max(multiple, (h // multiple) * multiple)
    if (w, h) == image.size:
        return image
    from PIL import Image

    return image.resize((w, h), Image.Resampling.LANCZOS)


def apply_presize(image, presize, *, max_area: int = 1024 * 1024, multiple: int = 16):
    """Resolve a provider ``presize`` param and apply it.

    ``None`` / ``""`` -> unchanged; ``"grid"`` -> :func:`fit_to_grid`;
    ``"WxH"`` -> stretch to exactly that size. Returns ``(image, "WxH" or "")``
    so the provider can record what the model actually saw in its metadata.
    """
    if presize is None or str(presize).strip() == "":
        return image, ""
    spec = str(presize).strip().lower()
    if spec == "grid":
        out = fit_to_grid(image, max_area=max_area, multiple=multiple)
    else:
        try:
            w_s, h_s = spec.split("x")
            w, h = int(w_s), int(h_s)
            if w <= 0 or h <= 0:
                raise ValueError
        except ValueError:
            raise EditError(
                f"invalid presize {presize!r}; expected 'grid' or 'WxH' (e.g. '1248x832')",
                transient=False,
            ) from None
        from PIL import Image

        out = image if image.size == (w, h) else image.resize((w, h), Image.Resampling.LANCZOS)
    return out, ("" if out.size == image.size else f"{out.size[0]}x{out.size[1]}")


def import_torch():
    try:
        import torch
    except ImportError as e:
        raise EditError(
            "torch not available for a local edit provider; install the 'gen' extra. "
            "See docs/generation.md.",
            transient=False,
        ) from e
    return torch


def import_diffusers_attr(name: str):
    """Fetch a class/factory from diffusers, with a clean EditError if missing.

    Used for pipeline classes (``Flux2KleinPipeline`` etc.), model classes
    (``QwenImageTransformer2DModel``), and ``BitsAndBytesConfig``.
    """
    try:
        import diffusers
    except ImportError as e:
        raise EditError(
            "diffusers not available for a local edit provider; install the 'gen' extra "
            "(diffusers, transformers, accelerate, safetensors). See docs/generation.md.",
            transient=False,
        ) from e
    attr = getattr(diffusers, name, None)
    if attr is None:
        raise EditError(
            f"diffusers {getattr(diffusers, '__version__', '?')} has no {name}; a newer "
            "diffusers is required for this model.",
            transient=False,
        )
    return attr


def diffusers_version() -> str:
    try:
        import diffusers

        return getattr(diffusers, "__version__", "unknown")
    except ImportError:
        return "missing"


def resolve_dtype(torch, device: str):
    """bf16 on a bf16-capable CUDA card, else fp16.

    bf16 is native on the 3090 and (unlike fp16) has fp32 range, so an
    fp16-fragile VAE does not overflow to a black image. For a 4-bit repo this is
    the dequant/compute dtype; storage stays quantized.
    """
    if device == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def apply_offload(pipe, offload: str, device: str) -> None:
    if offload == "model":
        pipe.enable_model_cpu_offload(device=device)
    elif offload == "sequential":
        pipe.enable_sequential_cpu_offload(device=device)
    else:  # "none": keep the whole pipeline resident on the GPU
        pipe.to(device)


def make_generator(torch, seed) -> tuple[object | None, str]:
    """A CPU generator (portable across cuda/mps) + the seed string for provenance."""
    if seed is None or str(seed) == "":
        return None, ""
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    return gen, str(int(seed))


def is_oom(exc: Exception, torch) -> bool:
    return isinstance(exc, getattr(torch, "OutOfMemoryError", ())) or (
        "out of memory" in str(exc).lower()
    )


def classify_load_error(model_id: str, exc: Exception) -> EditError:
    msg = str(exc)
    low = msg.lower()
    if any(k in low for k in ("gated", "401", "403", "restricted")) or (
        "access" in low and "token" in low
    ):
        return EditError(
            f"could not load {model_id} (looks HF access-gated): set HF_TOKEN and accept "
            f"the license at https://huggingface.co/{model_id} . Original: {msg[:200]}",
            transient=False,
        )
    if any(k in low for k in ("connection", "timeout", "temporarily", "503", "rate limit")):
        return EditError(f"transient error loading {model_id}: {msg[:200]}", transient=True)
    return EditError(f"could not load {model_id}: {msg[:300]}", transient=False)


def empty_cuda_cache() -> None:
    """Force a GC and empty the CUDA cache. Safe with nothing loaded.

    diffusers has no built-in unload, and accelerate offload hooks + pinned CPU
    memory linger after a plain ``del`` (a footgun that starves the next
    sequential GPU job). Callers null their pipe reference, then call this.
    """
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # best-effort cleanup
        pass


__all__ = [
    "VALID_OFFLOAD",
    "apply_offload",
    "apply_presize",
    "available_ram_gb",
    "classify_load_error",
    "diffusers_version",
    "empty_cuda_cache",
    "fit_to_grid",
    "import_diffusers_attr",
    "import_torch",
    "is_oom",
    "make_generator",
    "preflight_ram",
    "resolve_dtype",
    "validate_offload",
]
