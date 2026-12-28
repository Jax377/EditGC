"""Image loading for metric adapters.

A metric reads a :class:`~gconbench.schema.CanonicalPair`, whose ``input`` and
``output`` are :class:`~gconbench.schema.ImageRef` paths *relative to*
``GCONBENCH_DATA_ROOT``. These helpers resolve and load the pixels. No metric
opens files directly; everything routes through here so path resolution stays
centralised and metrics never see an absolute path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from gconbench.data.alignment import resample_box
from gconbench.schema import ImageRef
from gconbench.utils.paths import resolve_in_data

if TYPE_CHECKING:  # pragma: no cover
    import torch


def load_rgb_uint8(ref: ImageRef, max_side: int | None = None) -> np.ndarray:
    """Load an ``ImageRef`` as an ``(H, W, 3)`` uint8 RGB array.

    ``max_side`` optionally downscales (preserving aspect ratio) so the longer
    side is at most ``max_side`` px. Use it for backbones that process at native
    resolution and would otherwise OOM on full-res edit outputs (e.g. Metric3D's
    ViT attention on a 2048px image). Never upscales.
    """
    path = resolve_in_data(ref.path)
    with Image.open(path) as img:
        # Refuse non-8-bit sources loudly. PIL's convert("RGB") on an I;16
        # image saturates almost every pixel to 255 (99.61% on a ramp), which
        # would give every metric a plausible score for garbage input. This is
        # the check_not_i16 guard RoMa applies to file paths and that our
        # PIL-image call style bypasses (Audit D, docs/metric_fidelity.md).
        if img.mode.startswith("I;16") or img.mode in ("I", "F"):
            raise ValueError(
                f"{ref.path}: 16-bit/32-bit image (PIL mode {img.mode!r}); metrics "
                f"expect 8-bit sources, refusing rather than saturating"
            )
        img = img.convert("RGB")
        # An aligned input is compared on the box the editor's model received
        # (schema.ImageRef.crop, docs/editor_alignment.md); every metric reads
        # pixels here, so this is the one place the crop is applied. getattr:
        # scripts pass duck-typed refs carrying only ``path`` (human_study_rescore).
        crop = getattr(ref, "crop", None)
        if crop is not None:
            img = img.crop(crop)
        # An exactly aligned output is compared on the sub-pixel box that shows the
        # cropped input (schema.ImageRef.resample_box), resampled back to the file size
        # here and nowhere else. The schema never sets both on one ref.
        box = getattr(ref, "resample_box", None)
        if box is not None:
            img = resample_box(img, box)
        if max_side is not None and max(img.size) > max_side:
            scale = max_side / max(img.size)
            new_size = (max(1, round(img.size[0] * scale)), max(1, round(img.size[1] * scale)))
            img = img.resize(new_size, Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def load_rgb_float01(ref: ImageRef) -> np.ndarray:
    """Load an ``ImageRef`` as an ``(H, W, 3)`` float32 RGB array in ``[0, 1]``."""
    return load_rgb_uint8(ref).astype(np.float32) / 255.0


def load_rgb_tensor(ref: ImageRef, device: str = "cpu") -> torch.Tensor:
    """Load an ``ImageRef`` as a ``(1, 3, H, W)`` float32 tensor in ``[0, 1]``.

    ``device`` is the already-resolved device string (use
    :func:`gconbench.utils.device.resolve_device` in the caller, never a
    hardcoded literal).
    """
    import torch

    arr = load_rgb_float01(ref)  # (H, W, 3)
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return t.to(device)


def load_rgb_tensor_aligned(
    input_ref: ImageRef, output_ref: ImageRef, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load ``(input, output)`` as ``(1, 3, H, W)`` tensors on a *common* grid.

    Full-reference appearance metrics (SSIM/LPIPS/DISTS) require both images at
    the same resolution, but edit models routinely change the output resolution
    (e.g. a 512px input edited to 2048px). The output is resized to the input's
    ``(H, W)`` (bilinear); aspect ratios from these edits match, so this is a
    plain rescale. Returns ``(input_tensor, output_tensor)`` both at input size.
    """
    import torch.nn.functional as F  # noqa: N812

    x_in = load_rgb_tensor(input_ref, device)
    x_out = load_rgb_tensor(output_ref, device)
    if x_out.shape[-2:] != x_in.shape[-2:]:
        x_out = F.interpolate(x_out, size=x_in.shape[-2:], mode="bilinear", align_corners=False)
    return x_in, x_out
