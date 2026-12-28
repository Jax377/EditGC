"""Standalone OmniGen2 worker in its own Python environment.

OmniGen2 requires torch 2.6.0 and transformers 4.51.3. The provider
starts this script in a separate process to avoid dependency conflicts.

It is deliberately dependency-light: stdlib + torch + PIL + the ``omnigen2``
package from the clone (added to ``sys.path`` from ``--clone_dir``). It must NOT
import gconbench (that needs the shared venv). Contract with the provider:

  stdin/args -> one edit -> writes ``--output_image``; prints exactly one JSON
  line to stdout: ``{"ok": true, "output_size": "WxH", ...}`` on success, or
  ``{"ok": false, "error": "...", "oom": bool}`` (and a non-zero exit) on failure.

Weights resolve through ``$HF_HOME`` (the provider passes the env through), so the
same shared cache is reused.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback


def _round16(x: int) -> int:
    return max(16, (int(x) // 16) * 16)


def _bounded_dims(w: int, h: int, max_side: int) -> tuple[int, int]:
    """Scale (w, h) so the longest side <= max_side, rounded to multiples of 16.

    Bounds VRAM (OmniGen2 latents scale with pixels) while preserving aspect, and
    keeps output geometry matched to the input so a geometry-consistency metric
    sees a real edit rather than a reframe.
    """
    longest = max(w, h)
    scale = min(1.0, max_side / float(longest))
    return _round16(w * scale), _round16(h * scale)


def main() -> int:
    p = argparse.ArgumentParser(description="OmniGen2 single-edit worker")
    p.add_argument("--clone_dir", required=True, help="OmniGen2 repo clone (added to sys.path)")
    p.add_argument("--model_path", required=True, help="HF repo id or local snapshot dir")
    p.add_argument("--input_image", required=True)
    p.add_argument("--output_image", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative_prompt", default="")
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--text_guidance_scale", type=float, default=5.0)
    p.add_argument("--image_guidance_scale", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_side", type=int, default=1024, help="bound longest input side (VRAM)")
    p.add_argument("--max_sequence_length", type=int, default=1024)
    p.add_argument("--offload", default="model", choices=["model", "sequential", "none"])
    p.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    args = p.parse_args()

    # Import omnigen2 from the clone (no install; the repo is run from its root).
    sys.path.insert(0, args.clone_dir)
    try:
        import torch
        from omnigen2.models.transformers.transformer_omnigen2 import (
            OmniGen2Transformer2DModel,
        )
        from omnigen2.pipelines.omnigen2.pipeline_omnigen2 import OmniGen2Pipeline
        from PIL import Image, ImageOps
    except Exception as e:  # import/env failure -> structured, non-OOM
        print(json.dumps({"ok": False, "error": f"import failed: {e}", "oom": False}))
        traceback.print_exc(file=sys.stderr)
        return 2

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print(json.dumps({"ok": False, "error": "no CUDA device in worker", "oom": False}))
        return 3

    try:
        pipeline = OmniGen2Pipeline.from_pretrained(
            args.model_path, torch_dtype=dtype, trust_remote_code=True
        )
        pipeline.transformer = OmniGen2Transformer2DModel.from_pretrained(
            args.model_path, subfolder="transformer", torch_dtype=dtype
        )
        if args.offload == "sequential":
            pipeline.enable_sequential_cpu_offload()
        elif args.offload == "model":
            pipeline.enable_model_cpu_offload()
        else:
            pipeline = pipeline.to(device)

        img = Image.open(args.input_image).convert("RGB")
        img = ImageOps.exif_transpose(img)
        out_w, out_h = _bounded_dims(img.width, img.height, args.max_side)

        generator = torch.Generator(device=device).manual_seed(int(args.seed))
        result = pipeline(
            prompt=args.prompt,
            input_images=[img],
            width=out_w,
            height=out_h,
            num_inference_steps=int(args.steps),
            max_sequence_length=int(args.max_sequence_length),
            text_guidance_scale=float(args.text_guidance_scale),
            image_guidance_scale=float(args.image_guidance_scale),
            cfg_range=(0.0, 1.0),
            negative_prompt=args.negative_prompt,
            num_images_per_prompt=1,
            generator=generator,
            output_type="pil",
        )
        out = result.images[0]
        out = out if out.mode == "RGB" else out.convert("RGB")
        out.save(args.output_image, format="PNG")
        try:
            import transformers

            tfm_ver = transformers.__version__
        except Exception:
            tfm_ver = "unknown"
        print(
            json.dumps(
                {
                    "ok": True,
                    "output_size": f"{out.width}x{out.height}",
                    "input_size": f"{img.width}x{img.height}",
                    "requested_size": f"{out_w}x{out_h}",
                    "torch": torch.__version__,
                    "transformers": tfm_ver,
                }
            )
        )
        return 0
    except Exception as e:
        msg = str(e)
        oom = isinstance(e, getattr(torch, "OutOfMemoryError", ())) or (
            "out of memory" in msg.lower()
        )
        print(json.dumps({"ok": False, "error": msg[:500], "oom": bool(oom)}))
        traceback.print_exc(file=sys.stderr)
        return 4


if __name__ == "__main__":
    raise SystemExit(main())
