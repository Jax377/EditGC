"""MLLM geometry-preservation judge (VLM-as-judge).

The prompt asks for a description of geometric changes and a preservation
rating from 0 to 100. The metric returns ``1 - score/100``. It is an optional
comparison outside the default panel.

The implementation uses Qwen3-VL-8B locally by default. The alternative
``backend="gemini"`` uses Flash-Lite and requires Vertex credentials. In a
120-pair comparison, the AUROCs were 0.69 for Qwen, 0.71 for Flash-Lite
and 0.71 for Gemini Pro. The version that requested only a rating reached
0.52 with Qwen. The benchmark supplies the two images separately.

Local backend: Qwen3-VL-8B-Instruct via ``transformers`` (native in 5.x). CUDA
recommended (fp16 ~16 GB). Cloud backend: Gemini via ``google-genai`` (Vertex).
"""

from __future__ import annotations

import io
import logging
import re
from typing import ClassVar

import numpy as np

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device

_log = logging.getLogger(__name__)

_PROMPT_COT = (
    "Compare the INPUT and EDITED images for SCENE GEOMETRY preservation. The edit may "
    "freely change colour, texture, material, lighting and shadows (APPEARANCE); it should "
    "preserve GEOMETRY: object positions, sizes, shapes, scene layout, perspective and camera "
    "viewpoint.\n"
    "Step 1: In AT MOST 20 WORDS, note any differences in object POSITIONS, SIZES, SHAPES, "
    "scene LAYOUT, PERSPECTIVE, or camera VIEWPOINT. IGNORE colour/texture/lighting/shadow "
    "differences entirely.\n"
    "Step 2: Rate geometry preservation 0-100 (100 = geometry identical, only appearance "
    "changed; 0 = geometry completely different). BE CRITICAL: many edits DO alter geometry; "
    "reserve 90-100 ONLY for near-identical layout/perspective. If objects shift, resize, or "
    "the perspective changes at all, score below 80.\n"
    'Output ONLY JSON: {"differences": "<short>", "geometry_preservation": <integer 0-100>}'
)


def _parse_score(text: str):
    m = re.search(r'geometry_preservation"?\s*[:=]\s*(\d{1,3})', text)
    if m:
        return max(0, min(100, int(m.group(1))))
    m = re.search(r"\b(\d{1,3})\b", text)
    return max(0, min(100, int(m.group(1)))) if m else None


@register("mllm_geometry_judge")
class MLLMGeometryJudge:
    """VLM-as-judge geometry-preservation score. Oracle; local (Qwen) by default."""

    name: ClassVar[str] = "mllm_geometry_judge"
    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = None
    backbone_repo: ClassVar[str] = "Qwen3-VL (transformers) or Gemini (Vertex/google-genai)"
    backbone_license: ClassVar[str] = "Qwen3-VL Apache-2.0, Gemini subject to Vertex AI terms"
    default_qwen_model: ClassVar[str] = "Qwen/Qwen3-VL-8B-Instruct"
    default_gemini_model: ClassVar[str] = "gemini-3.1-flash-lite-preview"

    def __init__(
        self,
        device: str | None = None,
        backend: str = "qwen",
        model_id: str | None = None,
        overlay: bool = False,
        project: str | None = None,
        location: str = "global",
    ) -> None:
        if backend not in ("qwen", "gemini"):
            raise ValueError(f"backend must be 'qwen' or 'gemini', got {backend!r}")
        self._device = resolve_device(device)
        self._backend = backend
        self._model_id = model_id or (
            self.default_qwen_model if backend == "qwen" else self.default_gemini_model
        )
        self._overlay = overlay
        self._project = project
        self._location = location
        self._qwen = None
        self._proc = None
        self._client = None

    # ---- image inputs ----
    def _overlay_img(self, pair):
        from PIL import Image

        a = load_rgb_uint8(pair.input).astype(np.float32)
        b = load_rgb_uint8(pair.output).astype(np.float32)
        if b.shape != a.shape:
            bi = Image.fromarray(b.astype(np.uint8)).resize(
                (a.shape[1], a.shape[0]), Image.BILINEAR
            )
            b = np.asarray(bi, dtype=np.float32)
        return Image.fromarray((0.5 * a + 0.5 * b).clip(0, 255).astype(np.uint8))

    def _images(self, pair):
        from PIL import Image

        imgs = [
            Image.fromarray(load_rgb_uint8(pair.input)),
            Image.fromarray(load_rgb_uint8(pair.output)),
        ]
        if self._overlay:
            imgs.append(self._overlay_img(pair))
        return imgs

    # ---- backends ----
    def _judge_qwen(self, imgs) -> str:
        import torch

        if self._qwen is None:
            from transformers import AutoModelForImageTextToText, AutoProcessor

            self._proc = AutoProcessor.from_pretrained(self._model_id)
            self._qwen = AutoModelForImageTextToText.from_pretrained(
                self._model_id, dtype=torch.float16, device_map=self._device
            ).eval()
        content = [{"type": "image", "image": im} for im in imgs] + [
            {"type": "text", "text": _PROMPT_COT}
        ]
        msgs = [{"role": "user", "content": content}]
        inputs = self._proc.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self._device)
        with torch.no_grad():
            gen = self._qwen.generate(**inputs, max_new_tokens=512, do_sample=False)
        return self._proc.batch_decode(
            gen[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )[0]

    def _judge_gemini(self, imgs) -> str:
        import os

        from google import genai
        from google.genai import types

        if self._client is None:
            project = self._project or os.environ.get("GCONBENCH_VERTEX_PROJECT")
            if not project:
                raise RuntimeError(
                    "no Vertex project; pass project= or set GCONBENCH_VERTEX_PROJECT"
                )
            self._client = genai.Client(vertexai=True, project=project, location=self._location)
        parts = []
        for im in imgs:
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            parts.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))
        parts.append(_PROMPT_COT)
        resp = self._client.models.generate_content(model=self._model_id, contents=parts)
        return resp.text or ""

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        try:
            imgs = self._images(pair)
            text = self._judge_qwen(imgs) if self._backend == "qwen" else self._judge_gemini(imgs)
            score = _parse_score(text)
        except Exception as exc:
            hint = (
                "needs transformers + Qwen3-VL weights + CUDA"
                if self._backend == "qwen"
                else "needs google-genai + Vertex ADC (gcloud auth application-default login)"
            )
            reason = f"MLLM judge unavailable ({type(exc).__name__}: {str(exc)[:130]}). {hint}."
            _log.warning(reason)
            return MetricResult(
                name=self.name, value=float("nan"), skipped=True, skip_reason=reason
            )

        if score is None:
            return MetricResult(
                name=self.name,
                value=float("nan"),
                skipped=True,
                skip_reason=f"could not parse a score from judge output: {text[:120]!r}",
            )
        return MetricResult(
            name=self.name,
            value=1.0 - score / 100.0,
            diagnostic={
                "geometry_preservation": score,
                "backend": self._backend,
                "model": self._model_id,
                "overlay": self._overlay,
                "lower_better": True,
            },
        )
