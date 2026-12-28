"""Edge / boundary consistency metric (Su et al. 2021, PiDiNet).

A geometry-preserving edit should keep object/scene boundaries in place even if
texture and colour change. This metric runs PiDiNet edge detection on ``input``
and ``output`` and reports the mean absolute difference of the edge-probability
maps (with Pearson r and IoU@0.5 as diagnostics). Lower = more consistent
boundaries.

PiDiNet (hellozhuo/pidinet) is a research repo, not a pip package: the clone is
imported via ``gconbench.utils.paths.external_root``. Pretrained ``table5``
weights are pulled from the HF mirror ``lllyasviel/Annotators``. The pure-Python
pixel-difference convolutions need no CUDA extension.

License: **research-only / non-commercial** ("commercial use should be contacted
with authors first"). Wired up per "best model" policy; see SETUP_LOG.md
(substitute candidate).
"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from typing import ClassVar

from gconbench.metrics._image import load_rgb_tensor
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device
from gconbench.utils.paths import external_root

_log = logging.getLogger(__name__)
_EPS = 1e-8


@register("pidinet_edge_consistency")
class PiDiNetEdgeConsistency:
    """Edge-map consistency between a pair's input and output via PiDiNet."""

    name: ClassVar[str] = "pidinet_edge_consistency"
    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = None  # CPU OK
    backbone_repo: ClassVar[str] = "https://github.com/hellozhuo/pidinet"
    backbone_license: ClassVar[str] = "Research-only / non-commercial (substitute candidate)"
    hf_repo: ClassVar[str] = "lllyasviel/Annotators"
    hf_file: ClassVar[str] = "table5_pidinet.pth"

    def __init__(self, device: str | None = None, clone_dirname: str = "pidinet") -> None:
        self._device = resolve_device(device)
        self._clone_dirname = clone_dirname
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        import torch
        from huggingface_hub import hf_hub_download

        clone = str(external_root() / "clones" / self._clone_dirname)
        # PiDiNet's repo exposes a *generic* top-level ``models`` package. Import
        # it in an isolated scope and tear the entry down afterwards, so it can't
        # shadow other backbones that also use a top-level ``models`` package
        # (e.g. DUSt3R via MEt3R needs ``models.dpt_block``). The built net keeps
        # its own references, so removing the modules afterwards is safe.
        saved = {k: m for k, m in sys.modules.items() if k == "models" or k.startswith("models.")}
        for k in saved:
            del sys.modules[k]
        added_path = clone not in sys.path
        if added_path:
            sys.path.insert(0, clone)
        try:
            from models.pidinet import pidinet  # provided by the PiDiNet clone

            net = pidinet(SimpleNamespace(config="carv4", dil=True, sa=True))
        finally:
            for k in [k for k in sys.modules if k == "models" or k.startswith("models.")]:
                del sys.modules[k]
            sys.modules.update(saved)
            if added_path and clone in sys.path:
                sys.path.remove(clone)
        ckpt = torch.load(
            hf_hub_download(repo_id=self.hf_repo, filename=self.hf_file), map_location="cpu"
        )
        state = ckpt.get("state_dict", ckpt)
        state = {k.replace("module.", ""): v for k, v in state.items()}
        # strict: a key mismatch would leave layers at random init and produce
        # plausible-looking but meaningless scores. The table5 checkpoint loads
        # with zero missing/unexpected keys; anything else is checkpoint or
        # architecture drift and must fail loudly.
        net.load_state_dict(state, strict=True)
        self._model = net.to(self._device).eval()
        return self._model

    def _edge_map(self, ref):
        import torch

        model = self._ensure_model()
        img = load_rgb_tensor(ref, self._device)  # (1, 3, H, W) in [0, 1]
        # Upstream protocol: every hellozhuo/pidinet dataloader (including the
        # README's own-images Custom_Loader) applies ImageNet mean/std after
        # ToTensor; the table5 checkpoint is trained and evaluated on
        # normalized inputs. Audit C measured that feeding raw [0,1] shifts the
        # maps (mean edge prob 0.129 -> 0.102) and pair MAE by -10..-23%.
        mean = torch.tensor([0.485, 0.456, 0.406], device=img.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=img.device).view(1, 3, 1, 1)
        img = (img - mean) / std
        with torch.no_grad():
            out = model(img)
        return out[-1][0, 0]  # fused edge probability (H, W)

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        import torch.nn.functional as F  # noqa: N812

        e_a = self._edge_map(pair.input).float()
        e_b = self._edge_map(pair.output).float()
        if e_b.shape != e_a.shape:
            e_b = F.interpolate(
                e_b[None, None], size=e_a.shape[-2:], mode="bilinear", align_corners=False
            ).squeeze()

        mae = float((e_a - e_b).abs().mean().item())
        a_c, b_c = e_a.flatten() - e_a.mean(), e_b.flatten() - e_b.mean()
        pearson = float((a_c @ b_c / (a_c.norm() * b_c.norm() + _EPS)).item())
        ba, bb = e_a > 0.5, e_b > 0.5
        inter = float((ba & bb).sum().item())
        union = float((ba | bb).sum().item())
        iou = inter / union if union > 0 else 1.0

        return MetricResult(
            name=self.name,
            value=mae,
            diagnostic={
                "edge_map_mae": mae,
                "pearson_r": pearson,
                "edge_iou_at_0.5": iou,
                "device": self._device,
                "lower_better": True,
            },
        )

    def render_diagnostics(self, pair: CanonicalPair):
        """Expose the input/output edge-probability maps as a heatmap layer.

        Reuses the same ``_edge_map`` forward the score is built from, so the
        picture and the number agree. Maps are probabilities in [0, 1], so the
        layer uses the fixed [0, 1] range (no per-pair normalization), making
        edge strength comparable across pairs.
        """
        from gconbench.metrics.diagnostics import (
            NORM_FIXED01,
            DiagnosticBundle,
            DiagnosticLayer,
            to_float_map,
        )

        e_a = to_float_map(self._edge_map(pair.input))
        e_b = to_float_map(self._edge_map(pair.output))
        return DiagnosticBundle(
            layers=[
                DiagnosticLayer(
                    name="edges",
                    kind="heatmap",
                    input=e_a,
                    output=e_b,
                    normalize=NORM_FIXED01,
                    label="Edges",
                )
            ]
        )
