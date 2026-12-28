"""Clean-FID (Parmar et al. 2022): distribution distance between input and output sets.

FID is a *set-level* metric: it compares the Inception-feature distribution of
all inputs against all outputs of a run, so it cannot be evaluated on a single
pair. The real entry point is :meth:`CleanFidSet.compute_over_pairs` (or
:meth:`compute_dirs`). Per-pair ``__call__`` therefore returns a *skipped*
result with an explanatory reason, keeping the Metric protocol honest rather
than inventing a meaningless single-pair number.

Clean-FID uses MIT for its code. The Inception model is a separate download.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar

from PIL import Image

from gconbench.metrics._image import load_rgb_uint8
from gconbench.metrics.base import MetricResult, skip_if_unsupported_device
from gconbench.metrics.registry import register
from gconbench.schema import CanonicalPair
from gconbench.utils.device import resolve_device
from gconbench.utils.paths import resolve_in_data

_log = logging.getLogger(__name__)


@register("clean_fid")
class CleanFidSet:
    """Clean-FID between the input set and output set of a collection of pairs."""

    name: ClassVar[str] = "clean_fid"
    requires: ClassVar[frozenset[str]] = frozenset()
    supported_devices: ClassVar[frozenset[str] | None] = None
    backbone_repo: ClassVar[str] = "https://github.com/GaParmar/clean-fid"
    backbone_license: ClassVar[str] = "MIT (Clean-FID code), separate Inception model"

    def __init__(self, device: str | None = None, mode: str = "clean", batch_size: int = 8) -> None:
        self._device = resolve_device(device)
        self._mode = mode
        self._batch_size = batch_size

    def compute_dirs(self, input_dir: str | Path, output_dir: str | Path) -> float:
        """FID between two folders of images (the primitive operation)."""
        from cleanfid import fid

        return float(
            fid.compute_fid(
                str(input_dir),
                str(output_dir),
                mode=self._mode,
                device=self._device,
                num_workers=0,
                batch_size=self._batch_size,
            )
        )

    def compute_over_pairs(self, pairs: Iterable[CanonicalPair]) -> MetricResult:
        """FID between the input images and the output images across ``pairs``.

        Resolves each ImageRef through ``gconbench.utils.paths`` and stages the
        two sets into temp folders (clean-fid reads from directories).
        """
        skip = skip_if_unsupported_device(self.name, self._device, self.supported_devices)
        if skip is not None:
            return skip

        pairs = list(pairs)
        with tempfile.TemporaryDirectory() as tmp:
            in_dir = Path(tmp) / "inputs"
            out_dir = Path(tmp) / "outputs"
            in_dir.mkdir()
            out_dir.mkdir()
            for i, pair in enumerate(pairs):
                src_in = resolve_in_data(pair.input.path)
                src_out = resolve_in_data(pair.output.path)
                if pair.input.crop is None:
                    shutil.copy(src_in, in_dir / f"{i:06d}{src_in.suffix}")
                else:  # an aligned input counts as the box the editor received (lossless PNG)
                    Image.fromarray(load_rgb_uint8(pair.input)).save(in_dir / f"{i:06d}.png")
                if pair.output.resample_box is None:
                    shutil.copy(src_out, out_dir / f"{i:06d}{src_out.suffix}")
                else:  # an exactly aligned output counts as the loader reads it
                    Image.fromarray(load_rgb_uint8(pair.output)).save(out_dir / f"{i:06d}.png")
            value = self.compute_dirs(in_dir, out_dir)
        return MetricResult(
            name=self.name,
            value=value,
            diagnostic={
                "lower_better": True,
                "n_pairs": len(pairs),
                "mode": self._mode,
                "device": self._device,
                "set_level": True,
            },
        )

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        return MetricResult(
            name=self.name,
            value=float("nan"),
            skipped=True,
            skip_reason=(
                "clean_fid is a set-level distribution metric; evaluate it with "
                "compute_over_pairs(manifest) / compute_dirs(in, out), not on one pair."
            ),
        )
