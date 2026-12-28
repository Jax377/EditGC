"""Measure an image edit with the two EditGC metrics. See docs/weights.md."""

import argparse
import json
import math
import os
from pathlib import Path

from PIL import Image

from gconbench.metrics.geometry_scorer import GeometryScorer, resolve_setup
from gconbench.metrics.geowarp_v2 import GeoWarpV2Consistency
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.scorer.grid import REFPX
from gconbench.utils.device import resolve_device
from gconbench.utils.hashing import sha256_file, stable_pair_id
from gconbench.utils.paths import data_root, weights_root
from gconbench.utils.torch_state import IsolatedMetric

PINS = Path(__file__).resolve().parents[1] / "configs" / "editgc_weights.json"


def select_weights(folder: Path) -> None:
    """Check file integrity before either model loader reads the tensors."""
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    folder = folder.resolve()
    for name, expected in pins["files"].items():
        path = folder / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. See docs/weights.md.")
        if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
            raise ValueError(f"{path} differs from the EditGC release")
    os.environ.update(
        GCONBENCH_GEOWARP_V2_CKPT=str(folder / "editgc-matcher.pt"),
        GCONBENCH_GEOWARP_V2_SHA256=pins["weights_sha256"],
        GCONBENCH_SCORER_HEAD=str(folder / "editgc-head.pt"),
        GCONBENCH_SCORER_HEAD_SHA256=pins["files"]["editgc-head.pt"]["sha256"],
    )


def image_ref(path: Path) -> ImageRef:
    with Image.open(path) as image:
        if image.mode != "RGB":
            raise ValueError(f"Expected an 8-bit RGB image, got {image.mode} in {path}")
        return ImageRef(
            path=path.resolve().relative_to(data_root()).as_posix(),
            width=image.width,
            height=image.height,
            channels=3,
            colorspace="sRGB",
            sha256=sha256_file(path),
        )


def make_pair(original: Path, edited: Path) -> CanonicalPair:
    paths = [original.resolve(), edited.resolve()]
    os.environ["GCONBENCH_DATA_ROOT"] = os.path.commonpath([p.parent for p in paths])
    a, b = map(image_ref, paths)
    return CanonicalPair(
        pair_id=stable_pair_id("user", a.sha256, b.sha256),
        source_id="user",
        source_version="1",
        pair_kind="model_edit",
        input=a,
        output=b,
        geometry=Geometry(
            depth_gt=None, normals_gt=None, perspective_field_gt=None, camera=None, mask_fg=None
        ),
        license="user-supplied",
    )


def measure(metric, pair):
    try:
        result = IsolatedMetric(metric)(pair)
        if result.skipped:
            raise RuntimeError(result.skip_reason)
        return result
    finally:
        metric.close()


def score(pair: CanonicalPair) -> dict:
    device = resolve_device()
    if device != "cuda":
        raise RuntimeError("The EditGC matcher requires CUDA. Use readout.py for the CPU example.")
    # Close the first worker before starting the second to release its GPU memory.
    displacement = measure(GeoWarpV2Consistency(device=device), pair)
    scorer = measure(GeometryScorer(device=device), pair)
    values = {
        "median_refpx": displacement.value * REFPX,
        "confident_fraction": displacement.diagnostic["certainty_coverage"],
        "local_area_pct": scorer.value,
        "whole_picture_move_refpx": scorer.diagnostic["whole_picture_move_refpx"],
    }
    return {key: float(value) if math.isfinite(value) else None for key, value in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", nargs="?", type=Path)
    parser.add_argument("edited", nargs="?", type=Path)
    parser.add_argument("--weights", type=Path, default=weights_root())
    parser.add_argument(
        "--check-weights", action="store_true", help="Verify pins on the CPU and exit"
    )
    args = parser.parse_args()
    if not args.check_weights and (args.original is None or args.edited is None):
        parser.error("Provide the original and edited images or use --check-weights.")
    try:
        select_weights(args.weights)
        if args.check_weights:
            setup, _ = resolve_setup()
            print(f"Verified the matcher and scorer head for {setup.tag}")
            return
        print(json.dumps(score(make_pair(args.original, args.edited)), indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"EditGC: {exc}\n")


if __name__ == "__main__":
    main()
