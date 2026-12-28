"""Shared pytest fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils.hashing import sha256_file

_HEX64 = "a" * 64
_HEX64_B = "b" * 64


@pytest.fixture(autouse=True)
def _torch_globals_restored():
    """Every test leaves torch's global numerics flags as it found them.

    A backbone import inside one test (met3r's MASt3R sets matmul TF32 on) must
    not change what a later test in the same process measures; the fidelity
    goldens are defined at torch's defaults. Same utility the eval harness uses.
    Torch-free tests stay torch-free: an unimported torch has no flags to restore.
    """
    if "torch" not in sys.modules:
        yield
        return
    from gconbench.utils import torch_state

    before = torch_state.capture()
    yield
    torch_state.apply(before)


@pytest.fixture(autouse=True)
def _metric_model_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect model/checkpoint downloads under ``external/cache`` (gitignored).

    Metric backbones (LPIPS, DISTS, DreamSim, Depth Anything, ...) fetch weights
    on first use. Point every common cache env var at the repo-local
    ``external/cache`` so nothing lands in (or gets committed from) the tree, per
    "cache checkpoints under ./external/". Existing tests don't load models, so
    this is a no-op for them.
    """
    repo_root = Path(__file__).resolve().parents[1]
    cache = repo_root / "external" / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for var in (
        "TORCH_HOME",
        "HF_HOME",
        "HUGGINGFACE_HUB_CACHE",
        "DREAMSIM_CACHE_DIR",
        "XDG_CACHE_HOME",
    ):
        monkeypatch.setenv(var, str(cache))


def _draw_structured(size: int, *, hue_shift: int, seed: int) -> np.ndarray:
    """A deterministic structured scene: gradient + lines + shapes.

    Used by the metric smoke fixtures. Structured content (unlike pure noise)
    gives line / edge / perspective / depth backbones something real to detect,
    while ``hue_shift`` simulates an appearance edit that preserves geometry.
    """
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = (xx / max(w - 1, 1) * 255.0).astype(np.uint8)
    g = (yy / max(h - 1, 1) * 255.0).astype(np.uint8)
    b = (((xx + yy) / max(w + h - 2, 1)) * 255.0).astype(np.uint8)
    arr = np.stack([r, g, b], axis=-1)
    arr = (arr.astype(np.int16) + hue_shift).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    # Converging lines (perspective cue) toward a vanishing point.
    vx, vy = int(w * 0.5), int(h * 0.45)
    for x0 in range(0, w, max(size // 8, 8)):
        d.line([(x0, h - 1), (vx, vy)], fill=(255, 255, 255), width=2)
    for y0 in range(0, h, max(size // 8, 8)):
        d.line([(0, y0), (vx, vy)], fill=(220, 220, 220), width=1)
    # A couple of solid rectangles (edges + depth-discontinuity cue).
    d.rectangle([w // 6, h // 6, w // 3, h // 3], fill=(30, 30, 30))
    d.rectangle([w * 2 // 3, h // 2, w * 5 // 6, h * 5 // 6], fill=(200, 50, 50))
    rng = np.random.default_rng(seed)
    noise = rng.integers(-6, 7, size=(h, w, 3), dtype=np.int16)
    out = (np.asarray(img, dtype=np.int16) + noise).clip(0, 255).astype(np.uint8)
    return out


def _image_ref_for(path: Path, data_root: Path) -> ImageRef:
    rel = path.relative_to(data_root).as_posix()
    with Image.open(path) as img:
        w, h = img.size
        ch = len(img.getbands())
    return ImageRef(
        path=rel,
        sha256=sha256_file(path),
        height=h,
        width=w,
        channels=ch,
        colorspace="sRGB",
    )


@pytest.fixture
def synthetic_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> CanonicalPair:
    """A real on-disk pair under a temp ``GCONBENCH_DATA_ROOT``.

    Two 256x256 structured RGB images sharing geometry but differing in
    appearance (a hue shift + small noise), simulating a geometry-preserving
    edit. Returns a fully-valid ``CanonicalPair`` whose ImageRefs resolve through
    ``gconbench.utils.paths``. Metric smoke tests load pixels via
    ``gconbench.metrics._image``.
    """
    size = 256
    data_root = tmp_path / "data"
    out_dir = data_root / "synthetic"
    out_dir.mkdir(parents=True)
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data_root))

    p_in = out_dir / "pair_in.png"
    p_out = out_dir / "pair_out.png"
    Image.fromarray(_draw_structured(size, hue_shift=0, seed=1)).save(p_in)
    Image.fromarray(_draw_structured(size, hue_shift=40, seed=2)).save(p_out)

    return CanonicalPair(
        pair_id="synth_0001",
        source_id="synthetic",
        source_version="v1",
        pair_kind="model_edit",
        input=_image_ref_for(p_in, data_root),
        output=_image_ref_for(p_out, data_root),
        geometry=Geometry(),
        license="CC0",
        provenance={"adapter_version": "0.1.0"},
    )


@pytest.fixture
def image_ref() -> ImageRef:
    return ImageRef(
        path="hypersim/scene_0001/cam_00_rgb_0000.png",
        sha256=_HEX64,
        height=768,
        width=1024,
        channels=3,
        colorspace="sRGB",
    )


@pytest.fixture
def image_ref_b() -> ImageRef:
    return ImageRef(
        path="hypersim/scene_0001/cam_00_rgb_0001.png",
        sha256=_HEX64_B,
        height=768,
        width=1024,
        channels=3,
        colorspace="sRGB",
    )


@pytest.fixture
def canonical_pair(image_ref: ImageRef, image_ref_b: ImageRef) -> CanonicalPair:
    return CanonicalPair(
        pair_id="hs_0001_00",
        source_id="hypersim",
        source_version="v1",
        pair_kind="modality",
        input=image_ref,
        output=image_ref_b,
        geometry=Geometry(),
        license="CC-BY-4.0",
        provenance={"adapter_version": "0.1.0"},
    )
