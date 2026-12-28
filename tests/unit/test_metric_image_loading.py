"""Contract tests for the shared metric image loader (``gconbench.metrics._image``).

RoMa's own ``_check_input`` refuses 16-bit
images when given a file path (``check_not_i16``), but our wrapper hands it an
already-converted PIL image, which reaches only ``check_rgb``. PIL's
``convert("RGB")`` on an ``I;16`` image saturates almost every pixel to 255
(measured 99.61% on a synthetic ramp), so a misdirected ImageRef would yield a
plausible near-zero score instead of an exception. The loader must refuse
non-8-bit sources loudly. No benchmark ref is 16-bit today (28,848 refs probed),
so this changes no number.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gconbench.metrics._image import load_rgb_uint8
from gconbench.schema import ImageRef

_HEX64 = "c" * 64


def _ref(rel: str, w: int, h: int, channels: int) -> ImageRef:
    return ImageRef(
        path=rel, sha256=_HEX64, height=h, width=w, channels=channels, colorspace="sRGB"
    )


@pytest.fixture
def data_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "data"
    (root / "x").mkdir(parents=True)
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(root))
    return root


def test_load_rgb_uint8_refuses_16bit_grayscale(data_root: Path) -> None:
    ramp = np.linspace(0, 65535, 32 * 32).astype(np.uint16).reshape(32, 32)
    Image.fromarray(ramp).save(data_root / "x" / "depth16.png")
    with Image.open(data_root / "x" / "depth16.png") as img:
        assert img.mode == "I;16", img.mode  # fixture really is 16-bit
    with pytest.raises(ValueError, match=r"16-bit|I;16"):
        load_rgb_uint8(_ref("x/depth16.png", 32, 32, 1))


def test_load_rgb_uint8_refuses_32bit_and_float(data_root: Path) -> None:
    arr32 = (np.arange(16 * 16, dtype=np.int32) * 1000).reshape(16, 16)
    Image.fromarray(arr32, mode="I").save(data_root / "x" / "int32.tiff")
    with pytest.raises(ValueError):
        load_rgb_uint8(_ref("x/int32.tiff", 16, 16, 1))
    arrf = np.linspace(0.0, 1.0, 16 * 16, dtype=np.float32).reshape(16, 16)
    Image.fromarray(arrf, mode="F").save(data_root / "x" / "float.tiff")
    with pytest.raises(ValueError):
        load_rgb_uint8(_ref("x/float.tiff", 16, 16, 1))


def test_load_rgb_uint8_accepts_8bit_variants(data_root: Path) -> None:
    """8-bit RGB, greyscale, palette and RGBA still load as (H, W, 3) uint8
    (these are the conversions upstream's path branch also performs)."""
    rgb = np.random.default_rng(0).integers(0, 256, (20, 24, 3), dtype=np.uint8)
    Image.fromarray(rgb).save(data_root / "x" / "rgb.png")
    Image.fromarray(rgb).save(data_root / "x" / "rgb.jpg", quality=95)
    Image.fromarray(rgb).convert("L").save(data_root / "x" / "grey.png")
    Image.fromarray(rgb).convert("P").save(data_root / "x" / "pal.png")
    Image.fromarray(rgb).convert("RGBA").save(data_root / "x" / "rgba.png")
    for name in ("rgb.png", "rgb.jpg", "grey.png", "pal.png", "rgba.png"):
        out = load_rgb_uint8(_ref(f"x/{name}", 24, 20, 3))
        assert out.shape == (20, 24, 3) and out.dtype == np.uint8, name
    assert np.array_equal(load_rgb_uint8(_ref("x/rgb.png", 24, 20, 3)), rgb)
