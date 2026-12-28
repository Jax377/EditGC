"""Tests for the viewer JPEG preview cache."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from gconbench.viewer import previews
from gconbench.viewer.previews import PREVIEW_QUALITY, PREVIEW_WIDTH


def _make_png(
    path: Path,
    *,
    width: int = 1600,
    height: int = 900,
    color: tuple[int, int, int] = (128, 200, 64),
) -> None:
    img = Image.new("RGB", (width, height), color)
    img.save(path, format="PNG")


def test_ensure_one_writes_preview(tmp_path: Path) -> None:
    src = tmp_path / "src.png"
    _make_png(src, width=1600, height=900)
    cache = tmp_path / "cache"
    out = previews.ensure_one(src, "deadbeef" * 8, cache, rebuild=False)
    assert out.exists()
    assert out.name == "deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef.jpg"

    with Image.open(out) as img:
        w, h = img.size
    assert w == PREVIEW_WIDTH
    assert h == round(900 * (PREVIEW_WIDTH / 1600))


def test_ensure_one_is_idempotent(tmp_path: Path) -> None:
    src = tmp_path / "src.png"
    _make_png(src)
    cache = tmp_path / "cache"
    sha = "a" * 64

    out1 = previews.ensure_one(src, sha, cache, rebuild=False)
    bytes1 = out1.read_bytes()
    mtime1 = out1.stat().st_mtime_ns

    out2 = previews.ensure_one(src, sha, cache, rebuild=False)
    assert out2 == out1
    # No rewrite happens on cache hit.
    assert out2.stat().st_mtime_ns == mtime1
    assert out2.read_bytes() == bytes1


def test_ensure_one_rebuild_forces_regeneration(tmp_path: Path) -> None:
    src = tmp_path / "src.png"
    _make_png(src)
    cache = tmp_path / "cache"
    sha = "b" * 64
    previews.ensure_one(src, sha, cache)
    out_path = cache / f"{sha}.jpg"

    # Overwrite with a sentinel and confirm rebuild replaces it.
    out_path.write_bytes(b"sentinel")
    previews.ensure_one(src, sha, cache, rebuild=True)
    assert out_path.read_bytes() != b"sentinel"


def test_ensure_one_does_not_upscale_small_images(tmp_path: Path) -> None:
    """Inputs that are already narrower than PREVIEW_WIDTH should not grow."""
    src = tmp_path / "src.png"
    _make_png(src, width=400, height=300)
    cache = tmp_path / "cache"
    out = previews.ensure_one(src, "c" * 64, cache)
    with Image.open(out) as img:
        w, h = img.size
    assert w == 400
    assert h == 300


def test_quality_constant_is_used(tmp_path: Path) -> None:
    # Sanity check that the module-level constant is what we expect.
    # If this changes, the cache becomes lower/higher quality without
    # invalidation (sha-keyed, so users may not notice). Catch in CI.
    assert PREVIEW_QUALITY == 88
    assert PREVIEW_WIDTH == 768


def test_cache_dir_for_run_layout(tmp_path: Path) -> None:
    cache = previews.cache_dir_for_run(tmp_path, "my_run")
    assert cache.parts[-3:] == ("my_run", "viewer_cache", "previews")
