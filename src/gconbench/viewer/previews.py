"""Sha256-keyed JPEG preview cache.

Outputs from the generation pipeline are 2K-resolution PNGs (~12-16 MB each).
Loading 14 of them per scene over HTTP burns 2+ seconds before the viewer can
do anything useful. Previews are 768-wide JPEGs (~150 KB) that decode in <30 ms
each, used as the default rendering tier. Full-res PNGs are fetched on demand
when the user zooms past 1x or idles on a preset.

Cache layout: ``{cache_dir}/{sha256}.jpg``. Keyed by sha so cache invalidation
is automatic when an image changes.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path

from loguru import logger
from PIL import Image

from gconbench.schema import CanonicalPair
from gconbench.utils.paths import resolve_in_data

PREVIEW_WIDTH = 768
PREVIEW_QUALITY = 88


def _preview_path(cache_dir: Path, sha256: str) -> Path:
    return cache_dir / f"{sha256}.jpg"


def ensure_one(
    src_abs: Path,
    sha256: str,
    cache_dir: Path,
    *,
    rebuild: bool = False,
) -> Path:
    """Generate a single preview if it is not already cached.

    Returns the cached path. Idempotent: same sha -> same bytes (Pillow JPEG
    encoding is deterministic for fixed quality + subsampling on a fixed
    libjpeg).
    """
    out_path = _preview_path(cache_dir, sha256)
    if out_path.exists() and not rebuild:
        return out_path

    cache_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(src_abs) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if w > PREVIEW_WIDTH:
            new_h = round(h * (PREVIEW_WIDTH / w))
            rgb = rgb.resize((PREVIEW_WIDTH, new_h), Image.Resampling.LANCZOS)
        # Write to a temp file then rename, so a Ctrl-C mid-encode never
        # leaves a half-written {sha}.jpg in the cache.
        tmp_path = out_path.with_suffix(".jpg.tmp")
        rgb.save(
            tmp_path,
            format="JPEG",
            quality=PREVIEW_QUALITY,
            optimize=True,
            subsampling=1,
        )
        tmp_path.replace(out_path)

    return out_path


def ensure(
    pairs: Iterable[CanonicalPair],
    cache_dir: Path,
    *,
    rebuild: bool = False,
) -> dict[str, Path]:
    """Generate previews for every input and output referenced by ``pairs``.

    Returns a ``{sha256: cached_path}`` map for the things we touched.

    Generation is serial on Windows (Pillow + concurrent file handles get
    flaky under threads on NTFS) and serial elsewhere too because the disk
    cost is small and the simplicity is worth more than a few hundred ms
    saved on first launch.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate by sha so we don't redo the input N times for N presets.
    targets: dict[str, Path] = {}
    for pair in pairs:
        if pair.input.sha256 and pair.input.sha256 not in targets:
            targets[pair.input.sha256] = resolve_in_data(pair.input.path)
        if pair.output.sha256 and pair.output.sha256 not in targets:
            targets[pair.output.sha256] = resolve_in_data(pair.output.path)

    result: dict[str, Path] = {}
    skipped = 0
    built = 0
    failed = 0
    for sha, src_abs in targets.items():
        try:
            out_path = _preview_path(cache_dir, sha)
            if out_path.exists() and not rebuild:
                result[sha] = out_path
                skipped += 1
                continue
            result[sha] = ensure_one(src_abs, sha, cache_dir, rebuild=rebuild)
            built += 1
        except FileNotFoundError:
            logger.warning(f"preview: source missing for sha {sha[:12]}: {src_abs}")
            failed += 1
        except Exception as e:  # broad: Pillow raises various decoders' errors
            logger.warning(f"preview: failed for sha {sha[:12]} ({src_abs}): {e!r}")
            failed += 1

    logger.info(f"previews: {built} built, {skipped} cached, {failed} failed (cache: {cache_dir})")
    return result


def cache_dir_for_run(runs_root: Path, run_id: str) -> Path:
    return Path(runs_root) / run_id / "viewer_cache" / "previews"


# Platform note: Pillow on Windows can leak file handles if you spawn threads
# that all call Image.open on the same file. The serial loop above is
# deliberate. If preview-generation time ever becomes a real bottleneck (it
# won't for thesis-scale runs), switch to ProcessPoolExecutor, never threads.
_ = sys  # keep import for future platform-specific branches without an "unused" warning


__all__ = [
    "PREVIEW_QUALITY",
    "PREVIEW_WIDTH",
    "cache_dir_for_run",
    "ensure",
    "ensure_one",
]
