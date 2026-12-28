"""The DINO structure metric compares the full image on a 224 x 224 grid.

The default BitImageProcessor crops the centre after resizing the shorter
side. On non-square frames that discards part of the layout.
"""

from __future__ import annotations

import numpy as np
import pytest

from gconbench.metrics.dino_structure import DINOStructureDistance
from gconbench.schema import CanonicalPair


@pytest.mark.heavy
def test_dino_structure_sees_whole_image(synthetic_pair: CanonicalPair, tmp_path) -> None:
    """A wide (2:1) image and its own square-resized version must produce the
    SAME self-similarity matrix: if a center crop is applied, the wide original
    loses half its width and the matrices diverge."""
    from PIL import Image

    from gconbench.schema import ImageRef
    from gconbench.utils.hashing import sha256_file
    from gconbench.utils.paths import data_root

    # A wide image with distinct left/right content, saved under the fixture's
    # temp data root (synthetic_pair already pointed GCONBENCH_DATA_ROOT there).
    rng = np.random.default_rng(0)
    wide = rng.integers(0, 255, size=(224, 448, 3), dtype=np.uint8)
    wide[:, :112] = (255, 0, 0)  # left band a crop-at-center would discard
    root = data_root()
    p_wide = root / "synthetic" / "wide.png"
    Image.fromarray(wide).save(p_wide)
    p_square = root / "synthetic" / "wide_squashed.png"
    Image.fromarray(np.asarray(Image.fromarray(wide).resize((224, 224), Image.BICUBIC))).save(
        p_square
    )

    def ref_for(p):
        with Image.open(p) as img:
            w, h = img.size
        return ImageRef(
            path=p.relative_to(root).as_posix(),
            sha256=sha256_file(p),
            height=h,
            width=w,
            channels=3,
            colorspace="sRGB",
        )

    metric = DINOStructureDistance(device="cpu")
    s_wide = metric._self_sim(ref_for(p_wide))
    s_square = metric._self_sim(ref_for(p_square))

    assert s_wide.shape == s_square.shape == (256, 256), (
        f"expected the fixed 16x16 patch grid (256 tokens), got {s_wide.shape}"
    )
    # Bicubic 448->224 in the wrapper vs a PIL pre-squash differ by resample
    # noise only; a center crop instead discards the red band entirely and the
    # matrices diverge grossly. Threshold sits far above resample noise
    # (measured ~0.01) and far below the crop divergence (measured ~0.3).
    rms = float(np.sqrt(np.mean((s_wide - s_square) ** 2)))
    assert rms < 0.05, (
        f"self-similarity of the wide image differs from its whole-image square "
        f"resize by RMS {rms:.3f}: the preprocessing is not seeing the whole image "
        f"(center crop?)"
    )
