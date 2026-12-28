"""gconbench.data.alignment: the service cover-crop box and where it applies."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from gconbench.data.alignment import (
    cover_crop_box,
    crop_pixels,
    crop_to_box,
    exact_alignment,
    resample_box,
    service_crop_box,
)

NBPRO = "vertex_gemini_nano_banana_pro"


def test_multilum_bucket_box_matches_the_measured_margins():
    x0, y0, x1, y1 = cover_crop_box(1500, 1000, 1264, 848)
    assert x0 == pytest.approx(4.717, abs=1e-3)
    assert (y0, y1) == (0.0, 1000.0)
    assert x1 == pytest.approx(1500 - x0)
    assert crop_pixels((x0, y0, x1, y1)) == (5, 0, 1495, 1000)


def test_hypersim_buckets_crop_vertically_or_not_at_all():
    _, y0, _, y1 = cover_crop_box(1024, 768, 1200, 896)
    assert y0 == pytest.approx(1.707, abs=1e-3)
    assert y1 == pytest.approx(768 - y0)
    # 1195x896 is within 0.03 % of 4:3: the nearest whole-pixel box is all of A
    assert service_crop_box(NBPRO, 1024, 768, 1195, 896) is None


def test_only_the_measured_provider_inside_its_bucket_is_aligned():
    assert service_crop_box(NBPRO, 1500, 1000, 1264, 848) is not None
    assert service_crop_box("openai_gpt_image_2", 1500, 1000, 1728, 1152) is None
    assert service_crop_box("flux2_klein_4b", 1500, 1000, 1248, 832) is None
    # a 4:3 or 16:9 return for a 3:2 input is a recomposition, not a bucket fit
    assert service_crop_box(NBPRO, 1500, 1000, 1200, 896) is None
    assert service_crop_box(NBPRO, 1500, 1000, 1376, 768) is None
    assert service_crop_box(NBPRO, 512, 512, 1024, 1024) is None


def test_crop_keeps_a_pixels_untouched():
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(1000, 1500, 3), dtype=np.uint8)
    out = np.asarray(crop_to_box(Image.fromarray(arr), cover_crop_box(1500, 1000, 1264, 848)))
    assert out.shape == (1000, 1490, 3)
    assert np.array_equal(out, arr[:, 5:1495])


def test_exact_alignment_pins_the_hypersim_box_of_the_task_a_measurement():
    """The 329 Hypersim nb-pro edits (1024x768 -> 1200x896): A is cut to whole pixels and B
    is resampled over exactly the box that this crop maps to."""
    box = service_crop_box(NBPRO, 1024, 768, 1200, 896)
    assert box == pytest.approx((0.0, 1.7066667, 1024.0, 766.2933333), abs=1e-6)
    crop, out_box = exact_alignment(box, 1200, 896)
    assert crop == (0, 2, 1024, 766)
    assert out_box == (0.0, 0.34375, 1200.0, 895.65625)
    assert all(type(v) is int for v in crop) and all(type(v) is float for v in out_box)
    # the two boxes describe the same part of the scene: equal scale on both axes
    assert (out_box[2] - out_box[0]) / (crop[2] - crop[0]) == pytest.approx(1200 / 1024)
    assert (out_box[3] - out_box[1]) / (crop[3] - crop[1]) == pytest.approx(1200 / 1024)


def test_exact_alignment_rounds_inward_so_the_output_box_stays_inside_the_file():
    # x0 = 4.717 rounds to 5 either way; a box edge at 4.3 would round to 4, outside what
    # the model received, and map to a negative coordinate of B
    crop, out_box = exact_alignment(cover_crop_box(1500, 1000, 1264, 848), 1264, 848)
    assert crop == (5, 0, 1495, 1000)
    assert out_box == pytest.approx((0.24, 0.0, 1263.76, 848.0), abs=1e-6)
    crop, out_box = exact_alignment((4.3, 0.0, 1495.7, 1000.0), 1264, 848)
    assert crop == (5, 0, 1495, 1000)
    assert 0.0 <= out_box[0] < out_box[2] <= 1264.0
    assert out_box[0] == pytest.approx(0.7 * 1264 / 1491.4, abs=1e-6)


def test_resample_box_is_one_lanczos_step_at_the_image_size():
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 256, size=(96, 120, 3), dtype=np.uint8))
    box = (0.0, 0.34375, 120.0, 95.65625)
    got = resample_box(img, box)
    assert got.size == img.size
    assert np.array_equal(
        np.asarray(got), np.asarray(img.resize((120, 96), Image.Resampling.LANCZOS, box=box))
    )


def test_exact_alignment_undoes_a_service_cover_crop():
    """End to end on a synthetic image: what the service did, then the fix. The fixed pair
    agrees far better than the whole-pixel crop alone."""
    rng = np.random.default_rng(2)
    small = rng.integers(0, 256, size=(96, 128, 3), dtype=np.uint8)
    a = Image.fromarray(small).resize((1024, 768), Image.Resampling.BICUBIC)
    box = service_crop_box(NBPRO, 1024, 768, 1200, 896)
    b = a.resize((1200, 896), Image.Resampling.LANCZOS, box=box)  # the service
    crop, out_box = exact_alignment(box, 1200, 896)

    def err(b_img):
        ac = np.asarray(a.crop(crop).resize((1200, 896), Image.Resampling.LANCZOS), dtype=float)
        return float(np.abs(ac - np.asarray(b_img, dtype=float)).mean())

    assert err(resample_box(b, out_box)) < 0.5 * err(b)
