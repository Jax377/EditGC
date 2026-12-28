"""Regression test: full-reference appearance metrics on differently-sized pairs.

Edit models routinely change the output resolution (e.g. 512px in -> 2048px out),
which the equal-sized synthetic fixture never exercised. These metrics must
align the two images to a common grid, not crash.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("pyiqa", reason="pyiqa not installed")

from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils.hashing import sha256_file


def _ref(arr, path, data_root):
    Image.fromarray(arr).save(path)
    h, w = arr.shape[:2]
    return ImageRef(
        path=path.relative_to(data_root).as_posix(),
        sha256=sha256_file(path),
        height=h,
        width=w,
        channels=3,
        colorspace="sRGB",
    )


@pytest.fixture
def mismatched_pair(tmp_path, monkeypatch) -> CanonicalPair:
    data_root = tmp_path / "data"
    (data_root / "m").mkdir(parents=True)
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data_root))
    rng = np.random.default_rng(0)
    in_arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    out_arr = rng.integers(0, 256, (160, 160, 3), dtype=np.uint8)  # different size
    return CanonicalPair(
        pair_id="mismatch",
        source_id="synthetic",
        source_version="v1",
        pair_kind="model_edit",
        input=_ref(in_arr, data_root / "m" / "in.png", data_root),
        output=_ref(out_arr, data_root / "m" / "out.png", data_root),
        geometry=Geometry(),
        license="CC0",
        provenance={"adapter_version": "0.1.0"},
    )


def test_pyiqa_ssim_handles_size_mismatch(mismatched_pair) -> None:
    from gconbench.metrics.appearance import PyiqaSSIM

    res = PyiqaSSIM(device="cpu")(mismatched_pair)
    assert not res.skipped and math.isfinite(res.value)


@pytest.mark.heavy
def test_lpips_handles_size_mismatch(mismatched_pair) -> None:
    from gconbench.metrics.appearance import PyiqaLPIPS

    res = PyiqaLPIPS(device="cpu")(mismatched_pair)
    assert not res.skipped and math.isfinite(res.value)
