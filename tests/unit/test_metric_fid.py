"""Smoke test for clean-FID over a small synthetic set of pairs.

FID is set-level, so the test builds ~10 on-disk pairs under a temp
GCONBENCH_DATA_ROOT and exercises ``compute_over_pairs`` (which resolves each
ImageRef through gconbench.utils.paths). The per-pair ``__call__`` is asserted
to skip by design.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("cleanfid", reason="clean-fid not installed")

from gconbench.metrics.fid import CleanFidSet
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils.hashing import sha256_file


def _build_pairs(data_root, n: int = 10) -> list[CanonicalPair]:
    (data_root / "in").mkdir(parents=True)
    (data_root / "out").mkdir(parents=True)
    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    pairs: list[CanonicalPair] = []
    for i in range(n):
        a = (
            (base.astype(np.int16) + rng.integers(-15, 15, (128, 128, 3)))
            .clip(0, 255)
            .astype(np.uint8)
        )
        b = (
            (base.astype(np.int16) + 40 + rng.integers(-15, 15, (128, 128, 3)))
            .clip(0, 255)
            .astype(np.uint8)
        )
        p_in = data_root / "in" / f"{i:03d}.png"
        p_out = data_root / "out" / f"{i:03d}.png"
        Image.fromarray(a).save(p_in)
        Image.fromarray(b).save(p_out)

        def _ref(p):
            return ImageRef(
                path=p.relative_to(data_root).as_posix(),
                sha256=sha256_file(p),
                height=128,
                width=128,
                channels=3,
                colorspace="sRGB",
            )

        pairs.append(
            CanonicalPair(
                pair_id=f"synth_fid_{i:03d}",
                source_id="synthetic",
                source_version="v1",
                pair_kind="model_edit",
                input=_ref(p_in),
                output=_ref(p_out),
                geometry=Geometry(),
                license="CC0",
                provenance={"adapter_version": "0.1.0"},
            )
        )
    return pairs


@pytest.mark.heavy
def test_clean_fid_over_pairs_finite(tmp_path, monkeypatch) -> None:
    data_root = tmp_path / "data"
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data_root))
    pairs = _build_pairs(data_root, n=10)

    metric = CleanFidSet(device="cpu", batch_size=4)
    res = metric.compute_over_pairs(pairs)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value)
    assert res.diagnostic["n_pairs"] == 10

    # Per-pair evaluation is set-level-incompatible: must skip with a reason.
    single = metric(pairs[0])
    assert single.skipped and single.skip_reason
