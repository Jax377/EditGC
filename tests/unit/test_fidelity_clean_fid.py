"""Fidelity (parity) test: CleanFidSet == upstream cleanfid on the same dirs.

Measured 2026-07-15: compute_dirs (bs=8),
upstream fid.compute_fid (bs=32), and compute_over_pairs on the same 4 manifest
pairs all bit-identical (78.17918921484318). Batch size only matters when
batches actually split, and then by <= 5.8e-4 relative. Known upstream quirk,
identical on both sides: on Windows the case-insensitive glob lists every image
twice (EXTENSIONS carries jpg+JPG etc.), so absolute values are not
bit-comparable with Linux.

Frozen here: compute_dirs must equal the upstream call on the same two folders.
"""

from __future__ import annotations

import pytest

pytest.importorskip("cleanfid", reason="clean-fid not installed")
import numpy as np
import torch
from PIL import Image

from gconbench.metrics.fid import CleanFidSet


@pytest.mark.heavy
def test_clean_fid_compute_dirs_matches_upstream(tmp_path) -> None:
    from cleanfid import fid

    rng = np.random.default_rng(7)
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    for i in range(3):
        a = rng.integers(0, 255, size=(96, 128, 3), dtype=np.uint8)
        b = np.clip(a.astype(np.int16) + rng.integers(-40, 40), 0, 255).astype(np.uint8)
        Image.fromarray(a).save(in_dir / f"{i}.png")
        Image.fromarray(b).save(out_dir / f"{i}.png")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    metric = CleanFidSet(device=device)
    ours = metric.compute_dirs(in_dir, out_dir)

    ref = float(
        fid.compute_fid(str(in_dir), str(out_dir), mode="clean", device=device, num_workers=0)
    )
    assert ours == pytest.approx(ref, rel=1e-3)
