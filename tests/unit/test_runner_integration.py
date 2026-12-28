"""End-to-end check: new metrics flow through eval.runner.evaluate().

Builds a tiny 2-pair manifest on disk and runs a mix of metrics through the
runner, validating the integration contract:
  - a per-pair metric (pyiqa_ssim) returns a finite value for every pair;
  - a set-level metric (clean_fid) skips per pair with a reason;
  - a CUDA-only metric (neurvps) is skipped by the runner on CPU before it is
    even called (device-unsupported), with a reason.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image

from gconbench.data.manifest import write_manifest
from gconbench.eval.runner import evaluate
from gconbench.metrics.appearance import PyiqaSSIM
from gconbench.metrics.fid import CleanFidSet
from gconbench.metrics.vanishing import NeurVPSVanishingPointConsistency
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils.hashing import sha256_file


def _make_pair(idx: int, data_root) -> CanonicalPair:
    rng = np.random.default_rng(idx)
    refs = []
    for kind in ("in", "out"):
        arr = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
        p = data_root / f"p{idx}_{kind}.png"
        Image.fromarray(arr).save(p)
        refs.append(
            ImageRef(
                path=p.relative_to(data_root).as_posix(),
                sha256=sha256_file(p),
                height=64,
                width=64,
                channels=3,
                colorspace="sRGB",
            )
        )
    return CanonicalPair(
        pair_id=f"run_{idx}",
        source_id="synthetic",
        source_version="v1",
        pair_kind="model_edit",
        input=refs[0],
        output=refs[1],
        geometry=Geometry(),
        license="CC0",
        provenance={"adapter_version": "0.1.0"},
    )


def test_evaluate_over_manifest(tmp_path, monkeypatch) -> None:
    pytest.importorskip("pyiqa", reason="pyiqa not installed")
    data_root = tmp_path / "data"
    data_root.mkdir(parents=True)
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data_root))

    pairs = [_make_pair(i, data_root) for i in range(2)]
    manifest = data_root / "manifest.jsonl"
    assert write_manifest(manifest, pairs) == 2

    metrics = [
        PyiqaSSIM(device="cpu"),
        CleanFidSet(device="cpu"),
        NeurVPSVanishingPointConsistency(),  # CUDA-only -> runner skips on CPU
    ]
    rows = evaluate(manifest, metrics, device="cpu")

    assert len(rows) == len(pairs) * len(metrics)
    by_metric: dict[str, list[dict]] = {}
    for r in rows:
        by_metric.setdefault(r["metric"], []).append(r)

    # Per-pair metric: finite values, not skipped.
    for r in by_metric["pyiqa_ssim"]:
        assert not r["skipped"]
        assert math.isfinite(r["value"])

    # Set-level metric: skipped per pair, with a reason.
    for r in by_metric["clean_fid"]:
        assert r["skipped"] and r["reason"]

    # CUDA-only metric skipped by the runner on CPU (device unsupported).
    for r in by_metric["neurvps_vp_consistency"]:
        assert r["skipped"] and "device" in (r["reason"] or "")


def test_missing_requirements_rejects_unknown_field(tmp_path) -> None:
    """A typo'd requirement previously read as "missing GT" and silently
    skipped the metric on every pair (audit M12)."""
    from gconbench.eval.runner import _missing_requirements

    pair = _make_pair(0, tmp_path)
    with pytest.raises(ValueError, match="unknown geometry field"):
        _missing_requirements(pair, {"depth"})  # should be depth_gt


def test_missing_requirements_reports_absent_gt(tmp_path) -> None:
    from gconbench.eval.runner import _missing_requirements

    pair = _make_pair(0, tmp_path)
    assert _missing_requirements(pair, {"depth_gt", "camera"}) == {"depth_gt", "camera"}
    assert _missing_requirements(pair, set()) == set()
