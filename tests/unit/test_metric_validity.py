"""Validity (discrimination) tests for the geometry-consistency metrics.

A smoke test only proves a metric *runs*. These tests prove it *measures
geometry*: a geometry-preserving edit (recolour, same layout) must score as
MORE consistent than a geometry-destroying edit (90 deg rotation) on the same
base scene. If a metric's internal math is wrong (depth alignment, APFD angles,
normal dot-products, edge/line fields), the ordering breaks here even though the
smoke test passes.

Convention: every geometry metric here is ``lower_better`` (it reports a drift /
error), so we require ``value(rotated) > value(recoloured)``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from PIL import Image, ImageDraw

from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils.hashing import sha256_file


def _asymmetric_scene(size: int = 256) -> np.ndarray:
    """A deliberately up/down- and left/right-asymmetric structured scene.

    Asymmetry matters: a 90 deg rotation must actually change the perspective,
    depth layout, line orientations and edge positions, otherwise the negative
    case would look geometrically identical to the positive one.
    """
    h = w = size
    yy, _xx = np.mgrid[0:h, 0:w].astype(np.float32)
    # Strong vertical gradient (a clear "up" direction => depth/horizon cue).
    base = (yy / max(h - 1, 1) * 200.0).astype(np.uint8)
    arr = np.stack([base, (base * 0.6).astype(np.uint8), (255 - base).astype(np.uint8)], -1)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    # Lines converging to an off-centre vanishing point (perspective cue).
    vx, vy = int(w * 0.7), int(h * 0.3)
    for x0 in range(0, w, 24):
        d.line([(x0, h - 1), (vx, vy)], fill=(255, 255, 255), width=2)
    # Two rectangles at asymmetric positions (edges + depth discontinuities).
    d.rectangle([w // 8, h // 8, w // 3, h // 3], fill=(20, 20, 20))
    d.rectangle([w * 3 // 5, h * 2 // 3, w * 9 // 10, h * 9 // 10], fill=(210, 40, 40))
    return np.asarray(img, dtype=np.uint8)


def _recolour(arr: np.ndarray, seed: int = 0) -> np.ndarray:
    """Geometry-preserving edit: gentle brightness/hue shift, same layout.

    Kept gentle (shift +20, noise +-3): the point is to change *appearance* while
    leaving *geometry* identical. An overly aggressive recolour pushes a metric
    depth model (Metric3D) out of distribution on these abstract synthetic
    scenes, so its depth prediction moves more from the recolour than from a real
    geometry change. Depth Anything V2 is robust to the larger shift; Metric3D is
    not.
    """
    rng = np.random.default_rng(seed)
    noise = rng.integers(-3, 4, size=arr.shape, dtype=np.int16)
    return (arr.astype(np.int16) + 20 + noise).clip(0, 255).astype(np.uint8)


def _rotate90(arr: np.ndarray) -> np.ndarray:
    """Geometry-destroying edit: 90 deg rotation (same recolour on top)."""
    return _recolour(np.rot90(arr, k=1).copy(), seed=1)


def _write_ref(arr: np.ndarray, path, data_root) -> ImageRef:
    Image.fromarray(arr).save(path)
    rel = path.relative_to(data_root).as_posix()
    h, w = arr.shape[:2]
    return ImageRef(
        path=rel, sha256=sha256_file(path), height=h, width=w, channels=3, colorspace="sRGB"
    )


def _pair(pair_id, in_ref, out_ref) -> CanonicalPair:
    return CanonicalPair(
        pair_id=pair_id,
        source_id="synthetic",
        source_version="v1",
        pair_kind="model_edit",
        input=in_ref,
        output=out_ref,
        geometry=Geometry(),
        license="CC0",
        provenance={"adapter_version": "0.1.0"},
    )


@pytest.fixture
def geometry_pairs(tmp_path, monkeypatch):
    """(positive=recolour, negative=rotate90) pairs sharing one base scene."""
    data_root = tmp_path / "data"
    (data_root / "s").mkdir(parents=True)
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data_root))
    base = _asymmetric_scene()
    in_ref = _write_ref(base, data_root / "s" / "in.png", data_root)
    pos_ref = _write_ref(_recolour(base), data_root / "s" / "pos.png", data_root)
    neg_ref = _write_ref(_rotate90(base), data_root / "s" / "neg.png", data_root)
    return _pair("pos", in_ref, pos_ref), _pair("neg", in_ref, neg_ref)


def _run(metric, pair):
    res = metric(pair)
    assert not res.skipped, res.skip_reason
    assert math.isfinite(res.value)
    return res.value


@pytest.mark.heavy
def test_perspective_field_discriminates(geometry_pairs) -> None:
    pytest.importorskip("perspective2d")
    from gconbench.metrics.perspective import PerspectiveFieldAPFD

    pos, neg = geometry_pairs
    metric = PerspectiveFieldAPFD(device="cpu")
    assert _run(metric, neg) > _run(metric, pos)


@pytest.mark.heavy
def test_depth_anything_discriminates(geometry_pairs) -> None:
    pytest.importorskip("transformers")
    from gconbench.metrics.depth import DepthAnythingV2Consistency

    pos, neg = geometry_pairs
    metric = DepthAnythingV2Consistency(device="cpu")
    assert _run(metric, neg) > _run(metric, pos)


@pytest.mark.heavy
def test_geocalib_discriminates(geometry_pairs) -> None:
    pytest.importorskip("geocalib")
    from gconbench.metrics.calibration import GeoCalibCameraDrift

    pos, neg = geometry_pairs
    metric = GeoCalibCameraDrift(device="cpu")
    assert _run(metric, neg) > _run(metric, pos)


@pytest.mark.heavy
def test_pidinet_discriminates(geometry_pairs) -> None:
    from gconbench.utils.paths import external_root

    if not (external_root() / "clones" / "pidinet" / "models" / "pidinet.py").exists():
        pytest.skip("PiDiNet clone not present")
    from gconbench.metrics.edges import PiDiNetEdgeConsistency

    pos, neg = geometry_pairs
    metric = PiDiNetEdgeConsistency(device="cpu")
    assert _run(metric, neg) > _run(metric, pos)
