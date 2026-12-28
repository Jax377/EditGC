"""Diagnostics rendering: colormap helpers, the layer contract, the CLI writer,
and (heavy) the PiDiNet edge layer's consistency with the scalar it scores.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from gconbench.eval.diagnostics_cli import _merge_index, _render_layer
from gconbench.metrics.diagnostics import (
    HEATMAP,
    NORM_FIXED01,
    NORM_ROBUST,
    OVERLAY,
    RGB,
    DiagnosticBundle,
    DiagnosticLayer,
    SupportsDiagnostics,
)
from gconbench.viz import colormap

# colormap helpers


def test_turbo_lut_shape_and_dtype() -> None:
    lut = colormap.turbo_lut()
    assert lut.shape == (256, 3)
    assert lut.dtype == np.uint8
    assert colormap.turbo_lut() is lut  # cached


def test_normalize_and_apply_colormap() -> None:
    arr = np.array([[0.0, 0.5, 1.0]], dtype=np.float32)
    norm = colormap.normalize_to_01(arr, 0.0, 1.0)
    assert norm.min() == 0.0 and norm.max() == 1.0
    rgb = colormap.apply_colormap(norm)
    assert rgb.shape == (1, 3, 3) and rgb.dtype == np.uint8


def test_robust_range_is_nan_safe() -> None:
    arr = np.array([np.nan, 1.0, 2.0, 100.0], dtype=np.float32)
    lo, hi = colormap.robust_range(arr, 0, 100)
    assert math.isfinite(lo) and math.isfinite(hi) and hi > lo
    # all-NaN -> safe default
    lo2, hi2 = colormap.robust_range(np.full((4,), np.nan, dtype=np.float32))
    assert (lo2, hi2) == (0.0, 1.0)


def test_heatmap_png_and_encode_are_png() -> None:
    field = np.linspace(0, 5, 64, dtype=np.float32).reshape(8, 8)
    png = colormap.heatmap_png(field)
    assert png.startswith(b"\x89PNG")
    png2 = colormap.encode_png(colormap.apply_colormap(np.zeros((4, 4), np.float32)))
    assert png2.startswith(b"\x89PNG")


def test_normals_to_rgb_accepts_both_layouts() -> None:
    n_chw = np.zeros((3, 5, 5), dtype=np.float32)
    n_chw[2] = 1.0  # +z
    rgb = colormap.normals_to_rgb(n_chw)
    assert rgb.shape == (5, 5, 3) and rgb.dtype == np.uint8
    # +z -> blue channel near 255
    assert rgb[0, 0, 2] == 255
    rgb_hwc = colormap.normals_to_rgb(np.zeros((5, 5, 3), dtype=np.float32))
    assert rgb_hwc.shape == (5, 5, 3)


# diagnostic layer contract


def test_layer_rejects_unknown_kind() -> None:
    with pytest.raises(ValueError):
        DiagnosticLayer(name="x", kind="bogus", input=None, output=None)


def test_layer_rejects_unknown_normalize() -> None:
    """A typo'd policy would silently render with the shared robust range."""
    with pytest.raises(ValueError):
        DiagnosticLayer(name="x", kind=HEATMAP, input=None, output=None, normalize="robust_indep")


def test_overlay_render_rejects_nan_payload(tmp_path: Path) -> None:
    """NaN vector coords are not valid JSON; the layer must fail loudly in the
    CLI (counted failure) instead of writing a payload the viewer can never
    parse."""
    layer = DiagnosticLayer(
        name="horizon",
        kind=OVERLAY,
        input={"lines": [[float("nan"), 0.0, 1.0, 1.0]], "width": 8, "height": 8},
        output={"lines": [], "width": 8, "height": 8},
    )
    with pytest.raises(ValueError):
        _render_layer(layer, tmp_path, "abc123")


def test_normals_to_rgb_renders_non_finite_black() -> None:
    n = np.zeros((2, 2, 3), dtype=np.float32)
    n[0, 0] = [np.inf, 0.0, 0.0]
    n[0, 1] = [np.nan, 0.0, 0.0]
    n[1, 1] = [0.0, 0.0, 1.0]
    rgb = colormap.normals_to_rgb(n)
    assert (rgb[0, 0] == 0).all()  # inf -> black, not saturated colour
    assert (rgb[0, 1] == 0).all()  # nan -> black
    assert rgb[1, 1, 2] == 255  # finite +z untouched


def test_write_index_merges_and_leaves_no_tmp(tmp_path: Path) -> None:
    from gconbench.eval.diagnostics_cli import _write_index

    _write_index(tmp_path, {"m1": {"edges": {"kind": "heatmap", "label": "Edges"}}})
    _write_index(tmp_path, {"m2": {"normals": {"kind": "rgb", "label": "Normals"}}})
    data = json.loads((tmp_path / "index.json").read_text(encoding="utf-8"))
    assert set(data) == {"m1", "m2"}
    assert list(tmp_path.glob(".tmp_*")) == []


def test_bundle_default_empty() -> None:
    assert DiagnosticBundle().layers == []


def test_layer_index_entry_carries_half_labels() -> None:
    """A layer's per-half labels (GT / pred) must reach the index so the viewer can
    name the compare halves; a layer without them stays at the bare {kind,label}."""
    from gconbench.eval.diagnostics_cli import _layer_index_entry

    bare = DiagnosticLayer(name="depth", kind=HEATMAP, input=None, output=None, label="Depth")
    assert _layer_index_entry(bare) == {"kind": "heatmap", "label": "Depth"}

    labeled = DiagnosticLayer(
        name="depth_vs_gt",
        kind=HEATMAP,
        input=None,
        output=None,
        label="Depth: GT vs pred",
        input_label="GT",
        output_label="pred",
    )
    entry = _layer_index_entry(labeled)
    assert entry["label"] == "Depth: GT vs pred"
    assert entry["input_label"] == "GT" and entry["output_label"] == "pred"


def test_merge_index_accumulates_across_runs() -> None:
    # An all-device run, then a CUDA run, must not clobber each other.
    a = {"pidinet_edge_consistency": {"edges": {"kind": "heatmap", "label": "Edges"}}}
    b = {"metric3d_normal_consistency": {"normals": {"kind": "rgb", "label": "Normals"}}}
    merged = _merge_index(a, b)
    assert set(merged) == {"pidinet_edge_consistency", "metric3d_normal_consistency"}
    # Re-running a metric updates its own layer entry without dropping others.
    c = {"pidinet_edge_consistency": {"edges": {"kind": "heatmap", "label": "Edges v2"}}}
    merged2 = _merge_index(merged, c)
    assert merged2["pidinet_edge_consistency"]["edges"]["label"] == "Edges v2"
    assert "metric3d_normal_consistency" in merged2


# CLI _render_layer writes the right artifacts


def test_render_heatmap_layer_writes_two_pngs(tmp_path: Path) -> None:
    layer = DiagnosticLayer(
        name="depth",
        kind=HEATMAP,
        input=np.linspace(0, 10, 64, dtype=np.float32).reshape(8, 8),
        output=np.linspace(2, 12, 64, dtype=np.float32).reshape(8, 8),
        normalize=NORM_ROBUST,
    )
    _render_layer(layer, tmp_path, "abc123")
    assert (tmp_path / "abc123__input.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "abc123__output.png").read_bytes().startswith(b"\x89PNG")


def test_render_independent_heatmap(tmp_path: Path) -> None:
    # Wildly different per-side scales: independent normalization renders both.
    layer = DiagnosticLayer(
        name="depth",
        kind=HEATMAP,
        input=np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8),
        output=np.linspace(0, 1000, 64, dtype=np.float32).reshape(8, 8),
        normalize="robust_independent",
    )
    _render_layer(layer, tmp_path, "p")
    assert (tmp_path / "p__input.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "p__output.png").read_bytes().startswith(b"\x89PNG")


def test_render_fixed01_heatmap(tmp_path: Path) -> None:
    layer = DiagnosticLayer(
        name="edges",
        kind=HEATMAP,
        input=np.zeros((8, 8), dtype=np.float32),
        output=np.ones((8, 8), dtype=np.float32),
        normalize=NORM_FIXED01,
    )
    _render_layer(layer, tmp_path, "p")
    assert (tmp_path / "p__input.png").exists()
    assert (tmp_path / "p__output.png").exists()


def test_render_rgb_layer(tmp_path: Path) -> None:
    img = np.zeros((6, 6, 3), dtype=np.uint8)
    layer = DiagnosticLayer(name="normals", kind=RGB, input=img, output=img)
    _render_layer(layer, tmp_path, "pid")
    assert (tmp_path / "pid__input.png").read_bytes().startswith(b"\x89PNG")


def test_render_overlay_layer_writes_json(tmp_path: Path) -> None:
    layer = DiagnosticLayer(
        name="vp",
        kind=OVERLAY,
        input={"points": [[1, 2]]},
        output={"points": [[3, 4]]},
    )
    _render_layer(layer, tmp_path, "pid")
    payload = json.loads((tmp_path / "pid.json").read_text(encoding="utf-8"))
    assert payload["input"]["points"] == [[1, 2]]
    assert payload["output"]["points"] == [[3, 4]]


# edge metric exposes diagnostics consistent with its score (heavy)


def _pidinet_available() -> bool:
    from gconbench.utils.paths import external_root

    return (external_root() / "clones" / "pidinet" / "models" / "pidinet.py").exists()


@pytest.mark.heavy
@pytest.mark.skipif(not _pidinet_available(), reason="PiDiNet clone not present")
def test_pidinet_render_diagnostics_matches_score(synthetic_pair) -> None:
    from gconbench.metrics.edges import PiDiNetEdgeConsistency

    metric = PiDiNetEdgeConsistency(device="cpu")
    assert isinstance(metric, SupportsDiagnostics)

    res = metric(synthetic_pair)
    bundle = metric.render_diagnostics(synthetic_pair)
    assert len(bundle.layers) == 1
    layer = bundle.layers[0]
    assert layer.kind == HEATMAP and layer.normalize == NORM_FIXED01

    e_a = np.asarray(layer.input, dtype=np.float32)
    e_b = np.asarray(layer.output, dtype=np.float32)
    assert e_a.ndim == 2 and e_b.ndim == 2
    # synthetic_pair is square same-size, so the score is a plain MAE of the maps.
    mae = float(np.abs(e_a - e_b).mean())
    assert abs(mae - res.value) < 1e-3
