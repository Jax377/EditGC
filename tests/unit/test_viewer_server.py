"""Tests for the viewer HTTP server.

Path-traversal guard is the security-critical surface and gets the most
attention. Route dispatch is also tested so refactors that drop a route
fail loudly.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from gconbench.viewer import server as srv
from gconbench.viewer.server import (
    ViewerHandler,
    compute_delta,
    render_colormap_png,
    render_diff,
    safe_join,
)

# path traversal guard


def test_safe_join_allows_in_tree_file(tmp_path: Path) -> None:
    (tmp_path / "raw").mkdir()
    target = tmp_path / "raw" / "ok.png"
    target.write_bytes(b"\x89PNG\r\n")
    out = safe_join(tmp_path, "raw/ok.png")
    assert out == target.resolve()


def test_safe_join_rejects_parent_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / "secret.txt"
    outside.write_text("nope")
    try:
        assert safe_join(tmp_path, "../secret.txt") is None
        assert safe_join(tmp_path, "..\\secret.txt") is None
        assert safe_join(tmp_path, "raw/../../secret.txt") is None
    finally:
        outside.unlink()


def test_safe_join_rejects_percent_encoded_traversal(tmp_path: Path) -> None:
    from urllib.parse import unquote

    root = tmp_path / "images"
    root.mkdir()
    (tmp_path / "secret").write_text("outside")
    assert safe_join(root, "..%2Fsecret") is None
    assert safe_join(root, unquote("..%2Fsecret")) is None


def test_safe_join_rejects_absolute_path(tmp_path: Path) -> None:
    assert safe_join(tmp_path, "/etc/passwd") is None


def test_safe_join_rejects_missing_file(tmp_path: Path) -> None:
    assert safe_join(tmp_path, "does_not_exist.png") is None


def test_safe_join_rejects_directory(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    assert safe_join(tmp_path, "sub") is None


# route dispatcher


def test_routes_cover_expected_paths() -> None:
    """Every documented route must be present in the dispatcher."""
    routes = srv._wire_routes()
    patterns = [r.pattern for r, _ in routes]
    assert any(p == r"^/$" for p in patterns)
    assert any("static" in p for p in patterns)
    assert any("api/manifest" in p for p in patterns)
    assert any("api/diff" in p and "png" in p for p in patterns)
    assert any("api/diff" in p and "json" in p for p in patterns)
    assert any("preview" in p for p in patterns)
    assert any("/data/" in p for p in patterns)


@pytest.mark.parametrize(
    "path,should_match",
    [
        ("/", True),
        ("/static/viewer.js", True),
        ("/api/manifest", True),
        ("/api/manifest/", False),
        ("/preview/abc12345.jpg", True),
        ("/preview/" + "a" * 64 + ".jpg", True),
        ("/preview/abc.jpg", False),
        ("/preview/abc12345.png", False),
        ("/data/raw/foo.png", True),
        ("/api/diff/088104e0cf6e23d9.png", True),
        ("/api/diff/088104e0cf6e23d9.json", True),
        ("/api/diff/bad-id.png", False),
    ],
)
def test_route_matching(path: str, should_match: bool) -> None:
    routes = srv._wire_routes()
    matched = any(p.match(path) for p, _ in routes)
    assert matched == should_match


# regeneration flags


def test_regen_flag_routes_present() -> None:
    get_patterns = [r.pattern for r, _ in srv._wire_routes()]
    post_patterns = [r.pattern for r, _ in srv._wire_post_routes()]
    assert any("api/regen_flags" in p for p in get_patterns)
    assert any("api/regen_flag$" in p for p in post_patterns)


def test_regen_flag_store_roundtrip(tmp_path: Path) -> None:
    # The regen flags and the Audit B verdicts share one {key: record} store
    # implementation (_read/_write_json_store); this exercises it via the regen path.
    p = tmp_path / "regen_flags.json"
    assert srv._read_json_store(p) == {}  # missing file -> empty
    srv._write_json_store(p, {"pid1": {"reason": "bad"}})
    assert srv._read_json_store(p) == {"pid1": {"reason": "bad"}}
    # A corrupt store never crashes the viewer; it reads as empty.
    p.write_text("{not json", encoding="utf-8")
    assert srv._read_json_store(p) == {}


# Audit B queue


def test_audit_routes_present() -> None:
    get_patterns = [r.pattern for r, _ in srv._wire_routes()]
    post_patterns = [r.pattern for r, _ in srv._wire_post_routes()]
    assert any("api/audit_queue" in p for p in get_patterns)
    assert any("api/audit_notes" in p for p in get_patterns)
    assert any("api/audit_note$" in p for p in post_patterns)


def test_audit_note_store_survives_atomic_replace(tmp_path: Path) -> None:
    """Verdicts are the raw material of the failure cards, so they must persist.

    Keyed by metric AND pair: the same control pair is queued by several metrics
    and each carries its own verdict, so a pair-only key would overwrite them.
    """
    p = tmp_path / "_auditB" / "notes.json"
    srv._write_json_store(p, {"met3r_consistency::abc": {"locus": "comparator"}})
    srv._write_json_store(
        p,
        {
            **srv._read_json_store(p),
            "neurvps_vp_consistency::abc": {"locus": "estimator"},
        },
    )
    store = srv._read_json_store(p)
    assert store["met3r_consistency::abc"]["locus"] == "comparator"
    assert store["neurvps_vp_consistency::abc"]["locus"] == "estimator"


# bind safety


def test_run_server_refuses_public_bind(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="localhost-only"):
        srv.run_server(
            {"run_id": "x", "scenes": [], "preset_meta": {}, "provider_ids": []},
            run_id="x",
            preview_cache=tmp_path,
            host="0.0.0.0",
            port=0,
            open_browser=False,
        )


# diff rendering


def test_compute_delta_produces_uint8_array_and_stats(tmp_path: Path) -> None:
    from PIL import Image

    src = tmp_path / "src.png"
    out = tmp_path / "out.png"
    Image.new("RGB", (16, 16), (10, 20, 30)).save(src, format="PNG")
    Image.new("RGB", (32, 32), (12, 22, 32)).save(out, format="PNG")  # +2 each channel

    delta, stats = compute_delta(src, out)
    assert delta.dtype == np.uint8
    assert delta.shape == (32, 32)
    assert (delta == 2).all()
    # Constant delta of 2 over all pixels.
    assert stats["max"] == 2.0
    assert stats["mean"] == 2.0
    assert stats["width"] == 32
    assert stats["height"] == 32


def test_compute_delta_resizes_with_nearest_neighbor(tmp_path: Path) -> None:
    """At non-integer upscale, NN is the correct choice (bilinear would mix pixels
    and produce non-zero deltas where source == upscaled output)."""
    from PIL import Image

    src = tmp_path / "src.png"
    out = tmp_path / "out.png"
    img = Image.new("RGB", (60, 40), (50, 100, 150))
    img.save(src, format="PNG")
    upscaled = img.resize((192, 128), Image.Resampling.NEAREST)
    upscaled.save(out, format="PNG")

    delta, stats = compute_delta(src, out)
    assert stats["max"] == 0.0
    assert stats["mean"] == 0.0
    assert delta.max() == 0


def test_render_colormap_png_returns_valid_png() -> None:
    delta = np.array([[0, 50, 100, 200, 255]] * 4, dtype=np.uint8)
    png = render_colormap_png(delta, clip_threshold=255.0)
    assert png.startswith(b"\x89PNG")


def test_render_colormap_png_at_different_clips_differ() -> None:
    """The whole point of the percentile clip: same delta, different clip
    produces visibly different output. Equal-clip calls produce identical
    bytes (determinism)."""
    delta = np.tile(np.arange(0, 256, dtype=np.uint8), (32, 1))  # 0..255 gradient

    png_full = render_colormap_png(delta, clip_threshold=255.0)
    png_p50 = render_colormap_png(delta, clip_threshold=100.0)
    png_full2 = render_colormap_png(delta, clip_threshold=255.0)

    assert png_full != png_p50, "different clip should produce different bytes"
    assert png_full == png_full2, "same clip should be deterministic"


def test_render_colormap_png_saturates_above_clip() -> None:
    """Pixels with delta >= clip_threshold map to the colormap top (Turbo red)."""
    # Two flat delta arrays: one all-50, one all-200. With clip=100, both
    # should map to LUT[125] and LUT[max], respectively. The all-200 one
    # must saturate at LUT[255] since it's above clip.
    delta_50 = np.full((8, 8), 50, dtype=np.uint8)
    delta_200 = np.full((8, 8), 200, dtype=np.uint8)
    delta_above = np.full((8, 8), 255, dtype=np.uint8)

    png_50 = render_colormap_png(delta_50, clip_threshold=100.0)
    png_200 = render_colormap_png(delta_200, clip_threshold=100.0)
    png_above = render_colormap_png(delta_above, clip_threshold=100.0)

    # 200 is above clip=100, so it saturates exactly like 255.
    assert png_200 == png_above
    # 50 is below the clip ceiling, distinct color.
    assert png_50 != png_200


def test_render_colormap_png_handles_zero_clip_safely() -> None:
    """Defensive: clip_threshold < 1 should not divide by zero."""
    delta = np.array([[0, 1, 2]], dtype=np.uint8)
    png_zero = render_colormap_png(delta, clip_threshold=0.0)
    png_one = render_colormap_png(delta, clip_threshold=1.0)
    # Both clamp to 1.0, so identical output.
    assert png_zero == png_one


def test_render_diff_backcompat_still_works(tmp_path: Path) -> None:
    """The deprecated shim still produces the (path, stats) tuple it always did."""
    from PIL import Image

    src = tmp_path / "src.png"
    out = tmp_path / "out.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(src, format="PNG")
    Image.new("RGB", (8, 8), (15, 25, 35)).save(out, format="PNG")
    tmp_png, stats = render_diff(src, out)
    assert tmp_png.exists()
    assert tmp_png.suffix == ".tmp"
    assert stats["max"] == 5.0


def test_handler_has_required_class_attrs() -> None:
    """Smoke that the handler class declares the attributes the route
    callbacks rely on, so a missing attribute fails import / class-init rather
    than at first request."""
    for attr in (
        "manifest_json",
        "manifest_dict",
        "static_root",
        "preview_cache",
        "diff_cache",
        "pair_index",
        "routes",
    ):
        assert hasattr(ViewerHandler, attr), f"ViewerHandler missing {attr}"


def test_static_root_points_at_bundled_assets() -> None:
    assert ViewerHandler.static_root.name == "static"
    assert (ViewerHandler.static_root / "index.html").exists()


def test_url_regex_for_pair_id_accepts_real_pair_id() -> None:
    """pair_ids are short hex strings (see pair_builder.cell_pair_id)."""
    routes = srv._wire_routes()
    diff_route = next(r for r, _ in routes if "/api/diff/" in r.pattern and "png" in r.pattern)
    assert diff_route.match("/api/diff/088104e0cf6e23d9.png")
    assert isinstance(diff_route, re.Pattern)


def test_compute_delta_cuts_an_aligned_input_to_its_crop(tmp_path: Path) -> None:
    """An aligned cell (input.crop) is diffed on the crop, as the metrics read it: a
    service that cut 4 columns per side and returned the rest is then an exact match."""
    from PIL import Image

    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(40, 60, 3), dtype=np.uint8)
    src = tmp_path / "src.png"
    out = tmp_path / "out.png"
    Image.fromarray(arr).save(src, format="PNG")
    Image.fromarray(arr[:, 4:56]).save(out, format="PNG")

    _, uncropped = compute_delta(src, out)
    delta, stats = compute_delta(src, out, crop=(4, 0, 56, 40))
    assert uncropped["max"] > 0
    assert stats["max"] == 0.0
    assert delta.shape == (40, 52)


def test_compute_delta_resamples_a_boxed_output_as_the_loader_does(tmp_path: Path) -> None:
    """An exactly aligned cell (output.resample_box) is diffed on the resampled output,
    as the metrics read it."""
    from PIL import Image

    rng = np.random.default_rng(1)
    arr = rng.integers(0, 256, size=(40, 60, 3), dtype=np.uint8)
    src = tmp_path / "src.png"
    out = tmp_path / "out.png"
    Image.fromarray(arr).save(src, format="PNG")
    Image.fromarray(arr).save(out, format="PNG")
    box = (0.0, 0.34375, 60.0, 39.65625)

    plain, _ = compute_delta(src, out, crop=(0, 1, 60, 39))
    boxed, stats = compute_delta(src, out, crop=(0, 1, 60, 39), out_box=box)
    want_out = np.asarray(
        Image.fromarray(arr).resize((60, 40), Image.Resampling.LANCZOS, box=box), dtype=np.int16
    )
    want_src = np.asarray(
        Image.fromarray(arr[1:39]).resize((60, 40), Image.Resampling.NEAREST), dtype=np.int16
    )
    assert boxed.shape == plain.shape == (40, 60)
    assert np.array_equal(boxed, np.abs(want_out - want_src).max(axis=2).astype(np.uint8))
    assert not np.array_equal(boxed, plain)
    assert stats["width"] == 60 and stats["height"] == 40
