"""End-to-end smoke test: launch the viewer server, hit endpoints, verify shapes.

Marked ``integration`` because it spins up a real HTTP server (on a free port,
127.0.0.1 only) and round-trips real bytes through it. Still hermetic: no
network calls, no external manifests, no GPU.
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest
from PIL import Image

from gconbench.data.manifest import write_manifest
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.viewer import previews
from gconbench.viewer.manifest_builder import build, read_failures
from gconbench.viewer.server import (
    ViewerHandler,
    _build_pair_index,
    _serialize_manifest,
    _wire_routes,
)

_HEX_A = "a" * 64
_HEX_B = "b" * 64
_HEX_C = "c" * 64


pytestmark = pytest.mark.integration


@pytest.fixture
def fake_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Build a minimal data tree + manifest under a temp ``data_root``."""
    data_root = tmp_path / "data"
    runs_root = tmp_path / "runs"
    data_root.mkdir()
    runs_root.mkdir()
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data_root))
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(runs_root))

    # Source image.
    (data_root / "raw").mkdir()
    src_path = data_root / "raw" / "scene_A.png"
    Image.new("RGB", (60, 40), (30, 80, 120)).save(src_path, format="PNG")

    # Output image (3.2x NN upscale, same content as source).
    out_dir = data_root / "generated" / "test_run"
    out_dir.mkdir(parents=True)
    out_path = out_dir / "scene_A__id.png"
    src_img = Image.open(src_path).resize((192, 128), Image.Resampling.NEAREST)
    src_img.save(out_path, format="PNG")

    # Compute real sha256s so the schema accepts them.
    from gconbench.utils.hashing import sha256_file

    src_sha = sha256_file(src_path)
    out_sha = sha256_file(out_path)

    pair = CanonicalPair(
        pair_id="abc123def",
        source_id="user_seed_inputs",
        source_version="v1",
        pair_kind="model_edit",
        input=ImageRef(
            path="raw/scene_A.png",
            sha256=src_sha,
            height=40,
            width=60,
            channels=3,
            colorspace="sRGB",
        ),
        output=ImageRef(
            path="generated/test_run/scene_A__id.png",
            sha256=out_sha,
            height=128,
            width=192,
            channels=3,
            colorspace="sRGB",
        ),
        geometry=Geometry(),
        license="model-output|input:user-supplied",
        provenance={
            "preset_name": "identity_passthrough",
            "preset_category": "calibration",
            "preset_intensity": "low",
            "preset_expected_band": "none",
            "prompt_text": "Return the input unchanged.",
            "provider_id": "mock",
            "provider_version": "mock/v0",
            "sample_idx": "0",
        },
    )

    manifest_path = runs_root / "test_run" / "manifest.jsonl"
    manifest_path.parent.mkdir()
    write_manifest(manifest_path, [pair])

    return {
        "data_root": data_root,
        "runs_root": runs_root,
        "manifest_path": manifest_path,
        "pair": pair,
        "src_sha": src_sha,
        "out_sha": out_sha,
    }


@pytest.fixture
def fake_run_two_providers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """One input, one preset, TWO providers with visually distinct outputs.

    prov_a renders solid red, prov_b solid green, so a test can assert by
    canvas pixels which provider's image the viewer actually shows.
    """
    data_root = tmp_path / "data"
    runs_root = tmp_path / "runs"
    data_root.mkdir()
    runs_root.mkdir()
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data_root))
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(runs_root))

    (data_root / "raw").mkdir()
    src_path = data_root / "raw" / "scene_A.png"
    Image.new("RGB", (60, 40), (30, 80, 120)).save(src_path, format="PNG")

    out_dir = data_root / "generated" / "test_run"
    out_dir.mkdir(parents=True)
    out_a = out_dir / "scene_A__prov_a.png"
    out_b = out_dir / "scene_A__prov_b.png"
    Image.new("RGB", (192, 128), (200, 30, 30)).save(out_a, format="PNG")
    Image.new("RGB", (192, 128), (30, 200, 30)).save(out_b, format="PNG")

    from gconbench.utils.hashing import sha256_file

    src_sha = sha256_file(src_path)

    def _pair(pair_id: str, out_path: Path, provider: str) -> CanonicalPair:
        return CanonicalPair(
            pair_id=pair_id,
            source_id="user_seed_inputs",
            source_version="v1",
            pair_kind="model_edit",
            input=ImageRef(
                path="raw/scene_A.png",
                sha256=src_sha,
                height=40,
                width=60,
                channels=3,
                colorspace="sRGB",
            ),
            output=ImageRef(
                path=f"generated/test_run/{out_path.name}",
                sha256=sha256_file(out_path),
                height=128,
                width=192,
                channels=3,
                colorspace="sRGB",
            ),
            geometry=Geometry(),
            license="model-output|input:user-supplied",
            provenance={
                "preset_name": "identity_passthrough",
                "preset_category": "calibration",
                "preset_intensity": "low",
                "preset_expected_band": "none",
                "prompt_text": "Return the input unchanged.",
                "provider_id": provider,
                "provider_version": f"{provider}/v0",
                "sample_idx": "0",
            },
        )

    pairs = [
        _pair("aaa111", out_a, "prov_a"),
        _pair("bbb222", out_b, "prov_b"),
    ]
    manifest_path = runs_root / "test_run" / "manifest.jsonl"
    manifest_path.parent.mkdir()
    write_manifest(manifest_path, pairs)
    return {
        "data_root": data_root,
        "runs_root": runs_root,
        "manifest_path": manifest_path,
        "src_sha": src_sha,
    }


def _start_server(
    fake_run: dict,
    layers_available: dict | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread, str]:
    from gconbench.data.manifest import read_manifest

    pairs = list(read_manifest(fake_run["manifest_path"]))
    failures = read_failures(fake_run["manifest_path"].parent / "failures.jsonl")
    manifest = build(pairs, failures, run_id="test_run", layers_available=layers_available)

    preview_dir = previews.cache_dir_for_run(fake_run["runs_root"], "test_run")
    previews.ensure(pairs, preview_dir)

    ViewerHandler.manifest_dict = manifest
    ViewerHandler.run_id = "test_run"
    ViewerHandler.preview_cache = preview_dir
    ViewerHandler.diff_cache = fake_run["runs_root"] / "test_run" / "viewer_cache" / "diffs"
    ViewerHandler.diff_cache.mkdir(parents=True, exist_ok=True)
    ViewerHandler.diag_cache = fake_run["runs_root"] / "test_run" / "viewer_cache" / "diagnostics"
    ViewerHandler.diag_cache.mkdir(parents=True, exist_ok=True)
    ViewerHandler.pair_index = _build_pair_index(manifest)
    ViewerHandler.manifest_json = _serialize_manifest(manifest)
    ViewerHandler.routes = _wire_routes()

    server = ThreadingHTTPServer(("127.0.0.1", 0), ViewerHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, thread, f"http://{host}:{port}"


def _get(url: str) -> tuple[int, bytes, dict[str, str]]:
    with urllib.request.urlopen(url, timeout=5) as resp:
        return resp.status, resp.read(), dict(resp.headers)


def test_smoke_manifest_endpoint(fake_run: dict) -> None:
    server, _thread, base = _start_server(fake_run)
    try:
        status, body, headers = _get(f"{base}/api/manifest")
        assert status == 200
        assert "application/json" in headers["Content-Type"]
        manifest = json.loads(body)
        assert manifest["run_id"] == "test_run"
        assert len(manifest["scenes"]) == 1
        scene = manifest["scenes"][0]
        assert scene["item_id"] == "raw/scene_A.png"
        assert len(scene["cells"]) == 1
        assert scene["cells"][0]["preset_name"] == "identity_passthrough"
        assert scene["cells"][0]["pair_id"] == "abc123def"
        # No backreferences leak into the JSON.
        assert "_scene" not in scene["cells"][0]
        # Metrics blocks are present (empty here: no eval CSV joined).
        assert "metric_info" in manifest
        assert "pidinet_edge_consistency" in manifest["metric_info"]
        assert manifest["set_metrics"] == {}
        assert manifest["layers_available"] == {}
        assert scene["cells"][0]["metrics"] == {}
    finally:
        server.shutdown()


def test_smoke_diagnostics_route(fake_run: dict) -> None:
    """A precomputed diagnostic PNG is served; an absent one 404s."""
    server, _thread, base = _start_server(fake_run)
    try:
        # Write a fake precomputed heatmap for the edge layer.
        layer_dir = ViewerHandler.diag_cache / "pidinet_edge_consistency" / "edges"
        layer_dir.mkdir(parents=True, exist_ok=True)
        for which in ("input", "output"):
            Image.new("RGB", (8, 8), (10, 20, 30)).save(layer_dir / f"abc123def__{which}.png")

        s, body, h = _get(
            f"{base}/api/diagnostics/pidinet_edge_consistency/edges/abc123def__input.png"
        )
        assert s == 200
        assert h["Content-Type"] == "image/png"
        assert body.startswith(b"\x89PNG")

        # Overlay layers are served as JSON (image-space vectors).
        ov_dir = ViewerHandler.diag_cache / "geocalib_camera_drift" / "horizon"
        ov_dir.mkdir(parents=True, exist_ok=True)
        (ov_dir / "abc123def.json").write_text(
            json.dumps({"input": {"lines": [[0, 0, 1, 1]]}, "output": {"lines": []}}),
            encoding="utf-8",
        )
        so, ovbody, ovh = _get(
            f"{base}/api/diagnostics/geocalib_camera_drift/horizon/abc123def.json"
        )
        assert so == 200
        assert "application/json" in ovh["Content-Type"]
        assert json.loads(ovbody)["input"]["lines"] == [[0, 0, 1, 1]]

        # A metric/layer that was never precomputed -> 404.
        req = urllib.request.Request(
            f"{base}/api/diagnostics/depth_anything_v2_consistency/depth/abc123def__input.png"
        )
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req, timeout=5)
        assert ei.value.code == 404
    finally:
        server.shutdown()


def test_smoke_data_route_serves_image(fake_run: dict) -> None:
    server, _thread, base = _start_server(fake_run)
    try:
        status, body, headers = _get(f"{base}/data/raw/scene_A.png")
        assert status == 200
        assert headers["Content-Type"] == "image/png"
        assert body.startswith(b"\x89PNG")
    finally:
        server.shutdown()


def test_smoke_data_route_blocks_traversal(fake_run: dict) -> None:
    server, _thread, base = _start_server(fake_run)
    try:
        # File exists outside data_root; the guard must refuse.
        outside = fake_run["data_root"].parent / "secret.txt"
        outside.write_text("nope")
        try:
            req = urllib.request.Request(f"{base}/data/../secret.txt")
            with pytest.raises(urllib.error.HTTPError) as ei:
                urllib.request.urlopen(req, timeout=5)
            assert ei.value.code == 404
        finally:
            outside.unlink()
    finally:
        server.shutdown()


def test_smoke_preview_endpoint(fake_run: dict) -> None:
    server, _thread, base = _start_server(fake_run)
    try:
        status, body, headers = _get(f"{base}/preview/{fake_run['src_sha']}.jpg")
        assert status == 200
        assert headers["Content-Type"] == "image/jpeg"
        # JPEG SOI marker.
        assert body.startswith(b"\xff\xd8\xff")
    finally:
        server.shutdown()


def test_smoke_diff_endpoint(fake_run: dict) -> None:
    server, _thread, base = _start_server(fake_run)
    try:
        # PNG + stats round trip.
        s1, body, h1 = _get(f"{base}/api/diff/abc123def.png")
        assert s1 == 200
        assert h1["Content-Type"] == "image/png"
        assert body.startswith(b"\x89PNG")

        s2, body2, _h2 = _get(f"{base}/api/diff/abc123def.json")
        assert s2 == 200
        stats = json.loads(body2)
        assert "mean" in stats and "p95" in stats
        # We constructed input == NN-upscaled output, so abs delta is 0.
        assert stats["max"] == 0.0
    finally:
        server.shutdown()


def test_smoke_diff_accepts_clip_query_param(fake_run: dict) -> None:
    """``/api/diff/{pair}.png?clip=N`` returns 200 for any P in [50,100],
    falls back to clip=100 on invalid input. Cached delta (.npy) reuses
    across clips."""
    server, _thread, base = _start_server(fake_run)
    try:
        for clip in (50, 75, 95, 99, 100):
            status, body, _ = _get(f"{base}/api/diff/abc123def.png?clip={clip}")
            assert status == 200, f"clip={clip} returned {status}"
            assert body.startswith(b"\x89PNG"), f"clip={clip} not a PNG"

        # Invalid clip values fall through to a 200 (default 100), not 500.
        status, body, _ = _get(f"{base}/api/diff/abc123def.png?clip=bogus")
        assert status == 200
        assert body.startswith(b"\x89PNG")

        # The .npy cache should exist now and the .json stats.
        diff_cache = ViewerHandler.diff_cache
        assert (diff_cache / "abc123def.npy").exists()
        assert (diff_cache / "abc123def.json").exists()
    finally:
        server.shutdown()


def test_smoke_concurrent_diff_requests_do_not_race(fake_run: dict) -> None:
    """Browser fires /api/diff/{pair}.png and /api/diff/{pair}.json in parallel.

    Pre-fix: both threads raced to render + rename the same tmp file. On
    Windows the loser hit PermissionError -> 500, blanking the user's diff
    view. Post-fix: per-pair_id lock + double-checked existence.

    We simulate by clearing the cache and firing N concurrent requests.
    """
    import concurrent.futures

    server, _thread, base = _start_server(fake_run)
    try:
        # Wipe the diff cache so every request goes through the cold path.
        cache = ViewerHandler.diff_cache
        for f in cache.glob("*"):
            if f.is_file():
                f.unlink()

        urls = [
            f"{base}/api/diff/abc123def.png",
            f"{base}/api/diff/abc123def.json",
            f"{base}/api/diff/abc123def.png",
            f"{base}/api/diff/abc123def.json",
            f"{base}/api/diff/abc123def.png",
            f"{base}/api/diff/abc123def.json",
        ]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(urls)) as ex:
            futures = [ex.submit(_get, url) for url in urls]
            results = [f.result() for f in futures]

        statuses = [s for s, _, _ in results]
        assert all(s == 200 for s in statuses), f"some concurrent diff requests failed: {statuses}"
        # No leftover tmp files in the cache dir.
        leftover = list(cache.glob("*.tmp"))
        assert leftover == [], f"leftover tmp files: {leftover}"
    finally:
        server.shutdown()


def test_smoke_overlay_vectors_render_in_slider_and_compare(fake_run: dict) -> None:
    """Overlay-kind layers (horizon, up-field, VP rays) must draw their vectors
    in BOTH compare and slider mode.

    Regression test for the slider-mode overlay gap: drawCompare drew the
    vectors, drawSlider drew nothing (layer toggle active, RGB underneath, no
    vectors). Slider clipping semantics: output vectors only left of the
    slider line, input vectors only right of it.

    Skipped when Playwright's chromium is not installed.
    """
    playwright_api = pytest.importorskip("playwright.sync_api")

    layers_available = {
        "geocalib_camera_drift": {"horizon": {"kind": "overlay", "label": "Horizon"}}
    }
    server, _thread, base = _start_server(fake_run, layers_available=layers_available)
    try:
        ov_dir = ViewerHandler.diag_cache / "geocalib_camera_drift" / "horizon"
        ov_dir.mkdir(parents=True, exist_ok=True)
        # Horizontal mid-image lines spanning the full width, in each side's
        # native pixel coords (input 60x40, output 192x128), so some segment
        # falls on every horizontal stretch of the canvas at fit zoom.
        (ov_dir / "abc123def.json").write_text(
            json.dumps(
                {
                    "input": {"lines": [[0, 20, 60, 20]], "width": 60, "height": 40},
                    "output": {"lines": [[0, 64, 192, 64]], "width": 192, "height": 128},
                }
            ),
            encoding="utf-8",
        )

        # Counts pixels matching the overlay stroke colour #ffd166 (255,209,102)
        # within an x-fraction band of a canvas. Tolerances absorb antialiasing.
        scan_js = """([sel, x0frac, x1frac]) => {
            const c = document.querySelector(sel);
            const ctx = c.getContext('2d');
            const w = c.width, h = c.height;
            const img = ctx.getImageData(0, 0, w, h).data;
            const x0 = Math.floor(w * x0frac), x1 = Math.ceil(w * x1frac);
            let n = 0;
            for (let y = 0; y < h; y++) {
                for (let x = x0; x < x1; x++) {
                    const i = (y * w + x) * 4;
                    const r = img[i], g = img[i + 1], b = img[i + 2], a = img[i + 3];
                    if (a > 200 && r > 230 && g > 170 && g < 235 && b > 70 && b < 140) n++;
                }
            }
            return n;
        }"""

        with playwright_api.sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
            except Exception as e:
                pytest.skip(f"chromium unavailable: {e}")
            page = browser.new_context(viewport={"width": 1200, "height": 800}).new_page()
            page.goto(f"{base}/", wait_until="networkidle")
            page.evaluate(
                "async () => { const m = await import('/static/viewer.js'); window.__state = m.state; }"
            )
            page.wait_for_function(
                "() => window.__state && window.__state.bitmaps.input"
                " && window.__state.bitmaps.input.status === 'loaded'"
            )

            # Slider mode + activate the overlay layer via its toggle.
            page.keyboard.press("2")
            page.click('#layer-tabs button[data-key="geocalib_camera_drift/horizon"]')
            page.wait_for_function(
                "() => window.__state.diag.overlays.get("
                "'geocalib_camera_drift/horizon::abc123def')?.status === 'loaded'"
            )

            # Output vectors appear on canvas-b, left of the slider (pct=0.5).
            page.wait_for_function(scan_js, arg=["#canvas-b", 0.0, 0.48], timeout=5000)
            # ... and nowhere right of it.
            assert page.evaluate(scan_js, ["#canvas-b", 0.52, 1.0]) == 0
            # Input vectors appear on canvas-a, right of the slider only.
            assert page.evaluate(scan_js, ["#canvas-a", 0.52, 1.0]) > 0
            assert page.evaluate(scan_js, ["#canvas-a", 0.0, 0.48]) == 0

            # Compare mode still draws both overlays (one per half) on canvas-a.
            page.keyboard.press("1")
            page.wait_for_function(scan_js, arg=["#canvas-a", 0.0, 0.48], timeout=5000)
            assert page.evaluate(scan_js, ["#canvas-a", 0.52, 1.0]) > 0

            browser.close()
    finally:
        server.shutdown()


def test_smoke_stale_layer_load_does_not_poison_cache(fake_run: dict) -> None:
    """Switching layers while a diagnostic load is in flight must not blank the
    layer permanently.

    Regression test for the cache-poisoning bug: the post-fetch stale check in
    layers.js returned WITHOUT filling the slot, leaving it cached at status
    'loading' forever; the has(key) entry guard then blocked every retry, so
    the layer showed bare RGB / placeholder for that pair until a full page
    reload. Here we hold the overlay response, make the load stale by
    switching to RGB mid-flight, release it, then revisit the layer and assert
    the vectors render.

    Skipped when Playwright's chromium is not installed.
    """
    playwright_api = pytest.importorskip("playwright.sync_api")

    layers_available = {
        "geocalib_camera_drift": {"horizon": {"kind": "overlay", "label": "Horizon"}}
    }
    server, _thread, base = _start_server(fake_run, layers_available=layers_available)
    try:
        ov_dir = ViewerHandler.diag_cache / "geocalib_camera_drift" / "horizon"
        ov_dir.mkdir(parents=True, exist_ok=True)
        (ov_dir / "abc123def.json").write_text(
            json.dumps(
                {
                    "input": {"lines": [[0, 20, 60, 20]], "width": 60, "height": 40},
                    "output": {"lines": [[0, 64, 192, 64]], "width": 192, "height": 128},
                }
            ),
            encoding="utf-8",
        )

        scan_js = """([sel]) => {
            const c = document.querySelector(sel);
            const ctx = c.getContext('2d');
            const img = ctx.getImageData(0, 0, c.width, c.height).data;
            let n = 0;
            for (let i = 0; i < img.length; i += 4) {
                if (img[i + 3] > 200 && img[i] > 230 && img[i + 1] > 170
                    && img[i + 1] < 235 && img[i + 2] > 70 && img[i + 2] < 140) n++;
            }
            return n;
        }"""

        with playwright_api.sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
            except Exception as e:
                pytest.skip(f"chromium unavailable: {e}")
            page = browser.new_context(viewport={"width": 1200, "height": 800}).new_page()

            held: list = []
            page.route("**/api/diagnostics/**", lambda route: held.append(route))

            page.goto(f"{base}/", wait_until="networkidle")
            page.evaluate(
                "async () => { const m = await import('/static/viewer.js'); window.__state = m.state; }"
            )
            page.wait_for_function(
                "() => window.__state && window.__state.bitmaps.input"
                " && window.__state.bitmaps.input.status === 'loaded'"
            )

            # Start the overlay load; the route holds its response in flight.
            page.click('#layer-tabs button[data-key="geocalib_camera_drift/horizon"]')
            for _ in range(100):
                if held:
                    break
                page.wait_for_timeout(50)
            assert held, "overlay request never reached the held route"

            # Make the in-flight load stale, then release the response.
            page.click('#layer-tabs button[data-key="rgb"]')
            held[0].continue_()

            # The slot must still be populated (this is the regression point:
            # pre-fix it stayed at status 'loading' with null payloads).
            page.wait_for_function(
                "() => window.__state.diag.overlays.get("
                "'geocalib_camera_drift/horizon::abc123def')?.status === 'loaded'",
                timeout=5000,
            )

            # Revisiting the layer must render the vectors from the cached slot.
            page.click('#layer-tabs button[data-key="geocalib_camera_drift/horizon"]')
            page.wait_for_function(scan_js, arg=["#canvas-a"], timeout=5000)

            browser.close()
    finally:
        server.shutdown()


def test_smoke_multi_provider_cells_render_their_own_image(
    fake_run_two_providers: dict,
) -> None:
    """Two providers, same preset: each cell must render ITS image.

    Regression test for the preset_name-keyed bitmap cache: both cells shared
    one cache slot, so selecting provider A's cell rendered provider B's image
    next to A's metrics and metadata. Cells are now keyed by pair_id.

    Skipped when Playwright's chromium is not installed.
    """
    playwright_api = pytest.importorskip("playwright.sync_api")
    server, _thread, base = _start_server(fake_run_two_providers)
    try:
        pixel_js = """([xf, yf]) => {
            const c = document.querySelector('#canvas-a');
            const ctx = c.getContext('2d');
            const d = ctx.getImageData(
                Math.floor(c.width * xf), Math.floor(c.height * yf), 1, 1).data;
            return [d[0], d[1], d[2]];
        }"""

        with playwright_api.sync_playwright() as p:
            try:
                browser = p.chromium.launch(headless=True)
            except Exception as e:
                pytest.skip(f"chromium unavailable: {e}")
            page = browser.new_context(viewport={"width": 1200, "height": 800}).new_page()
            page.goto(f"{base}/", wait_until="networkidle")
            page.evaluate(
                "async () => { const m = await import('/static/viewer.js');"
                " window.__m = m; window.__state = m.state; }"
            )
            # Pre-fix the preset-keyed map held ONE slot for the two cells.
            page.wait_for_function(
                "() => { const v = [...window.__state.bitmaps.cells.values()];"
                " return v.length === 2 && v.every(s => s.preview || s.full); }",
                timeout=5000,
            )

            # Cells sort by provider within the preset: idx 0 = prov_a (red).
            page.wait_for_function(
                f"(arg) => {{ const px = ({pixel_js})(arg); return px[0] > 150 && px[1] < 100; }}",
                arg=[0.75, 0.5],
                timeout=5000,
            )
            # Switch to prov_b's cell: the right half must turn green.
            page.evaluate("() => window.__m.selectPreset(1)")
            page.wait_for_function(
                f"(arg) => {{ const px = ({pixel_js})(arg); return px[1] > 150 && px[0] < 100; }}",
                arg=[0.75, 0.5],
                timeout=5000,
            )
            browser.close()
    finally:
        server.shutdown()


def test_smoke_root_serves_index(fake_run: dict) -> None:
    server, _thread, base = _start_server(fake_run)
    try:
        status, body, headers = _get(f"{base}/")
        assert status == 200
        assert "text/html" in headers["Content-Type"]
        assert b"<title>GConBench Viewer" in body
        # All JS modules referenced exist as endpoints.
        for name in (
            "viewer.js",
            "viewport.js",
            "modes.js",
            "sidebar.js",
            "bookmarks.js",
            "layers.js",
            "metrics.js",
            "dock.js",
            "viewer.css",
        ):
            s, _, _ = _get(f"{base}/static/{name}")
            assert s == 200, name
    finally:
        server.shutdown()


def test_smoke_rejects_foreign_host_header(fake_run: dict) -> None:
    """DNS-rebinding guard: requests not addressed to loopback get 403."""
    server, _thread, base = _start_server(fake_run)
    try:
        req = urllib.request.Request(f"{base}/api/manifest", headers={"Host": "evil.example"})
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req, timeout=5)
        assert ei.value.code == 403
        # Loopback names keep working.
        for ok_host in ("127.0.0.1", "localhost", "127.0.0.1:9999"):
            req2 = urllib.request.Request(f"{base}/api/manifest", headers={"Host": ok_host})
            with urllib.request.urlopen(req2, timeout=5) as resp:
                assert resp.status == 200
    finally:
        server.shutdown()


def test_smoke_unknown_route_returns_404(fake_run: dict) -> None:
    server, _thread, base = _start_server(fake_run)
    try:
        req = urllib.request.Request(f"{base}/nope")
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req, timeout=5)
        assert ei.value.code == 404
    finally:
        server.shutdown()
        time.sleep(0.05)  # allow listener thread to settle (Windows quirk)
