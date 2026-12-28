"""Stdlib HTTP server for the viewer.

A tiny ``ThreadingHTTPServer`` with a regex-based route dispatcher. Routes:

  GET /                        -> static/index.html
  GET /static/<path>           -> bundled CSS/JS asset
  GET /api/manifest            -> the in-memory viewer manifest (JSON)
  GET /preview/<sha>.jpg       -> cached preview, 404 if absent
  GET /data/<rel>              -> any file under GCONBENCH_DATA_ROOT
                                  (path-traversal guarded; streamed)
  GET /api/diff/<pair_id>.png  -> server-rendered |output - source| heatmap
  GET /api/diff/<pair_id>.json -> diff summary stats (for the sanity chip)

The diff endpoint resizes ``input`` to output dimensions with NEAREST neighbor
(browser bilinear lies at non-integer upscale ratios) and writes a turbo-style
colormap PNG. Results are cached on disk keyed by ``pair_id``.

Localhost-only by design (no auth, no CSRF). Bind 127.0.0.1 explicitly.
"""

from __future__ import annotations

import contextlib
import json
import mimetypes
import os
import re
import shutil
import sys
import threading
import uuid
import webbrowser
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import unquote

import numpy as np
from loguru import logger
from PIL import Image

from gconbench.data.alignment import resample_box
from gconbench.utils.paths import data_root, runs_root
from gconbench.viz import colormap

# ---- diff colormap ---------------------------------------------------------
# The Turbo LUT and PNG encode live in gconbench.viz.colormap (torch-free), so
# the diff endpoint and the gconbench-diagnostics precompute colour the same
# value identically. Do not re-introduce a local copy here.

# ---- security guard --------------------------------------------------------


def safe_join(root: Path, rel: str) -> Path | None:
    """Return ``root / rel`` resolved, or ``None`` if it escapes ``root``.

    Uses ``Path.resolve().is_relative_to`` rather than string prefix matching,
    so ``..`` segments, percent-encoded traversals, and symlinks are caught.
    """
    rel = unquote(rel).replace("\\", "/")
    if not rel or rel.startswith("/"):
        return None
    try:
        candidate = (root / rel).resolve()
        root_resolved = root.resolve()
    except (OSError, ValueError):
        return None
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        return None
    if not candidate.exists() or not candidate.is_file():
        return None
    return candidate


# ---- handler ---------------------------------------------------------------


Route = tuple[re.Pattern[str], Callable[..., None]]


class ViewerHandler(BaseHTTPRequestHandler):
    """Request handler. Routes are wired by ``run_server`` via class attrs."""

    # Set by run_server before serve_forever.
    manifest_json: bytes = b"{}"
    manifest_dict: ClassVar[dict[str, Any]] = {}
    static_root: Path = Path(__file__).parent / "static"
    preview_cache: Path = Path(".")
    diff_cache: Path = Path(".")
    diag_cache: Path = Path(".")
    run_id: str = ""
    # Index by pair_id for diff lookups.
    pair_index: ClassVar[dict[str, dict[str, Any]]] = {}
    routes: ClassVar[list[Route]] = []
    post_routes: ClassVar[list[Route]] = []
    # Server-side store of cells flagged for regeneration, so the generation CLI
    # can read them directly (unlike localStorage bookmarks).
    regen_flags_path: Path = Path(".")
    # Audit B: the false-positive inspection queue (read-only, written by
    # `gconbench-calibrate failures`) and the verdicts recorded while walking it
    # (read-write; they become the failure cards, so they must outlive the tab).
    audit_queue_path: Path = Path(".")
    audit_notes_path: Path = Path(".")

    # Silence default per-request logging; loguru handles startup info.
    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_GET(self) -> None:  # BaseHTTPRequestHandler API method name
        self._headers_sent = False
        # Host check: localhost binding does not stop DNS rebinding (a hostile
        # page rebinds its hostname to 127.0.0.1 and issues same-origin
        # fetches). Refuse anything that is not addressed to loopback.
        host = (self.headers.get("Host") or "").split(":", 1)[0].strip("[]").lower()
        if host not in ("", "127.0.0.1", "localhost", "::1"):
            self._send_text(403, "forbidden host")
            return
        path = self.path.split("?", 1)[0]
        for pattern, handler in self.routes:
            m = pattern.match(path)
            if m:
                try:
                    handler(self, *m.groups())
                except ConnectionError:
                    # Browser cancelled the request mid-stream (BrokenPipe on
                    # POSIX, ConnectionReset/Aborted on Windows). Not our
                    # problem; a 500 to the dead socket would just raise again.
                    return
                except Exception as e:
                    logger.exception(f"viewer: unhandled error on {path}: {e!r}")
                    if not self._headers_sent:
                        # Generic body: exception text can carry absolute
                        # filesystem paths; details live in the log.
                        with contextlib.suppress(OSError):
                            self._send_text(500, "internal error; see server log")
                return
        self._send_text(404, f"no route for {path}")

    def do_POST(self) -> None:  # BaseHTTPRequestHandler API method name
        self._headers_sent = False
        host = (self.headers.get("Host") or "").split(":", 1)[0].strip("[]").lower()
        if host not in ("", "127.0.0.1", "localhost", "::1"):
            self._send_text(403, "forbidden host")
            return
        path = self.path.split("?", 1)[0]
        for pattern, handler in self.post_routes:
            m = pattern.match(path)
            if m:
                try:
                    handler(self, *m.groups())
                except ConnectionError:
                    return
                except Exception as e:
                    logger.exception(f"viewer: unhandled POST error on {path}: {e!r}")
                    if not self._headers_sent:
                        with contextlib.suppress(OSError):
                            self._send_text(500, "internal error; see server log")
                return
        self._send_text(404, f"no route for {path}")

    def _read_json_body(self) -> Any:
        length = int(self.headers.get("Content-Length", 0) or 0)
        raw = self.rfile.read(length) if length > 0 else b""
        return json.loads(raw.decode("utf-8")) if raw else {}

    # ---- response helpers -------------------------------------------------

    def _send_text(self, status: int, body: str) -> None:
        data = body.encode("utf-8")
        self._headers_sent = True
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _send_bytes(
        self,
        status: int,
        body: bytes,
        content_type: str,
        cache: str = "no-store",
    ) -> None:
        self._headers_sent = True
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _stream_file(
        self,
        path: Path,
        content_type: str | None = None,
        cache: str = "public, max-age=31536000, immutable",
    ) -> None:
        if content_type is None:
            content_type, _ = mimetypes.guess_type(path.name)
            content_type = content_type or "application/octet-stream"
        # Open (and stat through the handle) BEFORE sending headers: a failure
        # after end_headers cannot be reported cleanly anymore, the 500 would
        # land inside the body of an in-flight 200 with a promised
        # Content-Length (file deleted/locked between route check and open is
        # a real case on Windows).
        with open(path, "rb") as f:
            size = os.fstat(f.fileno()).st_size
            self._headers_sent = True
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            shutil.copyfileobj(f, self.wfile, length=64 * 1024)

    # ---- handlers ---------------------------------------------------------

    def handle_index(self) -> None:
        index = self.static_root / "index.html"
        if not index.exists():
            self._send_text(500, "index.html missing from viewer/static/")
            return
        self._stream_file(index, "text/html; charset=utf-8", cache="no-store")

    def handle_static(self, rel: str) -> None:
        target = safe_join(self.static_root, rel)
        if target is None:
            self._send_text(403, "forbidden")
            return
        self._stream_file(target, cache="public, max-age=300")

    def handle_manifest(self) -> None:
        self._send_bytes(
            200,
            self.manifest_json,
            "application/json; charset=utf-8",
            cache="no-store",
        )

    def handle_data(self, rel: str) -> None:
        target = safe_join(data_root(), rel)
        if target is None:
            self._send_text(404, "not found")
            return
        self._stream_file(target)

    def handle_preview(self, sha: str) -> None:
        target = self.preview_cache / f"{sha}.jpg"
        if not target.exists():
            self._send_text(404, "no preview")
            return
        self._stream_file(target, "image/jpeg")

    def handle_diff_png(self, pair_id: str) -> None:
        delta, stats = self._ensure_delta(pair_id)
        if delta is None or stats is None:
            self._send_text(404, f"unknown pair_id {pair_id}")
            return
        threshold = self._parse_clip_threshold(delta)
        png_bytes = render_colormap_png(delta, threshold)
        # Per-request render: different ?clip= values give different bytes,
        # so no immutable cache header here. The expensive part (the delta
        # array) IS cached on disk; the colormap pass is ~50 ms for a 2K
        # image and runs on every request.
        self._send_bytes(200, png_bytes, "image/png", cache="no-store")

    def handle_diff_json(self, pair_id: str) -> None:
        _delta, stats = self._ensure_delta(pair_id)
        if stats is None:
            self._send_text(404, f"unknown pair_id {pair_id}")
            return
        body = json.dumps(stats).encode("utf-8")
        self._send_bytes(200, body, "application/json; charset=utf-8", cache="no-store")

    def handle_diagnostic_png(self, metric: str, layer: str, pair_id: str, which: str) -> None:
        """Serve a precomputed diagnostic heatmap/rgb PNG, 404 if not rendered.

        Files come from ``gconbench-diagnostics``; the viewer never computes
        them. metric/layer are regex-constrained to ``[a-z0-9_]`` and pair_id to
        hex, so they can't escape the cache, but safe_join double-checks.
        """
        target = safe_join(self.diag_cache, f"{metric}/{layer}/{pair_id}__{which}.png")
        if target is None:
            self._send_text(404, "no diagnostic")
            return
        self._stream_file(target, "image/png")

    def handle_diagnostic_json(self, metric: str, layer: str, pair_id: str) -> None:
        """Serve a precomputed overlay layer (image-space vectors as JSON)."""
        target = safe_join(self.diag_cache, f"{metric}/{layer}/{pair_id}.json")
        if target is None:
            self._send_text(404, "no diagnostic")
            return
        self._stream_file(target, "application/json; charset=utf-8")

    # ---- regeneration flags ----------------------------------------------

    def handle_regen_flags_get(self) -> None:
        """Return the current {pair_id: record} flag store (for load-on-start)."""
        with _regen_lock:
            flags = _read_json_store(self.regen_flags_path)
        body = json.dumps({"flags": flags}).encode("utf-8")
        self._send_bytes(200, body, "application/json; charset=utf-8", cache="no-store")

    def handle_regen_flag_post(self) -> None:
        """Toggle/set/clear a cell's regeneration flag; persist server-side.

        Body: ``{"pair_id": str, "action": "toggle"|"add"|"remove", "record": {...}}``.
        Returns ``{"flagged": bool, "count": int}``. The store is a plain JSON
        dict the generation CLI reads via ``--regenerate-flagged``.
        """
        body = self._read_json_body()
        pair_id = body.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id:
            self._send_text(400, "pair_id (non-empty string) required")
            return
        action = body.get("action", "toggle")
        record = body.get("record") or {}
        with _regen_lock:
            flags = _read_json_store(self.regen_flags_path)
            currently = pair_id in flags
            if action == "add" or (action == "toggle" and not currently):
                flags[pair_id] = record
                flagged = True
            elif action == "remove" or (action == "toggle" and currently):
                flags.pop(pair_id, None)
                flagged = False
            else:
                self._send_text(400, f"unknown action {action!r}")
                return
            _write_json_store(self.regen_flags_path, flags)
            count = len(flags)
        body_out = json.dumps({"flagged": flagged, "count": count}).encode("utf-8")
        self._send_bytes(200, body_out, "application/json; charset=utf-8", cache="no-store")

    # ---- Audit B: the false-positive inspection queue ---------------------

    def handle_audit_queue_get(self) -> None:
        """Serve the queue `gconbench-calibrate failures` wrote for this run.

        Absent queue is not an error: most runs have no Audit B queue, and the
        frontend simply hides the panel. Same for an unwired path (the class
        default is the sentinel ``Path(".")``), hence ``is_file`` over ``exists``.
        """
        if not self.audit_queue_path.is_file():
            self._send_bytes(
                200,
                json.dumps({"items": []}).encode("utf-8"),
                "application/json; charset=utf-8",
                cache="no-store",
            )
            return
        self._stream_file(self.audit_queue_path, "application/json; charset=utf-8")

    def handle_audit_notes_get(self) -> None:
        """Return the {key: verdict} store of everything judged so far."""
        with _audit_lock:
            notes = _read_json_store(self.audit_notes_path)
        body = json.dumps({"notes": notes}).encode("utf-8")
        self._send_bytes(200, body, "application/json; charset=utf-8", cache="no-store")

    def handle_audit_note_post(self) -> None:
        """Record (or clear) the verdict on one queue item.

        Body: ``{"key": "<metric>::<pair_id>", "note": {...}|null}``. A null note
        deletes the entry. Keyed by metric AND pair because the same pair is
        queued by several metrics and each gets its own verdict.
        """
        body = self._read_json_body()
        key = body.get("key")
        if not isinstance(key, str) or not key:
            self._send_text(400, "key (non-empty string) required")
            return
        note = body.get("note")
        with _audit_lock:
            notes = _read_json_store(self.audit_notes_path)
            if note is None:
                notes.pop(key, None)
            elif isinstance(note, dict):
                notes[key] = note
            else:
                self._send_text(400, "note must be an object or null")
                return
            _write_json_store(self.audit_notes_path, notes)
            count = len(notes)
        out = json.dumps({"ok": True, "count": count}).encode("utf-8")
        self._send_bytes(200, out, "application/json; charset=utf-8", cache="no-store")

    def _ensure_delta(self, pair_id: str) -> tuple[np.ndarray | None, dict[str, float] | None]:
        """Load (delta, stats) from the on-disk cache, computing on miss.

        Cache layout (per pair):
          - ``{pair_id}.npy``   uint8 HxW delta map
          - ``{pair_id}.json``  summary stats

        The PNG colormap is NOT cached because clip values produce different
        bytes per request; the colormap pass is cheap (a LUT lookup).
        """
        cell = self.pair_index.get(pair_id)
        if cell is None or cell.get("status") != "ok" or cell.get("output") is None:
            return None, None

        scene = cell["_scene"]
        input_rel = scene["input"]["path"]
        output_rel = cell["output"]["path"]

        npy_path = self.diff_cache / f"{pair_id}.npy"
        stats_path = self.diff_cache / f"{pair_id}.json"

        if npy_path.exists() and stats_path.exists():
            try:
                return (
                    np.load(npy_path),
                    json.loads(stats_path.read_text(encoding="utf-8")),
                )
            except Exception as e:
                logger.warning(f"diff: cache read failed for {pair_id}: {e!r}")
                # Fall through to recompute.

        # Cold path: browsers fire img.src and fetch(/json) concurrently. A
        # per-pair lock + double-checked existence keeps both threads from
        # racing on the same tmp file.
        with _diff_lock(pair_id):
            if npy_path.exists() and stats_path.exists():
                try:
                    return (
                        np.load(npy_path),
                        json.loads(stats_path.read_text(encoding="utf-8")),
                    )
                except Exception:
                    pass
            try:
                self.diff_cache.mkdir(parents=True, exist_ok=True)
                crop = cell.get("input_crop")
                out_box = cell.get("output_box")
                delta, stats = compute_delta(
                    data_root() / input_rel,
                    data_root() / output_rel,
                    crop=tuple(crop) if crop else None,
                    out_box=tuple(out_box) if out_box else None,
                )
                tmp_npy = self.diff_cache / f".tmp_{uuid.uuid4().hex}.npy"
                np.save(tmp_npy, delta)
                tmp_npy.replace(npy_path)
                tmp_json = self.diff_cache / f".tmp_{uuid.uuid4().hex}.json"
                tmp_json.write_text(json.dumps(stats), encoding="utf-8")
                tmp_json.replace(stats_path)
                return delta, stats
            except FileNotFoundError as e:
                logger.warning(f"diff: source missing: {e}")
                return None, None

    def _parse_clip_threshold(self, delta: np.ndarray) -> float:
        """Parse ``?clip=P`` and return the absolute delta value at percentile P.

        Pixels with delta >= threshold render as the colormap maximum;
        everything below is stretched linearly across the LUT. P in [50,100].
        P=100 means no clipping (use the actual max). Invalid/missing param
        defaults to 100.
        """
        from urllib.parse import parse_qs, urlparse

        qs = parse_qs(urlparse(self.path).query)
        raw = qs.get("clip", ["100"])[0]
        try:
            p = float(raw)
        except ValueError:
            return max(1.0, float(delta.max()))
        p = max(50.0, min(100.0, p))
        if p >= 100.0:
            return max(1.0, float(delta.max()))
        # Use the actual delta array so the threshold is exact for every P,
        # not just the four anchors stored in stats. np.percentile on a uint8
        # array of 4M pixels is a few ms.
        return max(1.0, float(np.percentile(delta, p)))


# ---- diff rendering --------------------------------------------------------


# Each pair keeps a lock for the lifetime of the server. Guard the map
# with _diff_locks_mu before acquiring a pair lock.
_diff_locks: dict[str, threading.Lock] = {}
_diff_locks_mu = threading.Lock()


def _diff_lock(pair_id: str) -> threading.Lock:
    with _diff_locks_mu:
        lock = _diff_locks.get(pair_id)
        if lock is None:
            lock = threading.Lock()
            _diff_locks[pair_id] = lock
        return lock


# ---- regeneration-flag store ----------------------------------------------
# One JSON object {pair_id: record} per run, guarded by a single lock (a
# localhost single-user viewer has no real contention). The generation CLI
# reads this file via --regenerate-flagged.
_regen_lock = threading.Lock()
# Same deal for the Audit B verdicts, which are appended while walking the queue.
_audit_lock = threading.Lock()


def _read_json_store(path: Path) -> dict[str, Any]:
    """Read a ``{key: record}`` JSON store, tolerating absence and corruption.

    Used by both server-side stores (regen flags, audit verdicts). A corrupt file
    starts empty with a warning rather than killing the viewer: the store is
    review state, and losing it is better than being unable to review.

    ``is_file`` (not ``exists``): the class default for the store paths is the
    unset sentinel ``Path(".")``, and reading a directory raises before the
    JSON decode.
    """
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"json store: unreadable {path}: {e!r}; starting empty")
        return {}
    return data if isinstance(data, dict) else {}


def _write_json_store(path: Path, store: dict[str, Any]) -> None:
    """Write via a temp file + atomic replace, so a crash cannot truncate it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp_{uuid.uuid4().hex}")
    tmp.write_text(json.dumps(store, indent=2), encoding="utf-8")
    tmp.replace(path)


def compute_delta(
    input_abs: Path,
    output_abs: Path,
    crop: tuple[int, int, int, int] | None = None,
    out_box: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute |output - NN_upscaled_input| as an HxW uint8 delta map + stats.

    Returns the raw delta (channel-max abs difference per pixel) plus a
    summary dict. The delta is the cacheable artifact; per-request ?clip=P
    rendering scales/thresholds it before applying the Turbo LUT.

    Nearest-neighbor on the input upscale is deliberate: bilinear would
    invent intermediate values that didn't exist in the source, lying about
    pixels that are actually identical at non-integer ratios like 3.2x.

    ``crop`` is the cell's ``input.crop`` (an aligned row): the input is cut to it
    first, as the metrics read it. ``out_box`` is the cell's ``output.resample_box``
    (an exactly aligned row): the output is resampled over it first, by the same
    function the metric loader uses.
    """
    with Image.open(input_abs) as src_img, Image.open(output_abs) as out_img:
        src_rgb = src_img.convert("RGB")
        if crop is not None:
            src_rgb = src_rgb.crop(crop)
        out_rgb = out_img.convert("RGB")
        if out_box is not None:
            out_rgb = resample_box(out_rgb, out_box)
        out_w, out_h = out_rgb.size
        if src_rgb.size != out_rgb.size:
            src_rgb = src_rgb.resize((out_w, out_h), Image.Resampling.NEAREST)
        src = np.asarray(src_rgb, dtype=np.int16)
        out = np.asarray(out_rgb, dtype=np.int16)
        delta = np.abs(out - src).max(axis=2).astype(np.uint8)

    flat = delta.reshape(-1)
    stats: dict[str, float] = {
        "mean": float(flat.mean()),
        "p50": float(np.percentile(flat, 50)),
        "p95": float(np.percentile(flat, 95)),
        "p99": float(np.percentile(flat, 99)),
        "max": float(flat.max()),
        "width": int(delta.shape[1]),
        "height": int(delta.shape[0]),
    }
    return delta, stats


def render_colormap_png(delta: np.ndarray, clip_threshold: float) -> bytes:
    """Apply Turbo to the delta with a percentile-derived ceiling.

    Pixels with ``delta >= clip_threshold`` saturate at the colormap top;
    everything below is linearly stretched across the full 0..255 LUT range.
    ``clip_threshold`` is in absolute uint8 delta units (1..255).
    """
    if clip_threshold < 1.0:
        clip_threshold = 1.0
    scaled = np.minimum(delta.astype(np.float32) * (255.0 / clip_threshold), 255.0).astype(np.uint8)
    colored = colormap.turbo_lut()[scaled]
    return colormap.encode_png(colored)


def render_diff(
    input_abs: Path,
    output_abs: Path,
    *,
    tmp_dir: Path | None = None,
) -> tuple[Path, dict[str, float]]:
    """Backwards-compat: compute delta, render at clip=max, write to a tmp file.

    Kept for callers / tests that pre-date the (compute_delta, render_colormap_png)
    split. Production paths use those two directly.
    """
    delta, stats = compute_delta(input_abs, output_abs)
    png_bytes = render_colormap_png(delta, clip_threshold=max(1.0, stats["max"]))
    target_dir = tmp_dir if tmp_dir is not None else output_abs.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_path = target_dir / f".diff_{uuid.uuid4().hex}.png.tmp"
    tmp_path.write_bytes(png_bytes)
    return tmp_path, stats


# ---- server entry ----------------------------------------------------------


def _build_pair_index(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Flat {pair_id: cell} map for diff lookup. Each cell carries a ``_scene`` link."""
    index: dict[str, dict[str, Any]] = {}
    for scene in manifest["scenes"]:
        for cell in scene["cells"]:
            pid = cell.get("pair_id")
            if pid:
                cell["_scene"] = scene  # back-reference (not serialized to /api/manifest)
                index[pid] = cell
    return index


def _wire_routes() -> list[Route]:
    vh = ViewerHandler
    return [
        (re.compile(r"^/$"), vh.handle_index),
        (re.compile(r"^/static/(.+)$"), vh.handle_static),
        (re.compile(r"^/api/manifest$"), vh.handle_manifest),
        (re.compile(r"^/api/diff/([0-9a-f]+)\.png$"), vh.handle_diff_png),
        (re.compile(r"^/api/diff/([0-9a-f]+)\.json$"), vh.handle_diff_json),
        (
            re.compile(
                r"^/api/diagnostics/([a-z0-9_]+)/([a-z0-9_]+)/([0-9a-f]+)__(input|output)\.png$"
            ),
            vh.handle_diagnostic_png,
        ),
        (
            re.compile(r"^/api/diagnostics/([a-z0-9_]+)/([a-z0-9_]+)/([0-9a-f]+)\.json$"),
            vh.handle_diagnostic_json,
        ),
        (re.compile(r"^/api/regen_flags$"), vh.handle_regen_flags_get),
        (re.compile(r"^/api/audit_queue$"), vh.handle_audit_queue_get),
        (re.compile(r"^/api/audit_notes$"), vh.handle_audit_notes_get),
        (re.compile(r"^/preview/([0-9a-f]{8,64})\.jpg$"), vh.handle_preview),
        (re.compile(r"^/data/(.+)$"), vh.handle_data),
    ]


def _wire_post_routes() -> list[Route]:
    vh = ViewerHandler
    return [
        (re.compile(r"^/api/regen_flag$"), vh.handle_regen_flag_post),
        (re.compile(r"^/api/audit_note$"), vh.handle_audit_note_post),
    ]


def _serialize_manifest(manifest: dict[str, Any]) -> bytes:
    """Serialize, skipping the ``_scene`` back-reference we add to cells."""

    def _strip(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _strip(v) for k, v in obj.items() if k != "_scene"}
        if isinstance(obj, list):
            return [_strip(x) for x in obj]
        return obj

    # allow_nan=False: a stray NaN/inf would otherwise serialize to a token
    # JSON.parse rejects, killing the whole frontend. Fail loudly at startup
    # instead.
    return json.dumps(_strip(manifest), separators=(",", ":"), allow_nan=False).encode("utf-8")


def run_server(
    manifest: dict[str, Any],
    *,
    run_id: str,
    preview_cache: Path,
    host: str = "127.0.0.1",
    port: int = 0,
    open_browser: bool = True,
) -> None:
    """Bind, set up routes, optionally open a browser, then serve forever.

    ``port=0`` lets the OS pick a free port (returned in the log line).
    Always binds to ``127.0.0.1``; do not change without thinking about the
    consequence (16-megapixel generations served to your coffee shop wifi).
    """
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(
            f"refusing to bind {host!r}; viewer is localhost-only. "
            "If you really know what you're doing, edit this check."
        )

    ViewerHandler.manifest_dict = manifest
    ViewerHandler.run_id = run_id
    ViewerHandler.preview_cache = Path(preview_cache)
    ViewerHandler.diff_cache = runs_root() / run_id / "viewer_cache" / "diffs"
    ViewerHandler.diff_cache.mkdir(parents=True, exist_ok=True)
    ViewerHandler.diag_cache = runs_root() / run_id / "viewer_cache" / "diagnostics"
    ViewerHandler.pair_index = _build_pair_index(manifest)
    ViewerHandler.manifest_json = _serialize_manifest(manifest)
    ViewerHandler.regen_flags_path = runs_root() / run_id / "regen_flags.json"
    ViewerHandler.audit_queue_path = runs_root() / run_id / "_auditB" / "queue.json"
    ViewerHandler.audit_notes_path = runs_root() / run_id / "_auditB" / "notes.json"
    ViewerHandler.routes = _wire_routes()
    ViewerHandler.post_routes = _wire_post_routes()

    server = ThreadingHTTPServer((host, port), ViewerHandler)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    logger.info(f"viewer serving at {url}  (run_id={run_id})")
    logger.info(f"data_root: {data_root()}")
    logger.info(f"preview_cache: {ViewerHandler.preview_cache}")

    if open_browser:
        # Open AFTER bind, BEFORE serve_forever (which blocks). Use a short
        # thread so an unresponsive browser doesn't delay the loop.
        threading.Thread(
            target=lambda: webbrowser.open(url, new=1, autoraise=True),
            daemon=True,
        ).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("viewer: shutdown requested")
    finally:
        server.server_close()


# Allow ``python -m gconbench.viewer.server`` for ad-hoc smoke checks.
if __name__ == "__main__":  # pragma: no cover
    print(
        "Use `python -m gconbench.viewer --run-id <id>` "
        "or scripts/launch_viewer.py to start the viewer.",
        file=sys.stderr,
    )
    sys.exit(2)


__all__ = [
    "ViewerHandler",
    "compute_delta",
    "render_colormap_png",
    "render_diff",
    "run_server",
    "safe_join",
]
