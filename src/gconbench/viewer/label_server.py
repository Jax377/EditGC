"""Label mode of the viewer: a blind page for the hand audit.

One label set lives in ``runs/_labels/<set>/``:

  queue.json    image paths for each item, the pre-filled suggestion and a
                ``hidden`` block (pair id, kind, known answer, planted errors)
                that never leaves the server
  labels.jsonl  one line per submit, history kept; the latest line per item wins
  img/          constructed images, referenced as ``labelset:img/<name>``

The browser only ever sees opaque item ids: images are served by item id, and
the public queue carries the suggestion and nothing else, so the editor, the
preset and the scores cannot leak through a URL. Routes:

  GET  /                          -> static/label.html
  GET  /static/<path>             -> bundled CSS/JS asset
  GET  /api/label/queue           -> {"set", "items": [{"item", "suggestion"}]}
  GET  /api/label/img/<item>/a|b  -> the image
  GET  /api/label/labels          -> {item: latest record}
  POST /api/label                 -> {"set", "item", "label", "secs"} appended

Item ids repeat across sets, so a post names its set and a post for another set, or from
a page too old to name one, is refused (409). Localhost-only, like the viewer.
"""

from __future__ import annotations

import json
import re
import threading
import webbrowser
from datetime import UTC, datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

from loguru import logger

from gconbench.utils.paths import data_root
from gconbench.viewer.server import ViewerHandler, safe_join

WHOLE = ("unchanged", "moved", "unsure")
BOX_TYPES = ("added", "removed", "duplicated", "moved", "reshaped")
LABELSET_PREFIX = "labelset:"

_store_lock = threading.Lock()


def load_queue(label_dir: Path) -> dict[str, dict[str, Any]]:
    """{item_id: item}, in queue order (dicts keep insertion order)."""
    q = json.loads((label_dir / "queue.json").read_text(encoding="utf-8"))
    return {it["item"]: it for it in q["items"]}


def public_queue(queue: dict[str, dict[str, Any]], set_name: str = "") -> dict[str, Any]:
    return {
        "set": set_name,
        "items": [{"item": k, "suggestion": v.get("suggestion")} for k, v in queue.items()],
    }


def image_path(label_dir: Path, item: dict[str, Any], which: str) -> Path | None:
    rel = item[which]
    if rel.startswith(LABELSET_PREFIX):
        return safe_join(label_dir, rel[len(LABELSET_PREFIX) :])
    return safe_join(data_root(), rel)


def validate_label(label: Any) -> str | None:
    """None when the label is complete and well formed, else the reason."""
    if not isinstance(label, dict):
        return "label must be an object"
    if label.get("whole") not in WHOLE:
        return f"whole must be one of {WHOLE}"
    for flag in ("content_changed", "broken"):
        if not isinstance(label.get(flag), bool):
            return f"{flag} must be true or false"
    boxes = label.get("boxes")
    if not isinstance(boxes, list):
        return "boxes must be a list"
    for b in boxes:
        if not isinstance(b, dict) or b.get("type") not in BOX_TYPES:
            return f"every box needs a type from {BOX_TYPES}"
        try:
            x0, y0, x1, y1 = (float(b[k]) for k in ("x0", "y0", "x1", "y1"))
        except (KeyError, TypeError, ValueError):
            return "box coordinates x0, y0, x1, y1 required"
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            return "box coordinates must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1"
    return None


def append_label(path: Path, item: str, label: dict[str, Any], *, secs: float) -> None:
    rec = {
        "item": item,
        "label": label,
        "secs": round(float(secs), 2),
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    with _store_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(rec) + "\n")


def latest_labels(path: Path) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    if not path.is_file():
        return out
    with _store_lock:
        lines = path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if line.strip():
            rec = json.loads(line)
            out[rec["item"]] = rec
    return out


class LabelHandler(ViewerHandler):
    label_dir: Path = Path(".")
    set_name: str = ""
    queue: dict[str, dict[str, Any]] = {}  # noqa: RUF012  (set once by run_label_server)

    def handle_label_index(self) -> None:
        page = self.static_root / "label.html"
        self._stream_file(page, "text/html; charset=utf-8", cache="no-store")

    def handle_label_queue(self) -> None:
        body = json.dumps(public_queue(self.queue, self.set_name)).encode("utf-8")
        self._send_bytes(200, body, "application/json; charset=utf-8", cache="no-store")

    def handle_label_img(self, item_id: str, which: str) -> None:
        item = self.queue.get(item_id)
        target = image_path(self.label_dir, item, which) if item else None
        if target is None or not target.is_file():
            self._send_text(404, "not found")
            return
        self._stream_file(target, cache="no-store")

    def handle_label_labels(self) -> None:
        body = json.dumps(latest_labels(self.label_dir / "labels.jsonl")).encode("utf-8")
        self._send_bytes(200, body, "application/json; charset=utf-8", cache="no-store")

    def handle_label_static(self, rel: str) -> None:
        # no-store: after a restart a reloaded page must not run an older label.js
        target = safe_join(self.static_root, rel)
        if target is None:
            self._send_text(403, "forbidden")
            return
        self._stream_file(target, cache="no-store")

    def handle_label_post(self) -> None:
        body = self._read_json_body()
        if body.get("set") != self.set_name:
            # Item ids repeat across sets: a tab left open on another set must not save here.
            self._send_text(409, "this tab belongs to another label set; reload the page")
            return
        item = body.get("item")
        if item not in self.queue:
            self._send_text(400, "unknown item")
            return
        reason = validate_label(body.get("label"))
        if reason:
            self._send_text(400, reason)
            return
        secs = body.get("secs")
        if not isinstance(secs, int | float) or secs < 0:
            self._send_text(400, "secs must be a non-negative number")
            return
        append_label(self.label_dir / "labels.jsonl", item, body["label"], secs=secs)
        done = len(latest_labels(self.label_dir / "labels.jsonl"))
        out = json.dumps({"ok": True, "done": done}).encode("utf-8")
        self._send_bytes(200, out, "application/json; charset=utf-8", cache="no-store")


def make_label_server(
    label_dir: Path, *, port: int = 0, host: str = "127.0.0.1"
) -> ThreadingHTTPServer:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"refusing to bind {host!r}; label mode is localhost-only")
    LabelHandler.label_dir = label_dir
    LabelHandler.set_name = label_dir.name
    LabelHandler.queue = load_queue(label_dir)
    lh = LabelHandler
    LabelHandler.routes = [
        (re.compile(r"^/$"), lh.handle_label_index),
        (re.compile(r"^/static/(.+)$"), lh.handle_label_static),
        (re.compile(r"^/api/label/queue$"), lh.handle_label_queue),
        (re.compile(r"^/api/label/img/([A-Za-z0-9_-]+)/(a|b)$"), lh.handle_label_img),
        (re.compile(r"^/api/label/labels$"), lh.handle_label_labels),
    ]
    LabelHandler.post_routes = [(re.compile(r"^/api/label$"), lh.handle_label_post)]
    return ThreadingHTTPServer((host, port), LabelHandler)


def run_label_server(
    label_dir: Path, *, port: int = 0, open_browser: bool = True, host: str = "127.0.0.1"
) -> None:
    server = make_label_server(label_dir, port=port, host=host)
    bound_host, bound_port = server.server_address[:2]
    url = f"http://{bound_host}:{bound_port}/"
    logger.info(f"label mode serving {len(LabelHandler.queue)} items at {url}  ({label_dir})")
    if open_browser:
        threading.Thread(target=lambda: webbrowser.open(url, new=1), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("label mode: shutdown requested")
    finally:
        server.server_close()
