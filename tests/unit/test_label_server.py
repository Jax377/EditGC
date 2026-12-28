"""Label mode of the viewer: blindness of the public queue, label validation, label store."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from gconbench.viewer import label_server as ls


def _queue(tmp_path: Path) -> Path:
    d = tmp_path / "set"
    (d / "img").mkdir(parents=True)
    (d / "img" / "i0002_b.png").write_bytes(b"png")
    q = {
        "set": "t",
        "items": [
            {
                "item": "i0001",
                "a": "multilum/x/a.jpg",
                "b": "generated/qwen/pre_material_plastic/b.png",
                "suggestion": {"whole": "unchanged", "boxes": []},
                "hidden": {"pair_id": "abc", "kind": "edit"},
            },
            {
                "item": "i0002",
                "a": "multilum/x/a.jpg",
                "b": "labelset:img/i0002_b.png",
                "suggestion": {"whole": "unchanged", "boxes": []},
                "hidden": {"kind": "constructed", "answer": {"whole": "unchanged"}},
            },
        ],
    }
    (d / "queue.json").write_text(json.dumps(q), encoding="utf-8")
    return d


def test_public_queue_carries_no_paths_or_hidden_fields(tmp_path: Path) -> None:
    pub = ls.public_queue(ls.load_queue(_queue(tmp_path)))
    text = json.dumps(pub)
    assert [i["item"] for i in pub["items"]] == ["i0001", "i0002"]
    for leak in ("qwen", "pre_material", "pair_id", "constructed", "hidden", ".png", ".jpg"):
        assert leak not in text


def test_image_path_resolves_labelset_and_data_root(tmp_path: Path, monkeypatch) -> None:
    d = _queue(tmp_path)
    monkeypatch.setattr(ls, "data_root", lambda: tmp_path / "data")
    (tmp_path / "data" / "multilum" / "x").mkdir(parents=True)
    (tmp_path / "data" / "multilum" / "x" / "a.jpg").write_bytes(b"jpg")
    q = ls.load_queue(d)
    assert ls.image_path(d, q["i0002"], "b") == d / "img" / "i0002_b.png"
    assert ls.image_path(d, q["i0001"], "a") == tmp_path / "data" / "multilum/x/a.jpg"


def test_image_path_refuses_traversal(tmp_path: Path, monkeypatch) -> None:
    d = _queue(tmp_path)
    monkeypatch.setattr(ls, "data_root", lambda: tmp_path / "data")
    bad = {"item": "i9", "a": "../../secret.txt", "b": "labelset:../../secret.txt"}
    assert ls.image_path(d, bad, "a") is None
    assert ls.image_path(d, bad, "b") is None


GOOD = {
    "whole": "moved",
    "boxes": [{"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "type": "added", "unsure": False}],
    "content_changed": True,
    "broken": False,
}


def test_validate_accepts_a_complete_label() -> None:
    assert ls.validate_label(GOOD) is None


@pytest.mark.parametrize(
    "patch",
    [
        {"whole": "sideways"},
        {"boxes": [{"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "type": None}]},
        {"boxes": [{"x0": 0.3, "y0": 0.2, "x1": 0.1, "y1": 0.4, "type": "added"}]},
        {"boxes": [{"x0": -0.1, "y0": 0.2, "x1": 0.3, "y1": 1.4, "type": "moved"}]},
        {"content_changed": "yes"},
    ],
)
def test_validate_rejects_bad_labels(patch: dict) -> None:
    assert ls.validate_label({**GOOD, **patch}) is not None


def test_store_appends_and_latest_wins(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    ls.append_label(path, "i0001", GOOD, secs=12.5)
    ls.append_label(path, "i0002", GOOD, secs=3.0)
    ls.append_label(path, "i0001", {**GOOD, "whole": "unchanged"}, secs=4.0)
    latest = ls.latest_labels(path)
    assert set(latest) == {"i0001", "i0002"}
    assert latest["i0001"]["label"]["whole"] == "unchanged"
    assert len(path.read_text(encoding="utf-8").splitlines()) == 3  # history kept


def _post(port: int, body: dict) -> int:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/api/label",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_a_post_from_a_tab_of_another_set_is_refused(tmp_path: Path) -> None:
    d = _queue(tmp_path)  # the set is named after its directory: "set"
    server = ls.make_label_server(d, port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        body = {"item": "i0001", "label": GOOD, "secs": 1.0}
        # item ids repeat across sets: neither an old page nor another set's page may save
        assert _post(port, body) == 409
        assert _post(port, {**body, "set": "dev_audit_p2"}) == 409
        assert not (d / "labels.jsonl").exists()
        assert _post(port, {**body, "set": "set"}) == 200
        assert set(ls.latest_labels(d / "labels.jsonl")) == {"i0001"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
