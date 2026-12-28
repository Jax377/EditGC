"""gconbench-validate checks beyond per-row schema validation (audit D4)."""

from __future__ import annotations

import json
from pathlib import Path

from gconbench.data.manifest import write_manifest
from gconbench.data.validate import main
from gconbench.schema import CanonicalPair, Geometry, ImageRef

_HEX = "a" * 64


def _pair(pair_id: str, input_path: str = "raw/a.png") -> CanonicalPair:
    return CanonicalPair(
        pair_id=pair_id,
        source_id="synthetic",
        source_version="v1",
        pair_kind="model_edit",
        input=ImageRef(
            path=input_path, sha256=_HEX, height=4, width=4, channels=3, colorspace="sRGB"
        ),
        output=ImageRef(
            path="gen/a.png", sha256=_HEX, height=4, width=4, channels=3, colorspace="sRGB"
        ),
        geometry=Geometry(),
        license="test",
        provenance={},
    )


def test_validate_ok(tmp_path: Path) -> None:
    m = tmp_path / "m.jsonl"
    write_manifest(m, [_pair("p1"), _pair("p2")])
    assert main([str(m)]) == 0


def test_validate_rejects_duplicate_pair_ids(tmp_path: Path, capsys) -> None:
    m = tmp_path / "m.jsonl"
    write_manifest(m, [_pair("p1"), _pair("p1")])
    assert main([str(m)]) == 1
    assert "duplicate pair_id" in capsys.readouterr().err


def test_validate_rejects_unsafe_paths(tmp_path: Path, capsys) -> None:
    # Bypass the schema constructors: hand-write a row with a rooted path,
    # which per-row pydantic validation currently accepts.
    row = json.loads(_pair("p1").model_dump_json())
    row["input"]["path"] = "/etc/passwd"
    m = tmp_path / "m.jsonl"
    m.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert main([str(m)]) == 1
    assert "input.path" in capsys.readouterr().err


def test_validate_default_ignores_missing_files(tmp_path: Path, monkeypatch) -> None:
    # Without --check-exists, a well-formed manifest validates even when no image
    # files exist on disk (schema/path validation stays data-free, e.g. in CI).
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path / "data"))
    m = tmp_path / "m.jsonl"
    write_manifest(m, [_pair("p1")])
    assert main([str(m)]) == 0


def test_check_exists_flags_missing_image(tmp_path: Path, monkeypatch, capsys) -> None:
    # --check-exists catches a pruned/desynced dataset: the path is well-formed
    # but no file resolves under the data root. This is the failure that
    # otherwise surfaces as a FileNotFoundError on every metric at eval time.
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data))
    m = tmp_path / "m.jsonl"
    write_manifest(m, [_pair("p1")])
    assert main([str(m), "--check-exists"]) == 1
    err = capsys.readouterr().err
    assert "file not found" in err and "input.path" in err


def test_check_exists_passes_when_images_present(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "data"
    (data / "raw").mkdir(parents=True)
    (data / "gen").mkdir(parents=True)
    (data / "raw" / "a.png").write_bytes(b"\x89PNG")
    (data / "gen" / "a.png").write_bytes(b"\x89PNG")
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(data))
    m = tmp_path / "m.jsonl"
    write_manifest(m, [_pair("p1")])
    assert main([str(m), "--check-exists"]) == 0
