"""Tests for content-hash helpers."""

from __future__ import annotations

from pathlib import Path

from gconbench.utils.hashing import sha256_bytes, sha256_file, stable_pair_id


def test_sha256_bytes_known_vector() -> None:
    assert sha256_bytes(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert sha256_bytes(b"abc") == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_sha256_file_matches_bytes(tmp_path: Path) -> None:
    p = tmp_path / "blob"
    p.write_bytes(b"hello world")
    assert sha256_file(p) == sha256_bytes(b"hello world")


def test_stable_pair_id_deterministic_and_short() -> None:
    a = stable_pair_id("hypersim", "scene_0001", "cam_00", "rgb")
    b = stable_pair_id("hypersim", "scene_0001", "cam_00", "rgb")
    c = stable_pair_id("hypersim", "scene_0001", "cam_00", "depth")
    assert a == b
    assert a != c
    assert len(a) == 16
