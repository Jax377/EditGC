"""Content-hash helpers for manifest provenance."""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: str | Path, chunk_size: int = 1 << 16) -> str:
    """Streamed SHA-256 of a file, returned as lowercase hex."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_pair_id(*parts: str, length: int = 16) -> str:
    """Deterministic short hash for ``pair_id`` from identifying components.

    Use the identifying tuple ``(source_id, scene_id, view_id, variant)`` so
    rebuilds produce the same ids.
    """
    payload = "|".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]
