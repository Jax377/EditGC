"""Verify the released RoMa wheel and the cached checkpoints by content.

The wheel and training clone share a version number, so the package version
alone cannot identify the implementation. Large weight checks are optional.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
from pathlib import Path

import pytest

romatch = pytest.importorskip("romatch", reason="romatch not installed")

_REPO = Path(__file__).resolve().parents[2]
_CACHES = (
    _REPO / "external" / "cache" / "hub" / "checkpoints",  # Windows metric path
    _REPO / "external" / "cache" / "torch" / "hub" / "checkpoints",  # WSL trainer path
)

# sha256 measured 2026-09-14.
UPSTREAM_WEIGHTS = {
    "roma_indoor.pth": "4d3dca889ae1ef245123dc62aab914475c7bbf41f2c8002606450fb6cf2d91e6",
    "roma_outdoor.pth": "c7a45c80d41ad788a63c641d1b686d7cb3f297f40097c6f4e75039889e5cc8ba",
    "dinov2_vitl14_pretrain.pth": "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",
    "dinov2_vits14_pretrain.pth": "b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
    "romav2.pt": "3516ccdbbd8eb89d50dfc0bc4562ccdcc2c60b7908e1819d5aae0cbe1bf979bc",
    # romav2 2.0.1 release: retrained refiners, same DINOv3 + matcher
    "romav2.0.1.pt": "1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7",
}
GEOWARP_CHECKPOINTS = {
    # promoted default (src/gconbench/metrics/geowarp.py _CKPT_DEFAULT)
    "geowarp/geowarp_r3/ckpt_step002000.pt": "cb914dbfbc197b6593dc4308b197fd0e6257116242ee9410f5c28fe252d7cf6a",
    # the checkpoint that produced every shipped eval_geowarp.csv (2026-08-21)
    "geowarp/geowarp_r2/ckpt_step008000.pt": "1edb4dd972613d3df977a6024183b53b59cc1437d828ea4b3f39b801c3613de2",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def test_romatch_is_the_verified_0_1_2_wheel() -> None:
    """Version pin plus a RECORD re-verification: catches an upgrade (upstream main
    is already 4 commits past the only release) and an in-place edit of the
    installed package. Cheap: the wheel is 66 KB."""
    assert importlib.metadata.version("romatch") == "0.1.2"
    dist = importlib.metadata.distribution("romatch")
    record = dist.read_text("RECORD")
    assert record, "romatch dist-info RECORD missing"
    site = Path(dist.locate_file(""))
    checked = 0
    for line in record.splitlines():
        rel, digest, _size = line.rsplit(",", 2)
        if not digest or not rel.startswith("romatch/") or not rel.endswith(".py"):
            continue
        algo, b64 = digest.split("=", 1)
        assert algo == "sha256"
        expected = base64.urlsafe_b64decode(b64 + "=" * (-len(b64) % 4)).hex()
        assert _sha256(site / rel) == expected, f"installed {rel} differs from the wheel RECORD"
        checked += 1
    assert checked >= 30, checked


@pytest.mark.heavy
@pytest.mark.parametrize("name,expected", sorted(UPSTREAM_WEIGHTS.items()))
def test_upstream_weights_match_recorded_hashes(name: str, expected: str) -> None:
    present = [c / name for c in _CACHES if (c / name).is_file()]
    if not present:
        pytest.skip(f"{name} not cached in either torch hub root")
    for path in present:
        assert _sha256(path) == expected, f"{path} does not match the audited upstream bytes"


@pytest.mark.heavy
@pytest.mark.parametrize("rel,expected", sorted(GEOWARP_CHECKPOINTS.items()))
def test_geowarp_checkpoints_match_recorded_hashes(rel: str, expected: str) -> None:
    from gconbench.utils.paths import runs_root

    path = runs_root() / rel
    if not path.is_file():
        pytest.skip(f"{rel} not present under the runs root")
    assert _sha256(path) == expected, f"{path} has been modified since Audit D hashed it"
