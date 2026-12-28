"""Ingest bridge: adapter.pairs() -> a validatable run manifest."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from gconbench.data.adapters import all_sources, build_adapter
from gconbench.data.ingest import ingest, parse_adapter_opts
from gconbench.data.manifest import read_manifest
from gconbench.schema import CanonicalPair, Geometry, ImageRef

_SHA = "a" * 64


def _img(path: str) -> ImageRef:
    return ImageRef(path=path, sha256=_SHA, height=4, width=4, channels=3, colorspace="sRGB")


class _FakeAdapter:
    """A tiny in-memory adapter conforming to the SourceAdapter protocol."""

    source_id = "fake"
    source_version = "v1"
    license = "X"

    def __init__(self, n: int) -> None:
        self._n = n

    def pairs(self) -> Iterator[CanonicalPair]:
        for i in range(self._n):
            yield CanonicalPair(
                pair_id=f"f{i}",
                source_id="fake",
                source_version="v1",
                pair_kind="modality",
                input=_img(f"fake/{i}.png"),
                output=_img(f"fake/{i}.png"),
                geometry=Geometry(),
                license="X",
                provenance={"scene_key": f"fake/{i}"},
            )


def test_ingest_writes_validatable_manifest(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    out, n = ingest(_FakeAdapter(3), run_id="t")
    assert n == 3
    assert out == tmp_path / "t" / "manifest.jsonl"
    pairs = list(read_manifest(out))  # re-validates every row
    assert [p.pair_id for p in pairs] == ["f0", "f1", "f2"]
    assert all(p.provenance["scene_key"].startswith("fake/") for p in pairs)


def test_ingest_limit_truncates(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    out, n = ingest(_FakeAdapter(5), run_id="t", limit=2)
    assert n == 2
    assert len(list(read_manifest(out))) == 2


def test_registry_lists_known_sources() -> None:
    assert set(all_sources()) == {
        "holicity",
        "holicity_warp",
        "hypersim",
        "hypersim_warp",
        "hypersim_recomb",
        "multilum",
        "aligned_images",
        "scannetpp_pairs",
    }
    with pytest.raises(KeyError):
        build_adapter("nope")


def test_adapter_opts_parse_as_python_literals() -> None:
    # Types matter: a flow ladder must arrive as a tuple of numbers, not a string.
    opts = parse_adapter_opts(
        [
            "flow_targets=(0,2,5,10.5)",
            "max_cams_per_scene=2",
            "anchor_stride=25",
            "alphas=None",
        ]
    )
    assert opts == {
        "flow_targets": (0, 2, 5, 10.5),
        "max_cams_per_scene": 2,
        "anchor_stride": 25,
        "alphas": None,
    }
    # A bare non-literal stays a string (e.g. a name or a path fragment).
    assert parse_adapter_opts(["mode=fast"]) == {"mode": "fast"}
    assert parse_adapter_opts(None) == {}


def test_malformed_adapter_opt_raises() -> None:
    with pytest.raises(ValueError, match="k=v"):
        parse_adapter_opts(["flow_targets"])


def test_unknown_adapter_opt_fails_loudly() -> None:
    # A silently-ignored sampling knob would yield a plausible-looking run built on
    # the WRONG ladder, and nothing downstream would ever reveal it.
    with pytest.raises(TypeError):
        build_adapter("hypersim_warp", flow_targetz=(0, 2, 5))
