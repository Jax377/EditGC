"""A crash inside a metric wrapper is an error row that is retried, never a skip.

Five default-panel wrappers caught EVERY exception and
returned ``skipped=True`` with a reason such as "MEt3R backbone unavailable
(OutOfMemoryError ...)". That reason does not start with ``error:``, so the incremental
runner counted the cell as answered and never retried it, and every reader that drops
skipped pairs lost the pair without a sign: an out-of-memory error on a shared GPU
shrank a population silently.

The rule tested here, once per wrapper: a wrapper skips only for "not applicable" (the
device gate; a declared requirement is the runner's check). A failure of the backbone
propagates; both eval runners write it as an ``error:`` row and the incremental runner
tries the cell again on the next run.

No backbone is loaded: the stand-in replaces the wrapper's loader and raises, the way an
out-of-memory error does when another job takes the GPU. CPU only.
"""

from __future__ import annotations

import csv
import importlib

import pytest

from gconbench.data.manifest import write_manifest
from gconbench.eval import incremental
from gconbench.eval.csv_rows import ERROR_PREFIX
from gconbench.eval.runner import _evaluate_one
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils.torch_state import IsolatedMetric

# metric name -> (module, name of the loader the stand-in replaces, owner of the loader:
# the wrapper class, or None for a module-level function)
_WRAPPERS = {
    "roma_warp_consistency": (
        "gconbench.metrics.roma_warp",
        "_ensure_model",
        "RoMaWarpConsistency",
    ),
    "met3r_consistency": ("gconbench.metrics.met3r", "_ensure_model", "MEt3RConsistency"),
    "dino_structure_distance": (
        "gconbench.metrics.dino_structure",
        "_ensure_model",
        "DINOStructureDistance",
    ),
    "neurvps_vp_consistency": ("gconbench.metrics.vanishing", "_load_variant", None),
    "clip_image_similarity": (
        "gconbench.metrics.clip_image",
        "_ensure_model",
        "CLIPImageSimilarity",
    ),
}

_OOM = "CUDA out of memory. Tried to allocate 2.00 GiB (stand-in)"


def _pair() -> CanonicalPair:
    def img(path: str) -> ImageRef:
        return ImageRef(
            path=path, sha256="a" * 64, height=4, width=4, channels=3, colorspace="sRGB"
        )

    return CanonicalPair(
        pair_id="p0",
        source_id="hypersim",  # a name the NeurVPS table knows
        source_version="v1",
        pair_kind="model_edit",
        input=img("in/0.png"),
        output=img("out/0.png"),
        geometry=Geometry(),
        license="X",
        provenance={},
    )


def _install_raising_backbone(monkeypatch, name: str) -> tuple[type, list[int]]:
    """Replace the wrapper's backbone loader by one that raises. Returns the registered
    wrapper class and the list the stand-in appends to on every call."""
    module_name, loader, owner = _WRAPPERS[name]
    module = importlib.import_module(module_name)  # registers the wrapper
    cls = incremental.registry.get(name)
    calls: list[int] = []

    def boom(*args, **kwargs):
        calls.append(1)
        raise RuntimeError(_OOM)

    monkeypatch.setattr(module if owner is None else getattr(module, owner), loader, boom)
    # A CUDA-only wrapper must get past its device gate, as on the compute box. The gate
    # itself stays as declared; only the device this CPU process reports is replaced.
    if cls.supported_devices is not None and "cpu" not in cls.supported_devices:
        monkeypatch.setattr(module, "resolve_device", lambda device=None: "cuda")
    return cls, calls


def _device(cls: type) -> str:
    return "cpu" if cls.supported_devices is None or "cpu" in cls.supported_devices else "cuda"


@pytest.mark.parametrize("name", sorted(_WRAPPERS))
def test_backbone_crash_is_an_error_row_and_is_retried(name, tmp_path, monkeypatch) -> None:
    cls, calls = _install_raising_backbone(monkeypatch, name)
    monkeypatch.setattr(incremental, "load_all", lambda: None)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [_pair()])
    out = tmp_path / "eval.csv"

    stats = incremental.run_incremental(manifest, [name], out, device=_device(cls))
    assert stats == {"written": 1, "remaining_before": 1}
    assert calls == [1], "the stand-in backbone was never reached (device gate?)"
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["skipped"] == "True"
    assert rows[0]["reason"].startswith(f"{ERROR_PREFIX} RuntimeError: CUDA out of memory"), rows[
        0
    ]["reason"]
    assert incremental._is_exception_row(rows[0])

    # Not an answer: the next run calls the metric on the cell again.
    stats = incremental.run_incremental(manifest, [name], out, device=_device(cls))
    assert stats == {"written": 1, "remaining_before": 1}
    assert calls == [1, 1]


@pytest.mark.parametrize("name", sorted(_WRAPPERS))
def test_backbone_crash_propagates_and_the_stock_runner_writes_an_error_row(
    name, monkeypatch
) -> None:
    cls, calls = _install_raising_backbone(monkeypatch, name)
    metric = cls(device=_device(cls))

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        metric(_pair())  # the wrapper itself returns no skip for a crash

    row = _evaluate_one(_pair(), IsolatedMetric(metric), device=_device(cls))
    assert row["skipped"] is True
    assert row["reason"].startswith(f"{ERROR_PREFIX} RuntimeError: CUDA out of memory")
    assert calls == [1, 1]


@pytest.mark.parametrize("name", sorted(_WRAPPERS))
def test_missing_package_is_an_error_row_too(name, monkeypatch) -> None:
    """A missing backbone package (the issue's own example) is not "not applicable":
    the wrapper must not keep an ``except ImportError: return skip``."""
    module_name, loader, owner = _WRAPPERS[name]
    module = importlib.import_module(module_name)
    cls = incremental.registry.get(name)

    def missing(*args, **kwargs):
        raise ImportError("No module named 'backbone_stand_in'")

    monkeypatch.setattr(module if owner is None else getattr(module, owner), loader, missing)
    if cls.supported_devices is not None and "cpu" not in cls.supported_devices:
        monkeypatch.setattr(module, "resolve_device", lambda device=None: "cuda")
    row = _evaluate_one(_pair(), IsolatedMetric(cls(device=_device(cls))), device=_device(cls))
    assert row["skipped"] is True
    assert row["reason"].startswith(f"{ERROR_PREFIX} ImportError: No module named")
