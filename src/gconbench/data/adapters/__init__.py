"""Source-dataset adapter registry.

Adapters read a native dataset on disk and emit ``CanonicalPair`` rows (the
contract is ``_base.SourceAdapter``). This registry maps a source id to a factory
so one command (``gconbench-ingest``) and the calibration noise floor can construct
any adapter by name. Factories import their module lazily, so ``import
gconbench.data.adapters`` does not pull heavy deps (h5py, PIL) until an adapter is
actually built.

Factories take ``**opts`` and forward them to the adapter's constructor, so a
sampling knob (``flow_targets``, ``anchor_stride``, ``max_cams_per_scene``, ...) is
reachable from the CLI as ``--adapter-opt k=v`` instead of only from Python. An
unknown key raises ``TypeError`` from the constructor rather than being ignored: a
silently-dropped sampling option would produce a plausible-looking run built on the
wrong ladder, which is the expensive kind of mistake here.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from gconbench.data.adapters._base import SourceAdapter
from gconbench.utils.paths import data_root


def _holicity(**opts: Any) -> SourceAdapter:
    from gconbench.data.adapters.holicity import HoliCityAdapter

    return HoliCityAdapter(data_root() / "holicity", **opts)


def _hypersim(**opts: Any) -> SourceAdapter:
    from gconbench.data.adapters.hypersim import HypersimAdapter

    return HypersimAdapter(data_root() / "hypersim", **opts)


def _scannetpp_pairs(**opts: Any) -> SourceAdapter:
    from gconbench.data.adapters.scannetpp_pairs import ScanNetPPPairsAdapter

    return ScanNetPPPairsAdapter(data_root() / "scannetpp", **opts)


def _hypersim_warp(**opts: Any) -> SourceAdapter:
    from gconbench.data.adapters.hypersim_warp import HypersimWarpAdapter

    return HypersimWarpAdapter(data_root() / "hypersim", **opts)


def _holicity_warp(**opts: Any) -> SourceAdapter:
    from gconbench.data.adapters.holicity_warp import HoliCityWarpAdapter

    return HoliCityWarpAdapter(data_root() / "holicity", **opts)


def _hypersim_recomb(**opts: Any) -> SourceAdapter:
    from gconbench.data.adapters.hypersim_recomb import HypersimRecombAdapter

    return HypersimRecombAdapter(data_root() / "hypersim", **opts)


def _multilum(**opts: Any) -> SourceAdapter:
    from gconbench.data.adapters.multilum import MultiLumAdapter

    return MultiLumAdapter(data_root() / "multilum", **opts)


def _aligned_images(**opts: Any) -> SourceAdapter:
    from gconbench.data.adapters.aligned_images import AlignedImagesAdapter

    return AlignedImagesAdapter(data_root() / "aligned_images", **opts)


# source id -> factory yielding a fresh adapter rooted under data_root().
ADAPTERS: dict[str, Callable[..., SourceAdapter]] = {
    "holicity": _holicity,
    "holicity_warp": _holicity_warp,
    "hypersim": _hypersim,
    "hypersim_warp": _hypersim_warp,
    "hypersim_recomb": _hypersim_recomb,
    "multilum": _multilum,
    "aligned_images": _aligned_images,
    "scannetpp_pairs": _scannetpp_pairs,
}

# Sources that populate the geometry GT block (depth/normals/camera), so the
# estimator-vs-GT noise floor can run on them. The rest are appearance-only
# positive controls (no GT to validate against).
GT_SOURCES: tuple[str, ...] = ("holicity", "hypersim")


def all_sources() -> list[str]:
    return sorted(ADAPTERS)


def build_adapter(source_id: str, **opts: Any) -> SourceAdapter:
    """Construct the adapter registered under ``source_id`` (rooted under data_root()).

    ``opts`` are forwarded verbatim to the adapter's constructor; an unknown key is
    a ``TypeError``, never a silent no-op.
    """
    try:
        factory = ADAPTERS[source_id]
    except KeyError:
        raise KeyError(f"unknown source {source_id!r}; known: {all_sources()}") from None
    return factory(**opts)


__all__ = ["ADAPTERS", "GT_SOURCES", "all_sources", "build_adapter"]
