"""Per-region aggregation of a vs-GT error map.

An estimator-vs-GT metric reports one scalar over the whole image, but the error
is rarely uniform: a depth net may track walls well and fail on thin clutter, or
nail a facade and miss the sky boundary. Aggregating the per-pixel error by a
region map (Hypersim ``semantic`` classes, multilum ``materials``, HoliCity plane
instances) turns the single floor into a per-class floor, which is where the
weakness actually is.

The region map travels in ``provenance["region_map_path"]`` (a data-root-relative
``.npy`` the adapter materialized), not the schema: it is metric metadata, not
geometry GT, so no schema field is added. ``region_breakdown`` reads it and fills
``MetricResult.per_region``; ``per_region_mean`` is the pure, tested core.
"""

from __future__ import annotations

import numpy as np


def per_region_mean(
    error_map: np.ndarray,
    region_map: np.ndarray,
    valid: np.ndarray,
    *,
    min_pixels: int = 64,
    max_regions: int = 40,
    ignore: tuple[int, ...] = (-1,),
) -> dict[str, float]:
    """Mean error per region id over valid pixels.

    Returns ``{str(region_id): mean_error}`` for the ``max_regions`` largest
    regions that have at least ``min_pixels`` valid pixels. ``ignore`` drops
    sentinel ids (e.g. Hypersim ``-1`` unlabeled). Non-finite error pixels are
    excluded so a NaN region (sky) does not poison its class mean.
    """
    error_map = np.asarray(error_map, dtype=np.float64)
    region_map = np.asarray(region_map)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(error_map)
    if region_map.shape != error_map.shape or not valid.any():
        return {}
    ids = region_map[valid]
    errs = error_map[valid]
    rows: list[tuple[int, float, int]] = []
    for rid in np.unique(ids):
        if int(rid) in ignore:
            continue
        sel = ids == rid
        count = int(sel.sum())
        if count < min_pixels:
            continue
        rows.append((int(rid), float(errs[sel].mean()), count))
    rows.sort(key=lambda r: -r[2])  # largest regions first
    return {str(rid): mean for rid, mean, _ in rows[:max_regions]}


def region_breakdown(error_map, valid, pair) -> dict[str, float] | None:
    """Per-region error for ``pair`` if it carries a ``region_map_path``, else None.

    Loads the adapter-materialized region map (a data-root-relative ``.npy``)
    and aggregates ``error_map`` by it. Returns ``None`` when no region map is
    declared, the file shape mismatches, or no region qualifies, so the caller
    leaves ``MetricResult.per_region`` unset.
    """
    rel = pair.provenance.get("region_map_path")
    if not rel:
        return None
    from gconbench.utils.paths import resolve_in_data

    region = np.squeeze(np.load(resolve_in_data(rel)))
    out = per_region_mean(np.asarray(error_map), region, np.asarray(valid))
    return out or None


__all__ = ["per_region_mean", "region_breakdown"]
