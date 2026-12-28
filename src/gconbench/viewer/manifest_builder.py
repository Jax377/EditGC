"""Build the scene-grouped viewer manifest from CanonicalPair records.

The viewer renders by scene (= one input image). A scene contains one cell per
(preset, provider) combination, populated either from a successful pair or
from a failures.jsonl entry. A failed cell is kept (so a systematic provider
failure is visible in the sidebar) UNLESS the same cell also has a successful
pair: failures.jsonl is append-only across runs, so a transient failure that a
later --resume pass succeeded would otherwise show as a phantom error.

Provenance fields like ``preset_name`` live in ``CanonicalPair.provenance``,
not as top-level attributes (see ``schema.py`` ``extra="forbid"``).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

from gconbench.data.scene import (
    GT_VALIDATION_ROLE,
    classify_scene_type,
    pair_has_gt,
    scene_key_of,
)
from gconbench.schema import CanonicalPair
from gconbench.viewer import metric_info as metric_info_mod
from gconbench.viewer.scores import Scores


@dataclass(frozen=True)
class FailureRecord:
    item_id: str
    source_id: str
    preset_name: str
    provider_id: str
    sample_idx: int
    error: str
    status_code: int | None


def read_failures(path: str | Path) -> list[FailureRecord]:
    """Read ``failures.jsonl``. Returns ``[]`` if the file is absent."""
    p = Path(path)
    if not p.exists():
        return []
    out: list[FailureRecord] = []
    with open(p, encoding="utf-8") as f:
        for lineno, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # failures.jsonl is append-only; a killed run can tear its last
                # line. Skip the bad row instead of refusing to launch.
                logger.warning(f"failures.jsonl: skipping invalid JSON at line {lineno} of {p}")
                continue
            cell = row.get("cell") or {}
            out.append(
                FailureRecord(
                    item_id=cell.get("item_id", ""),
                    source_id=cell.get("source_id", ""),
                    preset_name=cell.get("preset_name", ""),
                    provider_id=cell.get("provider_id", ""),
                    sample_idx=int(cell.get("sample_idx", 0)),
                    error=str(row.get("error", "")),
                    status_code=row.get("status_code"),
                )
            )
    return out


def scan_diagnostics(run_dir: str | Path) -> dict[str, dict[str, dict[str, str]]]:
    """Read the diagnostics-cache ``index.json`` for a run.

    Returns ``{metric: {layer: {"kind", "label"}}}`` describing which visual
    layers ``gconbench-diagnostics`` produced, so the frontend offers only
    toggles that exist. Returns ``{}`` if diagnostics were never precomputed.
    """
    index_path = Path(run_dir) / "viewer_cache" / "diagnostics" / "index.json"
    if not index_path.exists():
        return {}
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _scan_layer_pairs(diag_cache: Path) -> dict[str, set[str]]:
    """Map ``pair_id -> {"metric/layer", ...}`` for artifacts present on disk.

    A layer counts as present for a pair when its primary artifact exists:
    ``{pair}__input.png`` (heatmap / rgb kinds) or ``{pair}.json`` (overlay).
    ``gconbench-diagnostics`` writes the input/output PNG pair atomically back
    to back, so keying on the input is sufficient.
    """
    out: dict[str, set[str]] = {}
    if not diag_cache.is_dir():
        return out
    for metric_dir in diag_cache.iterdir():
        if not metric_dir.is_dir():
            continue
        for layer_dir in metric_dir.iterdir():
            if not layer_dir.is_dir():
                continue
            key = f"{metric_dir.name}/{layer_dir.name}"
            for f in layer_dir.iterdir():
                name = f.name
                if name.endswith("__input.png"):
                    pid = name[: -len("__input.png")]
                elif name.endswith(".json"):
                    pid = name[: -len(".json")]
                else:
                    continue
                out.setdefault(pid, set()).add(key)
    return out


def annotate_availability(manifest: dict[str, Any], *, diag_cache: Path, data_root: Path) -> None:
    """Annotate each cell with what is actually available on disk for its pair.

    Mutates ``manifest`` in place, setting two fields per cell so the frontend
    offers only what exists instead of probing for absence with requests that
    404:

      - ``available_layers``: sorted ``"metric/layer"`` keys that have rendered
        diagnostic artifacts for this pair.
      - ``diff_available``: whether both source images (scene input + cell
        output) exist under ``data_root``. The diff endpoint computes
        ``|output - input|`` on demand from those files, so a ``--limit`` run
        that materialised only some of them cannot produce a diff for the rest.

    Failed cells get ``[]`` / ``False``. The run-global ``layers_available``
    catalog still decides which toggles exist; this decides which are live for
    each cell.
    """
    layer_pairs = _scan_layer_pairs(diag_cache)
    for scene in manifest.get("scenes", []):
        input_rel = (scene.get("input") or {}).get("path")
        input_ok = bool(input_rel) and (data_root / input_rel).is_file()
        for cell in scene.get("cells", []):
            if cell.get("status") != "ok":
                cell["available_layers"] = []
                cell["diff_available"] = False
                continue
            cell["available_layers"] = sorted(layer_pairs.get(cell.get("pair_id"), set()))
            output_rel = (cell.get("output") or {}).get("path")
            output_ok = bool(output_rel) and (data_root / output_rel).is_file()
            cell["diff_available"] = bool(input_ok and output_ok)


def _scene_label(scene_key: str) -> str:
    """Compact, sidebar-friendly label for a scene key.

    Image-path keys (flat-seed runs) use the filename stem
    (``raw/seed_inputs/aligned__00000064__1.png`` -> ``aligned__00000064__1``);
    namespaced scene keys drop the source prefix
    (``hypersim/ai_001/cam_00/frame.0000`` -> ``ai_001/cam_00/frame.0000``).
    """
    if scene_key.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        return Path(scene_key).stem
    return scene_key.split("/", 1)[1] if "/" in scene_key else scene_key


def build(
    pairs: Iterable[CanonicalPair],
    failures: Iterable[FailureRecord] = (),
    *,
    run_id: str,
    scores: Scores | None = None,
    layers_available: dict[str, dict[str, dict[str, str]]] | None = None,
) -> dict[str, Any]:
    """Group pairs + failures by scene -> cells.

    Returns a JSON-serializable dict.

    When ``scores`` is supplied (a parsed ``gconbench-eval`` CSV), each OK cell
    gains a ``metrics`` dict keyed by metric name (``{value, skipped, reason}``),
    joined by ``pair_id``. ``layers_available`` (from a diagnostics-cache scan)
    maps ``metric -> {layer_name: {"kind", "label"}}`` (the nested shape
    layers.js reads ``entry.kind`` / ``entry.label`` from) so the frontend only
    offers visual layers that were actually precomputed. Both default to
    absent.
    """
    pairs_list = list(pairs)
    failures_list = list(failures)
    scores = scores or Scores()
    layers_available = layers_available or {}

    preset_meta: dict[str, dict[str, str]] = {}
    provider_ids: set[str] = set()
    # Identities (input, preset, provider, sample) of cells that ultimately
    # succeeded, so a stale failure record for one is not shown as an error.
    succeeded_cells: set[tuple[str, str | None, str | None, int]] = set()

    scenes: dict[str, dict[str, Any]] = {}

    for pair in pairs_list:
        prov = pair.provenance
        # Generation rows always carry preset_name/provider_id; adapter-sourced
        # rows (GT/control pairs from a dataset adapter) do not. Fall back to the
        # provenance role / source_id so those scenes are browsable instead of
        # KeyError-ing the whole manifest build.
        preset_name = prov.get("preset_name") or prov.get("role") or pair.source_id
        provider_id = prov.get("provider_id") or pair.source_id
        provider_ids.add(provider_id)
        succeeded_cells.add(
            (
                pair.input.path,
                prov.get("preset_name"),
                prov.get("provider_id"),
                int(prov.get("sample_idx", "0")),
            )
        )

        if preset_name not in preset_meta:
            preset_meta[preset_name] = {
                "category": prov.get("preset_category", ""),
                "intensity": prov.get("preset_intensity", ""),
                "expected_band": prov.get("preset_expected_band", ""),
                "prompt_text": prov.get("prompt_text", ""),
            }

        # Group by the fixed-geometry scene key (the single definition in
        # gconbench.data.scene). For flat-seed generation runs this is the input
        # path, preserving the legacy one-input-per-scene behaviour; for ingested
        # / chained runs it groups a capture's GT and edits into one scene.
        scene_key = scene_key_of(pair)
        scene = scenes.get(scene_key)
        if scene is None:
            scene = {
                "item_id": scene_key,
                "scene_key": scene_key,
                "scene_label": _scene_label(scene_key),
                "source_id": pair.source_id,
                "source_version": pair.source_version,
                "input": {
                    "path": pair.input.path,
                    "sha256": pair.input.sha256,
                    "width": pair.input.width,
                    "height": pair.input.height,
                },
                "cells": [],
            }
            scenes[scene_key] = scene

        scene["cells"].append(
            {
                "pair_id": pair.pair_id,
                "preset_name": preset_name,
                "provider_id": provider_id,
                "provider_version": prov.get("provider_version", ""),
                "sample_idx": int(prov.get("sample_idx", "0")),
                "status": "ok",
                "error": None,
                "pair_kind": pair.pair_kind,
                "role": prov.get("role", ""),
                "control_polarity": prov.get("control_polarity", ""),
                "has_gt": pair_has_gt(pair),
                # Part of the scene input this cell is compared on (aligned rows only).
                "input_crop": list(pair.input.crop) if pair.input.crop else None,
                # Sub-pixel box of the output the metrics resample (exactly aligned rows only).
                "output_box": (
                    list(pair.output.resample_box) if pair.output.resample_box else None
                ),
                "output": {
                    "path": pair.output.path,
                    "sha256": pair.output.sha256,
                    "width": pair.output.width,
                    "height": pair.output.height,
                },
                "license": pair.license,
                "metrics": scores.by_pair.get(pair.pair_id, {}),
            }
        )

    # Failed cells: synthesize entries so they show in the sidebar. But
    # failures.jsonl is append-only ACROSS runs, so it accumulates records for
    # cells that failed in an early pass and then succeeded on a later --resume.
    # Skip a failure whose cell has a successful pair: it worked on retry and must
    # not show as an error. Only truly-failed cells (no successful pair) remain.
    for fail in failures_list:
        if (
            fail.item_id,
            fail.preset_name,
            fail.provider_id,
            fail.sample_idx,
        ) in succeeded_cells:
            continue
        provider_ids.add(fail.provider_id)
        if fail.preset_name and fail.preset_name not in preset_meta:
            # Failed before we ever saw this preset succeed. Fields unknown.
            preset_meta[fail.preset_name] = {
                "category": "",
                "intensity": "",
                "expected_band": "",
                "prompt_text": "",
            }

        # Failures carry the input item id (the scene key for flat-seed runs).
        item_id = fail.item_id
        if item_id not in scenes:
            # Scene has zero successful pairs. Create a stub with no input dims.
            scenes[item_id] = {
                "item_id": item_id,
                "scene_key": item_id,
                "scene_label": _scene_label(item_id),
                "source_id": fail.source_id,
                "source_version": "",
                "input": {
                    "path": item_id,
                    "sha256": "",
                    "width": 0,
                    "height": 0,
                },
                "cells": [],
            }

        scenes[item_id]["cells"].append(
            {
                "pair_id": None,
                "preset_name": fail.preset_name,
                "provider_id": fail.provider_id,
                "provider_version": "",
                "sample_idx": fail.sample_idx,
                "status": "failed",
                "error": fail.error,
                "pair_kind": None,
                "role": "",
                "control_polarity": "",
                "has_gt": False,
                "output": None,
                "license": None,
            }
        )

    # Stable ordering: scenes by item_id, cells by (preset category order, preset name).
    category_order = {"calibration": 0, "preserving": 1, "changing": 2, "": 3}

    def _cell_sort_key(cell: dict[str, Any]) -> tuple[int, str, str, int]:
        meta = preset_meta.get(cell["preset_name"], {})
        cat = meta.get("category", "")
        return (
            category_order.get(cat, 99),
            cell["preset_name"],
            cell["provider_id"],
            cell["sample_idx"],
        )

    scenes_sorted = sorted(scenes.values(), key=lambda s: s["item_id"])
    for scene in scenes_sorted:
        scene["cells"].sort(key=_cell_sort_key)
        # Aggregate counts for sidebar badges.
        total = len(scene["cells"])
        failed = sum(1 for c in scene["cells"] if c["status"] == "failed")
        scene["counts"] = {"total": total, "ok": total - failed, "failed": failed}
        # Scene-level role summary (drives GT / variant badges and lets the dock
        # tell GT captures, real appearance variants, and model edits apart).
        ok_cells = [c for c in scene["cells"] if c["status"] == "ok"]
        scene["has_gt"] = any(c.get("has_gt") for c in ok_cells)
        scene["n_real_variants"] = sum(
            1
            for c in ok_cells
            if c.get("pair_kind") == "real_real" or c.get("role") == "positive_control"
        )
        scene["n_gt_validation"] = sum(1 for c in ok_cells if c.get("role") == GT_VALIDATION_ROLE)
        scene["n_edits"] = sum(1 for c in ok_cells if c.get("pair_kind") == "model_edit")
        # Derived display type the viewer keys its default lens off (the rule lives in
        # data.scene so eval/ingest share one definition). Computed from the same ok
        # cells as the badges above, so it cannot drift from them.
        scene["scene_type"] = classify_scene_type(
            n_gt_validation=scene["n_gt_validation"],
            n_real_variants=scene["n_real_variants"],
            n_edits=scene["n_edits"],
        )

    return {
        "run_id": run_id,
        "provider_ids": sorted(provider_ids),
        "preset_meta": preset_meta,
        "scenes": scenes_sorted,
        "metric_info": metric_info_mod.as_json_dict(),
        "set_metrics": dict(scores.set_level),
        "layers_available": layers_available,
    }


__all__ = [
    "FailureRecord",
    "annotate_availability",
    "build",
    "read_failures",
    "scan_diagnostics",
]
