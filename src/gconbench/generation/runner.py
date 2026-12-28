"""Run a generation matrix and write a CanonicalPair manifest.

Resume is implemented at the runner level by reading the existing manifest
(if any), building a ``{pair_id: output_sha256}`` map, and skipping cells
whose pair_id is already present AND whose output file matches its recorded
sha256. Half-corrupted runs regenerate cleanly.

Failures (after the provider exhausts its own retries) are appended to a
sidecar ``failures.jsonl`` so the manifest stays valid for downstream eval.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger
from PIL import Image
from tqdm import tqdm

from gconbench.data.manifest import (
    append_line,
    append_pair,
    dedupe_manifest_keep_last,
    read_manifest,
)
from gconbench.generation.config import GenerationRunConfig, PresetFilter, ProviderCfg
from gconbench.generation.loaders import build_loader
from gconbench.generation.loaders._base import InputItem, InputLoader
from gconbench.generation.pair_builder import build_pair, cell_pair_id
from gconbench.generation.paths import output_rel_path
from gconbench.generation.presets import PromptPreset, load_presets_dir
from gconbench.generation.providers import build_provider
from gconbench.generation.providers._base import EditError, EditProvider
from gconbench.utils.hashing import sha256_file
from gconbench.utils.paths import resolve_in_data, runs_root
from gconbench.utils.seed import set_all_seeds


@dataclass(frozen=True)
class Cell:
    item: InputItem
    preset: PromptPreset
    provider_id: str
    sample_idx: int


@dataclass
class RunSummary:
    total_cells: int
    succeeded: int
    skipped_resume: int
    failed: int
    manifest_path: Path
    failures_path: Path


def _filter_presets(
    presets: list[PromptPreset],
    cfg_filter: PresetFilter,
    extra_filter: dict[str, str | set[str]] | None,
) -> list[PromptPreset]:
    cats: set[str] | None = set(cfg_filter.categories) if cfg_filter.categories else None
    names: set[str] | None = set(cfg_filter.names) if cfg_filter.names else None
    intensities: set[str] | None = set(cfg_filter.intensities) if cfg_filter.intensities else None
    if extra_filter:
        for key, vals in extra_filter.items():
            # Accept a single value (library callers) or a set (the CLI's
            # repeatable --filter).
            vals_set = {vals} if isinstance(vals, str) else set(vals)
            if key == "category":
                cats = (cats or set()) | vals_set
            elif key == "name":
                names = (names or set()) | vals_set
            elif key == "intensity":
                intensities = (intensities or set()) | vals_set
            else:
                raise ValueError(
                    f"unknown CLI --filter key: {key!r} (valid: category, name, intensity)"
                )
    out = list(presets)
    if cats is not None:
        out = [p for p in out if p.category in cats]
    if names is not None:
        out = [p for p in out if p.name in names]
    if intensities is not None:
        out = [p for p in out if p.intensity in intensities]
    if not out:
        raise ValueError("preset filter excluded every preset")
    return out


def build_cells(
    items: Iterable[InputItem],
    presets: list[PromptPreset],
    provider_ids: list[str],
    samples_per_cell: int,
) -> Iterator[Cell]:
    for item in items:
        for preset in presets:
            for provider_id in provider_ids:
                for s in range(samples_per_cell):
                    yield Cell(
                        item=item,
                        preset=preset,
                        provider_id=provider_id,
                        sample_idx=s,
                    )


def _assert_unique_cells(
    cells: list[Cell],
    providers: dict[str, EditProvider],
    *,
    output_subdir: str,
    run_id: str,
) -> None:
    """Fail fast when two cells would share an output path or a pair_id.

    Reachable via duplicate upstream pair_ids (the manifest loader passes them
    through verbatim) or item-id collisions; either way the later cell would
    silently overwrite the earlier one's output, leaving two manifest rows
    pointing at one file and corrupting scores downstream.
    """
    seen_out: dict[str, Cell] = {}
    seen_pid: dict[str, Cell] = {}
    problems: list[str] = []
    for cell in cells:
        provider = providers[cell.provider_id]
        out_rel = output_rel_path(
            output_subdir=output_subdir,
            provider_id=provider.provider_id,
            run_id=run_id,
            preset_name=cell.preset.name,
            item_id=cell.item.item_id,
            sample_idx=cell.sample_idx,
        )
        pid = cell_pair_id(
            item=cell.item, provider=provider, preset=cell.preset, sample_idx=cell.sample_idx
        )
        prev = seen_out.setdefault(out_rel, cell)
        if prev is not cell:
            problems.append(
                f"output path collision {out_rel!r}: item ids "
                f"{prev.item.item_id!r} and {cell.item.item_id!r}"
            )
        prev = seen_pid.setdefault(pid, cell)
        if prev is not cell:
            problems.append(
                f"pair_id collision {pid}: item ids {prev.item.item_id!r} and {cell.item.item_id!r}"
            )
    if problems:
        shown = "; ".join(problems[:5])
        raise ValueError(f"{len(problems)} cell collision(s), refusing to run: {shown}")


def _existing_pair_ids(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.exists():
        return {}
    return {pair.pair_id: pair.output.sha256 for pair in read_manifest(manifest_path)}


def _resume_skip(pair_id: str, output_abs: Path, existing: dict[str, str]) -> bool:
    expected = existing.get(pair_id)
    if expected is None:
        return False
    if not output_abs.exists():
        logger.warning(f"resume: file missing for {pair_id}, will regenerate")
        return False
    actual = sha256_file(output_abs)
    if actual != expected:
        logger.warning(f"resume: sha mismatch for {pair_id}, will regenerate")
        return False
    return True


def _record_failure(
    path: Path,
    cell: Cell | None,
    error: str,
    status_code: Any | None,
) -> None:
    record: dict[str, Any] = {
        "cell": None
        if cell is None
        else {
            "item_id": cell.item.item_id,
            "source_id": cell.item.source_id,
            "preset_name": cell.preset.name,
            "provider_id": cell.provider_id,
            "sample_idx": cell.sample_idx,
        },
        "error": error,
        "status_code": status_code,
    }
    append_line(path, json.dumps(record))


def run_generation(
    cfg: GenerationRunConfig,
    *,
    dry_run: bool = False,
    resume: bool = False,
    no_write: bool = False,
    extra_preset_filter: dict[str, str | set[str]] | None = None,
    workers_override: int | None = None,
    limit_override: int | None = None,
    only_pair_ids: set[str] | None = None,
) -> RunSummary:
    # Activate the run config's seed (declared as cfg.seed but previously unused)
    # so any RNG-using provider (mock_deterministic, a local diffusers backbone)
    # is reproducible across runs.
    set_all_seeds(cfg.seed)
    presets = _filter_presets(
        load_presets_dir(cfg.presets_dir),
        cfg.preset_filter,
        extra_preset_filter,
    )
    logger.info(f"presets after filter: {len(presets)} ({[p.name for p in presets]})")

    input_cfg = cfg.input
    if limit_override is not None:
        input_cfg = input_cfg.model_copy(update={"limit": limit_override})
    loader: InputLoader = build_loader(input_cfg)
    items: list[InputItem] = list(loader)
    logger.info(f"inputs: {len(items)} (loader={loader.loader_id})")

    prov_cfgs: dict[str, ProviderCfg] = {pc.id: pc for pc in cfg.providers}
    providers: dict[str, EditProvider] = {
        pc.id: build_provider(pc, cfg.retry) for pc in cfg.providers
    }
    logger.info(f"providers: {sorted(providers)}")

    cells = list(build_cells(items, presets, [pc.id for pc in cfg.providers], cfg.samples_per_cell))

    # Regeneration: keep only the cells whose deterministic pair_id was flagged.
    # pair_id is keyed on (source, item, provider, preset, sample), all known
    # here, so a viewer-flagged pair maps back to exactly one cell.
    if only_pair_ids is not None:
        matched: set[str] = set()
        kept: list[Cell] = []
        for c in cells:
            pid = cell_pair_id(
                item=c.item,
                provider=providers[c.provider_id],
                preset=c.preset,
                sample_idx=c.sample_idx,
            )
            if pid in only_pair_ids:
                kept.append(c)
                matched.add(pid)
        unmatched = only_pair_ids - matched
        if unmatched:
            logger.warning(
                f"regenerate: {len(unmatched)} flagged pair_id(s) matched no cell in this "
                f"config (wrong config, or the preset/input was filtered out): "
                f"{sorted(unmatched)[:5]}"
            )
        cells = kept
        logger.info(f"regenerate: selected {len(cells)} flagged cell(s) of {len(only_pair_ids)}")

    total = len(cells)
    logger.info(
        f"matrix: {len(items)} inputs x {len(presets)} presets x "
        f"{len(providers)} providers x {cfg.samples_per_cell} samples = {total} cells"
    )
    _assert_unique_cells(cells, providers, output_subdir=cfg.output_subdir, run_id=cfg.run_id)

    manifest_path = runs_root() / cfg.run_id / cfg.manifest_path
    failures_path = runs_root() / cfg.run_id / "failures.jsonl"

    if dry_run:
        per_provider = len(items) * len(presets) * cfg.samples_per_cell
        for pid in sorted(providers):
            logger.info(f"dry-run: {pid}: {per_provider} calls")
        logger.info(f"dry-run: total calls: {total}")
        return RunSummary(
            total_cells=total,
            succeeded=0,
            skipped_resume=0,
            failed=0,
            manifest_path=manifest_path,
            failures_path=failures_path,
        )

    existing = _existing_pair_ids(manifest_path) if resume else {}
    workers = workers_override if workers_override is not None else cfg.concurrency.workers
    timeout = cfg.concurrency.per_call_timeout_s
    max_runner_requeues = cfg.retry.runner_requeue_attempts

    succeeded = 0
    skipped = 0
    failed = 0
    requeued_total = 0

    def _process(cell: Cell):
        provider = providers[cell.provider_id]
        prov_cfg = prov_cfgs[cell.provider_id]
        merged_params = {**prov_cfg.default_params, **cell.preset.params_override}

        out_rel = output_rel_path(
            output_subdir=cfg.output_subdir,
            provider_id=provider.provider_id,
            run_id=cfg.run_id,
            preset_name=cell.preset.name,
            item_id=cell.item.item_id,
            sample_idx=cell.sample_idx,
        )
        out_abs = resolve_in_data(out_rel)
        pair_id = cell_pair_id(
            item=cell.item,
            provider=provider,
            preset=cell.preset,
            sample_idx=cell.sample_idx,
        )

        if resume and _resume_skip(pair_id, out_abs, existing):
            return ("skipped", cell, pair_id, None, None)

        request_id = f"{cfg.run_id}:{pair_id}"
        input_abs = resolve_in_data(cell.item.image_ref.path)
        with Image.open(input_abs) as img:
            input_image = img.convert("RGB").copy()

        try:
            edit_result = provider.edit(
                input_image, cell.preset.prompt_text, merged_params, request_id=request_id
            )
        except EditError as e:
            return ("failed", cell, pair_id, None, e)

        if no_write:
            return ("succeeded_nowrite", cell, pair_id, None, None)

        built = build_pair(
            item=cell.item,
            preset=cell.preset,
            provider=provider,
            sample_idx=cell.sample_idx,
            edit_result=edit_result,
            output_rel=out_rel,
            run_id=cfg.run_id,
            effective_params=merged_params,
            loader_id=loader.loader_id,
            model_output_license_label=provider.model_output_license_label,
        )
        return ("ok", cell, pair_id, built, None)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with (
        ThreadPoolExecutor(max_workers=workers) as ex,
        tqdm(total=total, desc="generate") as bar,
    ):
        # Future -> (cell, attempt_index). attempt_index is 0 on first try,
        # incremented on each runner-level requeue. Provider-internal retries
        # do not bump it; only post-provider re-submissions do.
        in_flight: dict[Future, tuple[Cell, int]] = {}
        in_flight_cap = max(workers * 4, workers + 1)
        cell_iter = iter(cells)

        def _submit(cell: Cell, attempt: int) -> None:
            in_flight[ex.submit(_process, cell)] = (cell, attempt)

        def _submit_next_fresh() -> None:
            try:
                _submit(next(cell_iter), 0)
            except StopIteration:
                return

        # Initial fill.
        for _ in range(in_flight_cap):
            try:
                _submit(next(cell_iter), 0)
            except StopIteration:
                break

        while in_flight:
            done, _pending = wait(in_flight.keys(), return_when=FIRST_COMPLETED, timeout=timeout)
            if not done:
                # Nothing completed in `timeout` seconds. Surface, keep waiting.
                logger.warning(
                    f"no completions in {timeout}s; {len(in_flight)} cells still in flight"
                )
                continue

            for future in done:
                cell, attempt = in_flight.pop(future)
                try:
                    status, _cell_echo, pair_id, built, err = future.result()
                except Exception as e:
                    failed += 1
                    logger.error(f"unexpected runner exception for cell: {e!r}")
                    _record_failure(failures_path, cell, repr(e), None)
                    bar.update(1)
                    _submit_next_fresh()
                    continue

                if (
                    status == "failed"
                    and err is not None
                    and getattr(err, "transient", False)
                    and attempt < max_runner_requeues
                ):
                    requeued_total += 1
                    logger.info(
                        f"requeue {pair_id} (transient, runner attempt "
                        f"{attempt + 1}/{max_runner_requeues}): {err}"
                    )
                    _submit(cell, attempt + 1)
                    continue

                if status == "skipped":
                    skipped += 1
                elif status == "failed":
                    failed += 1
                    logger.warning(f"failed cell {pair_id}: {err}")
                    _record_failure(
                        failures_path,
                        cell,
                        str(err),
                        getattr(err, "status_code", None),
                    )
                elif status == "succeeded_nowrite":
                    succeeded += 1
                elif status == "ok":
                    assert built is not None
                    succeeded += 1
                    append_pair(manifest_path, built.pair)

                bar.update(1)
                _submit_next_fresh()

    logger.info(
        f"done: {succeeded} succeeded, {skipped} skipped (resume), "
        f"{failed} failed, {requeued_total} requeued"
    )
    return RunSummary(
        total_cells=total,
        succeeded=succeeded,
        skipped_resume=skipped,
        failed=failed,
        manifest_path=manifest_path,
        failures_path=failures_path,
    )


# Offset added to cfg.seed when reseeding a regeneration, so seedable local
# editors draw a *fresh* sample instead of reproducing the flagged-bad output.
# Cloud editors have no seed and re-sample regardless.
REGEN_SEED_OFFSET = 1_000_003


def load_regen_flags(flag_path: str | Path) -> set[str]:
    """Read the viewer's ``regen_flags.json`` and return the flagged pair_ids.

    The file is a ``{pair_id: {provider_id, preset_name, prompt_text, ...}}``
    map written by the viewer's flag endpoint. A bare list of ids is also
    accepted for hand-authored flag files.
    """
    p = Path(flag_path)
    if not p.exists():
        raise FileNotFoundError(f"regen flags file not found: {p}")
    data = _json_load(p)
    if isinstance(data, dict):
        return set(data.keys())
    if isinstance(data, list):
        return {str(x) for x in data}
    raise ValueError(
        f"regen flags file {p} must be a JSON object or list, got {type(data).__name__}"
    )


def _json_load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def regenerate_flagged(
    cfg: GenerationRunConfig,
    flag_path: str | Path,
    *,
    reseed: bool = True,
    workers_override: int | None = None,
) -> RunSummary:
    """Re-run only the viewer-flagged cells and collapse the manifest.

    Reuses the full generation machinery restricted to the flagged pair_ids
    (``run_generation(only_pair_ids=...)``, resume off so the bad output is
    overwritten), then dedupes the manifest keeping the fresh row per id. With
    ``reseed`` (default), bumps ``cfg.seed`` so seedable local editors draw a
    new sample; cloud editors re-sample regardless. Note: if a preset or
    provider pins an explicit ``seed`` in its params, that pin overrides the
    bump and a local editor would reproduce the same output, use a different
    provider or clear the pinned seed to force diversity.
    """
    flagged = load_regen_flags(flag_path)
    manifest_path = runs_root() / cfg.run_id / cfg.manifest_path
    failures_path = runs_root() / cfg.run_id / "failures.jsonl"
    if not flagged:
        logger.info("regenerate: no flags in file, nothing to do")
        return RunSummary(0, 0, 0, 0, manifest_path, failures_path)

    if reseed:
        cfg = cfg.model_copy(update={"seed": cfg.seed + REGEN_SEED_OFFSET})
        logger.info(f"regenerate: reseeded to {cfg.seed} for fresh samples")

    logger.info(f"regenerate: {len(flagged)} flagged cell(s) from {flag_path}")
    summary = run_generation(
        cfg,
        resume=False,
        only_pair_ids=flagged,
        workers_override=workers_override,
    )
    if summary.succeeded:
        collapsed = dedupe_manifest_keep_last(summary.manifest_path)
        logger.info(f"regenerate: manifest collapsed to {collapsed} unique rows")
    return summary


__all__ = [
    "Cell",
    "RunSummary",
    "build_cells",
    "load_regen_flags",
    "regenerate_flagged",
    "run_generation",
]
