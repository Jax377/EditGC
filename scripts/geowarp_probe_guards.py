"""Guards shared by the GeoWarp probes (geowarp_probe.py v1, geowarp_probe_v2.py).

Both probes check the following conditions.

  - a `.meta.json` sidecar per tag naming the setup (backbone, checkpoint path, WEIGHTS
    sha256, operating point, model_kind); the probe refuses to append to a CSV that has
    rows but no sidecar, or whose sidecar differs on any pinned key;
  - a failure budget (`--max-fail`, default 0): a per-pair exception aborts instead of
    silently shrinking the population;
  - a 0-byte or headerless CSV is new: the header is written and flushed before the
    first pair is scored (a crash right after start no longer leaves an unreadable file).

Sidecars written before this module (v2 only) have no `model_kind`; `defaults` supplies
the value those files imply ("raw"), so an unchanged tag is still accepted.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from PIL import Image

PIN_DEFAULTS = {"model_kind": "raw"}


def sidecar_path(out_csv: Path) -> Path:
    return out_csv.with_suffix(".meta.json")


def weights_sha256(state_dict: Mapping) -> str:
    """geowarp_v2_lib.state_dict_sha256 (imported lazily: it lives in scripts/training)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "training"))
    import geowarp_v2_lib as lib

    return lib.state_dict_sha256(state_dict)


def _read_rows(out_csv: Path) -> tuple[bool, list[dict]]:
    """(has_header, rows). A 0-byte file or one whose first line is not a header
    (no `pair_id` column) has no header."""
    if not out_csv.is_file() or out_csv.stat().st_size == 0:
        return False, []
    with out_csv.open(newline="", encoding="utf-8") as fh:
        first = next(csv.reader(fh), [])
        if "pair_id" not in first:
            return False, []
        fh.seek(0)
        return True, list(csv.DictReader(fh))


def csv_has_rows(out_csv: Path) -> bool:
    return bool(_read_rows(out_csv)[1])


def prepare_scores_csv(out_csv: Path, fields: Iterable[str]) -> set[str]:
    """Pair_ids already scored. A missing, 0-byte or headerless CSV is treated as new:
    the header is written and flushed now. A non-empty headerless file is moved aside
    to `<name>.headerless` (never overwritten silently)."""
    has_header, rows = _read_rows(out_csv)
    if has_header:
        return {r["pair_id"] for r in rows}
    if out_csv.is_file() and out_csv.stat().st_size > 0:
        aside = out_csv.with_name(out_csv.name + ".headerless")
        n = 1
        while aside.exists():
            n += 1
            aside = out_csv.with_name(f"{out_csv.name}.headerless{n}")
        out_csv.replace(aside)
        print(f"notice: {out_csv.name} had no header; moved to {aside.name}", flush=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        csv.DictWriter(fh, fieldnames=list(fields)).writeheader()
        fh.flush()
    return set()


def check_meta(
    out_csv: Path,
    meta: dict,
    keys: Iterable[str],
    defaults: Mapping | None = None,
) -> None:
    """Refuse to mix setups in one CSV. A CSV without scored rows (new, 0-byte,
    header-only) gets its sidecar (re)written; one with rows needs a sidecar that agrees
    with `meta` on every key (a key absent from an old sidecar reads as defaults[key])."""
    defaults = PIN_DEFAULTS if defaults is None else defaults
    side = sidecar_path(out_csv)
    if csv_has_rows(out_csv):
        if not side.is_file():
            raise SystemExit(
                f"{out_csv} has rows but no {side.name}; refusing to append (use a new --tag)"
            )
        old = json.loads(side.read_text(encoding="utf-8"))
        diff = {
            k: (old.get(k, defaults.get(k)), meta.get(k, defaults.get(k)))
            for k in keys
            if old.get(k, defaults.get(k)) != meta.get(k, defaults.get(k))
        }
        if diff:
            raise SystemExit(f"{out_csv} was scored with a different setup {diff}; use a new --tag")
    else:
        side.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def score_pairs(
    match: Callable,
    tasks: list[dict],
    out_csv: Path,
    max_fail: int,
    *,
    fields: list[str],
    stats_fn: Callable,
) -> None:
    """Score `tasks` with `match(im_a, im_b) -> (warp, cert)` and append to `out_csv`
    (resumable by pair_id). More than `max_fail` per-pair exceptions abort."""
    import torch

    done = prepare_scores_csv(out_csv, fields)
    todo = [t for t in tasks if t["pair_id"] not in done]
    print(f"{len(tasks)} pairs selected, {len(todo)} to score", flush=True)
    fails = 0
    with out_csv.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        for i, t in enumerate(todo):
            t0 = time.time()
            try:
                im_a = Image.open(t["_in"]).convert("RGB")
                im_b = Image.open(t["_out"]).convert("RGB")
                with torch.no_grad():
                    warp, cert = match(im_a, im_b)
            except Exception as exc:
                fails += 1
                print(f"FAIL {t['pair_id']}: {type(exc).__name__}: {exc}", flush=True)
                if fails > max_fail:
                    fh.flush()
                    raise SystemExit(
                        f"{fails} failure(s) > --max-fail {max_fail}; aborting"
                    ) from exc
                continue
            row = {k: t[k] for k in fields if k in t}
            row.update(stats_fn(warp, cert))
            row["secs"] = f"{time.time() - t0:.2f}"
            writer.writerow(row)
            if (i + 1) % 50 == 0:
                fh.flush()
                print(f"{i + 1}/{len(todo)} scored", flush=True)


BASE_PROBE_RES = 640  # the base model has no training resolution; 640 = the round-1 training resolution (v201base640)


def resolve_probe_res(
    requested: int | None, train_res, allow_mismatch: bool = False, default: int = BASE_PROBE_RES
) -> int:
    """Probe resolution. Default = the checkpoint's own training resolution (`train_res`,
    [ht, wt]); an explicit value that differs is refused unless allow_mismatch, because a
    candidate probed away from its training resolution is not comparable with a reference
    probed at the resolution it was trained for. No checkpoint (train_res None): `default`."""
    if train_res is None:
        return default if requested is None else requested
    ht, wt = train_res
    if ht != wt:
        raise SystemExit(f"checkpoint trained at non-square {ht}x{wt}: pass --res explicitly")
    if requested is None or requested == ht:
        return ht
    if allow_mismatch:
        return requested
    raise SystemExit(
        f"--res {requested} differs from the checkpoint's training resolution {ht}; pass "
        "--allow-res-mismatch to probe it there anyway"
    )
