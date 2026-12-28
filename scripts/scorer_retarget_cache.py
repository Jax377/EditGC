"""Give a built scorer cache the targets of the current homography fit.

A cache holds, per pair, the matcher's maps and the targets. The targets depend on the
frame's best-fit homography (gconbench.scorer.builder.targets), not on the matcher. When
the fitting procedure changes (gconbench.scorer.homography.FIT_VERSION), the maps stay
valid and only targets can change. This script writes a NEW cache directory beside the
old one; the source cache is never modified.

Which pairs can change. The current fit returns the result of the loop started from all
points (the whole procedure of fit version 1) whenever more than half of the fitted
cells lie within the target floor of it. A target of 0 marks exactly such a cell. So a
pair whose stored targets are 0 on more than half of ALL cells, in both directions, is
unchanged by construction: its file is hard-linked. Every other pair is rebuilt on the
CPU from its index record (source x recipe, no matcher):

* first with the version-1 procedure, which must reproduce the stored target byte for
  byte, otherwise the script stops (the rebuilt truth would not be the truth the cache
  was built from);
* then with the current fit. The new file holds the stored maps and the new targets.

The new index carries ``fit_version`` and ``retargeted_from`` in every record and the
recomputed target shares of the rebuilt pairs; plan.json carries them in ``args``.

Caches of measured truth (recipe "camera") are refused: no cell of
measured truth is exact, so the shortcut above does not hold; rebuild them with
scripts/scorer_build_cache.py.

Usage (main venv, CPU only; relative paths are under the runs root). The output
directory must be on the volume of the source cache (hard links); create it as a
junction first if the source is one:
  python scripts/scorer_retarget_cache.py --cache scorer/cache/train_mask_v2raw640 \
      --out scorer/cache/train_mask_v2raw640_f2
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gconbench.scorer import homography
from gconbench.scorer.builder import build_example, get_source
from gconbench.scorer.builder import targets as targets_mod
from gconbench.scorer.builder.targets import direction_target
from gconbench.scorer.cache import INDEX, read_index
from gconbench.scorer.paths import runs_path

HALF = 0.5


def fit_version_1(src: np.ndarray, dst: np.ndarray, tau_min_refpx: float = 0.25):
    """The version 1 fitting procedure: the refit loop started from all points."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    ok = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    src, dst = src[ok], dst[ok]
    if len(src) < homography.MIN_POINTS:
        return None
    return homography._refit(src, dst, np.ones(len(src), dtype=bool), tau_min_refpx)


def unchanged_by_construction(rec: dict) -> bool:
    """More than half of all cells are preserved (target 0) in both directions."""
    return all(1.0 - rec[f"violated_{d}"] - rec[f"ignore_{d}"] > HALF for d in ("ab", "ba"))


def targets_v1(truth) -> tuple[np.ndarray, np.ndarray]:
    """Both directions' targets under fit version 1 (to check a rebuilt truth)."""
    current = targets_mod.fit_homography
    targets_mod.fit_homography = fit_version_1
    try:
        return (
            direction_target(truth.match_ab, truth.unknown_ab).as_uint8(),
            direction_target(truth.match_ba, truth.unknown_ba).as_uint8(),
        )
    finally:
        targets_mod.fit_homography = current


_SOURCES: dict = {}


def _source(dataset: str, split: str):
    if (dataset, split) not in _SOURCES:
        _SOURCES[(dataset, split)] = get_source(dataset)(split=split)
    return _SOURCES[(dataset, split)]


def retarget_one(job: tuple[str, str, dict]) -> dict:
    """Rebuild one pair and write its file with the stored maps and the new targets."""
    src_dir, out_dir, rec = job
    with np.load(Path(src_dir) / f"{rec['stem']}.npz") as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    ex = build_example(
        _source(rec["dataset"], rec["split"]),
        rec["item"],
        rec["recipe"],
        rec["seed"],
        rec["params"],
    )
    old_ab, old_ba = targets_v1(ex.truth)
    if not (
        np.array_equal(old_ab, arrays["target_ab"]) and np.array_equal(old_ba, arrays["target_ba"])
    ):
        return {
            "stem": rec["stem"],
            "error": "the rebuilt version-1 target differs from the stored one",
        }
    new_ab, new_ba = ex.target_ab.as_uint8(), ex.target_ba.as_uint8()
    changed = int((new_ab != old_ab).sum() + (new_ba != old_ba).sum())
    arrays["target_ab"], arrays["target_ba"] = new_ab, new_ba
    tmp = Path(out_dir) / f"{rec['stem']}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, Path(out_dir) / f"{rec['stem']}.npz")
    return {
        "stem": rec["stem"],
        "cells_changed": changed,
        "violated_ab": float(ex.target_ab.violated.mean()),
        "violated_ba": float(ex.target_ba.violated.mean()),
        "ignore_ab": float(ex.target_ab.ignore.mean()),
        "ignore_ba": float(ex.target_ba.ignore.mean()),
    }


def retarget(src: Path, out: Path, workers: int = 4) -> dict:
    """Write ``out`` from ``src``; returns the counts. Refuses an ``out`` that has an index."""
    index = read_index(src)
    if not index:
        raise SystemExit(f"{src} has no index")
    if (out / INDEX).is_file():
        raise SystemExit(f"{out} already has an index; use a new --out")
    if any(r.get("fit_version", 1) == homography.FIT_VERSION for r in index):
        raise SystemExit(f"{src} already holds targets of fit version {homography.FIT_VERSION}")
    if any(
        r["recipe"] == "camera" or r.get("measured_band", "no_loss") != "no_loss" for r in index
    ):
        raise SystemExit(f"{src} holds measured truth; rebuild it with scorer_build_cache.py")
    out.mkdir(parents=True, exist_ok=True)
    rebuild = [r for r in index if not unchanged_by_construction(r)]
    for r in index:
        dst = out / f"{r['stem']}.npz"
        if r in rebuild or dst.is_file():
            continue
        try:
            os.link(src / f"{r['stem']}.npz", dst)
        except OSError as exc:
            raise SystemExit(
                f"cannot hard-link into {out} ({exc}); put it on the volume of {src}"
            ) from exc
    jobs = [(str(src), str(out), r) for r in rebuild]
    if workers > 1 and len(jobs) > 1:
        with Pool(workers) as pool:
            results = list(pool.imap(retarget_one, jobs, chunksize=1))
    else:
        results = [retarget_one(j) for j in jobs]
    bad = [r for r in results if "error" in r]
    if bad:
        raise SystemExit(f"{len(bad)} pairs could not be retargeted, e.g. {bad[0]}")
    new = {r["stem"]: r for r in results}
    lines = []
    for r in index:
        rec = dict(r, fit_version=homography.FIT_VERSION, retargeted_from=src.name)
        if r["stem"] in new:
            rec.update({k: v for k, v in new[r["stem"]].items() if k != "stem"})
        lines.append(json.dumps(rec, sort_keys=True))
    plan_path = src / "plan.json"
    if plan_path.is_file():
        spec = json.loads(plan_path.read_text(encoding="utf-8"))
        spec["args"] = dict(
            spec.get("args", {}), fit_version=homography.FIT_VERSION, retargeted_from=src.name
        )
        (out / "plan.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    tmp = out / (INDEX + ".tmp")
    tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(tmp, out / INDEX)  # the index last: a killed run leaves no index and is redone
    return {
        "pairs": len(index),
        "linked": len(index) - len(rebuild),
        "rebuilt": len(rebuild),
        "pairs_changed": sum(1 for r in results if r["cells_changed"]),
        "cells_changed": sum(r["cells_changed"] for r in results),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    counts = retarget(runs_path(a.cache), runs_path(a.out), a.workers)
    print(f"[retarget] {a.cache} -> {a.out}: {json.dumps(counts)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
