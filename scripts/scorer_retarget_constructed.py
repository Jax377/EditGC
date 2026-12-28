"""Give the constructed test pairs the targets of the current homography fit.

The with-minus-without pairs on the fresh HoliCity test edits (scripts/scorer_build_constructed.py) were built on 2026-11-05 with fit version 1. A pair's image does not depend on the
fit; its per-cell targets and the two ``target_area_*_pct`` answers do. Version 2 fixed the fit
(gconbench.scorer.homography.FIT_VERSION = 2): a rigidly moved region of 12.5 % of the frame
or more pulled the version-1 fit, and the stored answers of such pairs have to be rebuilt
before the test read. CPU only, no matcher, no head: no test score is read here.

Per pair:

* Unchanged by construction (the rule of scripts/scorer_retarget_cache.py): the stored targets
  are 0 on more than half of all cells in both directions. The current fit then returns the
  version-1 result, so the pair is kept as it is. ``--verify-kept N`` rebuilds a seeded sample
  of N such pairs anyway and stops if one of them would change.
* Every other pair is rebuilt from its plan entry. The rebuilt image must equal the stored
  image pixel for pixel, and the targets under fit version 1 must equal the stored targets
  byte for byte; otherwise the script stops (the rebuilt truth would not be the truth the set
  was built from). Then the targets of the current fit are written. The version-1 file is
  copied to ``targets_fit1/`` first.

After all pairs: ``index.jsonl`` and ``answers.csv`` get the new ``target_area_*_pct`` of the
changed pairs (the old files are kept as ``index_fit1.jsonl`` and ``answers_fit1.csv``), and
``retarget_fit2.json`` records what was done. ``manifest.jsonl``, ``plan.json`` and the images
are not written. A run that was killed is simply run again: a pair with a file in
``targets_fit1/`` is always rebuilt, and one whose stored targets already are the current
ones is recognised. A finished set (the record exists) is refused.

    python scripts/scorer_retarget_constructed.py --dry-run     # counts only, writes nothing
    python scripts/scorer_retarget_constructed.py [--workers 12] [--verify-kept 200]
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"  # before numpy loads; spawned workers inherit it

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from gconbench.scorer import homography  # noqa: E402
from gconbench.scorer.builder import targets as targets_mod  # noqa: E402
from gconbench.scorer.constructed import (  # noqa: E402
    ANSWER_FIELDS,
    RUN_ID,
    TestEdits,
    build_pair,
    read_edits,
)
from gconbench.utils.paths import data_root, runs_root  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scorer_retarget_cache import fit_version_1  # noqa: E402

HALF = 0.5
RECORD = "retarget_fit2.json"
BACKUP_TARGETS = "targets_fit1"
AREAS = ("target_area_ab_pct", "target_area_ba_pct")
_SOURCE: TestEdits | None = None
_RUN: Path | None = None
_DRY = True


def read_index(path: Path) -> list[dict]:
    """The index records in file order (a killed writer's unterminated last line is cut)."""
    raw = path.read_text(encoding="utf-8")
    lines = raw.split("\n")
    if not raw.endswith("\n"):
        lines = lines[:-1]
    return [json.loads(x) for x in lines if x.strip()]


def load_targets(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as z:
        return np.asarray(z["target_ab"]), np.asarray(z["target_ba"])


def unchanged_by_construction(t_ab: np.ndarray, t_ba: np.ndarray) -> bool:
    """More than half of all cells are preserved (target 0) in both directions."""
    return all(float((t == 0).mean()) > HALF for t in (t_ab, t_ba))


def build_v1(source: TestEdits, entry: dict):
    """The pair as fit version 1 built it (the image is the same under every fit)."""
    current = targets_mod.fit_homography
    targets_mod.fit_homography = fit_version_1
    try:
        return build_pair(source, entry)
    finally:
        targets_mod.fit_homography = current


def _same(a: tuple[np.ndarray, np.ndarray], b: tuple[np.ndarray, np.ndarray]) -> bool:
    return np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def retarget_one(job: tuple[dict, str, bool]) -> dict:
    """One pair: ``kept`` (unchanged by construction), ``same`` (rebuilt, the fit changes
    nothing), ``changed`` (new targets written), ``already`` (a killed run wrote them)."""
    entry, image_rel, force = job
    assert _SOURCE is not None and _RUN is not None
    pid = entry["pair_id"]
    out = {"pair_id": pid, "recipe": entry["recipe"], "size_bin": entry["size_bin"]}
    try:
        path = _RUN / "targets" / f"{pid}.npz"
        stored = load_targets(path)
        # a backup marks a pair that a killed run was rewriting: its new target may already
        # be in place, and that one is mostly preserved, so the shortcut must not keep it
        resumed = (_RUN / BACKUP_TARGETS / path.name).is_file()
        kept = unchanged_by_construction(*stored) and not resumed
        if kept and not force:
            return dict(out, state="kept")
        new = build_pair(_SOURCE, entry)
        image = np.array(Image.open(_SOURCE.root / image_rel).convert("RGB"))
        if not np.array_equal(image, new.image_b):
            return dict(out, error="the rebuilt image differs from the stored image")
        t_new = (new.target_ab.as_uint8(), new.target_ba.as_uint8())
        areas = {k: new.answer[k] for k in AREAS}
        if kept:  # a verification sample: the shortcut says nothing changes
            if not _same(stored, t_new):
                return dict(out, error="a pair kept by the shortcut changes under the current fit")
            return dict(out, state="kept", verified=True)
        old = build_v1(_SOURCE, entry)
        t_old = (old.target_ab.as_uint8(), old.target_ba.as_uint8())
        if _same(t_old, t_new):
            if not _same(stored, t_new):
                return dict(out, error="the stored target is not the rebuilt target")
            return dict(out, state="same")
        if _same(stored, t_new):
            return dict(out, state="already", **areas)
        if not _same(stored, t_old):
            return dict(out, error="the stored target is neither the version-1 nor the current one")
        cells = int((t_new[0] != t_old[0]).sum() + (t_new[1] != t_old[1]).sum())
        if not _DRY:
            backup = _RUN / BACKUP_TARGETS / path.name
            backup.parent.mkdir(parents=True, exist_ok=True)
            if not backup.is_file():
                shutil.copy2(path, backup)
            tmp = path.with_name(path.stem + ".tmp.npz")
            np.savez_compressed(tmp, target_ab=t_new[0], target_ba=t_new[1])
            os.replace(tmp, path)
        old_areas = {f"old_{k}": old.answer[k] for k in AREAS}
        return dict(out, state="changed", cells_changed=cells, **areas, **old_areas)
    except Exception as e:  # one pair's failure is reported, the set is then not finalised
        return dict(out, error=f"{type(e).__name__}: {e}")


def _init(rows: list[dict], data: str, run: str, dry: bool) -> None:
    global _SOURCE, _RUN, _DRY
    cv2.setNumThreads(1)  # as the builder: the stored images are the single-threaded ones
    _SOURCE = TestEdits(rows, data_root=Path(data))
    _RUN, _DRY = Path(run), dry


def _lower_priority() -> None:
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def write_answers(path: Path, plan: list[dict], by_id: dict[str, dict]) -> None:
    """answers.csv as scripts/scorer_build_constructed.py writes it: plan order, ANSWER_FIELDS."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ANSWER_FIELDS)
        w.writeheader()
        for e in plan:
            w.writerow(by_id[e["pair_id"]]["answer"])
    os.replace(tmp, path)


def retarget(
    out: Path,
    rows: list[dict],
    data: Path,
    workers: int = 12,
    dry_run: bool = True,
    verify_kept: int = 0,
    recipes: list[str] | None = None,
) -> dict:
    """Retarget the constructed set in ``out``; returns the counts (and writes the record)."""
    if (out / RECORD).is_file():
        raise SystemExit(f"{out / RECORD} exists: the set already holds the current targets")
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))["plan"]
    index = read_index(out / "index.jsonl")
    by_id = {r["pair_id"]: r for r in index}
    missing = [e["pair_id"] for e in plan if e["pair_id"] not in by_id]
    if missing:
        raise SystemExit(
            f"{len(missing)} plan entries are not in the index; finish the build first"
        )
    todo = [e for e in plan if recipes is None or e["recipe"] in recipes]
    if recipes is not None and not dry_run:
        raise SystemExit("--recipes is for a dry run; the set is retargeted as a whole")
    sample = set()
    if verify_kept:
        ids = sorted(e["pair_id"] for e in todo)
        random.Random(0).shuffle(ids)
        sample = set(ids[:verify_kept])  # forced pairs that are not kept are rebuilt anyway
    jobs = [(e, by_id[e["pair_id"]]["row"]["output"]["path"], e["pair_id"] in sample) for e in todo]
    init = (rows, str(data), str(out), dry_run)
    t0 = time.time()
    results = []
    if workers > 1 and len(jobs) > 1:
        with mp.get_context("spawn").Pool(workers, initializer=_init, initargs=init) as pool:
            for n, r in enumerate(pool.imap_unordered(retarget_one, jobs, chunksize=16), 1):
                results.append(r)
                if n % 5000 == 0 or n == len(jobs):
                    print(f"[retarget] {n}/{len(jobs)} {time.time() - t0:.0f} s", flush=True)
    else:
        _init(*init)
        results = [retarget_one(j) for j in jobs]
    bad = [r for r in results if "error" in r]
    states = Counter(r["state"] for r in results if "error" not in r)
    moved = [r for r in results if r.get("state") in ("changed", "already")]
    counts = {
        "fit_version": homography.FIT_VERSION,
        "pairs": len(results),
        "errors": len(bad),
        **{s: states.get(s, 0) for s in ("kept", "same", "changed", "already")},
        "kept_verified": sum(1 for r in results if r.get("verified")),
        "cells_changed": sum(r.get("cells_changed", 0) for r in results),
        "changed_by_size": dict(
            sorted(Counter(f"{r['recipe']} {r['size_bin']}" for r in moved).items())
        ),
        "dry_run": dry_run,
    }
    if bad:
        for r in bad[:10]:
            print(f"[retarget] ERROR {r['pair_id']} ({r['recipe']} {r['size_bin']}): {r['error']}")
        raise SystemExit(f"{len(bad)} pairs failed; index and answers are not rewritten")
    if dry_run:
        return counts
    for name, backup in (("index.jsonl", "index_fit1.jsonl"), ("answers.csv", "answers_fit1.csv")):
        if not (out / backup).is_file():
            shutil.copy2(out / name, out / backup)
    for r in moved:
        by_id[r["pair_id"]]["answer"].update({k: r[k] for k in AREAS})
    tmp = out / "index.jsonl.tmp"
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in index:
            fh.write(json.dumps(rec) + "\n")
    os.replace(tmp, out / "index.jsonl")
    write_answers(out / "answers.csv", plan, by_id)
    record = dict(
        counts,
        date=time.strftime("%Y-%m-%dT%H:%M:%S"),
        changed_pair_ids=sorted(r["pair_id"] for r in moved),
        kept_backups=[BACKUP_TARGETS, "index_fit1.jsonl", "answers_fit1.csv"],
    )
    (out / RECORD).write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--dry-run", action="store_true", help="count only, write nothing")
    ap.add_argument("--verify-kept", type=int, default=200, help="rebuild N kept pairs as a check")
    ap.add_argument("--recipes", nargs="*", help="dry run only: these recipes only")
    a = ap.parse_args(argv)
    run = runs_root() / RUN_ID
    rows = read_edits(run / "manifest.jsonl")
    _lower_priority()
    counts = retarget(
        run / "constructed", rows, data_root(), a.workers, a.dry_run, a.verify_kept, a.recipes
    )
    print(f"[retarget] {json.dumps(counts, indent=1)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
