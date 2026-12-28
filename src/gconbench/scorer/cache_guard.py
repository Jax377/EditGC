"""Guard line of a scorer queue: the caches a head is trained or evaluated on are whole.

A training step after a failed or partial cache build would train on what is there
(the INVALID head of 2026-10-16), so a queue puts this CPU line before its first
training line and runs with -StopOnFailure. For every named cache it checks:

* the index has exactly the expected number of pairs, and every indexed file exists
* every record carries the current homography fit version (the targets rest on it)
* one matcher tag, the expected one
* no scene of the shared exclusion list (configs/training_exclusions.json). For a
  cache given with ``--train`` (training and validation pairs) the whole list holds,
  as in the builder. For a cache given with ``--dev`` (evaluation pairs) the test
  slices hold: the list's other entries are scenes with bad matcher labels, which an
  evaluation population may contain.

Usage (relative paths under the runs root)::

    python -m gconbench.scorer.cache_guard --matcher romav2_201_raw640 \
        --train scorer/cache/train_v2raw640_f2=4800 scorer/cache/val_v2raw640_f2=240 \
        --dev scorer/cache/dev_heldout_v2raw640_f2=1980

Exit code 0 when every check holds, 1 otherwise (each failure on its own line).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from gconbench.scorer.builder.split import excluded_scenes
from gconbench.scorer.cache import read_index
from gconbench.scorer.homography import FIT_VERSION
from gconbench.scorer.paths import runs_path

TEST_SLICE = "Test slice"  # how the reason of a shared-split entry starts


def test_slice_scenes(dataset: str, scenes, exclusions: Path | None = None) -> set[str]:
    """The scenes of ``scenes`` that are a test slice of ``dataset`` in the exclusion list."""
    listed = excluded_scenes(dataset, exclusions)
    return {s for s in scenes if listed.get(s, "").startswith(TEST_SLICE)}


test_slice_scenes.__test__ = False  # a helper, not a pytest test


def check_cache(
    cache: Path,
    expected: int,
    matcher: str,
    dev: bool,
    exclusions: Path | None = None,
) -> tuple[list[str], dict]:
    """(failures, summary) of one cache."""
    index = read_index(cache)
    fails = []
    if len(index) != expected:
        fails.append(f"{cache}: {len(index)} pairs in the index, expected {expected}")
    stems = [r["stem"] for r in index]
    if len(set(stems)) != len(stems):
        fails.append(f"{cache}: {len(stems) - len(set(stems))} repeated stems in the index")
    on_disk = {p.name for p in cache.glob("*.npz")} if cache.is_dir() else set()
    missing = [s for s in stems if f"{s}.npz" not in on_disk]
    if missing:
        fails.append(f"{cache}: {len(missing)} indexed pairs without a file, e.g. {missing[0]}")
    versions = sorted({int(r.get("fit_version", 1)) for r in index})
    if versions != [FIT_VERSION]:
        fails.append(f"{cache}: fit versions {versions}, the code is at {FIT_VERSION}")
    tags = sorted({str(r.get("matcher")) for r in index})
    if tags != [matcher]:
        fails.append(f"{cache}: matcher tags {tags}, expected {matcher!r}")
    scenes = {(r.get("dataset"), r.get("scene")) for r in index}
    hit = []
    for dataset in sorted({d for d, _ in scenes if d}):
        listed = excluded_scenes(dataset, exclusions)
        if dev:
            listed = {s: why for s, why in listed.items() if why.startswith(TEST_SLICE)}
        hit += [f"{dataset}/{s}" for d, s in scenes if d == dataset and s in listed]
    if any(d is None for d, _ in scenes):
        fails.append(f"{cache}: records without a dataset, the exclusion list cannot be checked")
    if hit:
        kind = "test-slice" if dev else "excluded"
        fails.append(f"{cache}: {len(hit)} {kind} scenes, e.g. {sorted(hit)[0]}")
    summary = {
        "cache": str(cache),
        "pairs": len(index),
        "scenes": len(scenes),
        "role": "dev" if dev else "train",
    }
    return fails, summary


def _specs(items: list[str] | None) -> list[tuple[str, int]]:
    out = []
    for it in items or []:
        name, _, n = it.rpartition("=")
        if not name or not n.isdigit():
            raise SystemExit(f"expected CACHE=PAIRS, got {it!r}")
        out.append((name, int(n)))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m gconbench.scorer.cache_guard", description=__doc__.splitlines()[0]
    )
    ap.add_argument("--matcher", required=True, help="the matcher tag every cache must carry")
    ap.add_argument("--train", nargs="*", help="CACHE=PAIRS, training and validation caches")
    ap.add_argument("--dev", nargs="*", help="CACHE=PAIRS, evaluation (DEV held-out) caches")
    a = ap.parse_args(argv)
    fails: list[str] = []
    for dev, specs in ((False, _specs(a.train)), (True, _specs(a.dev))):
        for name, n in specs:
            f, s = check_cache(runs_path(name), n, a.matcher, dev)
            fails += f
            state = "FAIL" if f else "ok"
            print(f"[guard] {state} {name}: {s['pairs']} pairs, {s['scenes']} scenes ({s['role']})")
    for f in fails:
        print(f"[guard] FAIL {f}")
    if not fails:
        print(
            f"[guard] all caches whole: fit version {FIT_VERSION}, matcher {a.matcher}, "
            "no excluded scene in the training caches, no test-slice scene in the named caches"
        )
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
