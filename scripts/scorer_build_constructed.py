"""Build the with-minus-without constructed pairs on the fresh HoliCity test edits.

Every test edit x every recipe of gconbench.scorer.constructed: one lossless image, one
CanonicalPair row, one exact answer, the per-cell targets. CPU only, no matcher, so no
test score is read here. Resumable: pairs already in the index are skipped. A pair that
fails is listed in failures.jsonl and the outputs are not finalised.

Writes, relative to the two roots:
  data/constructed/holicity_fresh_test/<recipe>/<pair_id>.png
  runs/holicity_fresh_test/constructed/plan.json        the plan and the sizes
  runs/holicity_fresh_test/constructed/index.jsonl      one record per finished pair
  runs/holicity_fresh_test/constructed/targets/<pair_id>.npz   target_ab, target_ba (uint8)
  runs/holicity_fresh_test/constructed/manifest.jsonl   CanonicalPair rows, in plan order
  runs/holicity_fresh_test/constructed/answers.csv      gconbench.scorer.evaluation's input

The manifest and the answers are written once every pair exists. answers.csv has no tripod
rows yet; the read adds them.

Workers run single-threaded at below-normal priority to avoid one BLAS thread pool
per process.

The images on disk are the record (their sha256 is in the manifest). A rebuild matches them
exactly with OpenCV single-threaded, as here; multithreaded, cv2.bilateralFilter (retexture)
differs by one grey level in up to 0.003 % of the pixels.

    python scripts/scorer_build_constructed.py [--workers 16] [--limit N]
    python scripts/scorer_build_constructed.py --check
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from collections import Counter
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"  # before numpy loads; spawned workers inherit it

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from gconbench.scorer.constructed import (  # noqa: E402
    ALL_RECIPES,
    ANSWER_FIELDS,
    RUN_ID,
    TestEdits,
    build_pair,
    constructed_plan,
    manifest_row,
    read_edits,
)
from gconbench.utils.paths import data_root, runs_root  # noqa: E402

IMG_ROOT = f"constructed/{RUN_ID}"
OUT_ROOT = f"{RUN_ID}/constructed"
_SOURCE: TestEdits | None = None
_RUN: Path | None = None
_DATA: Path | None = None


def _init(manifest: str, run: str, data: str) -> None:
    global _SOURCE, _RUN, _DATA
    cv2.setNumThreads(1)  # one pair per worker
    _SOURCE = TestEdits(read_edits(Path(manifest)))
    _RUN, _DATA = Path(run), Path(data)


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _work(entry: dict) -> dict:
    assert _SOURCE is not None and _RUN is not None and _DATA is not None
    try:
        built = build_pair(_SOURCE, entry)
        ok, png = cv2.imencode(
            ".png", cv2.cvtColor(built.image_b, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3]
        )
        if not ok:
            raise OSError("PNG encoding failed")
        rel = f"{IMG_ROOT}/{entry['recipe']}/{entry['pair_id']}.png"
        data = png.tobytes()
        _write_atomic(_DATA / rel, data)
        tgt = _RUN / "targets" / f"{entry['pair_id']}.npz"
        tgt.parent.mkdir(parents=True, exist_ok=True)
        tmp = tgt.with_name(tgt.stem + ".tmp.npz")
        np.savez_compressed(
            tmp, target_ab=built.target_ab.as_uint8(), target_ba=built.target_ba.as_uint8()
        )
        os.replace(tmp, tgt)
        h, w = built.image_b.shape[:2]
        row = manifest_row(
            _SOURCE.rows[entry["base_pair_id"]],
            entry,
            rel,
            hashlib.sha256(data).hexdigest(),
            h,
            w,
        )
        return {"pair_id": entry["pair_id"], "row": row, "answer": built.answer, "meta": built.meta}
    except Exception as e:  # one pair's failure is listed, the rest go on
        return {"pair_id": entry["pair_id"], "error": f"{type(e).__name__}: {e}"}


def _read_index(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8")
    lines = raw.split("\n")
    if not raw.endswith("\n"):
        lines = lines[:-1]  # a killed writer's unterminated last line
    return {r["pair_id"]: r for r in (json.loads(x) for x in lines if x.strip())}


def repair_index(path: Path) -> None:
    """Cut a killed writer's unterminated last line, so the next append starts a new one
    instead of merging into it."""
    if not path.is_file():
        return
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        path.write_bytes(raw[: raw.rfind(b"\n") + 1])


def _lower_priority() -> None:
    """Below normal priority for this process and the workers it spawns (Windows only)."""
    if sys.platform == "win32":
        below_normal = 0x4000
        ctypes.windll.kernel32.SetPriorityClass(
            ctypes.windll.kernel32.GetCurrentProcess(), below_normal
        )


def _finalise(out: Path, plan: list[dict], index: dict[str, dict]) -> None:
    with (out / "manifest.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for e in plan:
            fh.write(json.dumps(index[e["pair_id"]]["row"]) + "\n")
    with (out / "answers.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ANSWER_FIELDS)
        w.writeheader()
        for e in plan:
            w.writerow(index[e["pair_id"]]["answer"])


def _check(out: Path, plan: list[dict], rows: list[dict]) -> int:
    """Every edit x recipe present and on disk, every base paired, the sizes balanced."""
    problems = []
    index = _read_index(out / "index.jsonl")
    missing = [e["pair_id"] for e in plan if e["pair_id"] not in index]
    if missing:
        problems.append(f"{len(missing)} pairs not built")
    manifest = out / "manifest.jsonl"
    written = (
        [json.loads(x) for x in manifest.read_text(encoding="utf-8").splitlines()]
        if manifest.is_file()
        else []
    )
    if len(written) != len(rows) * len(ALL_RECIPES):
        problems.append(f"manifest holds {len(written)} rows")
    root = data_root()
    gone = [r["pair_id"] for r in written if not (root / r["output"]["path"]).is_file()]
    if gone:
        problems.append(f"{len(gone)} images missing")
    tgt = [r["pair_id"] for r in written if not (out / "targets" / f"{r['pair_id']}.npz").is_file()]
    if tgt:
        problems.append(f"{len(tgt)} target files missing")
    per_base = Counter(e["base_pair_id"] for e in plan)
    if set(per_base.values()) != {len(ALL_RECIPES)} or len(per_base) != len(rows):
        problems.append("not every base has every recipe exactly once")
    if (out / "answers.csv").is_file():
        with (out / "answers.csv").open(newline="", encoding="utf-8") as fh:
            ans = list(csv.DictReader(fh))
        if len(ans) != len(plan):
            problems.append(f"answers.csv holds {len(ans)} rows")
        cells = Counter((a["editor"], a["preset"], a["type"], a["size_bin"]) for a in ans)
        by_type: dict[tuple, list[int]] = {}
        for (ed, pre, t, _b), n in cells.items():
            by_type.setdefault((ed, pre, t), []).append(n)
        uneven = {k: v for k, v in by_type.items() if max(v) - min(v) > 1}
        if uneven:
            problems.append(f"{len(uneven)} cells with an uneven size split")
        print(f"answers: {len(ans)} rows, {len(by_type)} editor x prompt x recipe cells")
    for p in problems:
        print("PROBLEM:", p)
    print("check:", "OK" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, help="first N plan entries only (smoke)")
    ap.add_argument("--check", action="store_true", help="verify only, build nothing")
    args = ap.parse_args(argv)

    manifest = runs_root() / RUN_ID / "manifest.jsonl"
    out = runs_root() / OUT_ROOT
    rows = read_edits(manifest)
    plan = constructed_plan(rows, seed=args.seed)
    if args.check:
        return _check(out, plan, rows)
    if args.limit:
        plan = plan[: args.limit]

    out.mkdir(parents=True, exist_ok=True)
    plan_path = out / "plan.json"
    spec = {"seed": args.seed, "recipes": list(ALL_RECIPES), "n": len(plan), "plan": plan}
    if plan_path.is_file() and not args.limit:
        old = json.loads(plan_path.read_text(encoding="utf-8"))
        if old["seed"] != args.seed or old["plan"] != plan:
            raise SystemExit(f"{plan_path} holds another plan; move it away first")
    if not args.limit:
        plan_path.write_text(json.dumps(spec) + "\n", encoding="utf-8", newline="\n")

    _lower_priority()
    repair_index(out / "index.jsonl")
    index = _read_index(out / "index.jsonl")
    todo = [e for e in plan if e["pair_id"] not in index]
    print(f"[constructed] {len(plan)} pairs, {len(index)} done, {len(todo)} to build", flush=True)
    failures = 0
    if todo:
        t0 = time.time()
        ctx = mp.get_context("spawn")
        init = (str(manifest), str(out), str(data_root()))
        with (
            ctx.Pool(args.workers, initializer=_init, initargs=init) as pool,
            (out / "index.jsonl").open("a", encoding="utf-8", newline="\n") as fh,
            (out / "failures.jsonl").open("a", encoding="utf-8", newline="\n") as ferr,
        ):
            for n, rec in enumerate(pool.imap_unordered(_work, todo, chunksize=8), 1):
                if "error" in rec:
                    failures += 1
                    ferr.write(json.dumps(rec) + "\n")
                    ferr.flush()
                    print(f"[constructed] FAILED {rec['pair_id']}: {rec['error']}", flush=True)
                else:
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    index[rec["pair_id"]] = rec
                if n % 500 == 0 or n == len(todo):
                    el = time.time() - t0
                    print(
                        f"[constructed] {n}/{len(todo)} {el / n:.3f} s/pair, "
                        f"eta {el / n * (len(todo) - n) / 60:.1f} min, {failures} failed",
                        flush=True,
                    )
    if failures:
        print(f"[constructed] {failures} failed; see failures.jsonl. Not finalised.", flush=True)
        return 1
    if args.limit:
        print("[constructed] --limit: not finalised", flush=True)
        return 0
    _finalise(out, plan, index)
    return _check(out, plan, rows)


if __name__ == "__main__":
    sys.exit(main())
