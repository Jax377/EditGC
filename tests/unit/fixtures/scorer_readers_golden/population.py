"""A small synthetic population for the two scorer readers in which EVERY pair has a value.

Used twice:

* ``python tests/unit/fixtures/scorer_readers_golden/population.py --write`` ran once on
  the readers as they were BEFORE the rule (the commit is recorded in golden.json) and
  stored what they wrote for this population;
* ``tests/unit/test_scorer_readers_golden.py`` builds the same population again and asserts
  that every field of that record is still what the readers write.

The population: fixed-camera pairs in scenes, known violations of several types and sizes
(some scored as the difference to a base pair), a content-only type, audited edits with a
label set, and the floor tables of two heads with one extra fixed-camera set that has a
cluster file. Every number is drawn from ``random.Random`` with a fixed seed and rounded to
four decimals, so the input files are the same text on every platform.

The functions take the two reader modules as arguments, so that the record can be made
with any version of them.
"""

from __future__ import annotations

import contextlib
import csv
import json
import os
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GOLDEN = HERE / "golden.json"
READOUTS = ("local_area_pct", "whole_picture_move_refpx", "median_refpx")
SEED = 20261122
BOOT = 200


def _write(path: Path, header: list[str], rows: list[list]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def _r(rng: random.Random, lo: float, hi: float) -> float:
    return round(rng.uniform(lo, hi), 4)


# evaluation


def _evaluation_tables(runs: Path) -> dict[str, Path]:
    rng = random.Random(SEED)
    scores: list[list] = []
    answers: list[list] = []

    def score(pid: str, area: float, w: float, d: float) -> None:
        scores.append([pid, area, w, d, _r(rng, 0.9, 1.0)])

    for i in range(40):  # fixed-camera pairs: mostly no area, small w and D
        area = _r(rng, 0.5, 2.0) if i % 13 == 0 else (_r(rng, 0.0, 0.3) if i % 4 == 0 else 0.0)
        score(f"t{i:02d}", area, _r(rng, 0.03, 0.3), _r(rng, 0.03, 0.3))
        answers.append([f"t{i:02d}", "tripod", "", 0, ""])
    for i in range(12):  # an editor's own outputs: the bases of the with-minus-without pairs
        score(f"b{i:02d}", _r(rng, 0.0, 0.4), _r(rng, 0.1, 0.6), _r(rng, 0.1, 0.6))
    grid = {
        "move": {"0.5% 2px": (0.3, 0.2), "20% 32px": (12.0, 3.0)},
        "add_rect": {"5%": (4.0, 0.3)},
        "wp_shift": {"8px": (0.2, 8.0)},
    }
    n = 0
    for typ, sizes in grid.items():
        for size, (lift_area, lift_move) in sizes.items():
            for i in range(12):
                score(
                    f"v{n:03d}",
                    _r(rng, 0.0, 0.6) + lift_area,
                    _r(rng, 0.1, 0.6) + (lift_move if typ == "wp_shift" else 0.0),
                    _r(rng, 0.1, 0.6) + lift_move,
                )
                answers.append([f"v{n:03d}", typ, size, 1, f"b{i:02d}"])
                n += 1
    for i in range(12):  # content only: nothing moved, the base's own content changed again
        score(f"c{i:02d}", _r(rng, 0.0, 0.5), _r(rng, 0.1, 0.6), _r(rng, 0.1, 0.6))
        answers.append([f"c{i:02d}", "relight_content", "", 0, f"b{i:02d}"])
    for i in range(10):  # violations scored raw, without a base
        score(f"r{i:02d}", _r(rng, 0.2, 6.0), _r(rng, 0.05, 0.5), _r(rng, 0.05, 1.5))
        answers.append([f"r{i:02d}", "remove", "small" if i < 5 else "large", 1, ""])
    for i in range(1, 21):  # audited edits
        score(f"P{i:02d}", _r(rng, 0.0, 3.0), _r(rng, 0.05, 2.0), _r(rng, 0.05, 2.0))
    return {
        "scores": _write(
            runs / "golden" / "scores.csv", ["pair_id", *READOUTS, "coverage_ab"], scores
        ),
        "answers": _write(
            runs / "golden" / "answers.csv",
            ["pair_id", "type", "size_bin", "violated", "base_pair_id"],
            answers,
        ),
    }


BOX_A = {"x0": 0.1, "y0": 0.1, "x1": 0.3, "y1": 0.3}
BOX_B = {"x0": 0.6, "y0": 0.6, "x1": 0.8, "y1": 0.8}
PHANTOM = {"x0": 0.62, "y0": 0.55, "x1": 0.78, "y1": 0.72, "type": "added"}
NONE = {"whole": "unchanged", "boxes": []}


def _lab(whole="unchanged", boxes=(), broken=False) -> dict:
    return {"whole": whole, "content_changed": False, "broken": broken, "boxes": list(boxes)}


def _box(b: dict, type_: str, unsure=False) -> dict:
    return {**b, "type": type_, "unsure": unsure, "source": "drawn", "edited": True}


def _item(item: str, hidden: dict, suggestion: dict = NONE) -> dict:
    return {
        "item": item,
        "a": "x/a.jpg",
        "b": "x/b.png",
        "suggestion": suggestion,
        "hidden": hidden,
    }


def _label_set(runs: Path) -> Path:
    rng = random.Random(SEED + 1)
    d = runs / "_labels" / "golden"
    d.mkdir(parents=True, exist_ok=True)
    items, labels = [], {}
    for i in range(1, 21):  # the audited edits P01..P20
        key = f"i{i:04d}"
        items.append(_item(key, {"kind": "edit", "pair_id": f"P{i:02d}"}))
        roll = rng.random()
        if i == 19:
            labels[key] = _lab(broken=True)
        elif i == 20:
            continue  # unlabelled
        elif roll < 0.3:
            labels[key] = _lab()
        elif roll < 0.55:
            labels[key] = _lab(boxes=[_box(BOX_A, "moved")])
        elif roll < 0.75:
            labels[key] = _lab("moved")
        elif roll < 0.9:
            labels[key] = _lab("moved", [_box(BOX_B, "added")])
        else:
            labels[key] = _lab("unsure", [_box(BOX_A, "moved", unsure=True)])
    added = {"whole": "unchanged", "boxes": [{**BOX_A, "type": "added"}]}
    shift = {
        "whole": "moved",
        "boxes": [],
        "move": {"kind": "shift", "size": 8, "unit": "px", "refpx": 8.0},
    }
    phantom = {"whole": "unchanged", "boxes": [PHANTOM]}
    known = [
        (
            "i0101",
            {"kind": "control", "pair_id": "k1", "answer": NONE, "planted": None},
            NONE,
            _lab(),
        ),
        (
            "i0102",
            {"kind": "constructed", "pair_id": "k2", "answer": added, "planted": None},
            NONE,
            _lab(boxes=[_box(BOX_A, "added")]),
        ),
        (
            "i0103",
            {"kind": "constructed", "pair_id": "k3", "answer": shift, "planted": None},
            NONE,
            _lab("moved"),
        ),
        (
            "i0104",
            {"kind": "constructed", "pair_id": "k4", "answer": shift, "planted": None},
            NONE,
            _lab(),
        ),
        (
            "i0105",
            {
                "kind": "control",
                "pair_id": "k5",
                "answer": NONE,
                "planted": "phantom",
                "true_suggestion": NONE,
            },
            phantom,
            _lab(boxes=[_box(PHANTOM, "added")]),
        ),
        (
            "i0106",
            {
                "kind": "control",
                "pair_id": "k6",
                "answer": NONE,
                "planted": "phantom",
                "true_suggestion": NONE,
            },
            phantom,
            _lab(),
        ),
    ]
    for key, hidden, suggestion, label in known:
        items.append(_item(key, hidden, suggestion))
        labels[key] = label
    (d / "queue.json").write_text(json.dumps({"set": "golden", "items": items}), encoding="utf-8")
    with (d / "labels.jsonl").open("w", encoding="utf-8") as fh:
        for k, v in labels.items():
            fh.write(json.dumps({"item": k, "label": v, "secs": 2.0}) + "\n")
    return d


def _manifest(runs: Path) -> Path:
    rows = []
    for i in range(1, 21):
        prov = {
            "provider_id": "X" if i % 2 else "Y",
            "preset_name": "p",
            "preset_category": "changing" if i % 5 == 0 else "preserving",
        }
        rows.append({"pair_id": f"P{i:02d}", "provenance": prov})
    p = runs / "golden" / "manifest.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


@contextlib.contextmanager
def _runs_root(runs: Path):
    """GCONBENCH_RUNS_ROOT = ``runs`` and the working directory inside it, then restored."""
    old_env, old_cwd = os.environ.get("GCONBENCH_RUNS_ROOT"), Path.cwd()
    os.environ["GCONBENCH_RUNS_ROOT"] = str(runs)
    os.chdir(runs)
    try:
        yield
    finally:
        os.chdir(old_cwd)
        if old_env is None:
            os.environ.pop("GCONBENCH_RUNS_ROOT", None)
        else:
            os.environ["GCONBENCH_RUNS_ROOT"] = old_env


def _text(path: Path) -> str:
    with path.open(newline="", encoding="utf-8") as fh:  # keep the csv line ends as written
        return fh.read()


def run_evaluation(root: Path, ev) -> dict[str, dict[str, str]]:
    """The evaluation's two files for two calls of its CLI, as text."""
    runs = root / "runs"
    t = _evaluation_tables(runs)
    _label_set(runs)
    manifest = _manifest(runs)
    base = ["--scores", str(t["scores"]), "--answers", str(t["answers"]), "--readouts", *READOUTS]
    calls = {
        # the scorer's own rate on the fixed-camera pairs sets the budget; audit and editors
        "fa_from_with_audit": [
            *base,
            "--fa-from",
            "local_area_pct:0.5",
            "--label-set",
            "golden",
            "--manifest",
            str(manifest),
        ],
        # a fixed budget, the AUROC read against the content-only pairs
        "fa_fixed_against_content": [*base, "--fa", "0.1", "--auroc-against", "relight_content"],
    }
    out = {}
    with _runs_root(runs), contextlib.redirect_stdout(None):
        for name, args in calls.items():
            assert ev.main([*args, "--out", f"golden/out_{name}"]) == 0
            d = runs / "golden" / f"out_{name}"
            out[name] = {
                "report.csv": _text(d / "report.csv"),
                "report.txt": _text(d / "report.txt"),
            }
    return out


def evaluation_functions(root: Path, ev) -> dict[str, float]:
    """The three shared functions on the columns of the score table."""
    t = _evaluation_tables(root / "runs_fn")
    scores = ev.read_scores(t["scores"]).values
    answers = ev.read_answers(t["answers"]).rows
    out = {}
    for rd in READOUTS:
        trip = [scores[a.pair_id][rd] for a in answers if a.type == "tripod"]
        pos = [scores[a.pair_id][rd] for a in answers if a.violated]
        out[f"auroc {rd}"] = ev.auroc(pos, trip)
        for fa in (0.0, 0.05, 0.25):
            cut = ev.matched_cut(trip, fa)
            out[f"matched_cut {rd} {fa}"] = cut
            out[f"rate_at tripod {rd} {fa}"] = ev.rate_at(trip, cut)
            out[f"rate_at violated {rd} {fa}"] = ev.rate_at(pos, cut)
    return out


# floors


def _tripod_table(path: Path, rng: random.Random, n: int, scenes: list[str]) -> list[dict]:
    rows = []
    for i in range(n):
        area = _r(rng, 0.5, 2.5) if i % 11 == 0 else (_r(rng, 0.0, 0.2) if i % 3 == 0 else 0.0)
        rows.append(
            {
                "pair_id": f"p{i:03d}",
                "scene": scenes[i % len(scenes)],
                "local_area_pct": area,
                "whole_picture_move_refpx": _r(rng, 0.02, 0.35),
                "median_refpx": _r(rng, 0.02, 0.35),
            }
        )
    _write(path, list(rows[0]), [list(r.values()) for r in rows])
    return rows


def _heldout_table(path: Path, rng: random.Random, slope: float) -> None:
    rows = []
    n = 0
    for violation in ("add", "move", "remove"):
        for true in (0.5, 2.0, 5.0, 10.0, 20.0):
            for k in range(6):
                got = round(max(slope * true + rng.gauss(0.0, 0.4), 0.0), 4)
                rows.append([f"x{n:03d}", f"s{k}", "plan", violation, true, got])
                n += 1
    for k in range(12):  # twins: no violation, no true area (an empty cell in the file)
        rows.append([f"x{n:03d}", f"s{k % 6}", "relight", "", "", _r(rng, 0.0, 0.2)])
        n += 1
    header = ["stem", "scene", "recipe", "violation", "target_area_pct", "local_area_pct"]
    _write(path, header, rows)


def _floor_tables(runs: Path) -> None:
    rng = random.Random(SEED + 2)
    for head, slope in (("h0", 0.9), ("h1", 1.05)):
        d = runs / "scorer" / head
        _heldout_table(d / "eval" / "heldout_scores.csv", rng, slope)
        _heldout_table(d / "eval_multilum" / "heldout_scores.csv", rng, slope)
        _tripod_table(
            d / "eval_multilum" / "tripod_scores.csv", rng, 48, [f"s{k}" for k in range(8)]
        )
        _tripod_table(
            d / "eval_x" / "tripod_scores.csv", rng, 36, [f"{v}{k}" for v in "abcd" for k in "123"]
        )
    groups = {"scenes": {f"{v}{k}": {"view": v} for v in "abcd" for k in "123"}}
    (runs / "groups.json").write_text(json.dumps(groups), encoding="utf-8")


def run_floors(root: Path, fl) -> dict[str, str]:
    """floors.csv and floors.txt of the floor reader's CLI for two heads, as text.

    The CLI is given paths relative to the runs root and is run from inside it, so the
    ``source`` column does not depend on where the population was built; path separators
    are written as "/".
    """
    runs = root / "runs"
    _floor_tables(runs)
    args = [
        "--heads", "scorer/h0", "scorer/h1",
        "--out", "scorer/floors",
        "--boot", str(BOOT),
        "--tripods", "x=eval_x/tripod_scores.csv",
        "--clusters", "x=groups.json",
    ]  # fmt: skip
    keep = fl.runs_path
    fl.runs_path = Path  # relative paths stay relative: read from the working directory
    try:
        with _runs_root(runs), contextlib.redirect_stdout(None):
            assert fl.main(args) == 0
    finally:
        fl.runs_path = keep
    d = runs / "scorer" / "floors"
    return {n: _text(d / n).replace("\\", "/") for n in ("floors.csv", "floors.txt")}


def floor_functions(root: Path, fl) -> dict[str, dict]:
    """tripod_floor and calibration on the tables of the first head."""
    runs = root / "runs_fn"
    _floor_tables(runs)
    d = runs / "scorer" / "h0"
    trip = fl.read_rows(d / "eval_multilum" / "tripod_scores.csv")
    held = fl.read_rows(d / "eval" / "heldout_scores.csv")
    return {
        "tripod_floor": fl.tripod_floor(trip),
        "tripod_floor cut 0.1": fl.tripod_floor(trip, cut=0.1),
        "calibration": fl.calibration(held),
        "calibration move": fl.calibration(held, violation="move"),
    }


def everything(root: Path, ev, fl) -> dict:
    return {
        "evaluation": run_evaluation(root, ev),
        "evaluation_functions": evaluation_functions(root, ev),
        "floors": run_floors(root, fl),
        "floor_functions": floor_functions(root, fl),
    }


def main(argv: list[str]) -> int:
    """Write golden.json from the readers that are importable now. Refuses to replace it."""
    if len(argv) != 2 or argv[0] != "--write" or GOLDEN.exists():
        print("usage: population.py --write <commit of the readers>; golden.json must not exist")
        return 2
    import platform
    import tempfile

    import numpy

    from gconbench.scorer import evaluation as ev
    from gconbench.scorer import floors as fl

    with tempfile.TemporaryDirectory() as tmp:
        record = everything(Path(tmp), ev, fl)
    record = {
        "made_with": {
            "readers_at_commit": argv[-1],
            "numpy": numpy.__version__,
            "python": platform.python_version(),
            "platform": sys.platform,
        },
        **record,
    }
    GOLDEN.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {GOLDEN}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
