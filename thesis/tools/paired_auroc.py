"""Supplementary check for Appendix D.3 using the saved constructed pairs.

Run python thesis/tools/paired_auroc.py --data runs/holicity_fresh_test
from the repository root. Read only the three pinned exports. The primary
comparison includes all pairs. The sensitivity check keeps the same pairs for
both measures, separately for local violations and whole-picture moves.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

FILES = {
    "constructed/_eval/eval_scorer_def_s3.csv": "61792371fc23ed18dd6919a899af96aa18fe77a7d9b31ce9de97a8b6fd8939d2",
    "_eval/eval_scorer_def_s3.csv": "168f691179c93af2c6474ed96b7047caf6c6d445d068ca0d91fe282efb62643b",
    "constructed/answers.csv": "c87b086d04025849e2b7ebd4c4322e653b01dd6f6016a31abc875676ac9989b7",
}
CONTROL = ("relight", "recolor", "retexture")
LOCAL = ("add_rect", "add_seamless", "remove", "duplicate", "move", "stretch", "bend")
WHOLE = ("wp_shift", "wp_zoom", "wp_rotate", "wp_tilt")
FIELDS = ("value", "whole_picture_move_refpx", "scorer_median_refpx")


def auroc(positive, negative):
    """Count strict wins and half of the ties, with missing differences last."""
    p = np.where(np.isfinite(positive), positive, np.inf)
    n = np.sort(np.where(np.isfinite(negative), negative, np.inf))
    if not len(n) or not len(p):
        raise ValueError("Both classes are required")
    left = np.searchsorted(n, p, side="left")
    right = np.searchsorted(n, p, side="right")
    return float((left + right).sum() / (2 * len(p) * len(n)))


def compare(violations, controls, measure):
    """Compare the two readouts on all pairs and on the intersection."""

    def result(pos, neg):
        return dict(
            violations=len(pos),
            controls=len(neg),
            auroc={
                label: auroc(pos[:, i], neg[:, i]) for i, label in enumerate((measure, "D_prime"))
            },
        )

    def joint(scores):
        return scores[np.isfinite(scores).all(axis=1)]

    return dict(
        primary=result(violations, controls), paired=result(joint(violations), joint(controls))
    )


def scores(path):
    out = {}
    with path.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["pair_id"]
            if (
                key in out
                or row["metric"] != "geometry_scorer"
                or row["skipped"] != "False"
                or row["reason"]
            ):
                raise ValueError("Unexpected or duplicate score")
            out[key] = np.array([float(row[f]) for f in FIELDS])
    return out


def run(root):
    for name, expected in FILES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected data in {name}")
    modified, original, answers = [root / f for f in FILES]
    before, after = scores(original), scores(modified)
    bins = {t: [] for t in CONTROL + LOCAL + WHOLE}
    with answers.open(encoding="utf8", newline="") as stream:
        for row in csv.DictReader(stream):
            delta = after.pop(row["pair_id"]) - before[row["base_pair_id"]]
            kind = row["type"]
            if kind == "stretch" and float(row["changed_frac"]) == 0:
                continue
            bins[kind].append(delta)
    if (
        after
        or len(before) != 4000
        or any(len(x) != 4000 - int(k == "stretch") for k, x in bins.items())
    ):
        raise ValueError("The constructed population changed")

    def group(types, index):
        return np.concatenate([bins[k] for k in types])[:, [index, 2]]

    return {
        name: compare(group(types, i), group(CONTROL, i), name)
        for i, (name, types) in enumerate((("a", LOCAL), ("w", WHOLE)))
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    print(json.dumps(run(parser.parse_args().data), indent=2, allow_nan=False))
