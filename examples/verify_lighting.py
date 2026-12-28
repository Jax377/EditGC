"""Recompute the lighting comparison from the published per-pair displacements."""

import csv
import hashlib
import io
import json
import math
from pathlib import Path
from zipfile import ZipFile

ARCHIVE = Path(__file__).resolve().parents[1] / "runs" / "lighting-and-displacement.zip"
SHA256 = "943003496f0f7aaeda6f67818e95624a91c0ce3b32f82fcbe6ce5c3ca1b8956e"


def arms(name):
    """Return the control and movement groups used in one comparison."""
    for prefix, control, motion in (
        ("photo_", "lighting", "shift"),
        ("crop_", "shade_removed_crop", "slide"),
    ):
        if name.startswith(prefix):
            group = name.removeprefix(prefix)
            if group == "shifts":
                return control, [motion + "_left", motion + "_right"]
            return control, [group]
    if name == "original_zero":
        return "zero", ["base_camera"]
    return name.removesuffix("_depth5"), [
        "base_camera" if name.startswith("warm") else "shaded_camera"
    ]


def verify_step(rows, step):
    name = step["arm"]
    control, moves = arms(name)
    size = float(step["step_px"])
    subset = [row for row in rows if not name.endswith("_depth5") or float(row["invalid"]) <= 0.05]
    stationary = [(float(r["D"]), r["unit"]) for r in subset if r["arm"] == control]
    moved = [
        (float(r["D"]), r["unit"]) for r in subset if r["arm"] in moves and float(r["step"]) == size
    ]
    expected = (
        int(step["control"]),
        int(step["moved"]),
        float(step["max_stationary"]),
        float(step["min_moved"]),
    )
    if (len(stationary), len(moved), max(stationary)[0], min(moved)[0]) != expected:
        raise ValueError(f"{name}, {size} px: sample count or displacement mismatch")

    for paired in (False, True):
        delta = [x - y for x, a in moved for y, b in stationary if not paired or a == b]
        prefix = "same_" if paired else ""
        count = "same_n" if paired else "comparisons"
        stats = (len(delta), sum(x < 0 for x in delta), delta.count(0), min(delta))
        target = (
            int(step[count]),
            int(step[prefix + "reversals"]),
            int(step[prefix + "ties"]),
            float(step[prefix + "margin"]),
        )
        if stats != target:
            raise ValueError(f"{name}, {size} px: comparison mismatch")
        auc = step["same_auc" if paired else "auroc"]
        observed = (sum(x > 0 for x in delta) + 0.5 * delta.count(0)) / len(delta)
        if auc and abs(float(auc) - observed) > 1e-14:
            raise ValueError(f"{name}, {size} px: AUROC mismatch")
        if not auc and min(len(moved), len(stationary)) >= 5:
            raise ValueError(f"{name}, {size} px: missing AUROC")


def check_printed_row(title, n, m, low, high):
    table = ARCHIVE.parents[1] / "thesis" / "tables" / "appendix_lighting.tex"
    expected = rf"{title} & {n} & {m} & {low:.3f} & {high:.3f} \\"
    if expected not in table.read_text(encoding="utf-8").splitlines():
        raise ValueError(f"{title} differs from the appendix")


def verify(path=ARCHIVE):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("The score archive differs from the release")
    with ZipFile(path) as archive:
        hs = json.loads(archive.read("hypersim_1px.json"))
        check_printed_row("Hypersim", hs["n_pos"], hs["n_neg"], hs["pos_min"], hs["neg_max"])
        for dataset, count in (("real", 1380), ("street", 4668)):

            def read_table(filename):
                with archive.open(filename) as stream:
                    return list(csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8")))

            rows = read_table(f"scores_{dataset}.csv")
            steps = read_table(f"steps_{dataset}.csv")
            if len(rows) != count or not all(
                math.isfinite(float(r["D"])) and float(r["cov"]) > 0 for r in rows
            ):
                raise ValueError(f"Unexpected score data in {dataset}")
            for step in steps:
                verify_step(rows, step)
            title, arm = (
                ("Multi-Illumination", "photo_shifts")
                if dataset == "real"
                else ("HoliCity", "shade_removed_masked")
            )
            (one,) = [s for s in steps if s["arm"] == arm and float(s["step_px"]) == 1]
            check_printed_row(
                title,
                one["moved"],
                one["control"],
                float(one["min_moved"]),
                float(one["max_stationary"]),
            )
            print(f"{dataset}: verified {len(steps)} comparisons from {count} scores")
        print("Matched all three rows of the one-pixel comparison in the appendix.")


if __name__ == "__main__":
    verify()
