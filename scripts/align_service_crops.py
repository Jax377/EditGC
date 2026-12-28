"""Align service-cropped cells in data: compare A on the box the editor's model received.

Context: Gemini fits the
input into a fixed size bucket by scale-to-cover and centre crop, so nb-pro's model
never sees the cut columns (1500x1000 -> 1264x848: 4.72 px per side). The kept box
is an exact function of the two sizes (gconbench.data.alignment.service_crop_box).
This script writes that box, rounded to whole pixels, into ``input.crop`` of each
eligible row; every metric then reads A through the crop (metrics/_image.py).

Acceptance gate, measured on the run's preserving cells with the crop applied
(gconbench.eval.frame_fit): median |scale - 1| <= 0.0005 on both axes and median
|shift| <= 0.2 px. The rounding to whole pixels leaves a known residual (multilum:
scale 0.9997, about 0.24 px at the frame edge), inside the gate. Rows that carry
geometry ground truth are refused (it lives in the uncropped frame); rows already
aligned are left as they are.

    python scripts/align_service_crops.py --run multilum_test            # dry run
    python scripts/align_service_crops.py --run multilum_test --apply

``--exact``: where the whole-pixel
rounding itself fails the gate (Hypersim 1024x768 -> 1200x896, a 1.707 px cut per
side: scale 0.99923), the row gets the whole-pixel crop of A inside the box AND
``output.resample_box``, the sub-pixel box of B that shows exactly that crop
(gconbench.data.alignment.exact_alignment). The loader resamples B over it, so the
pair carries no residual zoom. The gate is the same, fitted on the pair as the
metrics will read it.

    python scripts/align_service_crops.py --run hypersim_test --exact    # dry run

With ``--exact``, rows aligned earlier by the whole-pixel method (``input.crop``, no
output box: the 87 multilum cells of 2026-10-20) are upgraded when their crop is the one
the exact alignment writes; the output box is added and the old note is kept under
``upgraded_from``. A row whose crop differs stops the run before anything is written.

``--apply`` rewrites the manifest only on PASS, under the manifest lock, after
copying it to ``runs/<run>/_align/manifest.pre_align.jsonl``; it also writes the
per-cell gate table ``_align/gate.csv`` and the aligned ids to
``runs/<run>/align_flags.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import statistics as st
import sys
import time
from collections import Counter
from pathlib import Path

from PIL import Image

from gconbench.data.alignment import (
    Box,
    crop_pixels,
    exact_alignment,
    resample_box,
    service_crop_box,
)
from gconbench.data.manifest import file_lock, read_manifest, write_manifest
from gconbench.eval.frame_fit import frame_fit
from gconbench.utils.paths import resolve_in_data, runs_root

GATE_SCALE = 0.0005
GATE_SHIFT_PX = 0.2
FLAG_SCALE = 0.001  # per-cell listing, as the regeneration gate's no-op threshold
FLAG_SHIFT_PX = 0.3


def gate_verdict(fits: list[dict]) -> dict:
    """Median residuals over the preserving cells and the PASS/FAIL verdict."""
    ok = [f for f in fits if f["sx"] is not None]
    if not ok:
        return {"n": 0, "verdict": "FAIL"}
    med = {
        "n": len(ok),
        "sx": st.median(f["sx"] for f in ok),
        "sy": st.median(f["sy"] for f in ok),
        "abs_dx": st.median(abs(f["dx"]) for f in ok),
        "abs_dy": st.median(abs(f["dy"]) for f in ok),
    }
    passed = (
        abs(med["sx"] - 1) <= GATE_SCALE
        and abs(med["sy"] - 1) <= GATE_SCALE
        and med["abs_dx"] <= GATE_SHIFT_PX
        and med["abs_dy"] <= GATE_SHIFT_PX
    )
    return {**med, "verdict": "PASS" if passed else "FAIL"}


def alignment_of(
    box: Box, out_w: int, out_h: int, exact: bool
) -> tuple[tuple[int, int, int, int], Box | None]:
    """``(input crop, output resample box or None)`` for a service crop ``box``."""
    if not exact:
        return crop_pixels(box), None
    crop, out_box = exact_alignment(box, out_w, out_h)
    if out_box == (0.0, 0.0, float(out_w), float(out_h)):
        return crop, None  # the box fell on pixel edges: the whole of B shows the crop
    return crop, out_box


_GT_FIELDS = ("depth_gt", "normals_gt", "perspective_field_gt", "camera", "mask_fg")


def _stamped(directory: Path, stem: str, suffix: str) -> Path:
    """A path in ``directory`` carrying the time, never one that exists."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    k = 0
    while True:
        path = directory / f"{stem}_{stamp}{f'_{k}' if k else ''}{suffix}"
        if not path.exists():
            return path
        k += 1


def _write_flags(run_dir: Path, add: list[str]) -> list[str]:
    """Merge into ``align_flags.json``: the ids of earlier applies stay."""
    path = run_dir / "align_flags.json"
    old = set(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else set()
    ids = sorted(old | set(add))
    path.write_text(json.dumps(ids, indent=0) + "\n", encoding="utf-8")
    return ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--apply", action="store_true")
    ap.add_argument(
        "--exact",
        action="store_true",
        help="also write output.resample_box, the sub-pixel box of B matching the crop of A",
    )
    args = ap.parse_args()

    run_dir = runs_root() / args.run
    manifest = run_dir / "manifest.jsonl"
    pairs = list(read_manifest(manifest))
    plan, refused, already, upgrade, mismatch = {}, [], 0, set(), []
    for p in pairs:
        box = service_crop_box(
            p.provenance.get("provider_id", ""),
            p.input.width,
            p.input.height,
            p.output.width,
            p.output.height,
        )
        if box is None:
            continue
        if p.input.crop is not None:
            # --exact upgrades a row of the whole-pixel method (crop, no output box) when
            # its crop is the one the exact alignment writes (the 87 multilum cells,
            # 2026-11-20); a different crop is refused, never overwritten.
            if not args.exact or p.output.resample_box is not None:
                already += 1
            elif tuple(p.input.crop) == alignment_of(box, p.output.width, p.output.height, True)[0]:
                upgrade.add(p.pair_id)
                plan[p.pair_id] = box
            else:
                mismatch.append(p.pair_id)
            continue
        if any(getattr(p.geometry, f) is not None for f in _GT_FIELDS):
            refused.append(p.pair_id)
            continue
        plan[p.pair_id] = box
    print(
        f"{args.run}: {len(plan)} rows to align ({len(upgrade)} of them upgraded from the "
        f"whole-pixel crop), {already} already aligned, {len(refused)} refused (geometry GT)"
    )
    if refused:
        print(f"  refused, e.g. {refused[:3]}: crop the GT first (docs/editor_alignment.md, Guard)")
        return 1
    if mismatch:
        print(
            f"  {len(mismatch)} rows carry a crop the exact alignment would not write, e.g. {mismatch[:3]}: nothing written"
        )
        return 1
    if not plan:
        return 0
    # The gate below fits preserving cells only. A model id that has rows to align but no
    # preserving cell among them is not covered by it: look at this split, and fit such
    # rows on their own cells (docs/editor_alignment.md, the 45 Hypersim rows of 2026-11-16).
    split = Counter(
        (p.provenance.get("provider_version", ""), p.provenance.get("preset_category", ""))
        for p in pairs
        if p.pair_id in plan
    )
    for (version, category), n in sorted(split.items()):
        print(f"  to align: {n} {category} rows of {version}")

    rows = []
    for p in pairs:
        if p.pair_id not in plan or p.provenance.get("preset_category") != "preserving":
            continue
        a = Image.open(resolve_in_data(p.input.path)).convert("RGB")
        b = Image.open(resolve_in_data(p.output.path)).convert("RGB")
        crop, out_box = alignment_of(plan[p.pair_id], p.output.width, p.output.height, args.exact)
        b_read = b if out_box is None else resample_box(b, out_box)  # as the loader reads B
        raw, cor = frame_fit(a, b), frame_fit(a.crop(crop), b_read)
        rows.append(
            {
                "pair_id": p.pair_id,
                "provider": p.provenance.get("provider_id"),
                "preset": p.provenance.get("preset_name"),
                "crop": "x".join(map(str, crop)),
                "output_box": "" if out_box is None else "x".join(map(str, out_box)),
                **{f"raw_{k}": getattr(raw, k) if raw else None for k in ("sx", "sy", "dx", "dy")},
                **{
                    k: getattr(cor, k) if cor else None for k in ("sx", "sy", "dx", "dy", "inliers")
                },
            }
        )
    raw_gate = gate_verdict([{k: r[f"raw_{k}"] for k in ("sx", "sy", "dx", "dy")} for r in rows])
    gate = gate_verdict(rows)
    print(
        f"  preserving cells: {gate['n']} fitted; raw sx {raw_gate.get('sx', float('nan')):.5f} "
        f"sy {raw_gate.get('sy', float('nan')):.5f}"
    )
    print(
        f"  with crop:  sx {gate.get('sx', float('nan')):.5f} sy {gate.get('sy', float('nan')):.5f} "
        f"|dx| {gate.get('abs_dx', float('nan')):.3f} |dy| {gate.get('abs_dy', float('nan')):.3f} px "
        f"-> {gate['verdict']} (limits {GATE_SCALE} scale, {GATE_SHIFT_PX} px)"
    )
    for r in rows:
        if r["sx"] is None:
            print(f"  no fit: {r['pair_id']} {r['preset']}")
        elif (
            max(abs(r["sx"] - 1), abs(r["sy"] - 1)) > FLAG_SCALE
            or max(abs(r["dx"]), abs(r["dy"])) > FLAG_SHIFT_PX
        ):
            print(
                f"  beyond {FLAG_SCALE}/{FLAG_SHIFT_PX} px: {r['pair_id']} {r['preset']} sx {r['sx']:.4f} "
                f"sy {r['sy']:.4f} dx {r['dx']:+.2f} dy {r['dy']:+.2f} (inliers {r['inliers']})"
            )
    if not args.apply:
        print("dry run: nothing written")
        return 0 if gate["verdict"] == "PASS" else 1
    if gate["verdict"] != "PASS":
        print("gate FAILED: manifest not changed")
        return 1

    out_dir = run_dir / "_align"
    out_dir.mkdir(exist_ok=True)
    # gate.csv and manifest.pre_align.jsonl describe the FIRST apply and are never
    # overwritten; every apply also leaves a time-stamped pair (a second apply used to
    # copy the already aligned manifest over the only pre-align backup).
    gate_files = [_stamped(out_dir, "gate", ".csv")]
    if not (out_dir / "gate.csv").exists():
        gate_files.append(out_dir / "gate.csv")
    for path in gate_files:
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    stamp = time.strftime("%Y-%m-%d")
    record = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in gate.items()}
    with file_lock(manifest):
        current = list(read_manifest(manifest))
        if [p.pair_id for p in current] != [p.pair_id for p in pairs]:
            print("manifest changed while the gate ran: nothing written, run again")
            return 1
        backup = _stamped(out_dir, "manifest.pre", ".jsonl")
        shutil.copy2(manifest, backup)
        if not (out_dir / "manifest.pre_align.jsonl").exists():
            shutil.copy2(manifest, out_dir / "manifest.pre_align.jsonl")
        aligned = []
        for i, p in enumerate(current):
            box = plan.get(p.pair_id)
            if box is None:
                continue
            crop, out_box = alignment_of(box, p.output.width, p.output.height, args.exact)
            prov = dict(p.provenance)
            note = {
                "rule": "service_cover_crop_exact" if args.exact else "service_cover_crop",
                "box": [round(v, 4) for v in box],
                "crop": list(crop),
                "aligned": stamp,
                "gate": record,
            }
            if p.pair_id in upgrade and prov.get("alignment_json"):
                note["upgraded_from"] = json.loads(prov["alignment_json"])
            update = {"input": p.input.model_copy(update={"crop": crop}), "provenance": prov}
            if out_box is not None:
                note["output_box"] = list(out_box)
                update["output"] = p.output.model_copy(update={"resample_box": out_box})
            prov["alignment_json"] = json.dumps(note, sort_keys=True)
            current[i] = p.model_copy(update=update)
            aligned.append(p.pair_id)
        # model_copy skips validation: re-validate every changed row before writing
        current = [type(p).model_validate(p.model_dump()) for p in current]
        write_manifest(manifest, current)
    ids = _write_flags(run_dir, aligned)
    print(
        f"aligned {len(aligned)} rows; backup {backup}; align_flags.json now lists {len(ids)} ids"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
