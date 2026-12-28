"""Build the seed manifest for the fresh HoliCity test edits.

The 200 crops are fixed by the shared split (``configs/shared_split.json``, slice
``holicity_fresh_test``, one crop per panorama, none in holicity_test or training).
This ingests exactly those crops through the HoliCity adapter (depth, normals and
camera GT materialised like holicity_test) into ``runs/holicity_fresh_test/inputs.jsonl``,
which the ``holicity_fresh_*.yaml`` generation configs read. The run lands in its
own manifest, never in holicity_test.

    python scripts/build_holicity_fresh_inputs.py [--check]

``--check`` only verifies an existing inputs.jsonl against the split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gconbench.data.adapters.holicity import HoliCityAdapter
from gconbench.data.ingest import ingest
from gconbench.utils.paths import data_root, runs_root

SPLIT_JSON = Path(__file__).resolve().parents[1] / "configs" / "shared_split.json"
SLICE = "holicity_fresh_test"
RUN_ID = "holicity_fresh_test"
MANIFEST = "inputs.jsonl"


def split_crops(path: Path = SPLIT_JSON) -> list[str]:
    """The slice's crop ids, sorted (one per panorama)."""
    split = json.loads(path.read_text(encoding="utf-8"))
    (entry,) = [s for s in split["slices"] if s["name"] == SLICE]
    crops = sorted(entry["crops"].values())
    if len(crops) != entry["n"]:
        raise ValueError(f"{SLICE}: {len(crops)} crops but n={entry['n']}")
    return crops


def check_inputs(rows: list[dict], crops: list[str]) -> list[str]:
    """Problems with an inputs manifest against the split (empty = OK)."""
    problems = []
    got = [r["provenance"]["crop_id"] for r in rows]
    if sorted(got) != crops:
        problems.append(
            f"crop ids differ from the split: {len(set(got) - set(crops))} extra, "
            f"{len(set(crops) - set(got))} missing, {len(got) - len(set(got))} duplicated"
        )
    for field in ("depth_gt", "normals_gt", "camera"):
        lacking = [r["provenance"]["crop_id"] for r in rows if r["geometry"][field] is None]
        if lacking:
            problems.append(f"{len(lacking)} crop(s) without {field}: {lacking[:5]}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify only, do not ingest")
    args = ap.parse_args(argv)

    crops = split_crops()
    out = runs_root() / RUN_ID / MANIFEST
    if not args.check:
        adapter = HoliCityAdapter(data_root() / "holicity", crop_ids=crops)
        out, n = ingest(adapter, run_id=RUN_ID, manifest_name=MANIFEST)
        print(f"ingested {n} crops -> {out}")

    rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    problems = check_inputs(rows, crops)
    for p in problems:
        print(f"PROBLEM: {p}", file=sys.stderr)
    if not problems:
        print(f"OK: {len(rows)} inputs match {SLICE}, all with depth, normals and camera GT")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
