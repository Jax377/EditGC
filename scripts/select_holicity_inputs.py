"""Select the holicity_test generation seed set from the raw ingest.

`gconbench-ingest --source holicity --manifest-name inputs.jsonl --limit N`
emits the first N sorted HoliCity crops that carry depth+image+camr GT (and
materializes their GT .npy arrays). This script narrows that to the final seed
set for the run:

  1. keep only crops in the 2019-04 ALL-FOUR intersection (normals present too,
     `provenance["normals_available"] == "True"`), so every seed has depth +
     normals + camera GT -- the co-located GT that the vs-GT floors and the real
     rho-flow reprojection axis need;
  2. cap crops per panorama (crops of one pano share a camera center) so the
     geometry sample is spread across many distinct viewpoints, not piled onto a
     few panoramas;
  3. take the first TARGET after a stable sort, so the selection is deterministic.

The raw ingest is preserved next to the output as `inputs_all.jsonl` (audit
trail); `inputs.jsonl` is overwritten with the selected seeds, which is what the
holicity_*.yaml generation configs read.

    python scripts/select_holicity_inputs.py [TARGET] [CAP_PER_PANO]
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

from gconbench.utils.paths import runs_root

TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 150
CAP_PER_PANO = int(sys.argv[2]) if len(sys.argv) > 2 else 3


def main() -> int:
    inputs = runs_root() / "holicity_test" / "inputs.jsonl"
    backup = runs_root() / "holicity_test" / "inputs_all.jsonl"

    rows = [json.loads(ln) for ln in inputs.read_text(encoding="utf-8").splitlines() if ln.strip()]
    # Preserve the raw ingest once (do not clobber an existing audit copy).
    if not backup.exists():
        backup.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    allfour = [r for r in rows if r["provenance"].get("normals_available") == "True"]
    allfour.sort(key=lambda r: r["provenance"]["crop_id"])

    per_pano: dict[str, int] = defaultdict(int)
    selected: list[dict] = []
    for r in allfour:
        pano = r["provenance"]["crop_id"].split("_LD_")[0]
        if per_pano[pano] >= CAP_PER_PANO:
            continue
        per_pano[pano] += 1
        selected.append(r)
        if len(selected) >= TARGET:
            break

    if len(selected) < TARGET:
        print(
            f"WARNING: only {len(selected)} all-four crops available under cap "
            f"{CAP_PER_PANO}/pano (wanted {TARGET}); raise the ingest --limit or the cap.",
            file=sys.stderr,
        )

    inputs.write_text("\n".join(json.dumps(r) for r in selected) + "\n", encoding="utf-8")
    n_panos = len({r["provenance"]["crop_id"].split("_LD_")[0] for r in selected})
    print(
        f"selected {len(selected)} seeds across {n_panos} panoramas "
        f"(from {len(allfour)} all-four / {len(rows)} ingested) -> {inputs}\n"
        f"raw ingest preserved -> {backup}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
