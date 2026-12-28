"""Build the shared scene split of the matcher fine-tunes and the learned scorer.

Enumerates each dataset's universe from disk, takes the
existing held-out tiers, draws the multilum and fresh-HoliCity test slices with
one fixed seed (scripts/training/shared_split.py), and writes

  configs/shared_split.json        every slice with its derivation; draws also
                                   record pool, seed stream and result, so the
                                   draw redoes without the data
  configs/training_exclusions.json one entry per test-slice scene under its
                                   dataset key (source "shared split ..."); the
                                   audit entries already there are kept as they are

Slices:
  hypersim  hypersim_final_ladder  the ladder's FINAL half: runs/hypersim_ladder_v2
                                   scenes outside the DEV volumes of geowarp_probe.py
  multilum  multilum_everett       data/multilum/test (everett_*)
            multilum_train_draw    draw from the trainers' multilum train part
                                   (train dirs minus the 14n_* DEV building, minus
                                   the last-30 val split, minus audit exclusions)
  scannetpp scannetpp_test         the `test` key of configs/scannetpp_eval_scenes.json
  megadepth megadepth_romatch_test RoMa's own held-out MegaDepth scenes (IMC21 and
                                   MegaDepth-1500), never trained by the v1 base recipe,
                                   by v2 (169 training scenes = 192 minus romatch's 23
                                   held out) or by our MegaDepth replay
  holicity  holicity_test          panoramas of runs/holicity_test/inputs.jsonl
            holicity_fresh_test    200 panoramas with an all-four-GT crop
                                   (image, depth, normals, camera), none used by the
                                   holicity_test ingest (runs/holicity_test/inputs_all.jsonl,
                                   which also covers the gpt25 quality test), one crop each

Draws are FROZEN once recorded: a rerun keeps every draw already in
configs/shared_split.json (checked to redo from its recorded pool) and re-derives
only the tiers, so data fetched later cannot move a draw. A pool on disk that
differs from the recorded one is reported, not redrawn.

Usage (main venv, CPU, seconds):
  python scripts/build_shared_split.py            # write both configs
  python scripts/build_shared_split.py --check    # rebuild, compare, write nothing
  python scripts/build_shared_split.py --redraw   # discard the recorded draws (only
                                                  # before any run has used them)
Data and runs resolve through GCONBENCH_DATA_ROOT / GCONBENCH_RUNS_ROOT.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from gconbench.utils.paths import data_root, runs_root

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "training"))

import shared_split as ss  # noqa: E402
import training_exclusions as te  # noqa: E402

SEED = 20261014
DATE = "2026-10-14"
HOLICITY_FRESH_N = 200
# mirrors of the trainers' constants (train_geowarp.py MM_VAL, extra_cells.py
# DEV_SCENE_PREFIX, geowarp_probe.py DEV_VOLUMES); tests/unit/test_build_shared_split.py
# checks they still agree
MM_VAL = 30
MM_DEV_PREFIX = "14n_"
LADDER_DEV_VOLUMES = ("ai_001_", "ai_006_", "ai_011_", "ai_016_", "ai_021_")
# romatch/datasets/megadepth.py MegadepthBuilder: imc21_scenes + test_scenes_loftr, the
# scenes RoMa holds out as its own test (IMC21 and MegaDepth-1500); roma_indoor's recipe
# (experiments/roma_indoor.py:199-208) never trains them, nor does our build_megadepth
# (imc21_ignore=True; test_loftr is outside the pinned pool)
ROMATCH_MD_TEST = ["0008", "0019", "0021", "0024", "0025", "0032", "0063", "1589", "0015", "0022"]
SOURCE = f"{ss.SOURCE_TAG} (configs/shared_split.json)"


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def hypersim_final_ladder(runs: Path) -> dict:
    scenes = {
        r["provenance"]["scene"] for r in _jsonl(runs / "hypersim_ladder_v2" / "manifest.jsonl")
    }
    final = sorted(s for s in scenes if not s.startswith(LADDER_DEV_VOLUMES))
    return {
        "name": "hypersim_final_ladder",
        "dataset": "hypersim",
        "kind": "tier",
        "derivation": "Hypersim ladder v2 (runs/hypersim_ladder_v2/manifest.jsonl) scenes outside "
        "the DEV volumes ai_001/006/011/016/021 of scripts/geowarp_probe.py: the FINAL half.",
        "scenes": final,
    }


def multilum_slices(data: Path) -> list[dict]:
    everett = sorted(p.name for p in (data / "multilum" / "test").iterdir() if p.is_dir())
    train_dirs = sorted(p.name for p in (data / "multilum" / "train").iterdir() if p.is_dir())
    if any(s.startswith("everett_") for s in train_dirs):  # extra_cells.list_train_scenes' guard
        raise SystemExit("everett_* (TEST split) found under multilum/train")
    trainable = [s for s in train_dirs if not s.startswith(MM_DEV_PREFIX)]
    train_part, val = trainable[:-MM_VAL], trainable[-MM_VAL:]
    audit = sorted(e["scene"] for e in _audit_entries("multilum"))
    pool = [s for s in train_part if s not in set(audit)]
    n = ss.draw_size(len(train_part))
    return [
        {
            "name": "multilum_everett",
            "dataset": "multilum",
            "kind": "tier",
            "derivation": "The multilum test split (data/multilum/test, everett_*), never under train/.",
            "scenes": everett,
        },
        {
            "name": "multilum_train_draw",
            "dataset": "multilum",
            "kind": "draw",
            "derivation": f"Drawn from the trainers' multilum train part: data/multilum/train dirs "
            f"minus the {MM_DEV_PREFIX}* DEV building, minus the last-{MM_VAL} val split, minus "
            f"the audit exclusions. n = draw_size(n_dataset) with n_dataset = the {len(train_part)} "
            "scenes of the train part.",
            "stream": "multilum_train_draw",
            "n_dataset": len(train_part),
            "n": n,
            "pool": pool,
            "outside_pool": {
                f"val_last_{MM_VAL}": val,
                "dev_building": sorted(s for s in train_dirs if s.startswith(MM_DEV_PREFIX)),
                "audit_excluded": audit,
            },
            "scenes": ss.draw_scenes(pool, n, SEED, "multilum_train_draw"),
        },
    ]


def scannetpp_test() -> dict:
    cfg = json.loads((REPO / "configs" / "scannetpp_eval_scenes.json").read_text(encoding="utf-8"))
    if set(cfg["test"]) & set(cfg["train"]):
        raise SystemExit("scannetpp_eval_scenes.json: test and train overlap")
    return {
        "name": "scannetpp_test",
        "dataset": "scannetpp",
        "kind": "tier",
        "derivation": "The `test` key of configs/scannetpp_eval_scenes.json (scene-disjoint from "
        "`train` by construction, re-pin 2026-08-31).",
        "scenes": sorted(cfg["test"]),
    }


def megadepth_romatch_test(data: Path) -> dict:
    infos = data / "megadepth" / "prep_scene_info_original"
    missing = [s for s in ROMATCH_MD_TEST if not (infos / f"{s}.npy").is_file()]
    if missing:
        raise SystemExit(f"MegaDepth scene infos missing for {missing}")
    return {
        "name": "megadepth_romatch_test",
        "dataset": "megadepth",
        "kind": "tier",
        "derivation": "RoMa's own held-out MegaDepth scenes (romatch MegadepthBuilder imc21_scenes "
        "and test_scenes_loftr = MegaDepth-1500): the existing tier. The v1 base recipe "
        "(experiments/roma_indoor.py: train_loftr with the imc21 and loftr ignores) never trains "
        "them, v2's 169 MegaDepth scenes are romatch's 192 minus its 23 held out, and our replay "
        "builder skips imc21 and pins a pool without them. Scene infos are on disk "
        "(data/megadepth/prep_scene_info_original); images are fetched by the ticket that reads "
        "the slice.",
        "scenes": sorted(ROMATCH_MD_TEST),
    }


def _holicity_all_four(data: Path) -> dict[str, list[str]]:
    """{panorama: [crop ids]} of the crops with image, depth, normals and camera."""
    p = data / "holicity" / "perspective"

    def crops(sub: str, suffix: str) -> set[str]:
        return {f.name[: -len(suffix)] for f in (p / sub).glob(f"*/*{suffix}")}

    four = (
        crops("depth-v1/depth-v1", "_dpth.npz")
        & crops("image-v1/image-v1", "_imag.jpg")
        & crops("normal-v1/normal-v1", "_nrml.npz")
        & crops("camr-v1", "_camr.npz")
    )
    out: dict[str, list[str]] = {}
    for c in sorted(four):
        out.setdefault(ss.holicity_panorama(c), []).append(c)
    return out


def _holicity_crop_ids(path: Path) -> list[str]:
    return [r["provenance"]["crop_id"] for r in _jsonl(path)]


def holicity_slices(data: Path, runs: Path) -> list[dict]:
    test_panos = sorted(
        {
            ss.holicity_panorama(c)
            for c in _holicity_crop_ids(runs / "holicity_test" / "inputs.jsonl")
        }
    )
    ingested = {
        ss.holicity_panorama(c)
        for c in _holicity_crop_ids(runs / "holicity_test" / "inputs_all.jsonl")
    }
    used = sorted(ingested | set(test_panos))
    four = _holicity_all_four(data)
    pool = [p for p in sorted(four) if p not in set(used)]
    panos = ss.draw_scenes(pool, HOLICITY_FRESH_N, SEED, "holicity_fresh_test")
    cands = {p: four[p] for p in panos}
    return [
        {
            "name": "holicity_test",
            "dataset": "holicity",
            "kind": "tier",
            "derivation": "Panoramas of the 150 holicity_test crops (runs/holicity_test/inputs.jsonl); "
            "holicity_warp and the spike-in battery reuse these crops.",
            "scenes": test_panos,
        },
        {
            "name": "holicity_fresh_test",
            "dataset": "holicity",
            "kind": "draw",
            "derivation": f"{HOLICITY_FRESH_N} panoramas drawn from those with an all-four-GT crop "
            "(image, depth, normals, camera on disk) minus every panorama of the holicity_test "
            "ingest (runs/holicity_test/inputs_all.jsonl: holicity_test, the gpt25 quality test "
            "and the raw GT validation); then one crop per panorama (crop_stream). Scene id = "
            "panorama id, so every crop of a drawn panorama is excluded from training.",
            "stream": "holicity_fresh_test",
            "n": HOLICITY_FRESH_N,
            "pool": pool,
            "outside_pool": {"used_panoramas": used},
            "scenes": panos,
            "crop_stream": "holicity_fresh_test_crops",
            "crop_candidates": cands,
            "crops": ss.draw_crops(cands, SEED, "holicity_fresh_test_crops"),
        },
    ]


def _audit_entries(dataset: str, path: Path | None = None) -> list[dict]:
    data = json.loads(Path(path or te.EXCLUSIONS_JSON).read_text(encoding="utf-8"))
    return [e for e in data.get(dataset, []) if ss.SOURCE_TAG not in e.get("source", "")]


def freeze_draws(fresh: list[dict], frozen: dict | None, redraw: bool = False) -> list[dict]:
    """Keep every draw already recorded in ``frozen`` (after checking that it redoes from
    its recorded pool and seed); tiers and new draws come from ``fresh``. A recorded
    draw whose pool differs from the fresh one is kept and reported."""
    if frozen is None or redraw:
        return fresh
    old = {s["name"]: s for s in frozen["slices"] if s["kind"] == "draw"}
    out = []
    for s in fresh:
        f = old.get(s["name"])
        if s["kind"] != "draw" or f is None:
            out.append(s)
            continue
        if ss.draw_scenes(f["pool"], f["n"], frozen["seed"], f["stream"]) != f["scenes"]:
            raise SystemExit(f"{f['name']}: recorded draw does not redo from its pool and seed")
        if "crops" in f and (
            ss.draw_crops(f["crop_candidates"], frozen["seed"], f["crop_stream"]) != f["crops"]
        ):
            raise SystemExit(f"{f['name']}: recorded crop draw does not redo")
        added, dropped = set(s["pool"]) - set(f["pool"]), set(f["pool"]) - set(s["pool"])
        if added or dropped:
            print(
                f"[frozen] {f['name']}: pool on disk differs from the recorded one "
                f"(+{len(added)} -{len(dropped)}); recorded draw kept",
                flush=True,
            )
        out.append(f)
    return out


def build(data: Path, runs: Path) -> dict:
    slices = [
        hypersim_final_ladder(runs),
        *multilum_slices(data),
        scannetpp_test(),
        megadepth_romatch_test(data),
        *holicity_slices(data, runs),
    ]
    return {
        "_doc": "The shared scene split of the matcher fine-tunes and the learned scorer."
        " Every slice is a TEST slice: its scenes are listed in "
        "configs/training_exclusions.json and never trained on by either. Draws redo from "
        "seed + stream + pool (scripts/training/shared_split.py); written by "
        "scripts/build_shared_split.py. Validation stays on the DEV scenes.",
        "seed": SEED,
        "date": DATE,
        "slices": slices,
    }


def merged_exclusions(record: dict, path: Path | None = None) -> dict:
    """The exclusions file with this split's entries replaced, audit entries and
    comment keys kept. The file is validated first (load_exclusions raises on an
    unknown dataset key or a malformed entry), so a rewrite never drops one."""
    path = Path(path or te.EXCLUSIONS_JSON)
    for dataset in te.KNOWN_DATASETS:
        te.load_exclusions(dataset, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    out = {k: v for k, v in data.items() if k.startswith("_")}
    for dataset in te.KNOWN_DATASETS:
        entries = _audit_entries(dataset, path)
        seen = {e["scene"] for e in entries}
        for s in record["slices"]:
            if s["dataset"] != dataset:
                continue
            for scene in s["scenes"]:
                if scene in seen:
                    raise SystemExit(f"{dataset} {scene}: already excluded, would list twice")
                seen.add(scene)
                entries.append(
                    {
                        "scene": scene,
                        "reason": f"Test slice {s['name']} of the shared matcher/scorer split.",
                        "date": record["date"],
                        "source": SOURCE,
                    }
                )
        if entries:
            out[dataset] = entries
    return out


def _dump(obj: dict) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "--check", action="store_true", help="compare with the committed files, write nothing"
    )
    ap.add_argument("--redraw", action="store_true", help="discard the recorded draws")
    args = ap.parse_args()

    record = build(data_root(), runs_root())
    frozen = ss.load_split() if ss.SPLIT_JSON.is_file() else None
    record["slices"] = freeze_draws(record["slices"], frozen, redraw=args.redraw)
    split_text = _dump(record)
    excl_text = _dump(merged_exclusions(record))
    targets = [(ss.SPLIT_JSON, split_text), (te.EXCLUSIONS_JSON, excl_text)]
    for s in record["slices"]:
        print(
            f"{s['dataset']:10s} {s['name']:22s} {s['kind']:5s} {len(s['scenes']):4d} scenes"
            + (
                f"  (pool {len(s['pool'])}, n_dataset {s.get('n_dataset', '-')})"
                if s["kind"] == "draw"
                else ""
            )
        )
    if args.check:
        stale = [
            p.name
            for p, text in targets
            if not p.is_file() or p.read_text(encoding="utf-8") != text
        ]
        if stale:
            raise SystemExit(f"differs from disk: {stale}")
        print("check: both configs match a fresh build")
        return
    for p, text in targets:
        p.write_bytes(text.encode("utf-8"))  # LF on every platform
        print(f"wrote {p.relative_to(REPO).as_posix()}")


if __name__ == "__main__":
    main()
