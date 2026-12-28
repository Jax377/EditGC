"""Build ``configs/hypersim_cameras.json`` entries and the tranche-3 scene list from Apple's metadata.

Inputs are Apple's own tables from github.com/apple/ml-hypersim, fetched into a directory
outside the repo and passed as paths (never committed):

* ``contrib/mikeroberts3000/metadata_camera_parameters.csv``: one row per scene, the
  ``M_cam_from_uv_ij`` columns are the per-scene camera matrix (ray_cam = M @ [u, v, 1]);
* ``evermotion_dataset/analysis/metadata_images_split_scene_v1.csv``: one row per frame with
  the official split and the public-release flag.

Subcommands:

``parity``      rebuild every entry already in ``configs/hypersim_cameras.json`` from the csv
                and compare exactly (floats parsed with ``float()`` on the csv text, which is
                how the 105 shipped entries were written). Exit 1 on any difference.
``candidates``  count the tranche-3 scenes (the tranche rule of tranches 1 and 2, outside the
                eval volumes, the exclusions file and tranches 1 and 2) with their cameras
                and frames. Writes nothing.
``write``       parity first, then append the camera entries of the tranche-3 scenes to
                ``configs/hypersim_cameras.json`` (existing entries are never touched) and
                write ``configs/hypersim_train_tranche3.json``.

The tranche rule (``configs/hypersim_train_tranche1.json`` purpose line, reproduced here by
``tests/unit/test_build_hypersim_cameras.py`` against tranches 1 and 2): official train split,
publicly released frames only, at least 90 such frames in the scene, the ten eval volumes
(001/006/011/016/021/026/031/036/041/046) excluded as whole volumes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CAMERAS_JSON = REPO / "configs" / "hypersim_cameras.json"
EXCLUSIONS_JSON = REPO / "configs" / "training_exclusions.json"
TRANCHES = ("hypersim_train_tranche1.json", "hypersim_train_tranche2.json")
TRANCHE3 = REPO / "configs" / "hypersim_train_tranche3.json"

EVAL_VOLUMES = ("001", "006", "011", "016", "021", "026", "031", "036", "041", "046")
MIN_TRAIN_FRAMES = 90
IMAGE_SIZE = (1024, 768)
HOLDOUT_PER_TRANCHE = 3  # the last 3 scenes of the list are validation (train_geowarp)

TRANCHE3_PURPOSE = (
    "GeoWarp training tranche 3: every further usable Hypersim scene under the "
    "rule of tranches 1 and 2 (official train split, publicly released frames, >=90 train "
    "frames in the scene, EVAL VOLUMES 001/006/011/016/021/026/031/036/041/046 fully "
    "excluded), disjoint from tranches 1 and 2 and from every scene of "
    "configs/training_exclusions.json. Order: ascending scene id; the last 3 are the "
    "validation scenes (hypersim_scene_split rule)."
)


def volume(scene: str) -> str:
    """'ai_042_003' -> '042'."""
    return scene.split("_")[1]


def read_camera_matrices(csv_path: Path) -> dict[str, list[list[float]]]:
    """{scene: 3x3 M_cam_from_uv} as nested lists of python floats."""
    out: dict[str, list[list[float]]] = {}
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            scene = row["scene_name"]
            size = (
                int(float(row["settings_output_img_width"])),
                int(float(row["settings_output_img_height"])),
            )
            if size != IMAGE_SIZE:
                raise ValueError(
                    f"{scene}: image size {size}, the camera table assumes {IMAGE_SIZE}"
                )
            if scene in out:
                raise ValueError(f"{scene}: duplicate row in {csv_path}")
            out[scene] = [[float(row[f"M_cam_from_uv_{i}{j}"]) for j in range(3)] for i in range(3)]
    return out


def read_train_frames(csv_path: Path) -> dict[str, dict[str, int]]:
    """{scene: {camera: n}} counting official-train, publicly released frames only."""
    out: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    with Path(csv_path).open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if (
                row["split_partition_name"] == "train"
                and row["included_in_public_release"] == "True"
            ):
                out[row["scene_name"]][row["camera_name"]] += 1
    return {s: dict(c) for s, c in out.items()}


def select_scenes(
    train_frames: dict[str, dict[str, int]],
    exclude: set[str],
    min_frames: int = MIN_TRAIN_FRAMES,
) -> list[str]:
    """The tranche rule: scenes with >= min_frames train frames, outside the eval volumes
    and ``exclude`` (exclusions file, earlier tranches), ascending scene id."""
    return sorted(
        s
        for s, cams in train_frames.items()
        if sum(cams.values()) >= min_frames and volume(s) not in EVAL_VOLUMES and s not in exclude
    )


def merge_cameras(
    existing: dict[str, list[list[float]]], new: dict[str, list[list[float]]]
) -> dict[str, list[list[float]]]:
    """existing plus new entries; a scene already present must carry the same matrix."""
    merged = dict(existing)
    for scene, m in new.items():
        if scene in merged and merged[scene] != m:
            raise ValueError(f"{scene}: would change an existing camera entry")
        merged.setdefault(scene, m)
    return merged


def parity(
    existing: dict[str, list[list[float]]], built: dict[str, list[list[float]]]
) -> list[str]:
    """Scenes of ``existing`` that the csv-built table does not reproduce exactly."""
    return [s for s, m in existing.items() if built.get(s) != m]


def dump_cameras(data: dict) -> str:
    """The file format of configs/hypersim_cameras.json (json indent=1, trailing newline)."""
    return json.dumps(data, indent=1, ensure_ascii=False) + "\n"


def load_exclusion_scenes(path: Path = EXCLUSIONS_JSON) -> set[str]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {e["scene"] for e in data.get("hypersim", [])}


def load_tranche_scenes(cfg_dir: Path = REPO / "configs") -> set[str]:
    out: set[str] = set()
    for name in TRANCHES:
        out |= set(json.loads((Path(cfg_dir) / name).read_text(encoding="utf-8"))["scenes"])
    return out


def tranche3_scenes(split_csv: Path, cfg_dir: Path = REPO / "configs") -> tuple[list[str], dict]:
    frames = read_train_frames(split_csv)
    exclude = load_exclusion_scenes(
        Path(cfg_dir) / "training_exclusions.json"
    ) | load_tranche_scenes(cfg_dir)
    return select_scenes(frames, exclude), frames


def tranche3_json(scenes: list[str]) -> str:
    return json.dumps({"purpose": TRANCHE3_PURPOSE, "scenes": scenes}, indent=1) + "\n"


def _summary(scenes: list[str], frames: dict[str, dict[str, int]]) -> str:
    per_vol: dict[str, list[str]] = defaultdict(list)
    for s in scenes:
        per_vol[volume(s)].append(s)
    n_cam = sum(len(frames[s]) for s in scenes)
    n_fr = sum(sum(frames[s].values()) for s in scenes)
    lines = [f"tranche 3 candidates: {len(scenes)} scenes, {n_cam} cameras, {n_fr} frames"]
    for v in sorted(per_vol):
        lines.append(f"  ai_{v}: {len(per_vol[v])} " + " ".join(s[7:] for s in per_vol[v]))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("command", choices=("parity", "candidates", "write"))
    ap.add_argument("--camera-csv", type=Path, required=True, help="metadata_camera_parameters.csv")
    ap.add_argument("--split-csv", type=Path, help="metadata_images_split_scene_v1.csv")
    ap.add_argument("--cameras-json", type=Path, default=CAMERAS_JSON)
    ap.add_argument("--tranche3-json", type=Path, default=TRANCHE3)
    args = ap.parse_args(argv)

    built = read_camera_matrices(args.camera_csv)
    doc = json.loads(args.cameras_json.read_text(encoding="utf-8"))
    bad = parity(doc["scenes"], built)
    print(
        f"parity: {len(doc['scenes']) - len(bad)} of {len(doc['scenes'])} existing entries reproduced exactly"
    )
    if bad:
        print("  MISMATCH: " + " ".join(bad))
        return 1
    if args.command == "parity":
        return 0

    if args.split_csv is None:
        ap.error("--split-csv is required for candidates and write")
    scenes, frames = tranche3_scenes(args.split_csv, args.cameras_json.parent)
    print(_summary(scenes, frames))
    if args.command == "candidates":
        return 0

    missing = [s for s in scenes if s not in built]
    if missing:
        print("scenes without a camera row: " + " ".join(missing))
        return 1
    doc["scenes"] = merge_cameras(doc["scenes"], {s: built[s] for s in scenes})
    with args.cameras_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(dump_cameras(doc))
    with args.tranche3_json.open("w", encoding="utf-8", newline="\n") as f:
        f.write(tranche3_json(scenes))
    print(f"wrote {len(doc['scenes'])} camera entries and {args.tranche3_json.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
