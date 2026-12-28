"""The Hypersim ladder (runs/hypersim_ladder_v2) built so that no row uses a
keyframe that fails the adapter's rotation check, reproducibly from code.

Keyframe 0 of ai_036_002 and ai_046_002 cam_00/cam_01 is not a rotation (det within 1e-3
of 1, max|R^T R - I| 0.021 to 0.026); the July build anchored 49 warp rows there (17.6 /
22.1 px of flow at alpha 0, 30 duplicate outputs) and 8 recomb rows. Since 4776834 /
6f1af15 the adapters skip such keyframes, so today's two ingests give 1,367 negatives and
300 positives. This script turns an ingest into the ladder:

The ladder's population is pinned: LADDER_SCENES, the 30 scenes of the July build. The
adapters enumerate every scene in data/hypersim, which has grown to about 300 scenes since
July, and have no scene filter, so a plain ingest today builds a different, larger
ladder. This script therefore builds through the adapters' own per-anchor and per-frame
code (HypersimWarpAdapter._anchor_pairs, HypersimRecombAdapter._frame_pairs) over the
cameras their selection rule picks in those 30 scenes.

No row uses a keyframe that fails the rotation check.
  warp:   on every camera, the stride anchors range(0, n-1, 33). An anchor whose keyframe
          a or a+1 fails the check is
            - re-anchored when the July adapter's determinant check (|det - 1| <= 1e-3)
              let it through (the defect that check missed): it moves to the first later
              position whose keyframes a and a+1 both pass and which is not a stride
              anchor, and its rows take the failing anchor's place;
            - left out when the determinant check already rejected it, as in July
              (scaled keyframes such as ai_011_003 / ai_011_004 cam_01), so the DEV half
              stays byte-identical.
          Any input row on a failing keyframe is dropped.
  recomb: any row on a failing keyframe is dropped (today's adapter never makes one).
The same function serves the July build (the history) and the live run (a fixed point).

  python scripts/hypersim_ladder_reanchor.py --input-dir <dir> --staging <dir2>
      post-process warp.jsonl + recomb.jsonl of a ladder (the July build, the live run)
      into <dir2> (warp, recomb, manifest = warp + recomb, reanchor_report.json). New PNGs
      of a re-anchored block are written only where missing; an existing file must equal
      the in-memory dry pass.
  python scripts/hypersim_ladder_reanchor.py --build --staging <dir2>
      builds the ladder from the data (WRITES the PNGs where missing, refuses a differing
      one), post-processes, writes <dir2>: the reproduction on a fresh machine.
  python scripts/hypersim_ladder_reanchor.py --rebuild-check --against <dir>
      the same build IN MEMORY, compared byte for byte with the warp.jsonl and
      recomb.jsonl in <dir>. Writes nothing.

Main venv, CPU. The DEV half (volumes ai_001/006/011/016/021, geowarp_probe.DEV_VOLUMES)
has no failing keyframe, so its rows pass through unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image

from gconbench.data.adapters import hypersim_recomb as hr
from gconbench.data.adapters import hypersim_warp as hw
from gconbench.data.adapters.hypersim import _h5, _meters_per_asset_unit, _world_to_cam_opencv
from gconbench.schema import ArrayRef, ImageRef
from gconbench.utils.paths import data_root, resolve_in_data

# scripts/geowarp_probe.py DEV_VOLUMES; asserted against that file's text in main().
DEV_VOLUMES = ("ai_001_", "ai_006_", "ai_011_", "ai_016_", "ai_021_")
WARP_OPTS = {"anchor_stride": 33, "max_cams_per_scene": 2}
# The 30 scenes of runs/hypersim_ladder_v2 (July build, commit 389555e); the adapters'
# camera rule (max_cams_per_scene 2) picks the 41 cameras inside them.
LADDER_SCENES = (
    "ai_001_001", "ai_001_002", "ai_001_003", "ai_006_001", "ai_006_002", "ai_006_003",
    "ai_011_001", "ai_011_003", "ai_011_004", "ai_016_001", "ai_016_002", "ai_016_003",
    "ai_021_001", "ai_021_002", "ai_021_003", "ai_026_001", "ai_026_002", "ai_026_003",
    "ai_031_001", "ai_031_003", "ai_031_004", "ai_036_001", "ai_036_002", "ai_036_003",
    "ai_041_001", "ai_041_002", "ai_041_003", "ai_046_001", "ai_046_002", "ai_046_003",
)  # fmt: skip
RECOMB_OPTS = {"frame_stride": 33, "max_cams_per_scene": 2}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_dev(scene: str) -> bool:
    return any(v in scene for v in DEV_VOLUMES)


def is_rotation(orientation) -> bool:
    """The adapter's own keyframe check (no second definition of 'valid')."""
    try:
        _world_to_cam_opencv(orientation, np.zeros(3), 1.0)
    except ValueError:
        return False
    return True


def det_rejected(orientation) -> bool:
    """The July adapter's check: |det - 1| > 1e-3 (it let det-1 anisotropic keyframes in)."""
    return abs(float(np.linalg.det(np.asarray(orientation, dtype=np.float64))) - 1.0) > 1e-3


def pick_anchor(valid: list[bool], a0: int, taken: set[int]) -> int | None:
    """First position a > a0 with valid[a] and valid[a+1], not already an anchor."""
    for a in range(a0 + 1, len(valid) - 1):
        if valid[a] and valid[a + 1] and a not in taken:
            return a
    return None


def _key(line: bytes) -> tuple[str, str, int]:
    pv = json.loads(line)["provenance"]
    return pv["scene"], pv["cam"], int(pv["src_frame"])


def group_blocks(lines: list[bytes]) -> OrderedDict:
    """Warp rows grouped by anchor (scene, cam, src position); the input must already be
    in the adapter's order (scenes, then cams, sorted; anchors ascending)."""
    blocks: OrderedDict = OrderedDict()
    for line in lines:
        k = _key(line)
        if k not in blocks:
            assert not blocks or k > next(reversed(blocks)), f"input not in adapter order at {k}"
            blocks[k] = []
        assert k == next(reversed(blocks)), f"input not in adapter order at {k}"
        blocks[k].append(line)
    return blocks


def assemble(blocks: dict) -> list[bytes]:
    return [x for k in sorted(blocks) for x in blocks[k]]


def drop_recomb(lines: list[bytes], valid_of) -> tuple[list[bytes], list[tuple]]:
    kept, dropped = [], []
    for line in lines:
        pv = json.loads(line)["provenance"]
        f = int(pv["frame"])
        if valid_of(pv["scene"], pv["cam"])[f]:
            kept.append(line)
        else:
            dropped.append((pv["scene"], pv["cam"], f))
    return kept, dropped


def _inmem_png(arr, rel_path, colorspace="sRGB"):
    """write_png_imageref without the write: the PNG bytes PIL would save, hashed."""
    a = np.asarray(arr, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "PNG")
    return ImageRef(
        path=rel_path,
        sha256=sha256_bytes(buf.getvalue()),
        height=int(a.shape[0]),
        width=int(a.shape[1]),
        channels=int(a.shape[2]) if a.ndim == 3 else 1,
        colorspace=colorspace,
    )


def _inmem_npy(arr, rel_path, unit=None):
    """write_npy_arrayref without the write: the .npy bytes np.save would write, hashed."""
    a = np.ascontiguousarray(arr)
    buf = io.BytesIO()
    np.save(buf, a)
    return ArrayRef(
        path=rel_path,
        sha256=sha256_bytes(buf.getvalue()),
        shape=tuple(int(x) for x in a.shape),
        dtype=str(a.dtype),
        unit=unit,
    )


class _Dry:
    """Context: the adapters' writers replaced by in-memory hashing (nothing is written)."""

    def __enter__(self):
        self.saved = (hw.write_png_imageref, hr.write_png_imageref, hr.write_npy_arrayref)
        hw.write_png_imageref = _inmem_png
        hr.write_png_imageref = _inmem_png
        hr.write_npy_arrayref = _inmem_npy

    def __exit__(self, *exc):
        hw.write_png_imageref, hr.write_png_imageref, hr.write_npy_arrayref = self.saved


class _Cam:
    def __init__(self, scene_dir: Path, cam: str, mpu: float):
        self.scene, self.cam, self.mpu = scene_dir.name, cam, mpu
        self.geom_dir = scene_dir / "images" / f"scene_{cam}_geometry_hdf5"
        self.final_dir = scene_dir / "images" / f"scene_{cam}_final_hdf5"
        self.depth_paths = sorted(self.geom_dir.glob("frame.*.depth_meters.hdf5"))
        self.orientations = _h5(scene_dir / "_detail" / cam / "camera_keyframe_orientations.hdf5")
        self.positions = _h5(scene_dir / "_detail" / cam / "camera_keyframe_positions.hdf5")
        self.valid = [is_rotation(o) for o in self.orientations]

    def rows(self, adapter, a: int, write: bool) -> list[bytes]:
        def run():
            return list(
                adapter._anchor_pairs(
                    self.scene, self.cam, self.geom_dir, self.final_dir, self.depth_paths[a],
                    a, a + 1, self.orientations, self.positions, self.mpu,
                )
            )  # fmt: skip

        if write:
            pairs = run()
        else:
            with _Dry():
                pairs = run()
        return [(p.model_dump_json() + "\n").encode("utf-8") for p in pairs]


def cameras(root: Path, max_cams: int, scenes=LADDER_SCENES) -> list[_Cam]:
    """The cameras the warp and recomb adapters pick in `scenes`, by their own rule."""
    out = []
    for scene_dir in sorted(p for p in root.glob("ai_*_*") if p.is_dir() and p.name in scenes):
        try:
            mpu = _meters_per_asset_unit(scene_dir)
        except (OSError, ValueError):
            continue
        used = 0
        for geom_dir in sorted(scene_dir.glob("images/scene_cam_*_geometry_hdf5")):
            if used >= max_cams:
                break
            cam = geom_dir.name.replace("_geometry_hdf5", "").replace("scene_", "")
            detail = scene_dir / "_detail" / cam
            if not (
                (scene_dir / "images" / f"scene_{cam}_final_hdf5").is_dir()
                and (detail / "camera_keyframe_orientations.hdf5").is_file()
                and (detail / "camera_keyframe_positions.hdf5").is_file()
            ):
                continue
            used += 1
            out.append(_Cam(scene_dir, cam, mpu))
    return out


def reanchor(warp_lines, recomb_lines, write: bool) -> tuple[list[bytes], list[bytes], dict]:
    root = data_root() / "hypersim"
    adapter = hw.HypersimWarpAdapter(root, **WARP_OPTS)
    stride = WARP_OPTS["anchor_stride"]
    cams = {(c.scene, c.cam): c for c in cameras(root, WARP_OPTS["max_cams_per_scene"])}
    blocks = group_blocks(warp_lines)
    rep: dict = {"dropped_warp_blocks": [], "reanchored": [], "left_out": [], "dropped_recomb": []}
    seen = {json.loads(x)["provenance"]["scene"] for x in warp_lines + recomb_lines}
    foreign = sorted(seen - set(LADDER_SCENES))
    if foreign:
        raise SystemExit(f"input has scenes outside LADDER_SCENES: {foreign[:5]}")
    for k in list(blocks):  # any row on a failing keyframe goes
        c = cams[(k[0], k[1])]
        if not (c.valid[k[2]] and c.valid[k[2] + 1]):
            rep["dropped_warp_blocks"].append({"key": list(k), "rows": len(blocks.pop(k))})
    for (s, cam), c in cams.items():
        grid = list(range(0, len(c.depth_paths) - 1, stride))
        for a0 in grid:
            if c.valid[a0] and c.valid[a0 + 1]:
                continue
            if det_rejected(c.orientations[a0]) or det_rejected(c.orientations[a0 + 1]):
                rep["left_out"].append({"scene": s, "cam": cam, "anchor": a0})
                continue
            a = pick_anchor(c.valid, a0, set(grid))
            if a is None:
                continue
            assert a < a0 + stride, f"{s}/{cam}: re-anchor {a} passes the next stride anchor"
            dry = c.rows(adapter, a, write=False)
            want = {ref["path"]: ref["sha256"]
                    for x in dry for ref in (json.loads(x)["input"], json.loads(x)["output"])}  # fmt: skip
            have = {p: sha256_file(resolve_in_data(p)) for p in want if resolve_in_data(p).exists()}
            differ = sorted(p for p, h in have.items() if h != want[p])
            assert not differ, f"refusing to overwrite {differ[:3]} (differs from the dry pass)"
            if write and len(have) < len(want):
                assert c.rows(adapter, a, write=True) == dry, f"{s}/{cam}/{a}: real != dry"
            elif len(have) < len(want):
                raise SystemExit(f"{s}/{cam}/{a}: PNGs missing in a check that writes nothing")
            existing = blocks.get((s, cam, a))
            assert existing in (None, dry), f"{s}/{cam}/{a}: input block differs from the build"
            blocks[(s, cam, a)] = dry
            rep["reanchored"].append({"scene": s, "cam": cam, "from": a0, "to": a, "rows": len(dry),
                                      "already_in_input": existing is not None})  # fmt: skip
    kept, dropped = drop_recomb(recomb_lines, lambda s, cam: cams[(s, cam)].valid)
    rep["dropped_recomb"] = [list(d) for d in dropped]
    return assemble(blocks), kept, rep


def _lines(p: Path) -> list[bytes]:
    return Path(p).read_bytes().splitlines(keepends=True)


def build_ladder(write: bool) -> tuple[list[bytes], list[bytes]]:
    """What the two ingests produce on LADDER_SCENES, through the adapters' per-anchor and
    per-frame code with the documented options (their pairs() loops, minus the scene
    enumeration): an anchor or frame that raises is skipped, as there."""
    root = data_root() / "hypersim"
    wa = hw.HypersimWarpAdapter(root, **WARP_OPTS)
    rc = hr.HypersimRecombAdapter(root, **RECOMB_OPTS)
    warp: list = []
    recomb: list = []

    def run():
        for c in cameras(root, WARP_OPTS["max_cams_per_scene"]):
            n = len(c.depth_paths)
            for a_i in range(0, n - 1, WARP_OPTS["anchor_stride"]):
                try:
                    warp.extend(
                        wa._anchor_pairs(
                            c.scene, c.cam, c.geom_dir, c.final_dir, c.depth_paths[a_i],
                            a_i, a_i + 1, c.orientations, c.positions, c.mpu,
                        )
                    )  # fmt: skip
                except (ValueError, OSError):
                    continue
            for f_i in range(0, n, RECOMB_OPTS["frame_stride"]):
                if f_i >= len(c.orientations):
                    continue
                try:
                    recomb.extend(
                        rc._frame_pairs(
                            c.scene, c.cam, c.geom_dir, c.final_dir, c.depth_paths[f_i],
                            f_i, c.orientations[f_i], c.positions[f_i], c.mpu,
                        )
                    )  # fmt: skip
                except (ValueError, OSError):
                    continue

    if write:
        run()
    else:
        with _Dry():
            run()

    def enc(ps):
        return [(p.model_dump_json() + "\n").encode("utf-8") for p in ps]

    return enc(warp), enc(recomb)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input-dir", help="an ingest run dir holding warp.jsonl and recomb.jsonl")
    ap.add_argument("--staging", help="output dir for the post-processed ladder")
    ap.add_argument("--build", action="store_true", help="build from the data (writes PNGs)")
    ap.add_argument("--rebuild-check", action="store_true", help="build in memory and compare")
    ap.add_argument("--against", help="dir whose warp.jsonl / recomb.jsonl the rebuild must equal")
    a = ap.parse_args(argv)
    repo = Path(__file__).resolve().parents[1]
    probe_src = (repo / "scripts" / "geowarp_probe.py").read_text(encoding="utf-8")
    assert f"DEV_VOLUMES = {DEV_VOLUMES!r}".replace("'", '"') in probe_src, "DEV_VOLUMES drifted"

    if a.rebuild_check:
        target = Path(a.against)
        warp_in, recomb_in = build_ladder(write=False)
        print(
            f"in-memory build: {len(warp_in)} warp rows, {len(recomb_in)} recomb rows", flush=True
        )
        warp, recomb, rep = reanchor(warp_in, recomb_in, write=False)
        res = {
            "ingest_warp_rows": len(warp_in),
            "ingest_recomb_rows": len(recomb_in),
            "rebuilt_warp_rows": len(warp),
            "rebuilt_recomb_rows": len(recomb),
            "warp_equal": warp == _lines(target / "warp.jsonl"),
            "recomb_equal": recomb == _lines(target / "recomb.jsonl"),
            "rebuilt_warp_sha256": sha256_bytes(b"".join(warp)),
            "rebuilt_recomb_sha256": sha256_bytes(b"".join(recomb)),
            "report": rep,
        }
        print(json.dumps(res, indent=1), flush=True)
        ok = res["warp_equal"] and res["recomb_equal"]
        print("REBUILD REPRODUCES" if ok else "REBUILD DIFFERS", flush=True)
        return 0 if ok else 1

    stage = Path(a.staging)
    if a.build:
        src = None
        warp_in, recomb_in = build_ladder(write=True)
    else:
        src = Path(a.input_dir)
        warp_in, recomb_in = _lines(src / "warp.jsonl"), _lines(src / "recomb.jsonl")
    warp, recomb, rep = reanchor(warp_in, recomb_in, write=True)
    stage.mkdir(parents=True, exist_ok=True)
    man = b"".join(warp) + b"".join(recomb)
    for name, data in (("warp.jsonl", b"".join(warp)), ("recomb.jsonl", b"".join(recomb)),
                       ("manifest.jsonl", man)):  # fmt: skip
        tmp = stage / (name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, stage / name)

    def dev(lines):
        return [x for x in lines if is_dev(json.loads(x)["provenance"]["scene"])]

    in_man = warp_in + recomb_in
    out_man = man.splitlines(keepends=True)
    rep["checks"] = {
        "input_rows": [len(warp_in), len(recomb_in)],
        "staged_rows": [len(warp), len(recomb)],
        "dev_rows_identical_in_order": dev(in_man) == dev(out_man),
        "dev_rows": len(dev(out_man)),
        "input_sha256": None
        if src is None
        else {n: sha256_file(src / n) for n in ("warp.jsonl", "recomb.jsonl")},
        "staged_sha256": {n: sha256_file(stage / n) for n in ("warp.jsonl", "recomb.jsonl", "manifest.jsonl")},
    }  # fmt: skip
    (stage / "reanchor_report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=1), flush=True)
    return 0 if rep["checks"]["dev_rows_identical_in_order"] else 1


if __name__ == "__main__":
    sys.exit(main())
