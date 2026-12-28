"""The Hypersim joint ladder, a known displacement together with a content change.

For every row of the plain test ladder (runs/hypersim_final_warp/manifest.jsonl) this
builds two joint rows, content "albedo" and content "relight": the first image is the
plain twin's first image, the second image is the plain twin's forward warp applied to
the frame's intrinsic recombination instead of to the photo (HypersimWarpAdapter with
its ``content`` option). Displacement, empty pixels and camera fields are the plain
twin's; the content is that of the content-only twin in
runs/hypersim_final_recomb/manifest.jsonl.

The build is driven by the plain manifest, one adapter call per anchor of that manifest
and kind (the adapters enumerate all of data/hypersim and have no scene filter, see
scripts/hypersim_ladder_reanchor.py). It scores nothing and writes nothing into the
plain ladder's or the floor's run folders.

Checked on every joint row, a failure stops the build:
  * the anchor has the plain manifest's rows in the plain order (same steps);
  * every provenance field of the plain twin except ``recipe`` is string-equal, the
    first image, the geometry block, source and license are equal, ``plain_pair_id``
    is the twin's id;
  * pixels: an index image goes through the same warp call as the row. With ``index``
    the source pixel that landed on each pixel (none = empty), the plain twin's STORED
    second image (file hash checked against the plain manifest) must equal
    ``photo[index]``, and the joint second image must equal ``content[index]``; both
    are black where nothing landed. ``content`` is the content-only twin's stored
    second image (file hash checked against the floor manifest), or, for an anchor
    without a twin in the floor, the recombination recomputed from the layers.
A joint row whose content-only twin is not in the floor is kept; its
``content_pair_id`` is set to the empty string and it is listed in the report.

  python scripts/hypersim_joint_ladder.py --build
      writes the missing PNGs under data/hypersim/canonical (an existing file is never
      rewritten; one that differs from the build is refused) and the run folder
      runs/hypersim_ladder_joint: manifest.jsonl (albedo rows in the plain order, then
      relight rows), albedo.jsonl, relight.jsonl, floor_albedo.jsonl, floor_relight.jsonl
      (rows of the pinned floor per kind), identity.jsonl, identity_albedo.jsonl,
      identity_relight.jsonl (joint rows with flow target 0 that pass the low-hole
      filter, the negatives of reading R7), build_report.json.
  python scripts/hypersim_joint_ladder.py --check [--record]
      the same build in memory with every check, compared byte for byte with the run
      folder. Writes nothing; with --record it appends one line (commit, result) to
      check_log.jsonl in the run folder. A run folder that holds a build is never built
      again, so build_report.json stays the record of the build that wrote the PNGs.

Main venv, CPU (set CUDA_VISIBLE_DEVICES=-1). About 20 minutes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from collections import Counter, OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hypersim_ladder_reanchor as lr
from gconbench.data.adapters import hypersim_recomb as hr
from gconbench.data.adapters import hypersim_warp as hw
from gconbench.data.adapters._gt_io import tonemap_hdr
from gconbench.data.adapters.hypersim import _h5
from gconbench.data.renderers.gtwarp import forward_warp
from gconbench.schema import ImageRef
from gconbench.utils.paths import data_root, resolve_in_data

REPO = Path(__file__).resolve().parents[1]
KINDS = ("albedo", "relight")
PLAIN = "runs/hypersim_final_warp/manifest.jsonl"
FLOOR = "runs/hypersim_final_recomb/manifest.jsonl"
OUT = "runs/hypersim_ladder_joint"
# The two populations the joint ladder is built against.
PINS = {
    PLAIN: "d3d401b29f25a09c60119ba68e0e698acb2a65be11b37e100fb88d93ab82c776",
    FLOOR: "060e70bd452ebf08fd161d6855d07b33c91b652ec81964318f1cb2a188ddf80b",
}
PROTECTED = ("hypersim_ladder_v2", "hypersim_final_warp", "hypersim_final_recomb")
HOLE_MAX = 0.05  # the low-hole filter of the readers (failure_analysis MAX_BASE_HOLE)
NEW_KEYS = ("content", "plain_pair_id", "content_pair_id")
README = """Hypersim joint ladder: a known displacement together with a content change.
Built by scripts/hypersim_joint_ladder.py --build; numbers and checks in build_report.json.

manifest.jsonl   1 joint row per row of runs/hypersim_final_warp/manifest.jsonl and content kind
                 (albedo rows in the plain order, then relight rows). The only file that is scored.
albedo.jsonl, relight.jsonl          the two halves of manifest.jsonl.
floor_albedo.jsonl, floor_relight.jsonl   rows of runs/hypersim_final_recomb/manifest.jsonl per recipe
                 (the content-only floor; byte-identical lines, scored with the floor, not here).
identity*.jsonl  joint rows with flow_target 0 that pass hole_frac_base <= 0.05 (lines of manifest.jsonl).

WARNING: a joint row looks like a plain ladder row. source_id (hypersim_warp), source_version, role,
family and every ground-truth field are those of its plain twin. Only provenance.content ("albedo" or
"relight"), plain_pair_id, content_pair_id, recipe, pair_id and the second image differ. Never
concatenate this manifest with a plain ladder manifest: readers that do not look at provenance.content
(gconbench-calibrate, failure_analysis.panel) would pool the two. content_pair_id is the empty string
on rows whose frame has no content-only pair in the floor (listed in build_report.json).
Keep test scene scores separate from development.
"""


class BuildError(Exception):
    """A check of the build failed; nothing after it is trusted."""


def _need(cond: bool, msg: str) -> None:
    if not cond:
        raise BuildError(msg)


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _decode(rel_path: str, want_sha: str) -> np.ndarray:
    """Pixels of a stored PNG whose file hash must be the manifest's."""
    p = resolve_in_data(rel_path)
    data = p.read_bytes()
    _need(_sha(data) == want_sha, f"{rel_path}: file hash differs from the manifest")
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def index_image(h: int, w: int) -> np.ndarray:
    """(h, w, 3) uint8: pixel i (row-major) carries i + 1 in its three bytes, 0 is free
    for the warp's fill value."""
    _need(h * w < (1 << 24) - 1, "image too large for a 24-bit index")
    i = np.arange(1, h * w + 1, dtype=np.int64).reshape(h, w)
    return np.stack([(i >> 16) & 255, (i >> 8) & 255, i & 255], axis=-1).astype(np.uint8)


def _index_of(code: np.ndarray) -> np.ndarray:
    c = code.astype(np.int64)
    return ((c[..., 0] << 16) | (c[..., 1] << 8) | c[..., 2]) - 1  # -1 = nothing landed


class _Capture:
    """The adapter's warp and PNG writer, wrapped for one anchor.

    The warp wrapper pushes an index image through the same call (same depth, camera and
    poses) and keeps the resulting pixel map. The writer hashes the PNG in memory, never
    rewrites an existing file (a differing one is an error), writes a missing one only in
    write mode, and ties each second image to the pixel map of the warp that made it.
    """

    def __init__(self, write: bool) -> None:
        self.write = write
        self.maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}  # path -> (pixels, index)
        self.last: tuple[np.ndarray, np.ndarray] | None = None
        self.pending: list[tuple[str, bytes]] = []
        self.written: list[str] = []
        self.missing: list[str] = []

    def __enter__(self):
        self.saved = (hw.warp_severity, hw.write_png_imageref)
        hw.warp_severity = self._warp
        hw.write_png_imageref = self._png
        return self

    def __exit__(self, *exc):
        hw.warp_severity, hw.write_png_imageref = self.saved

    def flush(self) -> None:
        """Write the PNGs this anchor still lacks. Called only after the anchor passed
        every check, so a failing build leaves no image behind."""
        for rel_path, data in self.pending:
            dst = resolve_in_data(rel_path)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
            self.written.append(rel_path)
        self.pending = []

    def _warp(self, rgb, depth_z, k, rt_src, rt_dst, **kw):
        warped, stats = self.saved[0](rgb, depth_z, k, rt_src, rt_dst, **kw)
        h, w = warped.shape[:2]
        code, filled, _ = forward_warp(index_image(h, w), depth_z, k, rt_src, rt_dst)
        idx = _index_of(code)
        _need(bool(((idx >= 0) == filled).all()), "index warp: fill mask and index disagree")
        self.last = (warped, idx)
        return warped, stats

    def _png(self, arr, rel_path, colorspace="sRGB"):
        a = np.asarray(arr, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, "PNG")
        data = buf.getvalue()
        sha = _sha(data)
        dst = resolve_in_data(rel_path)
        if dst.exists():
            _need(
                lr.sha256_file(dst) == sha,
                f"refusing to overwrite {rel_path}: the stored file differs from the build",
            )
        elif self.write:
            self.pending.append((rel_path, data))  # written by flush(), after the checks
        else:
            self.missing.append(rel_path)
        if self.last is not None and self.last[0] is arr:
            self.maps[rel_path] = (a, self.last[1])
        return ImageRef(
            path=rel_path,
            sha256=sha,
            height=int(a.shape[0]),
            width=int(a.shape[1]),
            channels=int(a.shape[2]) if a.ndim == 3 else 1,
            colorspace=colorspace,
        )


def _stored_images(rows: list[dict]) -> dict[str, str]:
    """path -> sha256 the manifests state, for every image the rows reference."""
    out: dict[str, str] = {}
    for r in rows:
        for side in ("input", "output"):
            ref = r[side]
            _need(
                out.setdefault(ref["path"], ref["sha256"]) == ref["sha256"],
                f"{ref['path']}: two hashes",
            )
    return out


def _stored_differing(want: dict[str, str]) -> list[str]:
    """Referenced images whose file is absent or does not have the stated hash."""
    return sorted(
        path
        for path, sha in want.items()
        if not resolve_in_data(path).is_file() or lr.sha256_file(resolve_in_data(path)) != sha
    )


def _frame_of(row: dict) -> str:
    """Frame id (the file name's number) of a row, from its first image's path."""
    return row["input"]["path"].split("/")[-2].split(".")[1]


def _anchor_key(row: dict) -> tuple[str, str, int]:
    pv = row["provenance"]
    return pv["scene"], pv["cam"], int(pv["src_frame"])


def _content_from_layers(final_dir: Path, frame: str, kind: str) -> np.ndarray:
    """The tonemapped recombination of a frame, for an anchor without a floor twin."""
    refl, illum, resid = (
        _h5(final_dir / f"frame.{frame}.{name}.hdf5").astype(np.float32)
        for name in ("diffuse_reflectance", "diffuse_illumination", "residual")
    )
    return tonemap_hdr(hr.recombined(kind, refl, illum, resid))


def _check_anchor(plain_rows, joint, cap, kind, floor, cam, tally, missing) -> None:
    """Every check of the module docstring for one anchor and kind; fills the tallies."""
    key = _anchor_key(plain_rows[0])
    _need(
        [j.provenance["flow_target"] for j in joint]
        == [r["provenance"]["flow_target"] for r in plain_rows],
        f"{key} {kind}: steps differ from the plain manifest",
    )
    frame = _frame_of(plain_rows[0])
    photo = _decode(plain_rows[0]["input"]["path"], plain_rows[0]["input"]["sha256"])
    h, w = photo.shape[:2]
    photo = photo.reshape(-1, 3)

    twin_id = joint[0].provenance["content_pair_id"]
    # The twin is looked up by what it is (scene, camera, frame id, recipe), not by the
    # id the adapter wrote, so a wrong id formula cannot pass as "no twin in the floor".
    twin = floor["by_frame"].get((key[0], key[1], frame, f"intrinsic_{kind}"))
    _need(
        (twin is None and twin_id not in floor["by_id"])
        or (twin is not None and twin["pair_id"] == twin_id),
        f"{key} {kind}: content_pair_id {twin_id} is not the id of this frame's floor row",
    )
    if twin is not None:
        _need(
            twin["input"] == plain_rows[0]["input"],
            f"{key} {kind}: the floor row {twin_id} has another first image",
        )
        content = _decode(twin["output"]["path"], twin["output"]["sha256"])
        source = "floor"
    else:
        content = _content_from_layers(cam.final_dir, frame, kind)
        source = "layers"
    _need(content.shape[:2] == (h, w), f"{key} {kind}: content image has another size")
    content = content.reshape(-1, 3)

    for r, j in zip(plain_rows, joint, strict=True):
        d = j.model_dump(mode="json")
        pv, jv = r["provenance"], d["provenance"]
        same = [k for k in pv if k != "recipe"]
        diff = [k for k in same if jv.get(k) != pv[k]]
        _need(not diff, f"{r['pair_id']} {kind}: provenance differs from the plain twin: {diff}")
        _need(
            set(jv) == set(pv) | set(NEW_KEYS), f"{r['pair_id']} {kind}: unexpected provenance keys"
        )
        _need(
            jv["content"] == kind
            and jv["plain_pair_id"] == r["pair_id"]
            and jv["content_pair_id"] == twin_id
            and jv["recipe"] == f"{pv['recipe']}+intrinsic_{kind}",
            f"{r['pair_id']} {kind}: content labels or twin ids wrong",
        )
        for f in ("input", "geometry", "source_id", "source_version", "pair_kind", "license"):
            _need(d[f] == r[f], f"{r['pair_id']} {kind}: {f} differs from the plain twin")
        _need(
            d["pair_id"] != r["pair_id"] and d["output"]["path"] != r["output"]["path"],
            f"{r['pair_id']} {kind}: joint row reuses the plain id or file",
        )

        pixels, idx = cap.maps[j.output.path]
        idx = idx.reshape(-1)
        landed = idx >= 0
        plain_out = _decode(r["output"]["path"], r["output"]["sha256"]).reshape(-1, 3)
        bad_plain = int((plain_out[landed] != photo[idx[landed]]).any(axis=1).sum()) + int(
            plain_out[~landed].any(axis=1).sum()
        )
        _need(
            bad_plain == 0,
            f"{r['pair_id']}: the pixel map does not reproduce the plain twin's stored image "
            f"({bad_plain} pixels)",
        )
        out = pixels.reshape(-1, 3)
        bad_joint = int((out[landed] != content[idx[landed]]).any(axis=1).sum()) + int(
            out[~landed].any(axis=1).sum()
        )
        _need(
            bad_joint == 0,
            f"{d['pair_id']} {kind}: second image is not the content moved through the plain "
            f"twin's pixel map ({bad_joint} pixels)",
        )
        n_empty = int((~landed).sum())
        _need(
            f"{float(1.0 - landed.mean()):.4f}" == pv["hole_frac"],
            f"{r['pair_id']}: empty pixels {n_empty} do not match hole_frac {pv['hole_frac']}",
        )
        tally["rows"] += 1
        tally["pixels_compared_per_image"] += h * w
        tally["empty_pixels"] += n_empty
        tally[f"content_from_{source}"] += 1
        tally["pixels_differing_from_plain_twin"] += int((out != plain_out).any(axis=1).sum())
        if twin is None:
            missing.append(
                {
                    "pair_id": d["pair_id"],
                    "plain_pair_id": r["pair_id"],
                    "scene": key[0],
                    "cam": key[1],
                    "frame": frame,
                    "content": kind,
                    "flow_target": pv["flow_target"],
                    "passes_low_hole_filter": float(pv["hole_frac_base"]) <= HOLE_MAX,
                }
            )


def build(plain_lines: list[bytes], floor_lines: list[bytes], write: bool, opts=None):
    """(files, report): the run folder's jsonl files as bytes and the build report."""
    opts = dict(lr.WARP_OPTS if opts is None else opts)
    root = data_root() / "hypersim"
    plain = [json.loads(x) for x in plain_lines]
    floor_rows = [json.loads(x) for x in floor_lines]
    floor = {
        "by_id": {r["pair_id"]: r for r in floor_rows},
        "by_frame": {
            (
                r["provenance"]["scene"],
                r["provenance"]["cam"],
                _frame_of(r),
                r["provenance"]["recipe"],
            ): r
            for r in floor_rows
        },
    }
    _need(
        len(floor["by_id"]) == len(floor_rows) == len(floor["by_frame"]),
        "floor manifest repeats a pair id or a frame and recipe",
    )
    _need(
        all(r["source_id"] == hw.SOURCE_ID and "content" not in r["provenance"] for r in plain),
        "the plain manifest must hold plain hypersim_warp rows only",
    )
    _need(
        all(r["source_id"] == hr.SOURCE_ID for r in floor_rows),
        "the floor manifest must hold hypersim_recomb rows only",
    )
    # The plain ladder's and the floor's images are other populations' files. They must
    # be the manifests' files before the build and untouched after it (the adapter's own
    # writer would rewrite input.png; _Capture never writes an existing file).
    stored = _stored_images(plain + floor_rows)
    differing = _stored_differing(stored)
    _need(
        not differing,
        f"stored images differ from their manifests before the build: {differing[:3]}",
    )
    anchors: OrderedDict = OrderedDict()
    for r in plain:
        anchors.setdefault(_anchor_key(r), []).append(r)
    scenes = {k[0] for k in anchors}
    cams = {(c.scene, c.cam): c for c in lr.cameras(root, opts["max_cams_per_scene"], scenes)}

    files: dict[str, list[bytes]] = {f"{k}.jsonl": [] for k in KINDS}
    tally: Counter = Counter()
    missing: list[dict] = []
    written: list[str] = []
    absent: list[str] = []
    for kind in KINDS:
        adapter = hw.HypersimWarpAdapter(root, content=kind, **opts)
        for (scene, cam_name, a), rows in anchors.items():
            c = cams[(scene, cam_name)]
            with _Capture(write) as cap:
                joint = list(
                    adapter._anchor_pairs(
                        scene, cam_name, c.geom_dir, c.final_dir, c.depth_paths[a],
                        a, a + 1, c.orientations, c.positions, c.mpu,
                    )
                )  # fmt: skip
            _check_anchor(rows, joint, cap, kind, floor, c, tally, missing)
            cap.flush()
            written += cap.written
            absent += cap.missing
            for j in joint:
                if j.provenance["content_pair_id"] not in floor["by_id"]:
                    j.provenance["content_pair_id"] = ""
                files[f"{kind}.jsonl"].append((j.model_dump_json() + "\n").encode("utf-8"))
            print(f"[{kind}] {scene}/{cam_name}/{a}: {len(joint)} rows", flush=True)

    files["manifest.jsonl"] = [x for k in KINDS for x in files[f"{k}.jsonl"]]
    ids = [json.loads(x)["pair_id"] for x in files["manifest.jsonl"]]
    taken = {r["pair_id"] for r in plain} | set(floor["by_id"])
    _need(len(set(ids)) == len(ids) and not set(ids) & taken, "joint pair ids are not unique")
    _need(len(ids) == len(KINDS) * len(plain), "joint rows are not two per plain row")
    blank = set()
    for line in files["manifest.jsonl"]:
        row = json.loads(line)
        pv = row["provenance"]
        twin = floor["by_frame"].get(
            (pv["scene"], pv["cam"], _frame_of(row), f"intrinsic_{pv['content']}")
        )
        _need(
            pv["content_pair_id"] == ("" if twin is None else twin["pair_id"]),
            f"{row['pair_id']}: content_pair_id is not the floor twin's id (empty when there is none)",
        )
        if twin is None:
            blank.add(row["pair_id"])
    _need(
        blank == {m["pair_id"] for m in missing} and len(blank) == len(missing),
        "rows with an empty content_pair_id and the list content_twin_missing disagree",
    )
    differing = _stored_differing(stored)
    _need(
        not differing, f"the build changed images of the plain ladder or the floor: {differing[:3]}"
    )
    for kind in KINDS:
        files[f"floor_{kind}.jsonl"] = [
            x
            for x, r in zip(floor_lines, floor_rows, strict=True)
            if r["provenance"]["recipe"] == f"intrinsic_{kind}"
        ]

        def is_identity(line: bytes) -> bool:
            pv = json.loads(line)["provenance"]
            return float(pv["flow_target"]) == 0.0 and float(pv["hole_frac_base"]) <= HOLE_MAX

        files[f"identity_{kind}.jsonl"] = [x for x in files[f"{kind}.jsonl"] if is_identity(x)]
    files["identity.jsonl"] = [x for k in KINDS for x in files[f"identity_{k}.jsonl"]]

    def counts(lines):
        rows = [json.loads(x)["provenance"] for x in lines]
        low = [p for p in rows if float(p["hole_frac_base"]) <= HOLE_MAX]
        moved = [p for p in low if float(p["flow_target"]) > 0]
        return {
            "rows": len(rows),
            "identity_anchors": sum(float(p["flow_target"]) == 0 for p in rows),
            "moved": sum(float(p["flow_target"]) > 0 for p in rows),
            "moved_after_low_hole_filter": len(moved),
            "scenes": len({p["scene"] for p in rows}),
            "scenes_with_a_moved_row_after_the_filter": len({p["scene"] for p in moved}),
            "rows_per_step": dict(
                sorted(Counter(p["flow_target"] for p in rows).items(), key=lambda kv: float(kv[0]))
            ),
            "rows_per_step_after_the_filter": dict(
                sorted(
                    Counter(p["flow_target"] for p in moved).items(), key=lambda kv: float(kv[0])
                )
            ),
            "scenes_per_step_after_the_filter": {
                t: len({p["scene"] for p in moved if p["flow_target"] == t})
                for t in sorted({p["flow_target"] for p in moved}, key=float)
            },
        }

    report = {
        "issue": "hypersim-joint-ladder",
        "adapter_options": opts,
        "kinds": list(KINDS),
        "plain_rows": len(plain),
        "floor_rows": len(floor_rows),
        "anchors": len(anchors),
        "populations": {
            name: counts(lines)
            if not name.startswith("floor_")
            else {
                "rows": len(lines),
                "scenes": len({json.loads(x)["provenance"]["scene"] for x in lines}),
            }
            for name, lines in files.items()
        },
        "checks": {
            **dict(tally),
            "rows_failing_a_check": 0,
            "note": "every row passed the provenance, twin and pixel checks of the module "
            "docstring; a failing row stops the build before this report is written",
        },
        "content_twin_missing": missing,
        "content_twin_missing_rows": len(missing),
        "content_twin_missing_moved_rows_after_the_filter": sum(
            m["passes_low_hole_filter"] and float(m["flow_target"]) > 0 for m in missing
        ),
        "stored_images_of_plain_ladder_and_floor_unchanged": len(stored),
        "png_written": len(written),
        "png_missing_in_a_run_that_writes_nothing": absent,
        "sha256": {name: _sha(b"".join(lines)) for name, lines in files.items()},
    }
    return files, report


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


CODE = (
    "src/gconbench/data/adapters/hypersim_warp.py",
    "src/gconbench/data/adapters/hypersim_recomb.py",
    "src/gconbench/data/adapters/_gt_io.py",
    "src/gconbench/data/renderers/gtwarp.py",
    "scripts/hypersim_joint_ladder.py",
    "scripts/hypersim_ladder_reanchor.py",
)


def _code_sha256() -> dict[str, str]:
    """sha256 of the code files a build or check ran (LF-normalised, as git stores them)."""
    return {c: _sha((REPO / c).read_bytes().replace(b"\r\n", b"\n")) for c in CODE}


def _git_dirty() -> list[str]:
    """Uncommitted changes to the code the build runs (empty = built from the commit)."""
    paths = [
        "src/gconbench/data/adapters",
        "src/gconbench/data/renderers",
        "scripts/hypersim_joint_ladder.py",
        "scripts/hypersim_ladder_reanchor.py",
    ]
    try:
        out = subprocess.run(
            ["git", "status", "--porcelain", "--", *paths],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
    except (OSError, subprocess.CalledProcessError):
        return ["unknown"]
    return [line.strip() for line in out.splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", action="store_true", help="write the PNGs and the run folder")
    ap.add_argument("--check", action="store_true", help="rebuild in memory and compare")
    ap.add_argument("--plain", default=PLAIN, help="the plain ladder's manifest")
    ap.add_argument("--floor", default=FLOOR, help="the content-only floor's manifest")
    ap.add_argument("--out", default=OUT, help="the joint ladder's run folder")
    ap.add_argument(
        "--record",
        action="store_true",
        help="with --check: append the result and the commit to <out>/check_log.jsonl",
    )
    ap.add_argument(
        "--no-pin",
        action="store_true",
        help="skip the sha256 pins (other inputs than the test ladder)",
    )
    a = ap.parse_args(argv)
    if a.build == a.check:
        ap.error("pass exactly one of --build and --check")
    out = (REPO / a.out).resolve()
    if any(part in PROTECTED for part in out.parts):
        ap.error(f"{out} lies in a pinned run folder, the joint ladder never writes into one")
    if a.build and (out / "build_report.json").exists():
        ap.error(f"{out} already holds a build (build_report.json); verify it with --check")
    inputs = {}
    for rel in (a.plain, a.floor):
        data = (REPO / rel).read_bytes()
        inputs[rel] = _sha(data)
        if not a.no_pin and PINS.get(rel) != inputs[rel]:
            raise SystemExit(f"{rel}: sha256 {inputs[rel]} is not the pinned population")
    plain_lines = (REPO / a.plain).read_bytes().splitlines(keepends=True)
    floor_lines = (REPO / a.floor).read_bytes().splitlines(keepends=True)
    try:
        files, report = build(plain_lines, floor_lines, write=a.build)
    except BuildError as exc:
        print(f"BUILD FAILED: {exc}", flush=True)
        return 1
    report["inputs_sha256"] = inputs

    if a.check:
        differ = [
            n for n, lines in files.items()
            if not (out / n).is_file() or (out / n).read_bytes() != b"".join(lines)
        ]  # fmt: skip
        absent = report["png_missing_in_a_run_that_writes_nothing"]
        print(json.dumps({"files_differing": differ, "png_missing": len(absent)}, indent=1))
        ok = not differ and not absent
        print("CHECK REPRODUCES" if ok else "CHECK DIFFERS", flush=True)
        if a.record:
            entry = {
                "checked": datetime.now().isoformat(timespec="seconds"),
                "git_commit": _git_head(),
                "working_tree_changes": _git_dirty(),
                "code_sha256": _code_sha256(),
                "reproduces": ok,
                "files_differing": differ,
                "png_missing": len(absent),
                "rows_checked": report["checks"]["rows"],
                "manifest_sha256": report["sha256"]["manifest.jsonl"],
            }
            with open(out / "check_log.jsonl", "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(entry) + "\n")
        return 0 if ok else 1

    out.mkdir(parents=True, exist_ok=True)
    blobs = {name: b"".join(lines) for name, lines in files.items()}
    differ = [
        n for n, data in blobs.items() if (out / n).exists() and (out / n).read_bytes() != data
    ]
    if differ:
        raise SystemExit(f"refusing to overwrite {differ} in {out}: they differ from this build")
    for name, data in blobs.items():
        tmp = (out / name).with_name(name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, out / name)
    (out / "README.txt").write_text(README, encoding="utf-8", newline="\n")
    report["git_commit_of_the_build"] = _git_head()
    report["working_tree_changes_at_the_build"] = _git_dirty()
    report["code_sha256"] = _code_sha256()
    (out / "build_report.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "content_twin_missing"}, indent=1))
    print("BUILD DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
