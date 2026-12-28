"""Measure the two ScanNet++ half-pixel conventions. CPU only; changes nothing.

Both were confirmed and fixed on 2026-11-15 (gconbench.data.scannetpp.load_scene returns
K + 0.5; the adapter's _label uses the exact convention). The tool measures relative to the corrected code: the sweep's shift 0
is load_scene's K (expected optimum near 0 now), ladder-offset reports the old manifest label
next to the current one, and repick diffs an old manifest against the current adapter.

1. ``sweep``: the principal point. The adapter, the SIFT screen and the EPE readout
   read K through load_scene (pixel i spans [i, i + 1), so cx = W/2 is the image centre).
   ScanNet++'s own undistortion (toolkit dslr/undistort.py, cv2 remap) puts pixel centres at
   integers, which made the true K equal the file's K + 0.5 (now applied in load_scene). Per
   non-identity ladder pair: SIFT inliers as the pose screen finds them
   (scannetpp_sift_epe.sift_inliers), the screen's exact per-keypoint label
   (label_landing: a ray per keypoint, mesh depth, projection, B's occlusion test) under K
   with (cx, cy) shifted by each --shifts value, and the end-point median on the keypoints
   that are usable under EVERY shift (one common set, so the shifts are paired). The pair is
   well matched with at least MIN_USED common keypoints (the screen's rule).
   ``summarize`` reads the per-pair CSVs: per tier and rung (and "all"), for each shift the
   median over well-matched pairs of (median under the shift - median under K), with a
   bootstrap CI (B = 3000, default_rng(0) fresh per cell) and the share of pairs it improves.

2. ``ladder-offset``: the adapter's ladder label. Before the fix, scannetpp_pairs._label
   reprojected a 1/4-res render with gtwarp.reproject on integer pixel coordinates, while
   render_depth cast each ray through i + 0.5. Per non-identity row: the OLD label
   (LegacyLabelAdapter on a render with the file's K: must equal an old manifest's
   warp_magnitude string; ``legacy_matches_manifest``), the CURRENT label (the fixed adapter
   with load_scene's K), and the EPE readout's GT (median |true flow| over covisible
   centres of the 640 grid, geowarp_epe.scannetpp_truth at native depth).

3. ``repick``: the current adapter's own flow-targeted selection rerun on a ladder's scenes,
   diffed against the manifest's (scene, frame_a, frame_b, flow_target).

  python scripts/scannetpp_convention_check.py sweep --manifest runs/scannetpp_exam/manifest.jsonl \\
      --out runs/scannetpp_qc/issue34/sweep_exam.csv [--shard 0/6]
  python scripts/scannetpp_convention_check.py summarize --pairs runs/scannetpp_qc/issue34/sweep_*.csv
  python scripts/scannetpp_convention_check.py ladder-offset --manifest <m> --out <csv> [--shard i/n]
  python scripts/scannetpp_convention_check.py repick --manifest runs/scannetpp_exam/manifest.jsonl \\
      --scene-config runs/scannetpp_exam/exam_scene_config.json --slice exam --out <json>
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")  # CPU only ("-1": "" would be dropped)

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "training"))

import scannetpp_sift_epe as S  # noqa: E402, N812
from gconbench.data.adapters.scannetpp_pairs import (  # noqa: E402
    _DOWNSCALE,
    ScanNetPPPairsAdapter,
)

SHIFTS = (0.0, 0.25, 0.5, 0.75)
B_BOOT = 3000


# ----------------------------------------------------------------------------- 1. sweep
def shifted_k(k: np.ndarray, shift: float) -> np.ndarray:
    k2 = np.asarray(k, dtype=np.float64).copy()
    k2[0, 2] += shift
    k2[1, 2] += shift
    return k2


def sweep_pair(mesh, k, t_a, t_b, pa, pb, mask_a, mask_b, w, h, shifts=SHIFTS) -> dict:
    """End-point median of the matches (pa -> pb, OpenCV pixel coordinates) against the label
    under each principal-point shift, on the keypoints usable under every shift."""
    pa, pb = np.asarray(pa, np.float64), np.asarray(pb, np.float64)
    ok = S._valid_at(mask_a, pa) & S._valid_at(mask_b, pb)
    labs = {}
    for s in shifts:
        lab = S.label_landing(mesh, shifted_k(k, s), t_a, t_b, pa, w, h)
        labs[s] = lab
        ok &= np.isfinite(lab).all(1)
    out = {"n_inliers": len(pa), "n_common": int(ok.sum())}
    for s in shifts:
        e = np.linalg.norm(labs[s][ok] - pb[ok], axis=1)
        out[f"med_{s:g}"] = float(np.median(e)) if len(e) else float("nan")
    return out


def summarize(df: pd.DataFrame, shifts=SHIFTS[1:], min_used: int = S.MIN_USED) -> pd.DataFrame:
    """Per tier and rung (and "all"), per shift: median over well-matched pairs of
    (median under the shift - median under K), bootstrap 95 % CI, share of pairs improved."""
    d = df[df["n_common"] >= min_used].copy()
    d["flow_target"] = d["flow_target"].astype(float)
    rows = []
    tiers = [*sorted(d["tier"].unique()), "all"] if "tier" in d else ["all"]
    for tier in tiers:
        dt = d if tier == "all" else d[d["tier"] == tier]
        for rung in [*sorted(dt["flow_target"].unique()), "all"]:
            g = dt if rung == "all" else dt[dt["flow_target"] == rung]
            for s in shifts:
                x = (g[f"med_{s:g}"] - g["med_0"]).dropna().to_numpy()
                if not len(x):
                    continue
                rng = np.random.default_rng(0)
                boot = [np.median(x[rng.integers(0, len(x), len(x))]) for _ in range(B_BOOT)]
                lo, hi = np.percentile(boot, [2.5, 97.5])
                rows.append({
                    "tier": tier,
                    "flow_target": rung if rung == "all" else f"{rung:g}",
                    "shift": s,
                    "n": len(x),
                    "median_delta": float(np.median(x)),
                    "lo": float(lo),
                    "hi": float(hi),
                    "share_better": float((x < 0).mean()),
                })  # fmt: skip
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- 2./3. ladder label
class LegacyLabelAdapter(ScanNetPPPairsAdapter):
    """The label as the adapter computed it before the pixel convention fix: gtwarp.reproject got K
    unchanged (the fixed _label subtracts 0.5, this adds it back). Used with a render made
    from the file's K (load_scene's K - 0.5), it reproduces an old manifest's labels."""

    def _label(self, scene, depth, k, a, b) -> dict:
        return super()._label(scene, depth, shifted_k(k, +0.5), a, b)


def repick_diff(old: list[tuple], new: list[tuple]) -> dict:
    """Rows are (scene, frame_a, frame_b, flow_target)."""
    o, n = set(old), set(new)
    pair_n = {(s, a, b): t for s, a, b, t in n}
    at_o = {(s, a, t) for s, a, _, t in o}
    at_n = {(s, a, t): b for s, a, b, t in n}
    moved = other = 0
    for s, a, b, t in o - n:
        if (s, a, b) in pair_n:
            moved += 1
        elif (s, a, t) in at_n:
            other += 1
    return {
        "old_rows": len(o),
        "new_rows": len(n),
        "unchanged": len(o & n),
        "old_rows_changed": len(o - n),
        "pair_moved_rung": moved,
        "same_anchor_target_other_partner": other,
        "target_dropped": len(at_o - set(at_n)),
        "target_added": len(set(at_n) - at_o),
    }


# ----------------------------------------------------------------------------- data plumbing
def _rows(manifest: Path) -> list[dict]:
    rows = [json.loads(x) for x in Path(manifest).read_text(encoding="utf-8").splitlines() if x]
    return [r for r in rows if r["source_id"] == "scannetpp_pairs"]


def _shard(items: list, spec: str | None, key) -> list:
    """Shard by scene (round robin over the sorted scenes), so a mesh loads in one shard."""
    if not spec:
        return items
    i, n = (int(x) for x in spec.split("/"))
    scenes = sorted({key(x) for x in items})
    mine = {s for j, s in enumerate(scenes) if j % n == i}
    return [x for x in items if key(x) in mine]


class _Scenes:
    """One loaded scene at a time (rows are processed scene by scene)."""

    def __init__(self) -> None:
        self.cur: dict = {}

    def get(self, scene_id: str) -> dict:
        from gconbench.data.scannetpp import MESH_REL, load_scene
        from gconbench.utils.paths import data_root

        if self.cur.get("id") != scene_id:
            sd = data_root() / "scannetpp" / "data" / scene_id
            sc = load_scene(sd)
            self.cur = {"id": scene_id, "scene": sc, "frames": {f.name: f for f in sc.frames},
                        "mesh": sd / MESH_REL}  # fmt: skip
        return self.cur


def run_sweep(manifests: list[Path], out: Path, shard: str | None, shifts=SHIFTS) -> None:
    from gconbench.data.scannetpp import anon_valid_mask

    todo = []
    for m in manifests:
        tier = Path(m).parent.name
        todo += [
            (tier, r) for r in _rows(m) if r["provenance"]["frame_a"] != r["provenance"]["frame_b"]
        ]
    todo = _shard(todo, shard, lambda x: x[1]["provenance"]["scene"])
    todo.sort(key=lambda x: (x[1]["provenance"]["scene"], x[1]["pair_id"]))
    scenes, recs, t0 = _Scenes(), [], time.time()
    for i, (tier, r) in enumerate(todo):
        pv = r["provenance"]
        s = scenes.get(pv["scene"])
        fa, fb = s["frames"][pv["frame_a"]], s["frames"][pv["frame_b"]]
        ia, ib = S._load_rgb(fa.image), S._load_rgb(fb.image)
        h, w = ia.shape[:2]
        pa, pb = S.sift_inliers(ia, ib)
        res = sweep_pair(s["mesh"], s["scene"].k, fa.t_wc, fb.t_wc, pa, pb,
                         anon_valid_mask(fa.mask, h, w), anon_valid_mask(fb.mask, h, w), w, h, shifts)  # fmt: skip
        recs.append({"pair_id": r["pair_id"], "tier": tier, "scene": pv["scene"],
                     "flow_target": float(pv["flow_target"]), **res})  # fmt: skip
        if (i + 1) % 20 == 0:
            print(f"{i + 1}/{len(todo)} ({time.time() - t0:.0f} s)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_csv(out, index=False)
    print(f"wrote {out}: {len(recs)} pairs in {time.time() - t0:.0f} s", flush=True)


def run_ladder_offset(manifest: Path, out: Path, shard: str | None) -> None:
    import geowarp_epe as E  # noqa: N812
    from gconbench.data.scannetpp import anon_valid_mask, render_depth

    rows = [r for r in _rows(manifest) if r["provenance"]["frame_a"] != r["provenance"]["frame_b"]]
    rows = _shard(rows, shard, lambda r: r["provenance"]["scene"])
    rows.sort(key=lambda r: (r["provenance"]["scene"], r["pair_id"]))
    current = ScanNetPPPairsAdapter.__new__(ScanNetPPPairsAdapter)
    legacy = LegacyLabelAdapter.__new__(LegacyLabelAdapter)
    scenes, recs, t0 = _Scenes(), [], time.time()
    for i, r in enumerate(rows):
        pv = r["provenance"]
        s = scenes.get(pv["scene"])
        sc, mesh = s["scene"], s["mesh"]
        fa, fb = s["frames"][pv["frame_a"]], s["frames"][pv["frame_b"]]
        w4, h4 = sc.width // _DOWNSCALE, sc.height // _DOWNSCALE
        k4 = sc.k.copy()
        k4[:2] /= _DOWNSCALE
        lc = current._label(sc, render_depth(mesh, k4, fa.t_wc, w4, h4), k4, fa, fb)
        k4_old = shifted_k(sc.k, -0.5)  # the file's K, as read before the fix
        k4_old[:2] /= _DOWNSCALE
        lo = legacy._label(sc, render_depth(mesh, k4_old, fa.t_wc, w4, h4), k4_old, fa, fb)
        w, h = sc.width, sc.height
        da = render_depth(mesh, sc.k, fa.t_wc, w, h)
        db = render_depth(mesh, sc.k, fb.t_wc, w, h)
        tr = E.scannetpp_truth(da, db, fb.t_wc @ np.linalg.inv(fa.t_wc), sc.k, E.REF_GRID,
                               anon_valid_mask(fa.mask, h, w), anon_valid_mask(fb.mask, h, w))  # fmt: skip
        mag = np.linalg.norm(tr["d_true_px"], axis=-1)[tr["covis"]]
        recs.append({
            "pair_id": r["pair_id"],
            "tier": Path(manifest).parent.name,
            "scene": pv["scene"],
            "flow_target": float(pv["flow_target"]),
            "warp_magnitude": float(pv["warp_magnitude"]),
            "label_legacy": lo.get("flow_px", float("nan")),
            "legacy_matches_manifest": f"{lo.get('flow_px', float('nan')):.4f}" == pv["warp_magnitude"],
            "label_current": lc.get("flow_px", float("nan")),
            "gt640_median": float(np.median(mag)) if mag.size else float("nan"),
            "gt640_covis": float(tr["covis"].mean()),
        })  # fmt: skip
        if (i + 1) % 50 == 0:
            print(f"{i + 1}/{len(rows)} ({time.time() - t0:.0f} s)", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(recs).to_csv(out, index=False)
    print(f"wrote {out}: {len(recs)} rows in {time.time() - t0:.0f} s", flush=True)


def run_repick(manifest: Path, scene_config: Path, slice_name: str, out: Path) -> dict:
    from gconbench.utils.paths import data_root

    old = [(r["provenance"]["scene"], r["provenance"]["frame_a"], r["provenance"]["frame_b"],
            float(r["provenance"]["flow_target"])) for r in _rows(manifest)]  # fmt: skip
    ad = ScanNetPPPairsAdapter(
        data_root() / "scannetpp", slice_name=slice_name, scene_config=scene_config
    )
    new = [(p.provenance["scene"], p.provenance["frame_a"], p.provenance["frame_b"],
            float(p.provenance["flow_target"])) for p in ad.pairs()]  # fmt: skip
    res = {"manifest": str(manifest), "scene_config": str(scene_config),
           "all_rungs": repick_diff(old, new)}  # fmt: skip
    for t in sorted({x[3] for x in old} | {x[3] for x in new}):
        res[f"rung_{t:g}"] = repick_diff(
            [x for x in old if x[3] == t], [x for x in new if x[3] == t]
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(res["all_rungs"]), flush=True)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("sweep")
    a1.add_argument("--manifest", nargs="+", required=True)
    a1.add_argument("--out", required=True)
    a1.add_argument("--shard", default=None, help="i/n, by scene")
    a1.add_argument("--shifts", nargs="+", type=float, default=list(SHIFTS))
    a2 = sub.add_parser("summarize")
    a2.add_argument("--pairs", nargs="+", required=True)
    a2.add_argument("--out", default=None)
    a3 = sub.add_parser("ladder-offset")
    a3.add_argument("--manifest", required=True)
    a3.add_argument("--out", required=True)
    a3.add_argument("--shard", default=None)
    a4 = sub.add_parser("repick")
    a4.add_argument("--manifest", required=True)
    a4.add_argument("--scene-config", required=True)
    a4.add_argument("--slice", required=True)
    a4.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "sweep":
        if 0.0 not in a.shifts:
            raise SystemExit("--shifts must include 0 (the K as read)")
        run_sweep([Path(m) for m in a.manifest], Path(a.out), a.shard, tuple(a.shifts))
    elif a.cmd == "summarize":
        df = pd.concat([pd.read_csv(p, dtype={"pair_id": str}) for p in a.pairs])
        shifts = sorted({float(c[4:]) for c in df.columns if c.startswith("med_")} - {0.0})
        t = summarize(df, tuple(shifts))
        print(t.to_string(index=False))
        if a.out:
            t.to_csv(a.out, index=False)
    elif a.cmd == "ladder-offset":
        run_ladder_offset(Path(a.manifest), Path(a.out), a.shard)
    else:
        run_repick(Path(a.manifest), Path(a.scene_config), a.slice, Path(a.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
