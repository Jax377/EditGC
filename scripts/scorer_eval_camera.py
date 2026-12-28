"""ScanNet++ DEV real-photo check of scorer heads.

Population: the 734 pairs of the ScanNet++ DEV ladder (runs/scannetpp_dev/manifest.jsonl:
150 identity anchors, then rungs at 20 / 40 / 80 / 160 / 320 px), the population of the
real-photo threshold check. Maps: a float32 cache
of exactly those pairs from the matcher the heads were trained on
(scripts/scorer_build_cache.py --plan dev_camera); the truth is rebuilt per pair by the
ScanNet++ source (gconbench.scorer.builder.camera) and must equal the cached target.

Per moving pair and direction, the per-pixel AUROC of each channel against three truths
(cells outside both classes are left out; a class under MIN_CLASS cells gives NaN):

* T1 ``nocp_prereg``: out of frame or occluded vs visible under the nearest-pixel
  depth test. Out-of-frame content explained by whole-picture movement is positive
  here and excluded from the scorer loss. Visible negatives include parallax cells
  (>= 0.25 ref-px) that the scorer is trained to mark as violations.
* T2 ``holes``: no counterpart and violated in the target (occluded, disoccluded,
  pushed out of the frame by parallax) vs visible cells whose residual after
  the target's homography is below the 0.25 ref-px cut.
* T3 ``target``: everything the target marks violated (holes and parallax >= 0.25
  ref-px) vs the same negatives as T2.

The negatives of T2 and T3 are cells the training target gives NO LOSS, not preserved
cells: on a real camera pair no cell has a residual of exactly 0, so the target's own
"preserved" class is empty (spec: "A residual in (0, 0.25) gets no loss"), and the
cells below the cut are the only negatives a camera pair has. The truth's own end-point
error is of the order of the cut (scripts/scorer_camera_qc.py: 0.51 native px on the
DEV scenes, about 0.15 ref-px), so the boundary between the classes is soft.

Channels per head: the scorer's probability (continuous) and the probability above
the head's decision cut (binary); the hole channel at t = 0.5 and t = 0.2 (certainty
<= t, binary: AUROC = (1 + hit - false alarm) / 2); 1 - certainty (continuous). Binary
channels also report hit and false-alarm rate.

Also reported, each a file under --out: the paired difference scorer - hole per pair
(median, scene-bootstrap 95 % CI, share of pairs where the scorer is higher), the
same per rung, false alarms on the 150 identity anchors (share of known cells
flagged), agreement of these strata with the pre-registered ones, the two
side effects of the out-of-frame rule (cells the rule gives no loss
that the matcher still reports confident, so the readout counts them; the sub-cut strip
of cells pushed out of the frame within 0.25 ref-px of the homography's prediction),
and each head's readout (local area, whole-picture move) per rung.

Usage (main venv; relative paths under the runs root):
  python scripts/scorer_eval_camera.py --cache scorer/cache/dev_camera_scannetpp_v1raw \
      --head before=scorer/mask_v1raw/head.pt --head after=scorer/camera_v1raw/head.pt \
      --out scorer/camera_v1raw/eval_scannetpp_dev
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from gconbench.scorer.builder import build_example, get_source
from gconbench.scorer.builder.camera import MIXED, OCCLUDED, OUT_OF_FRAME, VISIBLE
from gconbench.scorer.builder.sources.scannetpp import DEV_MANIFEST
from gconbench.scorer.builder.targets import CUT_REFPX, IGNORE
from gconbench.scorer.cache import read_entry, read_index
from gconbench.scorer.grid import REFPX, cell_centers
from gconbench.scorer.head import load_head, probabilities, score_maps
from gconbench.scorer.homography import apply_homography
from gconbench.scorer.maps import check_matcher
from gconbench.scorer.paths import runs_path
from gconbench.scorer.plans import CAMERA_RECIPE
from gconbench.utils.device import resolve_device
from gconbench.utils.paths import runs_root

MIN_CLASS = 100  # as the threshold check
HOLE_TS = (0.5, 0.2)
CONF = 0.5  # the readout's confidence cut
TRUTHS = ("nocp_prereg", "holes", "target")
OLD_NOCP, OLD_VISIBLE, OLD_UNKNOWN = (2, 3), 1, (0, 4)  # covis_strata codes
B_BOOT = 3000
DIRS = ("ab", "ba")


def check_tags(heads: dict, recs: list[dict], cache) -> str:
    """Every head and every cache record must carry one matcher tag (a record without one
    is from before the v2 tags: romav1_raw). Returns it; a mix is refused."""
    tag = next(iter(heads.values())).matcher
    for name, ck in heads.items():
        check_matcher(tag, ck.matcher, f"head {name}")
    check_matcher(tag, (r.get("matcher") or "romav1_raw" for r in recs), f"cache {cache}")
    return tag


def cache_measured_band(cache: Path) -> str:
    """The --measured-band the cache was built with (older caches used no_loss),
    so that the rebuilt truth gives the cached target."""
    spec = json.loads((cache / "plan.json").read_text(encoding="utf-8"))
    return spec["args"].get("measured_band", "no_loss")


def pixel_auroc(score: np.ndarray, label: np.ndarray, min_class: int = MIN_CLASS) -> float:
    """Rank AUROC of ``score`` for ``label`` True (ties averaged); NaN if a class has fewer
    than ``min_class`` cells."""
    label = np.asarray(label, dtype=bool).ravel()
    pos = int(label.sum())
    neg = label.size - pos
    if pos < min_class or neg < min_class:
        return float("nan")
    r = rankdata(np.asarray(score, dtype=np.float64).ravel())
    return float((r[label].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def truth_masks(
    old: np.ndarray, new: np.ndarray, target: np.ndarray, residual: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(positives, negatives) of each truth for one direction. ``old``: pre-registered
    strata; ``new``: these strata; ``target``: the cached uint8 target;
    ``residual``: ref-px distance of each visible cell's truth from the target's
    homography (NaN elsewhere)."""
    below = (new == VISIBLE) & np.isfinite(residual) & (residual < CUT_REFPX)
    nocp = np.isin(new, (OUT_OF_FRAME, OCCLUDED))
    return {
        "nocp_prereg": (np.isin(old, OLD_NOCP), old == OLD_VISIBLE),
        "holes": (nocp & (target == 1), below),
        "target": (target == 1, below),
    }


def channels(cert: np.ndarray, probs: dict[str, np.ndarray], cuts: dict[str, float]) -> dict:
    """name -> (score map, binary?)"""
    out = {}
    for name, p in probs.items():
        out[f"scorer:{name}"] = (p, False)
        out[f"scorer:{name}@cut"] = ((p > cuts[name]).astype(np.float64), True)
    for t in HOLE_TS:
        out[f"hole@{t:g}"] = ((cert <= t).astype(np.float64), True)
    out["1-cert"] = (1.0 - cert, False)
    return out


def pair_rows(base: dict, chans: dict, masks: dict, min_class: int = MIN_CLASS) -> list[dict]:
    """Long-format rows: one per (truth, channel) of one pair and direction."""
    rows = []
    for truth, (pos, neg) in masks.items():
        sel = pos | neg
        lab = pos[sel]
        for ch, (score, binary) in chans.items():
            s = score[sel]
            row = {
                **base,
                "truth": truth,
                "channel": ch,
                "n_pos": int(lab.sum()),
                "n_neg": int((~lab).sum()),
                "auroc": pixel_auroc(s, lab, min_class),
                "hit": float(s[lab].mean()) if binary and lab.any() else float("nan"),
                "fa": float(s[~lab].mean()) if binary and (~lab).any() else float("nan"),
            }
            rows.append(row)
    return rows


def _median(v) -> float:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=np.float64)
    return float(np.median(v)) if len(v) else float("nan")


def scene_bootstrap_median(values: list[float], scenes: list[str], b: int = B_BOOT, seed: int = 0):
    """Median of ``values`` and its 95 % CI, scenes resampled with replacement."""
    v = np.asarray(values, dtype=np.float64)
    s = np.asarray(scenes)
    ok = np.isfinite(v)
    v, s = v[ok], s[ok]
    if not len(v):
        return float("nan"), (float("nan"), float("nan"))
    groups = [v[s == u] for u in np.unique(s)]
    rng = np.random.default_rng(seed)
    meds = []
    for _ in range(b):
        pick = rng.integers(len(groups), size=len(groups))
        meds.append(np.median(np.concatenate([groups[i] for i in pick])))
    lo, hi = np.quantile(meds, [0.025, 0.975])
    return float(np.median(v)), (float(lo), float(hi))


def summarize(rows: list[dict], heads: list[str]) -> dict:
    """Medians per truth / direction / channel over moving pairs, per rung, and the paired
    scorer - hole differences with a scene bootstrap."""
    mov = [r for r in rows if r["rung"] > 0]
    out: dict = {"overall": {}, "per_rung": {}, "paired": {}}
    keys = sorted({(r["truth"], r["dir"], r["channel"]) for r in mov})
    for t, d, ch in keys:
        sel = [r for r in mov if (r["truth"], r["dir"], r["channel"]) == (t, d, ch)]
        out["overall"][f"{t}|{d}|{ch}"] = {
            "auroc_median": _median(r["auroc"] for r in sel),
            "n": int(sum(np.isfinite(r["auroc"]) for r in sel)),
            "hit_median": _median(r["hit"] for r in sel),
            "fa_median": _median(r["fa"] for r in sel),
        }
        for rung in sorted({r["rung"] for r in sel}):
            out["per_rung"][f"{t}|{d}|{ch}|{rung:g}"] = _median(
                r["auroc"] for r in sel if r["rung"] == rung
            )
    idx = {(r["pair_id"], r["truth"], r["dir"], r["channel"]): r for r in mov}
    pairs = sorted({(r["pair_id"], r["scene"], r["rung"]) for r in mov})
    for h in heads:
        for sc in (f"scorer:{h}", f"scorer:{h}@cut"):
            for t in TRUTHS:
                for d in DIRS:
                    for ref in [f"hole@{x:g}" for x in HOLE_TS] + ["1-cert"]:
                        diffs, scs, rungs = [], [], []
                        for pid, scene, rung in pairs:
                            a = idx.get((pid, t, d, sc))
                            c = idx.get((pid, t, d, ref))
                            if a is None or c is None:
                                continue
                            if np.isfinite(a["auroc"]) and np.isfinite(c["auroc"]):
                                diffs.append(a["auroc"] - c["auroc"])
                                scs.append(scene)
                                rungs.append(rung)
                        med, ci = scene_bootstrap_median(diffs, scs)
                        out["paired"][f"{t}|{d}|{sc}-{ref}"] = {
                            "median_diff": med,
                            "ci95": ci,
                            "n": len(diffs),
                            "share_scorer_higher": float(np.mean(np.asarray(diffs) > 0))
                            if diffs
                            else float("nan"),
                            "per_rung": {
                                f"{g:g}": _median(
                                    x for x, r in zip(diffs, rungs, strict=True) if r == g
                                )
                                for g in sorted(set(rungs))
                            },
                        }
    return out


def _dev_rungs() -> dict[str, float]:
    man = runs_root() / DEV_MANIFEST
    out = {}
    for line in man.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["pair_id"]] = float(r["provenance"]["flow_target"])
    return out


def _f(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


def _rel(p) -> str:
    """A path under the runs root as runs-relative (rule 16), anything else unchanged."""
    try:
        return Path(p).resolve().relative_to(runs_root().resolve()).as_posix()
    except ValueError:
        return str(p)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cache", default="scorer/cache/dev_camera_scannetpp_v1raw")
    ap.add_argument("--head", action="append", required=True, help="NAME=PATH, repeatable")
    ap.add_argument("--strata-dir", default="geowarp/sens/scannetpp_dev_strata")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", help="default: gconbench.utils.device.resolve_device()")
    ap.add_argument("--limit", type=int, help="first N pairs only (smoke)")
    a = ap.parse_args(argv)

    device = resolve_device(a.device)
    heads = {}
    for spec in a.head:
        name, path = spec.split("=", 1)
        heads[name] = load_head(runs_path(path), device)
    cache = runs_path(a.cache)
    recs = read_index(cache)
    try:
        check_tags(heads, recs, a.cache)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    measured_band = cache_measured_band(cache)
    if a.limit:
        recs = recs[: a.limit]
    rungs = _dev_rungs()
    src = get_source("scannetpp")(split="dev")
    strata_dir = runs_path(a.strata_dir)
    out = runs_path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    side: list[dict] = []
    readouts: list[dict] = []
    agree = {d: np.zeros((3, 3), np.int64) for d in DIRS}  # old class x new class
    t0 = time.time()
    for n, rec in enumerate(recs, 1):
        pid = rec["item"]
        maps = read_entry(cache, rec["stem"])
        ex = build_example(src, pid, CAMERA_RECIPE, measured_band=measured_band)
        for d, tg in (("ab", ex.target_ab), ("ba", ex.target_ba)):
            if not np.array_equal(tg.as_uint8(), maps[f"target_{d}"]):
                raise SystemExit(f"{pid}: rebuilt {d} target differs from the cached one")
        old = np.load(strata_dir / f"{pid}.npz")
        probs = {name: probabilities(ck.head, maps, device) for name, ck in heads.items()}
        cuts = {name: ck.head.cfg.cut for name, ck in heads.items()}
        rung = rungs[pid]
        for i, d in enumerate(DIRS):
            new = ex.meta_arrays[f"strata_{d}"]
            tgt = maps[f"target_{d}"]
            match = ex.truth.match_ab if d == "ab" else ex.truth.match_ba
            hom = (ex.target_ab if d == "ab" else ex.target_ba).homography
            pred = apply_homography(hom, cell_centers())
            residual = np.linalg.norm(match - pred, axis=-1) * REFPX
            prereg = old[f"strata_{d}"]
            masks = truth_masks(prereg, new, tgt, residual)
            cert = maps[f"cert_{d}"]
            dprobs = {k: v[i] for k, v in probs.items() if v[i] is not None}
            base = {"pair_id": pid, "scene": ex.scene, "rung": rung, "dir": d}
            if rung > 0:
                rows += pair_rows(base, channels(cert, dprobs, cuts), masks)
            else:  # identity anchors: false alarms on known cells
                known = ~np.isin(prereg, OLD_UNKNOWN)
                for ch, (score, binary) in channels(cert, dprobs, cuts).items():
                    if binary:
                        rows.append(
                            {
                                **base,
                                "truth": "anchor",
                                "channel": ch,
                                "n_pos": 0,
                                "n_neg": int(known.sum()),
                                "auroc": float("nan"),
                                "hit": float("nan"),
                                "fa": float(score[known].mean()),
                            }
                        )
            # agreement: 0 no counterpart, 1 visible, 2 no loss / unknown
            nocp = np.isin(new, (OUT_OF_FRAME, OCCLUDED))
            cls_prereg = np.where(
                np.isin(prereg, OLD_NOCP), 0, np.where(prereg == OLD_VISIBLE, 1, 2)
            )
            cls_new = np.where(nocp, 0, np.where(new == VISIBLE, 1, 2))
            agree[d] += np.bincount((cls_prereg * 3 + cls_new).ravel(), minlength=9).reshape(3, 3)
            # side effects of the out-of-frame rule
            leaves = nocp & (tgt == IGNORE)
            land = ex.meta_arrays[f"landing_{d}"].astype(np.float64)
            dist = np.linalg.norm(land - pred, axis=-1) * REFPX
            strip = (new == OUT_OF_FRAME) & (tgt == 1) & (dist < CUT_REFPX)
            s = {
                **base,
                "leaves_frac": float(leaves.mean()),
                "leaves_conf_frac": float((cert[leaves] > CONF).mean())
                if leaves.any()
                else float("nan"),
                "occluded_no_loss_frac": float(((new == OCCLUDED) & (tgt == IGNORE)).mean()),
                "strip_frac": float(strip.mean()),
                "mixed_frac": float((new == MIXED).mean()),
                "violated_frac": float((tgt == 1).mean()),
                "below_cut_frac": float(masks["target"][1].mean()),
                "preserved_frac": float((tgt == 0).mean()),
            }
            for k, v in dprobs.items():
                s[f"prob_leaves_{k}"] = float(v[leaves].mean()) if leaves.any() else float("nan")
            side.append(s)
        for name, ck in heads.items():
            r = score_maps(ck.head, maps, device)
            readouts.append(
                {
                    "pair_id": pid,
                    "scene": ex.scene,
                    "rung": rung,
                    "head": name,
                    "local_area_pct": r.local_area_pct,
                    "whole_picture_move_refpx": r.whole_picture_move_refpx,
                    "median_refpx": r.median_refpx,
                }
            )
        if n % 25 == 0 or n == len(recs):
            el = time.time() - t0
            print(f"[eval] {n}/{len(recs)} {el / n:.2f} s/pair", flush=True)

    def write(name: str, rs: list[dict]) -> str:
        p = out / name
        with p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        return _rel(p)

    files = {
        "pairs": write("pixel_auroc.csv", rows),
        "side_effects": write("side_effects.csv", side),
        "readouts": write("readouts.csv", readouts),
    }
    rep = summarize([r for r in rows if r["truth"] != "anchor"], list(heads))
    anchors = [r for r in rows if r["truth"] == "anchor"]
    rep["anchors"] = {
        f"{d}|{ch}": {
            "fa_median": _median(r["fa"] for r in anchors if (r["dir"], r["channel"]) == (d, ch)),
            "fa_p95": float(
                np.quantile([r["fa"] for r in anchors if (r["dir"], r["channel"]) == (d, ch)], 0.95)
            ),
        }
        for d, ch in sorted({(r["dir"], r["channel"]) for r in anchors})
    }
    mov_side = [s for s in side if s["rung"] > 0]
    rep["side_effects"] = {
        d: {
            k: {
                "median": _median(s[k] for s in mov_side if s["dir"] == d),
                "p90": float(np.nanquantile([s[k] for s in mov_side if s["dir"] == d], 0.9)),
            }
            for k in mov_side[0]
            if k not in ("pair_id", "scene", "rung", "dir")
        }
        for d in DIRS
    }
    rep["agreement"] = {
        d: {
            "rows_old_cols_new": agree[d].tolist(),
            "classes": ["no counterpart", "visible", "no loss/unknown"],
        }
        for d in DIRS
    }
    rep["readouts"] = {
        f"{h}|{g:g}": {
            "local_area_pct_median": _median(
                r["local_area_pct"] for r in readouts if (r["head"], r["rung"]) == (h, g)
            ),
            "whole_picture_move_refpx_median": _median(
                r["whole_picture_move_refpx"] for r in readouts if (r["head"], r["rung"]) == (h, g)
            ),
        }
        for h in heads
        for g in sorted({r["rung"] for r in readouts})
    }
    rep["files"] = {
        **files,
        "cache": _rel(cache),
        "measured_band": measured_band,
        "heads": dict(s.split("=", 1) for s in a.head),
        "strata": _rel(strata_dir),
        "n_pairs": len(recs),
    }
    (out / "report.json").write_text(json.dumps(rep, indent=1, default=_f), encoding="utf-8")
    print(f"[eval] wrote {out / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
