"""Tracer evaluation of a scorer head: held-out constructed violations and DEV tripod relights.

Two populations, both read through the head and the readout of gconbench.scorer:

1. Held-out paste pairs: a map cache built with ``--plan heldout --split dev``
   (scripts/scorer_build_cache.py): Hypersim DEV frames (never trained on), each with
   add_rect and add_seamless at areas 0.5 / 2 / 5 / 10 / 20 % on the plain and on the
   relit B, plus a relight twin and an identity twin of the same frame. The
   ``--plan heldout_displace`` cache holds the same frames and twins with stretch and
   bend (support 0.5 / 2 / 5 / 10 / 20 %, push 4 / 16 ref-px, plain and relit B) and one
   pinned shift, zoom, rotation and tilt each. Any local violation type in the cache
   becomes a positive of its type; whole-picture rows are read in their own section.
2. DEV tripod relights: the 192 multilum real_real controls of the DEV probe, read
   from their stored raw-v1 maps (runs/geowarp/sens/dump_base/, the T0 dump; the
   median is checked against dev_maps_base.csv's disp_med_conf).

Reported, each with the file it is computed from:

* pair-level AUROC, scorer (local violated area) vs median readout, every paste scored
  against the twin with the same B background: plain-B pastes against the identity
  twins, relit-B pastes against the relight twins, per size bin. Headline: all pastes
  against all twins; the twins are half identity, half relight, like the pastes are
  half plain, half relit, so whether B was relit cannot rank a pair by itself. The
  hole channel max(1 - coverage_ab, 1 - coverage_ba) at t = 0.5 stands beside, as info.
* the scorer's false-alarm rate on the DEV tripod relights: pairs whose local area is
  at least FA_AREA_PCT percent of the frame (0.5 %, the smallest held-out paste),
  with the distribution of the area on the tripods
* matched comparison: each readout's hit rate on the held-out pastes at the cut that
  gives it the scorer's tripod false-alarm rate (gconbench.scorer.evaluation.matched_cut)
* per type: AUROC per size bin. The displacement fields are binned three ways: by the
  nominal support and push of the plan, and by what was delivered (the target's
  violated area, the measured peak push), because a push is clipped on a small support
* area calibration: median of (scorer area / target violated area) per size bin
* whole-picture moves: the readout's whole-picture move against the constructed one,
  and the local area on them (it should stay 0)
* mask recipes (removed, duplicated, moved): the region is an object of the
  frame, whose area differs from the drawn one, so they are also binned on the
  delivered object area (nearest held-out area in log), and moves per distance

``--heldout`` takes several caches (e.g. the paste, displacement and mask caches) and
reports them together; a stem present in more than one (the shared twins) is read once.

Usage (main venv):
  python scripts/scorer_eval_tracer.py --head scorer/tracer_v1raw/head.pt \
      --heldout scorer/cache/dev_heldout_v1raw --out scorer/tracer_v1raw/eval
  python scripts/scorer_eval_tracer.py --head scorer/displace_v1raw/head.pt       --heldout scorer/cache/dev_heldout_displace_v1raw --out scorer/displace_v1raw/eval_displace
Relative paths are under the runs root (gconbench.scorer.paths.runs_path).

RoMa v2 heads (spec: Map producer). A head carries the matcher tag it was trained on, and
the whole evaluation reads that tag only: the held-out caches must have been built on it
(refused otherwise), and the tripod maps come from the same producer
(scripts/scorer_v2_worker.py: v2 at 640 pooled to 560), not from the v1 dump. They are
written once to ``scorer/tripod_dumps/{tag}/`` (bound to the tag by dump_meta.json; another
tag's directory is refused) and reused. A fine-tune head needs its checkpoint, whose tag
must be the head's:
  python scripts/scorer_eval_tracer.py --head scorer/tracer_v2raw/head.pt \
      --heldout scorer/cache/dev_heldout_v2raw --out scorer/tracer_v2raw/eval
  python scripts/scorer_eval_tracer.py --head scorer/tracer_v2_RUN/head.pt \
      --v2-checkpoint runs/geowarp_v2/RUN/ckpt_step000500.pt \
      --heldout scorer/cache/dev_heldout_v2_RUN_s500 --out scorer/tracer_v2_RUN/eval
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from gconbench.scorer.builder import VIOLATIONS
from gconbench.scorer.cache import read_entry
from gconbench.scorer.evaluation import auroc, matched_cut, rate_at
from gconbench.scorer.grid import REFPX
from gconbench.scorer.head import load_head, score_maps
from gconbench.scorer.maps import (
    MAP_KEYS,
    MATCHERS,
    check_matcher,
    claim_dump_dir,
    load_dump,
    load_matcher,
    match_maps,
    register_v2_finetune,
    save_dump_meta,
    v2_info,
    write_dump,
)
from gconbench.scorer.paths import runs_path
from gconbench.scorer.plans import HELDOUT_AREAS
from gconbench.scorer.train import read_caches
from gconbench.utils import torch_state
from gconbench.utils.device import resolve_device

FA_AREA_PCT = 0.5
TRIPOD_DUMP_MATCHER = "romav1_raw"  # runs/geowarp/sens/dump_base = raw RoMa v1 ("base")
# report label per ADR 0002 type ("all pastes vs all twins")
LABELS = {"add": "pastes", "remove": "removed", "duplicate": "duplicated", "move": "moved"}
# measured size bins of the displacement fields: violated area (edges between the
# held-out support areas 0.5 / 2 / 5 / 10 / 20 %) and delivered peak push
VIOLATED_BINS_PCT = (0.0, 1.0, 3.2, 7.1, 14.1, 100.0)
PUSH_BINS_REFPX = (0.0, 2.0, 8.0, math.inf)
MASK_TYPES = ("remove", "duplicate", "move")  # regions are objects (builder/objects.py)
READOUTS = ("local_area_pct", "median_refpx", "hole_max")  # scorer, median, hole (info)
COLS = [
    "local_area_pct",
    "local_area_ab_pct",
    "local_area_ba_pct",
    "whole_picture_move_refpx",
    "median_refpx",
    "coverage_ab",
    "coverage_ba",
    "hole_max",
]


def _row(r) -> dict:
    d = r.as_dict()
    d["hole_max"] = max(1.0 - r.coverage_ab, 1.0 - r.coverage_ba)
    return {k: d[k] for k in COLS}


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def size_bin(area_frac: float, bins: tuple[float, ...] = HELDOUT_AREAS) -> float:
    """The held-out area nearest to ``area_frac`` in log."""
    return min(bins, key=lambda b: abs(math.log(area_frac / b)))


def score_heldout(head, caches: list[str], device: str) -> list[dict]:
    """Every pair of the held-out caches; a stem seen in an earlier cache is skipped."""
    rows = []
    for rec in read_caches(caches):
        r = score_maps(head, read_entry(Path(rec["_cache"]), rec["stem"]), device)
        p, m = rec.get("params", {}), rec.get("meta", {})
        rows.append(
            {
                "stem": rec["stem"],
                "scene": rec["scene"],
                "item": rec["item"],
                "recipe": rec["recipe"],
                "violation": rec.get("violation") or "",
                "whole_picture": bool(m.get("whole_picture", False)),
                "area_target": p.get("area", ""),
                "area_frac": m.get("area_frac", ""),
                "peak": p.get("peak", ""),
                "peak_refpx": m.get("peak_refpx", ""),
                "move_true_refpx": m.get("move_refpx", ""),
                "distance_refpx": p.get("distance_refpx", ""),
                "target_area_pct": 100.0 * max(rec["violated_ab"], rec["violated_ba"]),
                "relit": p.get("relit", ""),
                "median_at_dump_refpx": rec["median_norm"] * REFPX,
                **_row(r),
            }
        )
    return rows


def tripod_controls(csv_path: Path, limit: int | None = None) -> list[dict]:
    """The real_real rows of the DEV probe csv (the 192 tripod relights), in file order."""
    with csv_path.open(newline="", encoding="utf-8") as fh:
        return [r for r in csv.DictReader(fh) if r["pair_kind"] == "real_real"][:limit]


def score_tripods(
    head,
    csv_path: Path,
    dump: Path,
    device: str,
    limit: int | None = None,
    parity_csv: bool = True,
) -> list[dict]:
    """``parity_csv``: the median readout of the maps is compared with the v1 probe csv
    (dev_maps_base.csv ``disp_med_conf``), an INDEPENDENT reference (the stored T0 dump,
    or a rebuild of it). For a v2 dump there is none: the stored median would be the same
    maps read twice, so the field is empty and the report says n/a."""
    rows = []
    for c in tripod_controls(csv_path, limit):
        r = score_maps(head, load_dump(dump / f"{c['pair_id']}.npz"), device)
        rows.append(
            {
                "pair_id": c["pair_id"],
                "scene": c["scene"],
                "probe_median_refpx": float(c["disp_med_conf"]) * REFPX if parity_csv else None,
                **_row(r),
            }
        )
    return rows


def build_tripod_dump(
    tag: str, controls: list[dict], dump: Path, device: str, producer=None
) -> dict[str, float]:
    """The tripod maps of matcher ``tag``, from the producer that builds the caches. The
    directory is bound to the tag (dump_meta.json); pairs already in it are kept. Returns
    the median readout at dump time (normalized units) per pair id."""
    from PIL import Image

    from gconbench.scorer.readout import median_readout

    meta = claim_dump_dir(dump, tag)
    # a pair is done only with its npz AND its median: a crash between the two (or inside
    # np.savez) leaves an npz without a median, which is simply rebuilt
    todo = [
        c
        for c in controls
        if not ((dump / f"{c['pair_id']}.npz").is_file() and c["pair_id"] in meta["median_norm"])
    ]
    if todo:
        got = torch_state.capture()
        if got != torch_state.DEFAULTS:  # the flags the cache builder requires
            raise SystemExit(f"torch global flags are not the defaults: {got}")
        import geowarp_sens_common as common

        by_id = {t["pair_id"]: t for t in common.multilum_controls()}
        missing = [c["pair_id"] for c in todo if c["pair_id"] not in by_id]
        if missing:
            raise SystemExit(f"{len(missing)} tripod pairs not in the manifest, e.g. {missing[:3]}")
        own = producer is None
        producer = producer or load_matcher(tag, device)
        try:
            for n, c in enumerate(todo, 1):
                t = by_id[c["pair_id"]]
                im_a = np.asarray(Image.open(t["_in"]).convert("RGB"))
                im_b = np.asarray(Image.open(t["_out"]).convert("RGB"))
                maps = match_maps(producer, im_a, im_b, device)
                write_dump(dump / f"{c['pair_id']}.npz", maps)
                med = median_readout(maps["disp_ab"], maps["cert_ab"])[0]
                meta["median_norm"][c["pair_id"]] = float(med)
                if n % 25 == 0 or n == len(todo):
                    save_dump_meta(dump, meta)
                    print(f"[tripods] {tag}: {n}/{len(todo)}", flush=True)
        finally:
            if own and hasattr(producer, "close"):
                producer.close()
        save_dump_meta(dump, meta)
    return {c["pair_id"]: meta["median_norm"][c["pair_id"]] for c in controls}


def compare_with_dump(new: Path, old: Path, ids: list[str]) -> dict:
    """Max |difference| per map key between two dumps of the same pairs (a rebuild of the
    v1 tripod maps through load_matcher against the stored dump_base)."""
    worst = dict.fromkeys(MAP_KEYS, 0.0)
    for pid in ids:
        a, b = load_dump(new / f"{pid}.npz"), load_dump(old / f"{pid}.npz")
        for k in MAP_KEYS:
            worst[k] = max(worst[k], float(np.abs(a[k] - b[k]).max()))
    return {"n": len(ids), "max_abs_diff": worst}


def resolve_head_matcher(head_matcher: str, v2_checkpoint: str | None) -> str:
    """The tag this evaluation runs on: the head's. A v2 fine-tune head needs its
    checkpoint registered and the tags equal; any other unknown tag is refused."""
    if v2_checkpoint is not None:
        check_matcher(
            head_matcher, register_v2_finetune(v2_checkpoint), f"--v2-checkpoint {v2_checkpoint}"
        )
    if head_matcher not in MATCHERS:
        raise ValueError(
            f"head reads matcher {head_matcher!r}, unknown here; "
            "for a v2 fine-tune head pass --v2-checkpoint"
        )
    return head_matcher


def _f(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def _label(violation: str) -> str:
    return LABELS.get(violation, violation)


def report(held: list[dict], trip: list[dict], files: dict[str, str]) -> dict:
    """Every number of the report from the scored rows (held-out and tripods).

    Positives are the rows of a local violation type (the recipe's ADR 0002 type),
    grouped per type; negatives are the twins. Whole-picture rows are no positives of
    the local number; they are read separately (whole-picture move against the
    constructed transform, local area as a false alarm).
    """
    twins = [r for r in held if r["recipe"] == "relight"]
    idents = [r for r in held if r["recipe"] == "identity"]
    local = [r for r in held if r["violation"]]
    types = [v for v in VIOLATIONS if any(r["violation"] == v for r in local)]

    def col(rows, k):
        return [float(r[k]) for r in rows]

    def aurocs(p, n):
        out = {k: _f(auroc(col(p, k), col(n, k))) for k in READOUTS}
        out["n_pos"], out["n_neg"] = len(p), len(n)
        return out

    def of(t):
        return [r for r in local if r["violation"] == t]

    out: dict = {"files": files}
    table = {}
    if len(types) > 1:
        table["all local violations vs all twins"] = aurocs(local, idents + twins)
    for t in types:
        lab, pos = _label(t), of(t)
        table[f"all {lab} vs all twins"] = aurocs(pos, idents + twins)
        table[f"{lab}: plain vs identity"] = aurocs([r for r in pos if r["relit"] is False], idents)
        table[f"{lab}: relit vs relight"] = aurocs([r for r in pos if r["relit"] is True], twins)
        field = any(r["peak"] != "" for r in pos)  # a displacement field: area = support
        size = "support" if field else "area"
        for a in sorted({r["area_target"] for r in pos if r["area_target"] != ""}):
            sel = [r for r in pos if r["area_target"] == a]
            table[f"{lab}, {size} {a:g} vs all twins"] = aurocs(sel, idents + twins)
        if field:
            # the pinned push is clipped on small supports (no fold), so the field's size
            # is also binned on what was delivered: the target's violated area and the
            # measured peak displacement
            for name, key, edges in (
                ("violated", "target_area_pct", VIOLATED_BINS_PCT),
                ("delivered push", "peak_refpx", PUSH_BINS_REFPX),
            ):
                for lo, hi in itertools.pairwise(edges):
                    sel = [r for r in pos if lo <= float(r[key]) < hi]
                    if sel:
                        unit = "%" if key == "target_area_pct" else "ref-px"
                        rng_ = f"{lo:g}-{hi:g} {unit}"
                        table[f"{lab}, {name} {rng_} vs all twins"] = aurocs(sel, idents + twins)
            for pk in sorted({r["peak"] for r in pos if r["peak"] != ""}):
                sel = [r for r in pos if r["peak"] == pk]
                table[f"{lab}, nominal push {pk:g} ref-px vs all twins"] = aurocs(
                    sel, idents + twins
                )
        if t in MASK_TYPES:  # an object: delivered area != drawn area
            for b in sorted({size_bin(float(r["area_frac"])) for r in pos}):
                sel = [r for r in pos if size_bin(float(r["area_frac"])) == b]
                table[f"{lab}, object area {b:g} vs all twins"] = aurocs(sel, idents + twins)
        for d in sorted({r.get("distance_refpx", "") for r in pos} - {""}):
            sel = [r for r in pos if r.get("distance_refpx", "") == d]
            table[f"{lab}, distance {d:g} ref-px vs all twins"] = aurocs(sel, idents + twins)
        recipes = sorted({r["recipe"] for r in pos})
        if len(recipes) > 1:
            for rec in recipes:
                sel = [r for r in pos if r["recipe"] == rec]
                table[f"{rec} vs all twins"] = aurocs(sel, idents + twins)
    out["auroc"] = table

    area_t = np.array(col(trip, "local_area_pct"))
    fa = rate_at(area_t, FA_AREA_PCT)
    out["tripod_false_alarms"] = {
        "file": files["tripods"],
        "n": len(trip),
        "cut_area_pct": FA_AREA_PCT,
        "rate": _f(fa),
        "rate_area_gt_0": _f(float((area_t > 0).mean())),
        "area_pct_p50": _f(float(np.median(area_t))),
        "area_pct_p95": _f(float(np.quantile(area_t, 0.95))),
        "area_pct_max": _f(float(area_t.max())),
        "median_refpx_p95": _f(float(np.nanquantile(col(trip, "median_refpx"), 0.95))),
        "median_parity_max_abs_refpx": _f(
            float(max(abs(r["median_refpx"] - r["probe_median_refpx"]) for r in trip))
        )
        if all(r["probe_median_refpx"] is not None for r in trip)
        else None,  # v2: no independent reference
    }
    matched = {}
    for k in READOUTS:
        cut = matched_cut(col(trip, k), fa)
        matched[k] = {
            "cut": _f(cut),
            "tripod_fa": _f(rate_at(col(trip, k), cut)),
            "hit_rate": {_label(t): _f(rate_at(col(of(t), k), cut)) for t in types},
        }
    out["matched_at_scorer_tripod_fa"] = matched

    calib = {}
    for t in types:
        pos = of(t)
        for a in sorted({r["area_target"] for r in pos if r["area_target"] != ""}):
            sel = [r for r in pos if r["area_target"] == a and r["target_area_pct"] > 0]
            ratio = [r["local_area_pct"] / r["target_area_pct"] for r in sel]
            calib[f"{_label(t)}, area {a:g}"] = _f(float(np.median(ratio))) if ratio else None
    out["area_ratio_median"] = calib

    wp = {}
    wp_rows = [r for r in held if r["whole_picture"]]
    for rec in sorted({r["recipe"] for r in wp_rows}) + (["all"] if wp_rows else []):
        sel = wp_rows if rec == "all" else [r for r in wp_rows if r["recipe"] == rec]
        true = np.array(col(sel, "move_true_refpx"))
        got = np.array(col(sel, "whole_picture_move_refpx"))
        area = np.array(col(sel, "local_area_pct"))
        med = np.array(col(sel, "median_refpx"))
        wp[rec] = {
            "n": len(sel),
            "move_true_refpx_p50": _f(float(np.median(true))),
            "move_ratio_p50": _f(float(np.nanmedian(got / true))),
            "move_abs_err_refpx_p50": _f(float(np.nanmedian(np.abs(got - true)))),
            "median_readout_ratio_p50": _f(float(np.nanmedian(med / true))),
            "local_area_pct_p50": _f(float(np.median(area))),
            "local_area_pct_p95": _f(float(np.quantile(area, 0.95))),
            "local_area_rate_ge_cut": _f(rate_at(area, FA_AREA_PCT)),
        }
    out["whole_picture"] = wp

    twin_area = np.array(col(twins, "local_area_pct"))
    out["relight_twin_area_pct"] = {
        "p50": _f(float(np.median(twin_area))),
        "p95": _f(float(np.quantile(twin_area, 0.95))),
        "rate_ge_cut": _f(rate_at(twin_area, FA_AREA_PCT)),
    }
    return out


def _text(rep: dict) -> str:
    lines = [f"Tracer evaluation, head {rep['files']['head']}", ""]
    lines.append("Pair-level AUROC on the held-out positives, each against its matched twins")
    lines.append(f"  file: {rep['files']['heldout']}")
    lines.append(f"  {'subset':<40} {'n+':>5} {'n-':>5} {'scorer':>8} {'median':>8} {'hole':>8}")
    for k, v in rep["auroc"].items():
        lines.append(
            f"  {k:<40} {v['n_pos']:>5} {v['n_neg']:>5} {v['local_area_pct']!s:>8} "
            f"{v['median_refpx']!s:>8} {v['hole_max']!s:>8}"
        )
    t = rep["tripod_false_alarms"]
    lines += ["", f"DEV tripod relights ({t['n']}), file: {t['file']}"]
    lines.append(f"  false-alarm rate at local area >= {t['cut_area_pct']} %: {t['rate']}")
    lines.append(
        f"  area > 0: {t['rate_area_gt_0']}; area p50 {t['area_pct_p50']}, "
        f"p95 {t['area_pct_p95']}, max {t['area_pct_max']}"
    )
    lines.append(
        "  median readout parity vs dev_maps_base.csv (v1 probe): max |diff| "
        f"{t['median_parity_max_abs_refpx']} ref-px (None: v2, no independent reference)"
    )
    lines += [
        "",
        "Matched at the scorer's tripod false-alarm rate (hit rate on held-out positives)",
    ]
    for k, v in rep["matched_at_scorer_tripod_fa"].items():
        hits = ", ".join(f"{t} {h}" for t, h in v["hit_rate"].items())
        lines.append(
            f"  {k:<16} cut {v['cut']!s:>9}  tripod FA {v['tripod_fa']!s:>6}  hits: {hits}"
        )
    lines += ["", "Area calibration: median(scorer area / target violated area) per size bin"]
    lines += [f"  {k}: {v}" for k, v in rep["area_ratio_median"].items()]
    if rep["whole_picture"]:
        lines += ["", "Whole-picture moves (constructed homography; the local area should stay 0)"]
        for k, v in rep["whole_picture"].items():
            lines.append(
                f"  {k:<10} n {v['n']:>4}  true move p50 {v['move_true_refpx_p50']} ref-px, "
                f"readout/true p50 {v['move_ratio_p50']}, |err| p50 {v['move_abs_err_refpx_p50']}, "
                f"median/true p50 {v['median_readout_ratio_p50']}; local area p50 "
                f"{v['local_area_pct_p50']}, p95 {v['local_area_pct_p95']}, "
                f"rate >= cut {v['local_area_rate_ge_cut']}"
            )
    r = rep["relight_twin_area_pct"]
    lines.append(
        f"Relight twins: area p50 {r['p50']}, p95 {r['p95']}, rate >= cut {r['rate_ge_cut']}"
    )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--head", required=True)
    ap.add_argument("--heldout", required=True, nargs="+")
    ap.add_argument("--tripod-csv", default="geowarp/sens/dev_maps_base.csv")
    ap.add_argument("--tripod-dump", default="geowarp/sens/dump_base")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device")
    ap.add_argument("--tripod-limit", type=int, help="first N tripods only (smoke)")
    ap.add_argument("--v2-checkpoint", help="the RoMa v2 fine-tune checkpoint of a v2 head")
    ap.add_argument(
        "--rebuild-v1-tripods",
        action="store_true",
        help="v1 head: rebuild the tripod maps through load_matcher('romav1_raw') into "
        "scorer/tripod_dumps/romav1_raw (tag-bound), the plumbing a v2 head uses, instead of "
        "reading the stored dump_base; the old dump stays and is compared with",
    )
    ap.add_argument(
        "--fit-cache",
        help="stored readout fits of the head's matcher tag (scripts/scorer_fit_cache.py), e.g. "
        "scorer/fit_cache/v2raw640.jsonl. The fit is the slow part of this evaluation and does "
        "not depend on the head. A pair that is not in the cache is fitted as usual and every "
        "200th stored fit is recomputed and must be equal, so the scores do not depend on it",
    )
    a = ap.parse_args(argv)
    device = resolve_device(a.device)
    fit_cache = None
    if a.fit_cache:
        from scorer_fit_cache import FitCache

        fit_cache = FitCache(runs_path(a.fit_cache))
        fit_cache.install()
    ck = load_head(runs_path(a.head), device=device)
    try:
        tag = resolve_head_matcher(ck.matcher, a.v2_checkpoint)
        for c in a.heldout:  # a cache of another tag is never scored by this head
            recs = read_caches(c)
            check_matcher(tag, (r.get("matcher") or "romav1_raw" for r in recs), f"cache {c}")
        if v2_info(tag) is None and tag != TRIPOD_DUMP_MATCHER:
            raise ValueError(f"no tripod maps for matcher {tag!r}")
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    out = runs_path(a.out)
    t0 = time.time()
    held = score_heldout(ck.head, a.heldout, device)
    is_v2 = v2_info(tag) is not None
    if a.rebuild_v1_tripods and is_v2:
        raise SystemExit("--rebuild-v1-tripods is for a raw RoMa v1 head")
    if not is_v2 and not a.rebuild_v1_tripods:  # raw RoMa v1: the stored T0 dump
        tripod_dump = runs_path(a.tripod_dump)
    else:  # the same producer as the caches, never the stored v1 dump
        old_dump = runs_path(a.tripod_dump)
        tripod_dump = runs_path(f"scorer/tripod_dumps/{tag}")
        controls = tripod_controls(runs_path(a.tripod_csv), a.tripod_limit)
        build_tripod_dump(tag, controls, tripod_dump, device)
        a.tripod_dump = f"scorer/tripod_dumps/{tag}"
        if not is_v2:
            cmp = compare_with_dump(tripod_dump, old_dump, [c["pair_id"] for c in controls])
            out.mkdir(parents=True, exist_ok=True)
            (out / "tripod_rebuild_vs_dump_base.json").write_text(
                json.dumps(cmp, indent=2), encoding="utf-8"
            )
            print(f"[tripods] rebuilt v1 maps vs dump_base: {cmp}", flush=True)
    trip = score_tripods(
        ck.head, runs_path(a.tripod_csv), tripod_dump, device, a.tripod_limit, parity_csv=not is_v2
    )
    files = {
        "head": a.head,
        "matcher": tag,
        "heldout_cache": ",".join(a.heldout),
        "heldout": str(out / "heldout_scores.csv"),
        "tripods": str(out / "tripod_scores.csv"),
        "tripod_maps": a.tripod_dump,
    }
    if fit_cache is not None:
        files["fit_cache"] = f"{a.fit_cache} ({fit_cache.summary()})"
        print(f"[fit-cache] {fit_cache.summary()}", flush=True)
    _write(out / "heldout_scores.csv", held)
    _write(out / "tripod_scores.csv", trip)
    rep = report(held, trip, files)
    rep["secs"] = round(time.time() - t0, 1)
    (out / "report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    txt = _text(rep)
    (out / "report.txt").write_text(txt, encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    sys.exit(main())
