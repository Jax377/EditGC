"""Build a learned-scorer map cache: examples from a plan, maps from a frozen matcher.

Each plan entry is built on CPU workers (gconbench.scorer.builder: source x recipe ->
image B + per-direction targets), matched on the GPU by the frozen matcher exactly as
the metric matches (gconbench.scorer.maps.match_maps: RoMa v1 indoor, coarse 560, one
model.match on two PIL images), and written to the cache (gconbench.scorer.cache).
Resumable: entries whose stem is already in the index are skipped. The plan and the
arguments are written to ``{out}/plan.json``; the first examples per recipe are
written as previews (A | B | targets) to ``{out}/_preview/``.

The script refuses to run unless torch's global flags are at their defaults before
and after the matcher loads, so the cached maps are the maps the metric computes
(gconbench.utils.torch_state; Audit D, docs/metric_fidelity.md).

Usage (main venv, GPU idle; relative paths are under the runs root):
  python scripts/scorer_build_cache.py --plan train --split train --out scorer/cache/train_v1raw
  python scripts/scorer_build_cache.py --plan train --split val --n-scale 0.05 --out scorer/cache/val_v1raw
  python scripts/scorer_build_cache.py --plan heldout --split dev --dtype float32 --out scorer/cache/dev_heldout_v1raw

Displacement recipes include stretch, bend and whole-picture homographies.
The trainer can read several caches together.
  python scripts/scorer_build_cache.py --plan train_displace --split train --out scorer/cache/train_displace_v1raw
  python scripts/scorer_build_cache.py --plan train_displace --split val --n-scale 0.05 --out scorer/cache/val_displace_v1raw
  python scripts/scorer_build_cache.py --plan heldout_displace --split dev --dtype float32 --out scorer/cache/dev_heldout_displace_v1raw

Mask recipes remove, duplicate or move a region. The held-out set shares
the tracer's frames and twins (gconbench.scorer.plans.heldout_plan):
  python scripts/scorer_build_cache.py --plan train_mask --split train --out scorer/cache/train_mask_v1raw
  python scripts/scorer_build_cache.py --plan train_mask --split val --n-scale 0.05 --out scorer/cache/val_mask_v1raw
  python scripts/scorer_build_cache.py --plan heldout_mask --split dev --dtype float32 --out scorer/cache/dev_heldout_mask_v1raw

For real photographs (multilum tripod sets, HoliCity crops), build each recipe with
the counts of gconbench.scorer.plans.REAL_TRAIN_COUNTS for the chosen --source, plus
held-out pastes on the multilum DEV building (the DEV tripods' scenes):
  python scripts/scorer_build_cache.py --plan train_real --source multilum --split train --out scorer/cache/train_real_multilum_v1raw
  python scripts/scorer_build_cache.py --plan train_real --source multilum --split val --n-scale 0.05 --out scorer/cache/val_real_multilum_v1raw
  python scripts/scorer_build_cache.py --plan train_real --source holicity --split train --out scorer/cache/train_real_holicity_v1raw
  python scripts/scorer_build_cache.py --plan train_real --source holicity --split val --n-scale 0.05 --out scorer/cache/val_real_holicity_v1raw
  python scripts/scorer_build_cache.py --plan heldout --source multilum --split dev --dtype float32 --out scorer/cache/dev_heldout_multilum_v1raw

Real camera pairs (recipe "camera"): CAMERA_COUNTS pairs per source, drawn
scene by scene (gconbench.scorer.plans.camera_plan), and the 734 pairs of the ScanNet++
DEV ladder for the real-photo check (scripts/scorer_eval_camera.py):
  python scripts/scorer_build_cache.py --plan train_camera --source scannetpp --split train --out scorer/cache/train_camera_scannetpp_v1raw
  python scripts/scorer_build_cache.py --plan train_camera --source scannetpp --split val --n-scale 0.05 --out scorer/cache/val_camera_scannetpp_v1raw
  python scripts/scorer_build_cache.py --plan train_camera --source megadepth --split train --out scorer/cache/train_camera_megadepth_v1raw
  python scripts/scorer_build_cache.py --plan train_camera --source megadepth --split val --n-scale 0.05 --out scorer/cache/val_camera_megadepth_v1raw
  python scripts/scorer_build_cache.py --plan dev_camera --source scannetpp --split dev --dtype float32 --out scorer/cache/dev_camera_scannetpp_v1raw

Optional experiment using the same camera caches with the band (0, 0.25) ref-px of
measured truth preserved instead of no loss (``--measured-band preserved``; constructed
truth is unaffected). The choice is in plan.json and every index record, and a cache is
never resumed under the other choice:
  python scripts/scorer_build_cache.py --plan train_camera --source scannetpp --split train --measured-band preserved --out scorer/cache/train_camera_pres_scannetpp_v1raw

RoMa v2 matchers (spec: Map producer). The maps come from a worker in the romav2 venv
(scripts/scorer_v2_worker.py, run at 640, pooled to the 560 grid; the main venv needs no
romav2) and the cache format is the same. One cache is built on one matcher tag, recorded
in every index record with the weights hash, run and step; a cache is never resumed under
another tag. Untrained 2.0.1, or a fine-tune checkpoint (its EMA ``model`` weights):
  python scripts/scorer_build_cache.py --plan train --split train --matcher romav2_201_raw640 --out scorer/cache/train_v2raw
  python scripts/scorer_build_cache.py --plan train --split train --v2-checkpoint runs/geowarp/<run>/ckpt_step000500.pt --out scorer/cache/train_v2_<run>_s500

Composed recipes ("<local>+<kind>": a local violation, then a whole-picture move;
gconbench.scorer.plans.COMPOSED_TRAIN_COUNTS per source, a plan seed of its own), and the
DEV population of composed pairs with their wp-only twins (plans.dev_composed_plan, on the
split plans.DEV_COMPOSED_SPLITS names: dev, or val for HoliCity):
  python scripts/scorer_build_cache.py --plan train_composed --source hypersim --split train --seed 21 --out scorer/cache/train_composed_hypersim_<tag>
  python scripts/scorer_build_cache.py --plan train_composed --source hypersim --split val --seed 21 --n-scale 0.05 --out scorer/cache/val_composed_hypersim_<tag>
  python scripts/scorer_build_cache.py --plan dev_composed --source hypersim --split dev --dtype float32 --out scorer/cache/dev_composed_hypersim_<tag>
  python scripts/scorer_build_cache.py --plan dev_composed --source holicity --split val --dtype float32 --out scorer/cache/dev_composed_holicity_<tag>
A composed plan is built only behind its fit audit: the same command with --fit-audit (CPU,
no matcher) builds every composed pair without matching and writes <out>/fit_audit.json, how
far each direction's target fit lies from the drawn move. The build then drops every pair
above composed.FIT_TOL_REFPX with its twin before any matching (plans.composed_fit_filter),
writes them to plan.json (n_planned, dropped) and stores fit_dev_refpx in each pair's record.
The exact twin of every pair of a built composed cache (the same frame, move and start of B
without the violation; plans.composed_twin_plan), in the split of its pairs:
  python scripts/scorer_build_cache.py --plan train_composed_twins --source hypersim --split train --pairs scorer/cache/train_composed_hypersim_<tag> --out scorer/cache/train_twins_hypersim_<tag>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gconbench.scorer.builder import (
    MEASURED_BANDS,
    build_example,
    example_key,
    file_stem,
    get_source,
)
from gconbench.scorer.builder.recipes.composed import FIT_TOL_REFPX, fit_deviations
from gconbench.scorer.builder.sources.content_mix import CONTENT_SOURCES
from gconbench.scorer.cache import read_index, write_entry
from gconbench.scorer.homography import FIT_VERSION
from gconbench.scorer.maps import (
    MATCHERS,
    check_matcher,
    load_matcher,
    match_maps,
    register_v2_finetune,
    v2_info,
)
from gconbench.scorer.paths import runs_path
from gconbench.scorer.plans import (
    CAMERA_COUNTS,
    CAMERA_RECIPE,
    COMPOSED_TRAIN_COUNTS,
    CONTENT_TRAIN_COUNTS,
    DEV_COMPOSED_COUNTS,
    DEV_COMPOSED_SPLITS,
    HELDOUT_MASK_RECIPES,
    REAL_RELIGHT_COUNTS,
    REAL_TRAIN_COUNTS,
    camera_plan,
    composed_fit_filter,
    composed_twin_plan,
    content_plan,
    dev_composed_plan,
    every_item_plan,
    heldout_displacement_plan,
    heldout_plan,
    heldout_weak_plan,
    train_plan,
)
from gconbench.scorer.readout import CERT_THRESH, median_readout
from gconbench.utils import torch_state
from gconbench.utils.device import resolve_device

TRAIN_COUNTS = {"add_rect": 1500, "add_seamless": 1500, "relight": 1500, "identity": 300}
DISPLACE_COUNTS = {
    "stretch": 1500,
    "bend": 1500,
    "wp_shift": 400,
    "wp_zoom": 400,
    "wp_rotate": 400,
    "wp_tilt": 400,
}
MASK_COUNTS = {"remove": 1500, "duplicate": 1500, "move": 1500}
TRAIN_PLANS = {"train": TRAIN_COUNTS, "train_displace": DISPLACE_COUNTS, "train_mask": MASK_COUNTS}
TRAIN_SPLITS = ("train", "val")  # a training plan never reads DEV
PLANS = (
    *TRAIN_PLANS,
    "train_real",
    "train_content",
    "train_relights",
    "train_camera",
    "train_composed",
    "train_composed_twins",
    "heldout",
    "heldout_displace",
    "heldout_mask",
    "heldout_weak",
    "dev_camera",
    "dev_composed",
)
N_PREVIEW = 6
COMPOSED_PLANS = ("train_composed", "dev_composed")
FIT_AUDIT = "fit_audit.json"


def _identity(x):
    return x  # keep numpy arrays as they are (module level: Windows workers pickle it)


class _Examples(torch.utils.data.Dataset):
    def __init__(self, source, plan: list[dict], measured_band: str = "no_loss") -> None:
        self.source, self.plan, self.measured_band = source, plan, measured_band

    def __len__(self) -> int:
        return len(self.plan)

    def __getitem__(self, i: int):
        e = self.plan[i]
        t0 = time.time()
        ex = build_example(
            self.source,
            e["item"],
            e["recipe"],
            e["seed"],
            e["params"],
            measured_band=self.measured_band,
        )
        fit_dev = _composed_fit_dev(ex)
        if fit_dev is not None and not all(v <= FIT_TOL_REFPX for v in fit_dev):
            raise RuntimeError(
                f"{ex.recipe} on {ex.item}: target fit {fit_dev} ref-px off the drawn move, "
                f"above the fit tolerance {FIT_TOL_REFPX}; the fit audit of this cache does "
                "not belong to this plan or this code"
            )
        return {
            "entry": e,
            "stem": file_stem(ex.key, ex.recipe),
            "image_a": ex.image_a,
            "image_b": ex.image_b,
            "target_ab": ex.target_ab.as_uint8(),
            "target_ba": ex.target_ba.as_uint8(),
            "record": {
                "key": ex.key,
                "dataset": ex.dataset,
                "scene": ex.scene,
                "item": ex.item,
                "recipe": ex.recipe,
                "violation": ex.violation,
                "seed": ex.seed,
                "params": e["params"],
                "measured_band": self.measured_band,
                "fit_version": FIT_VERSION,
                "meta": ex.meta,
                "violated_ab": float(ex.target_ab.violated.mean()),
                "violated_ba": float(ex.target_ba.violated.mean()),
                "ignore_ab": float(ex.target_ab.ignore.mean()),
                "ignore_ba": float(ex.target_ba.ignore.mean()),
                **({} if fit_dev is None else {"fit_dev_refpx": list(fit_dev)}),
                "build_secs": time.time() - t0,
            },
        }


def _composed_fit_dev(ex) -> tuple[float, float] | None:
    """The fit deviations of a composed pair (composed.fit_deviations); None for a twin
    and for every other recipe."""
    if ex.meta.get("twin") is not False or "wp_homography_norm" not in ex.meta:
        return None
    return fit_deviations(ex.meta, ex.target_ab, ex.target_ba)


class _FitAudit(torch.utils.data.Dataset):
    """The composed pairs of a plan (not their twins), built without matching: how far
    each direction's target fit lies from the drawn move, and the delivered target."""

    def __init__(self, source, plan: list[dict], measured_band: str = "no_loss") -> None:
        self.source, self.measured_band = source, measured_band
        self.jobs = [(i, e) for i, e in enumerate(plan) if not e["params"].get("twin")]

    def __len__(self) -> int:
        return len(self.jobs)

    def __getitem__(self, j: int) -> dict:
        i, e = self.jobs[j]
        t0 = time.time()
        ex = build_example(
            self.source,
            e["item"],
            e["recipe"],
            e["seed"],
            e["params"],
            measured_band=self.measured_band,
        )
        return {
            "index": i,
            "item": e["item"],
            "scene": ex.scene,
            "recipe": e["recipe"],
            "fit_dev_refpx": list(fit_deviations(ex.meta, ex.target_ab, ex.target_ba)),
            "violated_ab": float(ex.target_ab.violated.mean()),
            "violated_ba": float(ex.target_ba.violated.mean()),
            "area_frac": ex.meta.get("area_frac"),
            "wp_kind": ex.meta["wp_kind"],
            "wp_size": ex.meta["wp_size"],
            "wp_move_refpx": ex.meta["wp_move_refpx"],
            "wp_kept": ex.meta.get("wp_kept"),
            "region_fallback": ex.meta.get("region_fallback"),
            "build_secs": time.time() - t0,
        }


def plan_sha256(plan: list[dict]) -> str:
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode("utf-8")).hexdigest()


def _deviations(plan: list[dict], pairs: list[dict]) -> list[tuple[float, float] | None]:
    devs: list[tuple[float, float] | None] = [None] * len(plan)
    for r in pairs:
        devs[r["index"]] = (r["fit_dev_refpx"][0], r["fit_dev_refpx"][1])
    return devs


def run_fit_audit(a, out: Path, source, plan: list[dict]) -> int:
    """``--fit-audit``: measure every composed pair of ``plan`` on the CPU (no matcher, no
    cache entry) and write ``<out>/fit_audit.json``; the build of the same plan reads it."""
    dl = torch.utils.data.DataLoader(
        _FitAudit(source, plan, a.measured_band),
        batch_size=None,
        num_workers=a.workers,
        collate_fn=_identity,
        persistent_workers=False,
    )
    t0 = time.time()
    pairs = []
    for n, row in enumerate(dl, 1):
        pairs.append(row)
        if n % 200 == 0 or n == len(dl):
            print(f"[fit-audit] {n}/{len(dl)} {(time.time() - t0) / n:.2f} s/pair", flush=True)
    pairs.sort(key=lambda r: r["index"])
    kept, dropped = composed_fit_filter(plan, _deviations(plan, pairs), FIT_TOL_REFPX)
    gone = {d["index"] for d in dropped}
    worst = [max(r["fit_dev_refpx"]) for r in pairs]
    worst_kept = [max(r["fit_dev_refpx"]) for r in pairs if r["index"] not in gone]
    audit = {
        "tol_refpx": FIT_TOL_REFPX,
        "fit_version": FIT_VERSION,
        "plan_sha256": plan_sha256(plan),
        "plan": a.plan,
        "source": a.source,
        "split": a.split,
        "seed": a.seed,
        "n_plan": len(plan),
        "n_pairs": len(pairs),
        "n_dropped_pairs": sum(d["reason"] == "fit" for d in dropped),
        "n_dropped_entries": len(dropped),
        "n_kept": len(kept),
        "max_dev_refpx": max(worst, default=None),
        "max_dev_kept_refpx": max(worst_kept, default=None),
        "secs": time.time() - t0,
        "pairs": pairs,
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / FIT_AUDIT).write_text(json.dumps(audit, indent=1), encoding="utf-8", newline="\n")
    print(
        f"[fit-audit] {out}: plan {len(plan)}, composed pairs {len(pairs)}, dropped pairs "
        f"{audit['n_dropped_pairs']} (entries {len(dropped)}), kept {len(kept)}, max deviation "
        f"{audit['max_dev_refpx']} ref-px, among the kept {audit['max_dev_kept_refpx']}",
        flush=True,
    )
    return 0


def load_fit_audit(out: Path, plan: list[dict]) -> list[tuple[float, float] | None]:
    """The deviations of ``<out>/fit_audit.json`` for ``plan``; refuses a missing audit and
    one of another plan, tolerance or fit version."""
    path = out / FIT_AUDIT
    if not path.is_file():
        raise SystemExit(
            f"{path} is missing: a composed plan is built only behind its fit audit "
            "(the same command with --fit-audit, on the CPU)"
        )
    audit = json.loads(path.read_text(encoding="utf-8"))
    if audit["plan_sha256"] != plan_sha256(plan):
        raise SystemExit(f"{path} is the fit audit of another plan; run --fit-audit again")
    if audit["tol_refpx"] != FIT_TOL_REFPX:
        raise SystemExit(f"{path} is a fit audit at another tolerance ({audit['tol_refpx']})")
    if audit["fit_version"] != FIT_VERSION:
        raise SystemExit(f"{path} is a fit audit of fit version {audit['fit_version']}")
    return _deviations(plan, audit["pairs"])


def _preview(out: Path, item: dict) -> None:
    a, b = item["image_a"], item["image_b"]
    h = 240
    w = round(a.shape[1] * h / a.shape[0])

    def small(x):
        return np.array(Image.fromarray(x).resize((w, h), Image.BILINEAR))

    def tgt(t):
        rgb = np.zeros((*t.shape, 3), np.uint8)
        rgb[t == 1] = (255, 60, 60)
        rgb[t == 255] = (90, 90, 90)
        return np.array(Image.fromarray(rgb).resize((w, h), Image.NEAREST))

    row = np.concatenate(
        [small(a), small(b), tgt(item["target_ab"]), tgt(item["target_ba"])], axis=1
    )
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(row).save(out / f"{item['stem']}.png")


def check_resume(
    plan_path: Path,
    plan: list[dict],
    measured_band: str,
    matcher: str | None = None,
    fit_version: int | None = None,
) -> None:
    """Refuse to add to a cache built from another plan, another band rule (a cache
    without the setting uses no_loss), another matcher tag (a cache from
    before the v2 tags is romav1_raw) or another version of the homography fit the
    targets rest on (a cache without a version uses version 1)."""
    if not plan_path.is_file():
        return
    old = json.loads(plan_path.read_text(encoding="utf-8"))
    if old["plan"] != plan:
        raise SystemExit(f"{plan_path} holds a different plan; use a new --out")
    if old["args"].get("measured_band", "no_loss") != measured_band:
        raise SystemExit(f"{plan_path} was built with another --measured-band; use a new --out")
    if matcher is not None:
        try:
            check_matcher(matcher, old["args"].get("matcher") or "romav1_raw", str(plan_path))
        except ValueError as exc:
            raise SystemExit(f"{exc}; use a new --out") from exc
    built = old["args"].get("fit_version", 1)
    if fit_version is not None and built != fit_version:
        raise SystemExit(
            f"{plan_path} was built with fit version {built}, the code is at {fit_version} "
            "(gconbench.scorer.homography.FIT_VERSION); use a new --out, or "
            "scripts/scorer_retarget_cache.py to give a built cache the current targets"
        )


def resolve_matcher(matcher: str | None, v2_checkpoint: str | None) -> str:
    """The matcher tag of a run: ``--matcher`` (default romav1_raw), or the tag of
    ``--v2-checkpoint`` (registered here, hashing its model weights). Both given must agree."""
    if v2_checkpoint is None:
        tag = matcher or "romav1_raw"
    else:
        tag = register_v2_finetune(v2_checkpoint)
        if matcher is not None and matcher != tag:
            raise SystemExit(f"--matcher {matcher} is not the tag of --v2-checkpoint ({tag})")
    if tag not in MATCHERS:
        raise SystemExit(f"unknown matcher tag {tag!r}; known: {sorted(MATCHERS)}")
    return tag


def _check_globals(when: str) -> None:
    got = torch_state.capture()
    if got != torch_state.DEFAULTS:
        raise SystemExit(f"torch global flags are not the defaults {when}: {got}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--plan", choices=PLANS, required=True)
    ap.add_argument("--source", default="hypersim")
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--matcher", help=f"default romav1_raw; known: {sorted(MATCHERS)}")
    ap.add_argument(
        "--v2-checkpoint",
        help="RoMa v2 fine-tune checkpoint; its tag (weights sha256, run, step) is the matcher",
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-scale", type=float, default=1.0, help="scale the train-plan counts")
    ap.add_argument("--frames-per-scene", type=int, default=6)
    ap.add_argument("--dtype", default="float16", choices=("float16", "float32"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", help="default: gconbench.utils.device.resolve_device()")
    ap.add_argument("--limit", type=int, help="first N plan entries only (smoke)")
    ap.add_argument(
        "--measured-band",
        default="no_loss",
        choices=MEASURED_BANDS,
        help="the band (0, 0.25) ref-px of measured truth (camera pairs): no loss (spec) "
        "or preserved",
    )
    ap.add_argument(
        "--fit-audit",
        action="store_true",
        help="composed plans, CPU only: measure how far each pair's target fit lies from its "
        "drawn move, write <out>/fit_audit.json and build nothing (the build needs this file)",
    )
    ap.add_argument(
        "--pairs",
        help="--plan train_composed_twins: the built composed cache whose pairs get their twins",
    )
    a = ap.parse_args(argv)
    if (a.pairs is not None) != (a.plan == "train_composed_twins"):
        raise SystemExit("--pairs goes with --plan train_composed_twins, and that plan needs it")
    if a.fit_audit and a.plan not in COMPOSED_PLANS:
        raise SystemExit(f"--fit-audit is for the composed plans {COMPOSED_PLANS} only")

    a.matcher = resolve_matcher(a.matcher, a.v2_checkpoint)
    out = runs_path(a.out)
    device = resolve_device(a.device)
    if a.plan == "train_real":
        if a.source not in REAL_TRAIN_COUNTS:
            raise SystemExit(f"--plan train_real has counts for {sorted(REAL_TRAIN_COUNTS)} only")
        train_counts = REAL_TRAIN_COUNTS[a.source]
    elif a.plan == "train_content":
        train_counts = CONTENT_TRAIN_COUNTS
    elif a.plan == "train_relights":
        if a.source not in REAL_RELIGHT_COUNTS:
            raise SystemExit(
                f"--plan train_relights has counts for {sorted(REAL_RELIGHT_COUNTS)} only"
            )
        train_counts = REAL_RELIGHT_COUNTS[a.source]
    elif a.plan == "train_composed":
        if a.source not in COMPOSED_TRAIN_COUNTS:
            raise SystemExit(
                f"--plan train_composed has counts for {sorted(COMPOSED_TRAIN_COUNTS)} only"
            )
        train_counts = COMPOSED_TRAIN_COUNTS[a.source]
    else:
        train_counts = TRAIN_PLANS.get(a.plan)
    # A content-mix source keeps its wrapped source's dataset name, so an example key does
    # not tell its examples from the plain ones: only its own plan, and never plan seed 0,
    # the seed of every cache built before it.
    if (a.source in CONTENT_SOURCES) != (a.plan == "train_content"):
        raise SystemExit(
            f"--plan train_content goes with the sources {sorted(CONTENT_SOURCES)} only"
        )
    # Composed plans draw the recipes of earlier plans again: with plan seed 0, the
    # seed of every cache built before them, an example could repeat an earlier key. The
    # composed recipes are new names, but they keep the rule: each new training
    # plan has a seed of its own.
    if a.plan in ("train_content", "train_relights", "train_composed") and a.seed == 0:
        raise SystemExit(f"--plan {a.plan} needs a plan seed of its own (--seed, not 0)")
    if a.plan == "dev_composed":
        if a.source not in DEV_COMPOSED_COUNTS:
            raise SystemExit(
                f"--plan dev_composed has counts for {sorted(DEV_COMPOSED_COUNTS)} only"
            )
        want = DEV_COMPOSED_SPLITS[a.source]
        if a.split != want:  # validation and selection only, never a training scene
            raise SystemExit(f"--plan dev_composed on {a.source} reads the {want} split")
    if a.plan == "train_camera" and a.source not in CAMERA_COUNTS:
        raise SystemExit(f"--plan train_camera has counts for {sorted(CAMERA_COUNTS)} only")
    is_training = train_counts is not None or a.plan in ("train_camera", "train_composed_twins")
    if is_training and a.split not in TRAIN_SPLITS:
        # DEV scenes are for validation and selection only (spec: Splits)
        raise SystemExit(f"a training plan reads the {TRAIN_SPLITS} splits, not {a.split!r}")
    source = get_source(a.source)(split=a.split)
    if train_counts is not None:
        counts = {k: max(1, round(v * a.n_scale)) for k, v in train_counts.items()}
        draw = content_plan if a.plan == "train_content" else train_plan
        plan = draw(source, counts, seed=a.seed)
    elif a.plan == "train_camera":
        counts = {CAMERA_RECIPE: max(1, round(CAMERA_COUNTS[a.source] * a.n_scale))}
        plan = camera_plan(source, counts[CAMERA_RECIPE], seed=a.seed)
    elif a.plan == "dev_camera":
        counts = None
        plan = every_item_plan(source)
    elif a.plan == "heldout":
        counts = None
        plan = heldout_plan(source, frames_per_scene=a.frames_per_scene, seed=a.seed)
    elif a.plan == "heldout_mask":
        counts = None
        plan = heldout_plan(
            source,
            frames_per_scene=a.frames_per_scene,
            seed=a.seed,
            recipes=HELDOUT_MASK_RECIPES,
        )
    elif a.plan == "heldout_weak":
        counts = None
        plan = heldout_weak_plan(source, frames_per_scene=a.frames_per_scene, seed=a.seed)
    elif a.plan == "train_composed_twins":
        pairs = read_index(runs_path(a.pairs))
        if {r["dataset"] for r in pairs} != {source.dataset}:
            raise SystemExit(f"--pairs {a.pairs} does not hold pairs of the source {a.source}")
        if {r.get("split") for r in pairs} != {a.split}:
            raise SystemExit(f"--pairs {a.pairs} was not built on the split {a.split}")
        try:
            plan = composed_twin_plan(pairs)
        except ValueError as exc:
            raise SystemExit(f"--pairs {a.pairs}: {exc}") from exc
        counts = {"twins": len(plan)}
    elif a.plan == "dev_composed":
        counts = {"composed": DEV_COMPOSED_COUNTS[a.source]}
        plan = dev_composed_plan(
            source,
            DEV_COMPOSED_COUNTS[a.source],
            frames_per_scene=a.frames_per_scene,
            seed=a.seed,
        )
    else:
        counts = None
        plan = heldout_displacement_plan(source, frames_per_scene=a.frames_per_scene, seed=a.seed)
    if a.limit:
        plan = plan[: a.limit]
    dropped = None
    if a.plan in COMPOSED_PLANS:
        # A pair whose target fit left the drawn move is never matched
        if a.fit_audit:
            return run_fit_audit(a, out, source, plan)
        n_planned = len(plan)
        plan, dropped = composed_fit_filter(plan, load_fit_audit(out, plan), FIT_TOL_REFPX)
        print(f"[cache] fit audit: planned {n_planned}, dropped {len(dropped)}", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    a.fit_version = FIT_VERSION
    spec = {
        "args": vars(a),
        "counts": counts,
        "n": len(plan),
        "plan": plan,
        "removed": source.removed,
    }
    if dropped is not None:
        spec.update(n_planned=n_planned, fit_tol_refpx=FIT_TOL_REFPX, dropped=dropped)
    plan_path = out / "plan.json"
    check_resume(plan_path, plan, a.measured_band, a.matcher, FIT_VERSION)
    plan_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")

    index = read_index(out)
    if index:
        try:
            check_matcher(a.matcher, (r.get("matcher") or "romav1_raw" for r in index), str(out))
        except ValueError as exc:
            raise SystemExit(f"{exc}; use a new --out") from exc
    done = {r["stem"] for r in index}
    todo = [
        e
        for e in plan
        if file_stem(
            example_key(source.dataset, e["item"], e["recipe"], e["seed"], e["params"]), e["recipe"]
        )
        not in done
    ]
    print(f"[cache] {out}: plan {len(plan)}, done {len(done)}, todo {len(todo)}", flush=True)
    if not todo:
        return 0

    _check_globals("before the matcher loads")
    model = load_matcher(a.matcher, device)
    _check_globals("after the matcher loaded")
    try:
        return _build(a, out, model, device, source, todo)
    finally:
        if hasattr(model, "close"):  # a v2 producer owns a worker process
            model.close()


def _build(a, out, model, device, source, todo) -> int:
    info = v2_info(a.matcher)

    dl = torch.utils.data.DataLoader(
        _Examples(source, todo, a.measured_band),
        batch_size=None,
        num_workers=a.workers,
        collate_fn=_identity,
        persistent_workers=False,
    )
    previews: dict[str, int] = {}
    t0 = time.time()
    for n, item in enumerate(dl, 1):
        t1 = time.time()
        maps = match_maps(model, item["image_a"], item["image_b"], device)
        med, cov_ab = median_readout(maps["disp_ab"], maps["cert_ab"])
        rec = dict(
            item["record"],
            matcher=a.matcher,
            **({"matcher_info": info.as_record()} if info is not None else {}),
            split=a.split,
            plan=a.plan,
            median_norm=med,
            coverage_ab=cov_ab,
            coverage_ba=float((maps["cert_ba"] > CERT_THRESH).mean()),
            match_secs=time.time() - t1,
        )
        write_entry(
            out, item["stem"], maps, item["target_ab"], item["target_ba"], rec, dtype=a.dtype
        )
        r = rec["recipe"]
        if previews.get(r, 0) < N_PREVIEW:
            previews[r] = previews.get(r, 0) + 1
            _preview(out / "_preview", item)
        if n % 50 == 0 or n == len(todo):
            el = time.time() - t0
            print(
                f"[cache] {n}/{len(todo)} {el / n:.2f} s/pair, eta {el / n * (len(todo) - n) / 60:.1f} min",
                flush=True,
            )
    _check_globals("after the dump")
    return 0


if __name__ == "__main__":
    sys.exit(main())
