"""Probe bridge for RoMa v2 GeoWarp checkpoints (train_geowarp_v2.py): the same DEV
instruments and statistics as scripts/geowarp_probe.py, with only the model swapped.

geowarp_probe.select_tasks / axes / report_manifest and roma_v1_probe.pair_stats
run unchanged; `V2AsV1Matcher` wraps one RoMaV2 and returns v1's (1, H, 2W, 4)
warp and (1, H, 2W) certainty (geowarp_v2_lib.v1_layout), with overlap =
sigmoid(confidence[..., 0]) as RoMaV2.match returns it.

Operating point: RoMaV2.match at lr --res (default: the checkpoint's training resolution, 640 for the base model), no
hr stage, bidirectional (BA runs the same weights and fills the *_ba columns),
native local correlation. --precise reproduces runs/roma_v2_probe's setting
(800/1280) for the one-off regression check against scores_v2top.csv.

v1 out-of-bounds handling: v1's match() zeroes certainty where the warp leaves
[-1, 1] and clamps the warp; v2's match() does neither. --v1-oob (DEFAULT ON)
applies v1's rule so v2-vs-r3 numbers differ only by the model; --no-v1-oob is
v2's native behaviour (what runs/roma_v2_probe scored). v2 vs v2base560 is fair
either way, as long as both rows use the same setting.

Runs in the Windows romav2 venv (torch 2.13 cu126, no fused kernel; pandas 3.0.3
and scipy 1.17.1 added 2026-10-12 with uv):
  external\\venvs\\romav2\\Scripts\\python.exe scripts\\geowarp_probe_v2.py --tag v2base560
  external\\venvs\\romav2\\Scripts\\python.exe scripts\\geowarp_probe_v2.py --tag geowarp_b_s0_s000500 ^
      --checkpoint runs\\geowarp\\geowarp_b_s0\\ckpt_step000500.pt
  # regression check vs the existing v2 scores (precise, v2-native OOB, 10 pairs):
  external\\venvs\\romav2\\Scripts\\python.exe scripts\\geowarp_probe_v2.py --tag v2precise_check ^
      --precise --no-v1-oob --limit 10 --compare runs\\roma_v2_probe\\scores_v2top.csv

Outputs go to runs/geowarp_v2/ (NOT runs/geowarp/, where v1 tags such as `base`
and `basev2` already exist and score() would silently skip their pair_ids):
probe_scores_{tag}.csv (+ a .meta.json sidecar; the probe refuses to append to a
CSV whose sidecar is missing or names a different backbone / checkpoint (path or
weights sha256, which survives --slim-old-ckpts) / model_kind (ck["model_kind"], default
"raw"; "ema" checkpoints keep the EMA weights in ck["model"]) / operating point incl. the
resolution). The guards are shared with the v1 probe (geowarp_probe_guards.py): --max-fail
defaults to 0, and a 0-byte or headerless CSV is new. Axis rows go to probe_log_v2.csv. Rank checkpoints with
  python scripts/geowarp_select.py --run geowarp_b_s0 --scores-subdir geowarp_v2 --ref-tag v2base560
(every step bootstrapped against the base v2 row; --extra would put the base in as a
candidate against the run's last step instead)
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")  # Windows: no triton
os.environ.setdefault("TORCH_HOME", str(Path(__file__).resolve().parents[1] / "external" / "cache"))

import argparse
import datetime as dt
import json
import sys

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "training"))

import geowarp_v2_lib as lib

import geowarp_probe as v1probe
import geowarp_probe_guards as guards
from roma_v1_probe import FIELDS, RUNS_ROOT, pair_stats, rows_from_manifest

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = RUNS_ROOT / "geowarp_v2"
STATS = ("disp_med_conf", "disp_wmean_ab", "disp_med_top25")
# `setting` carries the operating resolution (H_lr/W_lr, H_hr/W_hr); `model_kind` is
# "raw" or "ema" (ck["model"] holds the EMA weights for "ema"). Sidecars written before
# model_kind existed read as "raw".
META_KEYS = (
    "backbone",
    "checkpoint",
    "model_sha256",
    "model_kind",
    "setting",
    "v1_oob",
    "local_corr",
)


class V2AsV1Matcher:
    """One RoMaV2 behind v1's `match(im_a, im_b, device) -> (warp, certainty)`."""

    def __init__(self, model, *, res: int, precise: bool, v1_oob: bool):
        self.model = model
        self.v1_oob = v1_oob
        if precise:
            model.apply_setting("precise")  # lr 800, hr 1280, bidirectional
        else:
            model.apply_setting("base")
            model.H_lr = model.W_lr = res
            model.H_hr = model.W_hr = None
            model.bidirectional = True
            model.threshold = None
        self.setting = {
            "H_lr": model.H_lr,
            "W_lr": model.W_lr,
            "H_hr": model.H_hr,
            "W_hr": model.W_hr,
            "bidirectional": model.bidirectional,
            "threshold": model.threshold,
        }

    def match(self, im_a, im_b, device=None):
        p = self.model.match(im_a, im_b)
        return lib.v1_layout(
            p["warp_AB"], p["overlap_AB"], p["warp_BA"], p["overlap_BA"], v1_oob=self.v1_oob
        )


def check_meta(out_csv: Path, meta: dict) -> None:
    """Refuse to mix backbones / checkpoints / operating points in one CSV."""
    guards.check_meta(out_csv, meta, META_KEYS)


def score(matcher, tasks: list[dict], out_csv: Path, max_fail: int) -> None:
    """The shared failure budget and header guard (geowarp_probe_guards): default
    --max-fail 0 aborts on the first failure."""
    guards.score_pairs(matcher.match, tasks, out_csv, max_fail, fields=FIELDS, stats_fn=pair_stats)


def compare(out_csv: Path, ref_csv: Path) -> None:
    a = pd.read_csv(out_csv).set_index("pair_id")
    b = pd.read_csv(ref_csv).set_index("pair_id")
    common = a.index.intersection(b.index)
    cols = [
        c
        for c in (
            "disp_wmean_ab",
            "disp_mean_ab",
            "disp_med_ab",
            "disp_med_conf",
            "coverage_ab",
            "nonrigid_ab",
            "disp_med_top25",
            "disp_med_top50",
            "disp_med_top75",
            "disp_p90_conf",
        )
        if c in a.columns and c in b.columns
    ]
    print(f"\n=== compare vs {ref_csv} on {len(common)} common pairs ===")
    for c in cols:
        d = (
            pd.to_numeric(a.loc[common, c], errors="coerce")
            - pd.to_numeric(b.loc[common, c], errors="coerce")
        ).abs()
        print(f"  {c:16s} max |diff| = {d.max():.3g}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--checkpoint", default=None, help="v2 GeoWarp ckpt; default = base romav2")
    ap.add_argument(
        "--res",
        type=int,
        default=None,
        help="operating resolution; default = the checkpoint's training resolution "
        f"({guards.BASE_PROBE_RES} for the base model). A value that differs from the "
        "checkpoint's is refused unless --allow-res-mismatch",
    )
    ap.add_argument("--allow-res-mismatch", action="store_true")
    ap.add_argument("--precise", action="store_true", help="romav2 'precise' (800/1280)")
    ap.add_argument("--v1-oob", dest="v1_oob", action="store_true", default=True)
    ap.add_argument("--no-v1-oob", dest="v1_oob", action="store_false")
    ap.add_argument("--full", action="store_true", help="INCLUDES the FINAL ladder half")
    ap.add_argument("--dev-full", action="store_true")
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N tasks")
    ap.add_argument("--compare", default=None, help="print max |diff| vs another score CSV")
    ap.add_argument("--max-fail", type=int, default=0)
    args = ap.parse_args()
    if args.res is not None and args.res % 16:
        raise SystemExit("--res must be a multiple of 16")
    os.chdir(REPO)  # select_tasks reads configs/qc/... relative to the repo root

    lib.verify_base_weights()
    corr = lib.set_local_corr("native")
    flags = lib.pin_torch_flags(cudnn_tf32=True)
    model = lib.build_romav2(setting="base", compile=False)
    steps, model_sha, model_kind, train_res = None, None, "raw", None
    if args.checkpoint:
        ck_path = Path(args.checkpoint)
        ck = torch.load(ck_path, map_location="cpu", weights_only=True)
        # Hash the WEIGHTS, not the file: --slim-old-ckpts rewrites older ckpts
        # without optimizer state (new file sha256, same weights), and a retry or
        # a later re-score under the same tag must still match the sidecar.
        model_sha = lib.state_dict_sha256(ck["model"])
        lib.load_v2_weights(model, ck)  # strict on everything but f.*
        steps = ck.get("steps")
        model_kind = ck.get("model_kind", "raw")
        train_res = ck.get("train_res")
        print(
            f"loaded {ck_path} (steps={steps}, trained at {ck.get('train_res')}, "
            f"kernel {ck.get('local_corr')}); all non-f.* keys strict-matched",
            flush=True,
        )
    model.eval()
    args.res = guards.resolve_probe_res(args.res, train_res, args.allow_res_mismatch)
    print(f"probe resolution {args.res}", flush=True)
    matcher = V2AsV1Matcher(model, res=args.res, precise=args.precise, v1_oob=args.v1_oob)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / f"probe_scores_{args.tag}.csv"
    meta = {
        "backbone": lib.BASE_TAG,
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "model_sha256": model_sha,
        "model_kind": model_kind,
        "setting": matcher.setting,
        "v1_oob": args.v1_oob,
        "local_corr": corr,
        "torch": str(torch.__version__),
        "torch_flags": flags,
    }
    check_meta(out_csv, meta)
    print(f"probe setting {json.dumps(meta)}", flush=True)

    if args.manifest:
        mpath = Path(args.manifest)
        tasks = list(rows_from_manifest(mpath, mpath.parent.name))[: args.limit]
        score(matcher, tasks, out_csv, args.max_fail)
        return v1probe.report_manifest(pd.read_csv(out_csv), args.tag)
    tasks = v1probe.select_tasks(args.full, dev_full=args.dev_full)[: args.limit]
    score(matcher, tasks, out_csv, args.max_fail)
    if args.compare:
        compare(out_csv, Path(args.compare))
    if args.limit is not None:
        print("--limit: partial set, no axis rows written", flush=True)
        return 0

    sc = pd.read_csv(out_csv)
    rows = v1probe.axes(sc, STATS)
    now = dt.datetime.now().isoformat(timespec="seconds")
    for r in rows:
        r.update(
            {
                "tag": args.tag,
                "checkpoint": args.checkpoint or f"base_{lib.BASE_TAG}",
                "steps": steps,
                "scored_at": now,
                "dev_subset": not (args.full or args.dev_full),
                "res": matcher.setting["H_lr"],
                "hr": matcher.setting["H_hr"],
                "v1_oob": args.v1_oob,
                "local_corr": corr,
                "cudnn_tf32": flags["cudnn_allow_tf32"],
                "matmul_precision": flags["matmul_precision"],
            }
        )
    log = OUT_DIR / "probe_log_v2.csv"
    df = pd.DataFrame(rows)
    df.to_csv(log, mode="a", header=not log.is_file(), index=False)
    pd.set_option("display.width", 220)
    print(
        f"\n=== {args.tag} on the benchmark axes (v2; compare against the v2base{args.res} "
        f"row, not v1's BASELINE) ==="
    )
    print(
        df.set_index("statistic")[
            ["illum_rho", "fp_rate", "rho_flow", "rho_flow_20px", "mdgc_relight", "mdgc_albedo"]
        ].to_string()
    )
    print(f"\nappended to {log}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
