"""Saved HoliCity rho-flow row per RoMa v2 checkpoint, plus the helpers the two
selection readers (geowarp_round_rule.py, geowarp_step_rule.py) share.

Input: the score CSV that `geowarp_probe_v2.py --manifest runs/holicity_warp/manifest.jsonl
--tag <HOLICITY_TAG>` writes to runs/geowarp_v2/probe_scores_<HOLICITY_TAG>.csv (+ sidecar).
Use a tag distinct from the DEV tag: both land in the same directory. Default
HOLICITY_TAG = <tag>_hw.

Definition: rho-flow = Spearman(score, warp_magnitude) over the negatives with
flow_target > 0, NO hole filter, on both readouts (disp_med_conf, disp_med_top25); the
1-20 px band is the same set restricted to warp_magnitude <= 20 (0.5 px rung included).
The row set comes from geowarp_select.rho_flow with its hole filter neutralised.

  python scripts/geowarp_v2_holicity_row.py --tag geowarp_v2_a_s0_s006000
Appends two rows (one per readout) to runs/geowarp_v2/holicity_rho_v2.csv; refuses a tag
that already has rows, a score file without a sidecar, a resolution other than --res
(default 640), a CSV whose `run` column is not holicity_warp, a CSV whose pair_ids differ
from the manifest (--manifest, default <runs-root>/holicity_warp/manifest.jsonl; a partial
probe), and a HoliCity sidecar whose checkpoint identity (backbone, checkpoint,
model_sha256, model_kind) differs from the DEV tag's sidecar.

Reference tag for the readers: the untrained romav2 2.0.1 at 640 (v201base640), identified
by its sidecar (backbone romav2_2.0.1, no checkpoint, no model_sha256), never by its tag.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geowarp_select as gs

READOUTS = ("disp_med_conf", "disp_med_top25")
HOLICITY_RUN = "holicity_warp"
ROW_FILE = "holicity_rho_v2.csv"
BAND = 20
STRIDE = 500


def tag_of(run: str, step: int) -> str:
    return f"{run}_s{step:06d}"


def unfiltered(sc: pd.DataFrame) -> pd.DataFrame:
    """Copy whose hole_frac_base is 0, so geowarp_select.rho_flow's hole filter keeps all."""
    return sc.assign(hole_frac_base=0.0)


def numeric(sc: pd.DataFrame) -> pd.DataFrame:
    sc = sc.copy()
    for c in ("warp_magnitude", "flow_target", "hole_frac_base"):
        if c in sc.columns:
            sc[c] = pd.to_numeric(sc[c], errors="coerce")
    return sc


def abs_rho(sc: pd.DataFrame, col: str, band: float | None = None, hole_filter: bool = False):
    """(rho, n): Spearman over geowarp_select.rho_flow's rows, hole filter optional. As in
    probe_log (geowarp_probe.axes) no row is dropped: a NaN readout on any of the rows makes
    the statistic NaN."""
    neg = gs.rho_flow(sc if hole_filter else unfiltered(sc), band)
    if len(neg) < 10 or neg[col].isna().any():
        return float("nan"), len(neg)
    return float(spearmanr(neg[col], neg.warp_magnitude).statistic), len(neg)


def read_meta(tag: str, root: str, subdir: str) -> dict:
    p = os.path.join(root, subdir, f"probe_scores_{tag}.meta.json")
    if not os.path.isfile(p):
        raise SystemExit(f"{tag}: no sidecar {p}; copy the .meta.json with the score CSV")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def require_tags(tags, root: str, subdir: str, res: int, kind: str | None = None) -> None:
    """Every tag has a score CSV, a sidecar, setting.H_lr == res and (if kind) model_kind."""
    for t in tags:
        csv = os.path.join(root, subdir, f"probe_scores_{t}.csv")
        if not os.path.isfile(csv):
            raise SystemExit(f"missing score file {csv}")
        meta = read_meta(t, root, subdir)
        got = meta.get("setting", {}).get("H_lr")
        if got != res:
            raise SystemExit(f"resolution mismatch: {t} was probed at {got}, expected {res}")
        if kind and meta.get("model_kind", "raw") != kind:
            raise SystemExit(
                f"{t}: model_kind {meta.get('model_kind', 'raw')!r}, expected {kind!r}"
            )


REF_BACKBONE = "romav2_2.0.1"
IDENT = ("backbone", "checkpoint", "model_sha256", "model_kind")


def require_reference(tag: str, root: str, subdir: str, res: int) -> None:
    """The reference is untrained romav2 2.0.1 at `res`, judged by its
    sidecar (not its tag): backbone romav2_2.0.1, no checkpoint, no model_sha256."""
    require_tags([tag], root, subdir, res)
    m = read_meta(tag, root, subdir)
    if m.get("backbone") != REF_BACKBONE or m.get("checkpoint") or m.get("model_sha256"):
        raise SystemExit(
            f"{tag} is not the untrained {REF_BACKBONE} reference (sidecar backbone "
            f"{m.get('backbone')!r}, checkpoint {m.get('checkpoint')!r}, "
            f"model_sha256 {m.get('model_sha256')!r})"
        )


def norm(v):
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def identity(meta: dict) -> dict:
    return {k: norm(meta.get(k, "raw" if k == "model_kind" else None)) for k in IDENT}


def check_row(row: pd.Series, meta: dict, res: int) -> None:
    """A saved HoliCity row must describe the same checkpoint, kind and resolution as the
    DEV sidecar it is paired with."""
    if int(row.res) != res:
        raise SystemExit(f"{row.tag}: HoliCity row res {row.res}, expected {res}")
    want = identity(meta)
    got = {k: norm(row.get(k)) for k in IDENT}
    if got != want:
        raise SystemExit(f"{row.tag}: HoliCity row identity {got} != DEV sidecar {want}")


def objective_of(tag: str, root: str, subdir: str) -> str:
    """Training objective of a run's checkpoint: the sidecar's `objective` if present,
    else the recipe stored in the checkpoint the sidecar names."""
    meta = read_meta(tag, root, subdir)
    if meta.get("objective"):
        return meta["objective"]
    ck = meta.get("checkpoint")
    if not ck or not os.path.isfile(ck):
        raise SystemExit(
            f"{tag}: objective unknown (no sidecar objective, checkpoint {ck!r} absent)"
        )
    import torch

    rec = torch.load(ck, map_location="cpu", weights_only=True, mmap=True).get("recipe", {})
    if "objective" not in rec:
        raise SystemExit(f"{tag}: checkpoint {ck} has no recipe objective")
    return rec["objective"]


def manifest_ids(path: str) -> set[str]:
    with open(path, encoding="utf-8") as fh:
        return {json.loads(line)["pair_id"] for line in fh if line.strip()}


def compare_table(run, root, subdir, ref_tag, stat, seed, steps) -> pd.DataFrame:
    """geowarp_select.compare's table for `run` over ALL its steps (its own seeding, so a
    step's numbers equal `geowarp_select.py --run RUN --ref-tag REF --seed SEED` exactly),
    restricted to the required steps; absent steps are refused."""
    ns = gs.parse_args(
        ["--run", run, "--runs-root", root, "--scores-subdir", subdir, "--ref-tag", ref_tag,
         "--statistic", stat, "--seed", str(seed), "--strict-pairs"]
    )  # fmt: skip
    _, _, df = gs.compare(ns)
    need = [tag_of(run, s) for s in steps]
    absent = [t for t in need if t not in df.index]
    if absent:
        raise SystemExit(f"{run}: no compared row for {absent} (checkpoint file absent?)")
    return df.loc[need]


def make_rows(tag: str, htag: str, root: str, subdir: str, res: int, manifest: str) -> pd.DataFrame:
    require_tags([tag, htag], root, subdir, res)
    dev, hol = read_meta(tag, root, subdir), read_meta(htag, root, subdir)
    if identity(dev) != identity(hol):
        raise SystemExit(
            f"{htag}: HoliCity sidecar identity {identity(hol)} != DEV sidecar of {tag} "
            f"{identity(dev)}"
        )
    sc = gs.load(htag, root, subdir)
    if "run" not in sc.columns or (sc.run != HOLICITY_RUN).any():
        raise SystemExit(f"{htag}: not a {HOLICITY_RUN} score file (run column)")
    want = manifest_ids(manifest)
    if set(sc.index) != want:
        raise SystemExit(
            f"{htag}: {len(sc)} scored pairs vs {len(want)} in {manifest} "
            f"({len(want - set(sc.index))} missing, {len(set(sc.index) - want)} extra); partial probe"
        )
    sc = numeric(sc)
    anchors = sc[(sc.polarity == "negative") & (sc.flow_target == 0)]
    rows = []
    for col in READOUTS:
        if col not in sc.columns:
            raise SystemExit(f"{htag}: no column {col}")
        rho, n = abs_rho(sc, col)
        rho_b, n_b = abs_rho(sc, col, BAND)
        a = anchors[col].dropna()
        rows.append(
            {
                "tag": tag,
                "holicity_tag": htag,
                "res": res,
                **identity(hol),
                "statistic": col,
                "n_neg": n,
                "rho_flow": rho,
                "n_band": n_b,
                "rho_flow_20px": rho_b,
                "n_anchor": len(a),
                "anchor_med": float(a.median()) if len(a) else np.nan,
                "anchor_p95": float(a.quantile(0.95)) if len(a) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def read_row(path: str, tag: str, col: str) -> pd.Series:
    """The saved row of (tag, readout); SystemExit when the file or the row is absent."""
    if not os.path.isfile(path):
        raise SystemExit(f"no HoliCity row file {path}; run geowarp_v2_holicity_row.py per tag")
    df = pd.read_csv(path)
    m = df[(df.tag == tag) & (df.statistic == col)]
    if len(m) != 1:
        raise SystemExit(f"{path}: {len(m)} rows for ({tag}, {col}); need exactly 1")
    return m.iloc[0]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--tag", required=True, help="the DEV tag of the checkpoint (row key)")
    ap.add_argument("--holicity-tag", default=None, help="default <tag>_hw")
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--scores-subdir", default="geowarp_v2")
    ap.add_argument("--res", type=int, default=640)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--out", default=None, help=f"default <runs-root>/<subdir>/{ROW_FILE}")
    a = ap.parse_args(argv)
    out = a.out or os.path.join(a.runs_root, a.scores_subdir, ROW_FILE)
    manifest = a.manifest or os.path.join(a.runs_root, "holicity_warp", "manifest.jsonl")
    rows = make_rows(
        a.tag, a.holicity_tag or f"{a.tag}_hw", a.runs_root, a.scores_subdir, a.res, manifest
    )
    if os.path.isfile(out) and (pd.read_csv(out).tag == a.tag).any():
        raise SystemExit(f"{out} already has rows for {a.tag}; refusing to duplicate")
    rows.to_csv(out, mode="a", header=not os.path.isfile(out), index=False)
    pd.set_option("display.width", 220)
    print(rows.drop(columns=["holicity_tag"]).round(6).to_string(index=False))
    print(f"appended to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
