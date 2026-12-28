"""Spike-in battery on real edits.

Construction-independent sufficiency test for the frozen metric: for real
(I_in, I_out) edit pairs, a small KNOWN warp resampled into I_out must raise
the score by about its own magnitude (sensitivity on the deployment
distribution), and a strong PURE recolor of I_out must not raise it
(invariance). Three spike families:

  global   translation ladder (1/2/4/8/16 ref-px), rotation, isotropic scale;
  local    Gaussian-bump displacement (peak 4/8/16 ref-px, ~15% radius): the
           known blind spot of a median statistic; read the tail columns;
  recolor  hue rotation 120 deg, channel permutation, strong per-channel
           gamma+gain: geometry-identical by construction.

Units: 1 ref-px = the length of one pixel in a 512x512 image = 1/256 of RoMa's
normalized coordinate unit. Score deltas convert via refpx = normalized * 256.
Injected-field statistics are computed exactly from the constructed field, so
measured deltas are compared against injected magnitudes in the same units.

The default --population dev_debug selects at most 20 Multi-Illumination edits for
development. The single evaluation with --population quoted --manifest <path>
requires a fresh population and refuses multilum_test.

Usage (main venv, GPU):
  python scripts/geowarp_spikein.py --tag r2_s8000 \
      --checkpoint runs/geowarp/geowarp_r2/ckpt_step008000.pt
Scores: runs/geowarp/spikein_{tag}.csv (resumable); summary printed + saved.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

REFPX = 512.0  # ref-px convention: px in a 512x512 image; normalized*256
TRANSLATE_LEVELS = (1.0, 2.0, 4.0, 8.0, 16.0)
ROTATE_DEGS = (0.5, 2.0)
SCALE_FACTORS = (1.02, 1.05)
LOCAL_LEVELS = (4.0, 8.0, 16.0)
LOCAL_SIGMA_FRAC = 0.15  # bump sigma as fraction of min(H, W)

STAT_KEYS = [
    "disp_wmean_ab",
    "disp_mean_ab",
    "disp_med_ab",
    "disp_med_conf",
    "coverage_ab",
    "nonrigid_ab",
    "disp_med_conf_ba",
    "coverage_ba",
    "disp_med_top25",
    "disp_med_top50",
    "disp_med_top75",
    "disp_p90_conf",
    "disp_frac_1px",
    "disp_frac_3px",
    "disp_med_simres",
]
FIELDS = [
    "pair_id",
    "spike_id",
    "family",
    "population",
    "provider",
    "preset",
    "category",
    "scene",
    "params",
    "inj_med_refpx",
    "inj_mean_refpx",
    "inj_p90_refpx",
    "inj_frac_gt1refpx",
    "inj_frac_gt3refpx",
    *STAT_KEYS,
    "secs",
]


@dataclass
class Spike:
    spike_id: str
    family: str  # none | global | local | recolor
    params: dict


def battery(pair_id: str) -> list[Spike]:
    """Deterministic battery for one pair; directions/centers seeded by pair_id."""
    rng = np.random.default_rng(int(pair_id, 16) % 2**32)
    theta = float(rng.uniform(0.0, 2.0 * np.pi))
    local_theta = float(rng.uniform(0.0, 2.0 * np.pi))
    bump_c = rng.uniform(0.25, 0.75, size=2)  # relative (x, y), away from borders
    spikes = [Spike("baseline", "none", {})]
    for lvl in TRANSLATE_LEVELS:
        spikes.append(
            Spike(
                f"translate_{lvl:04.1f}",
                "global",
                {"kind": "translate", "level": lvl, "theta": theta},
            )
        )
    for deg in ROTATE_DEGS:
        spikes.append(Spike(f"rotate_{deg:.1f}", "global", {"kind": "rotate", "deg": deg}))
    for s in SCALE_FACTORS:
        spikes.append(Spike(f"scale_{s:.2f}", "global", {"kind": "scale", "s": s}))
    for lvl in LOCAL_LEVELS:
        spikes.append(
            Spike(
                f"local_{lvl:04.1f}",
                "local",
                {
                    "kind": "bump",
                    "level": lvl,
                    "theta": local_theta,
                    "cx": float(bump_c[0]),
                    "cy": float(bump_c[1]),
                },
            )
        )
    for rid in ("hue120", "chanswap", "gammagain"):
        spikes.append(Spike(f"recolor_{rid}", "recolor", {"kind": rid}))
    return spikes


def _ref_dir_to_native(level: float, theta: float, w: int, h: int) -> tuple[float, float]:
    """Displacement of |level| ref-px along theta, as native-px components."""
    return level * np.cos(theta) * w / REFPX, level * np.sin(theta) * h / REFPX


def forward_field(spike: Spike, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact forward displacement (dx, dy) in native px, per output pixel."""
    p = spike.params
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    if spike.family == "none" or spike.family == "recolor":
        z = np.zeros((h, w), dtype=np.float32)
        return z, z.copy()
    if p["kind"] == "translate":
        dx, dy = _ref_dir_to_native(p["level"], p["theta"], w, h)
        return np.full((h, w), dx, np.float32), np.full((h, w), dy, np.float32)
    if p["kind"] == "rotate":
        a = np.float32(np.deg2rad(p["deg"]))
        rx, ry = xs - cx, ys - cy
        return (rx * np.cos(a) - ry * np.sin(a) - rx, rx * np.sin(a) + ry * np.cos(a) - ry)
    if p["kind"] == "scale":
        s = np.float32(p["s"])
        return (xs - cx) * (s - 1.0), (ys - cy) * (s - 1.0)
    if p["kind"] == "bump":
        dx0, dy0 = _ref_dir_to_native(p["level"], p["theta"], w, h)
        sigma = LOCAL_SIGMA_FRAC * min(w, h)
        bx, by = p["cx"] * (w - 1), p["cy"] * (h - 1)
        env = np.exp(-((xs - bx) ** 2 + (ys - by) ** 2) / (2.0 * sigma**2)).astype(np.float32)
        return env * np.float32(dx0), env * np.float32(dy0)
    raise ValueError(f"unknown spike kind: {p}")


def field_stats(dx: np.ndarray, dy: np.ndarray, w: int, h: int) -> dict:
    """Injected magnitudes in ref-px (native components rescaled per axis)."""
    mag = np.sqrt((dx * REFPX / w) ** 2 + (dy * REFPX / h) ** 2)
    return {
        "inj_med_refpx": f"{float(np.median(mag)):.4f}",
        "inj_mean_refpx": f"{float(mag.mean()):.4f}",
        "inj_p90_refpx": f"{float(np.percentile(mag, 90)):.4f}",
        "inj_frac_gt1refpx": f"{float((mag > 1.0).mean()):.4f}",
        "inj_frac_gt3refpx": f"{float((mag > 3.0).mean()):.4f}",
    }


def apply_spike(img: np.ndarray, spike: Spike) -> np.ndarray:
    """Return I_out with the spike resampled/recolored in. img: HxWx3 uint8 RGB."""
    h, w = img.shape[:2]
    p = spike.params
    if spike.family == "none":
        return img
    if spike.family == "recolor":
        if p["kind"] == "hue120":
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV_FULL)
            hsv[..., 0] = (hsv[..., 0].astype(np.int16) + 85) % 256
            return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB_FULL)
        if p["kind"] == "chanswap":
            return img[..., [1, 2, 0]].copy()
        if p["kind"] == "gammagain":
            gammas, gains = (0.6, 1.0, 1.6), (1.15, 0.90, 1.10)
            out = np.empty_like(img)
            for c in range(3):
                lut = np.clip(
                    255.0 * gains[c] * (np.arange(256) / 255.0) ** gammas[c], 0, 255
                ).astype(np.uint8)
                out[..., c] = lut[img[..., c]]
            return out
        raise ValueError(f"unknown recolor: {p}")
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    if p["kind"] == "translate":
        dx, dy = _ref_dir_to_native(p["level"], p["theta"], w, h)
        map_x, map_y = xs - np.float32(dx), ys - np.float32(dy)
    elif p["kind"] == "rotate":  # exact inverse: rotate by -deg
        a = np.float32(np.deg2rad(p["deg"]))
        rx, ry = xs - cx, ys - cy
        map_x = rx * np.cos(a) + ry * np.sin(a) + cx
        map_y = -rx * np.sin(a) + ry * np.cos(a) + cy
    elif p["kind"] == "scale":  # exact inverse: divide by s
        s = np.float32(p["s"])
        map_x, map_y = (xs - cx) / s + cx, (ys - cy) / s + cy
    elif p["kind"] == "bump":  # backward approximation, error O(|d| * |grad d|)
        dx, dy = forward_field(spike, w, h)
        map_x, map_y = xs - dx, ys - dy
    else:
        raise ValueError(f"unknown warp: {p}")
    return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)


def provider_of(out_path: Path) -> str:
    parts = list(out_path.parts)
    return parts[parts.index("generated") + 1] if "generated" in parts else ""


def select_dev_edits(limit: int) -> list[dict]:
    """<= limit valid DEV multilum edits, deterministic round-robin by provider."""
    from roma_v1_probe import RUNS_ROOT, rows_from_manifest

    bad = set(
        json.loads(Path("configs/qc/multilum_test_invalid.json").read_text(encoding="utf-8"))[
            "cells"
        ].keys()
    )
    edits = [
        t
        for t in rows_from_manifest(RUNS_ROOT / "multilum_test" / "manifest.jsonl", "multilum_test")
        if t["pair_kind"] == "model_edit" and t["pair_id"] not in bad
    ]
    by_prov: dict[str, list[dict]] = {}
    for t in sorted(edits, key=lambda t: t["pair_id"]):
        by_prov.setdefault(provider_of(t["_out"]), []).append(t)
    picked, i = [], 0
    while len(picked) < limit and any(by_prov.values()):
        for prov in sorted(by_prov):
            if by_prov[prov] and len(picked) < limit:
                picked.append(by_prov[prov].pop(0))
        i += 1
    return picked


def select_quoted(manifest: Path) -> list[dict]:
    from roma_v1_probe import rows_from_manifest

    rows = [
        t
        for t in rows_from_manifest(manifest, manifest.parent.name)
        if t["pair_kind"] == "model_edit"
    ]
    return sorted(rows, key=lambda t: t["pair_id"])


def load_model(checkpoint: str | None, device: str):
    import torch
    from romatch import roma_indoor

    model = roma_indoor(device=device)
    model.upsample_preds = False  # coarse warp, matches the shipped metric wrapper
    if checkpoint:
        ck = torch.load(checkpoint, map_location=device, weights_only=True)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model.load_state_dict(sd, strict=True)
        print(f"loaded {checkpoint}; all keys strict-matched", flush=True)
    model.eval()
    return model


def run_battery(model, tasks: list[dict], out_csv: Path, device: str, population: str) -> None:
    import torch
    from PIL import Image

    from roma_v1_probe import pair_stats

    done: set[tuple[str, str]] = set()
    if out_csv.is_file():
        with out_csv.open(newline="", encoding="utf-8") as fh:
            done = {(r["pair_id"], r["spike_id"]) for r in csv.DictReader(fh)}
    new_file = not out_csv.is_file()
    with out_csv.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for t in tasks:
            spikes = [s for s in battery(t["pair_id"]) if (t["pair_id"], s.spike_id) not in done]
            if not spikes:
                continue
            im_in = Image.open(t["_in"]).convert("RGB")
            out_np = np.asarray(Image.open(t["_out"]).convert("RGB"))
            h, w = out_np.shape[:2]
            for s in spikes:
                t0 = time.time()
                try:
                    spiked = Image.fromarray(apply_spike(out_np, s))
                    with torch.no_grad():
                        warp, cert = model.match(im_in, spiked, device=device)
                except Exception as exc:
                    print(
                        f"FAIL {t['pair_id']}/{s.spike_id}: {type(exc).__name__}: {exc}", flush=True
                    )
                    continue
                row = {
                    "pair_id": t["pair_id"],
                    "spike_id": s.spike_id,
                    "family": s.family,
                    "population": population,
                    "provider": provider_of(t["_out"]),
                    "preset": t["preset"],
                    "category": t["category"],
                    "scene": t["scene"],
                    "params": json.dumps(s.params, sort_keys=True),
                }
                row.update(field_stats(*forward_field(s, w, h), w, h))
                row.update(pair_stats(warp, cert))
                row["secs"] = f"{time.time() - t0:.2f}"
                writer.writerow(row)
            fh.flush()
            print(f"{t['pair_id']} done ({len(spikes)} cells)", flush=True)


def summarize(out_csv: Path, summary_csv: Path) -> None:
    import pandas as pd

    df = pd.read_csv(out_csv)
    num = ["inj_med_refpx", "inj_p90_refpx", "inj_frac_gt1refpx", *STAT_KEYS[:-1]]
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    base = (
        df[df.spike_id == "baseline"]
        .set_index("pair_id")[["disp_med_conf", "disp_p90_conf", "disp_frac_3px", "coverage_ab"]]
        .rename(columns=lambda c: c + "_base")
    )
    sp = df[df.spike_id != "baseline"].join(base, on="pair_id")
    sp["d_med_refpx"] = (sp.disp_med_conf - sp.disp_med_conf_base) * (REFPX / 2)
    sp["d_p90_refpx"] = (sp.disp_p90_conf - sp.disp_p90_conf_base) * (REFPX / 2)
    sp["d_frac3px"] = sp.disp_frac_3px - sp.disp_frac_3px_base
    sp["d_coverage"] = sp.coverage_ab - sp.coverage_ab_base
    g = (
        sp.groupby("spike_id")
        .agg(
            n=("pair_id", "size"),
            family=("family", "first"),
            inj_med=("inj_med_refpx", "median"),
            inj_p90=("inj_p90_refpx", "median"),
            d_med_refpx=("d_med_refpx", "median"),
            d_med_max=("d_med_refpx", "max"),
            d_p90_refpx=("d_p90_refpx", "median"),
            d_frac3px=("d_frac3px", "median"),
            d_coverage=("d_coverage", "median"),
        )
        .round(3)
        .sort_values(["family", "inj_med"])
    )
    g.to_csv(summary_csv)
    pd.set_option("display.width", 200)
    print(
        "\n=== spike-in summary (ref-px = px in a 512px image; deltas vs "
        "each pair's own baseline; medians over pairs) ==="
    )
    print(g.to_string())
    print(
        f"\nexpectations: global d_med_refpx ~= inj_med; recolor d_med_refpx ~= 0;"
        f"\nlocal: d_med may stay ~0 (median blindness), d_p90/d_frac3px must move."
        f"\nsummary written to {summary_csv}",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--checkpoint", default=None, help="training ckpt (.pt); default = base")
    ap.add_argument("--population", choices=("dev_debug", "quoted"), default="dev_debug")
    ap.add_argument(
        "--manifest",
        default=None,
        help="quoted population manifest (required for --population quoted)",
    )
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    from roma_v1_probe import RUNS_ROOT

    if args.population == "dev_debug":
        limit = min(args.limit, 20)  # firewall: tool debugging only
        tasks = select_dev_edits(limit)
        out_csv = RUNS_ROOT / "geowarp" / f"spikein_{args.tag}.csv"
    else:
        if not args.manifest:
            ap.error("--population quoted requires --manifest")
        mp = Path(args.manifest)
        if "multilum_test" in str(mp).replace("\\", "/"):
            ap.error("quoted battery must run on a FRESH population, not multilum_test")
        print("*** QUOTED RUN: final-tier, single shot (plan par. 3) ***", flush=True)
        tasks = select_quoted(mp)
        out_csv = RUNS_ROOT / "geowarp" / f"spikein_quoted_{args.tag}.csv"
    print(
        f"{len(tasks)} pairs x {len(battery('00'))} cells, population={args.population}", flush=True
    )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    model = load_model(args.checkpoint, args.device)
    run_battery(model, tasks, out_csv, args.device, args.population)
    summarize(out_csv, out_csv.with_name(out_csv.stem + "_summary.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
