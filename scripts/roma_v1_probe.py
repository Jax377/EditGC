"""Score RoMa v1 with the median displacement of confident matches.

Runs in the MAIN gconbench venv:  python scripts/roma_v1_probe.py
Output: runs/roma_v2_probe/scores_v1.csv (append + skip-done).
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import torch
from PIL import Image

# Probes run in isolated training environments without gconbench installed.
REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("GCONBENCH_DATA_ROOT") or REPO / "data")
RUNS_ROOT = Path(os.environ.get("GCONBENCH_RUNS_ROOT") or REPO / "runs")
OUT = RUNS_ROOT / "roma_v2_probe" / "scores_v1.csv"
CERT_THRESH = 0.5

FIELDS = [
    "pair_id",
    "run",
    "pair_kind",
    "scene",
    "preset",
    "category",
    "polarity",
    "recipe",
    "warp_magnitude",
    "flow_target",
    "hole_frac_base",
    "disp_wmean_ab",
    "disp_mean_ab",
    "disp_med_ab",
    "disp_med_conf",
    "coverage_ab",
    "nonrigid_ab",
    # v2 statistics:
    # BA half (additions/clones), fixed-fraction medians (confident-set-size
    # confound), tail + displaced-fraction (local changes), similarity residual
    # (reframing vs distortion). Older score CSVs predate these columns.
    "disp_med_conf_ba",
    "coverage_ba",
    "disp_med_top25",
    "disp_med_top50",
    "disp_med_top75",
    "disp_p90_conf",
    "disp_frac_1px",
    "disp_frac_3px",
    "disp_med_simres",
    "secs",
]


def rows_from_manifest(path: Path, run: str):
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        prov = r.get("provenance", {})
        yield {
            "pair_id": r["pair_id"],
            "run": run,
            "pair_kind": r.get("pair_kind", ""),
            "scene": prov.get("scene_key", prov.get("scene", "")),
            "preset": prov.get("preset", prov.get("preset_name", "")),
            "category": prov.get("preset_category", ""),
            "polarity": prov.get("control_polarity", ""),
            "recipe": prov.get("recipe", ""),
            "warp_magnitude": prov.get("warp_magnitude", ""),
            "flow_target": prov.get("flow_target", ""),
            "hole_frac_base": prov.get("hole_frac_base", ""),
            "_in": DATA_ROOT / r["input"]["path"],
            "_out": DATA_ROOT / r["output"]["path"],
        }


def pair_stats(warp, cert) -> dict:
    """The probe statistics for one matched pair. Both halves of the symmetric
    warp are used; in each half columns hold (match, self) or (self, match), and
    only the norm of their difference is consumed, so one formula serves both."""
    w = warp.shape[1] // 2 if warp.dim() == 3 else warp.shape[2] // 2
    if warp.dim() == 3:  # (H, 2W, 4) unbatched
        ab, c = warp[:, :w, :], cert[:, :w]
        ba, cb = warp[:, w:, :], cert[:, w:]
    else:  # (1, H, 2W, 4)
        ab, c = warp[0, :, :w, :], cert[0, :, :w]
        ba, cb = warp[0, :, w:, :], cert[0, :, w:]
    disp = ab[..., 2:] - ab[..., :2]
    mag = torch.linalg.norm(disp, dim=-1)
    wsum = c.sum() + 1e-8
    conf = c > CERT_THRESH
    mean_d = (disp * c[..., None]).sum(dim=(0, 1)) / wsum
    var = ((disp - mean_d) ** 2 * c[..., None]).sum(dim=(0, 1)) / wsum

    mag_ba = torch.linalg.norm(ba[..., 2:] - ba[..., :2], dim=-1)
    conf_ba = cb > CERT_THRESH
    px = 2.0 / mag.shape[0]  # one coarse-grid pixel in normalized units

    flat_m, flat_c = mag.flatten(), c.flatten()
    order = flat_c.argsort(descending=True)
    top = {}
    for q in (25, 50, 75):
        k = max(1, flat_m.numel() * q // 100)
        top[q] = float(flat_m[order[:k]].median())

    simres = float("nan")
    a_pts, b_pts = ab[..., :2][conf], ab[..., 2:][conf]
    if a_pts.shape[0] >= 10:
        ac, bc_ = a_pts.mean(0), b_pts.mean(0)
        az = torch.complex(a_pts[:, 0] - ac[0], a_pts[:, 1] - ac[1])
        bz = torch.complex(b_pts[:, 0] - bc_[0], b_pts[:, 1] - bc_[1])
        wsim = (bz * az.conj()).sum() / (az.abs() ** 2).sum().clamp(min=1e-12)
        pred = torch.stack(((wsim * az).real + bc_[0], (wsim * az).imag + bc_[1]), -1)
        simres = float((b_pts - pred).norm(dim=-1).median())

    mc = mag[conf]
    return {
        "disp_wmean_ab": f"{float((mag * c).sum() / wsum):.6f}",
        "disp_mean_ab": f"{float(mag.mean()):.6f}",
        "disp_med_ab": f"{float(mag.median()):.6f}",
        "disp_med_conf": f"{float(mc.median()) if conf.any() else float('nan'):.6f}",
        "coverage_ab": f"{float(conf.float().mean()):.4f}",
        "nonrigid_ab": f"{float(torch.sqrt(var.sum())):.6f}",
        "disp_med_conf_ba": f"{float(mag_ba[conf_ba].median()) if conf_ba.any() else float('nan'):.6f}",
        "coverage_ba": f"{float(conf_ba.float().mean()):.4f}",
        "disp_med_top25": f"{top[25]:.6f}",
        "disp_med_top50": f"{top[50]:.6f}",
        "disp_med_top75": f"{top[75]:.6f}",
        "disp_p90_conf": f"{float(mc.quantile(0.9)) if conf.any() else float('nan'):.6f}",
        "disp_frac_1px": f"{float((mc > px).float().mean()) if conf.any() else float('nan'):.4f}",
        "disp_frac_3px": f"{float((mc > 3 * px).float().mean()) if conf.any() else float('nan'):.4f}",
        "disp_med_simres": f"{simres:.6f}",
    }


def main() -> int:
    from romatch import roma_indoor

    device = "cuda"
    model = roma_indoor(device=device)
    model.upsample_preds = False  # coarse 560 warp, matches the shipped metric wrapper

    OUT.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if OUT.is_file():
        with OUT.open(newline="", encoding="utf-8") as fh:
            done = {r["pair_id"] for r in csv.DictReader(fh)}

    tasks = list(
        rows_from_manifest(RUNS_ROOT / "multilum_test" / "manifest.jsonl", "multilum_test")
    )
    tasks += list(
        rows_from_manifest(
            RUNS_ROOT / "hypersim_ladder_v2" / "manifest.jsonl", "hypersim_ladder_v2"
        )
    )
    todo = [t for t in tasks if t["pair_id"] not in done]
    print(f"{len(tasks)} pairs total, {len(todo)} to score", flush=True)

    new_file = not OUT.is_file()
    with OUT.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, t in enumerate(todo):
            t0 = time.time()
            try:
                im_a = Image.open(t["_in"]).convert("RGB")
                im_b = Image.open(t["_out"]).convert("RGB")
                with torch.no_grad():
                    warp, cert = model.match(im_a, im_b, device=device)
            except Exception as exc:
                print(f"FAIL {t['pair_id']}: {type(exc).__name__}: {exc}", flush=True)
                continue
            row = {k: t[k] for k in FIELDS if k in t}
            row.update(pair_stats(warp, cert))
            row["secs"] = f"{time.time() - t0:.2f}"
            writer.writerow(row)
            if (i + 1) % 50 == 0:
                fh.flush()
                print(f"{i + 1}/{len(todo)} scored ({row['secs']}s last)", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
