"""Shared helpers for the GeoWarp sensitivity instruments (2026-10-12).

The median displacement over confident A->B pixels
(src/gconbench/metrics/geowarp.py::median_confident_readout) is an area vote:
it cannot see a minority region that moved, nor content that vanished or
appeared. The scalar probe CSVs cannot test the readouts that could, because
no per-pixel map is stored anywhere. These helpers give every instrument the
same forward pass, the same maps and the same statistics so their numbers are
comparable with each other and with runs/geowarp/probe_scores_*.csv.

Nothing here changes the metric. The scorers in scripts/geowarp_sens_*.py are
diagnostics on the frozen checkpoint, run on DEV populations only.

Units: displacement magnitudes are in RoMa's normalized 560-square frame, the
same unit as the probe CSVs (1 unit = W/2 native px in x, H/2 in y). The
"ref-px" convention used in the thesis tables is value x 256
(runs/human_study/scores_r3.csv: value_refpx / value = 256). One coarse-grid
pixel is 2/560 units = 0.914 ref-px.

Thresholds in r3's normalized units, grid-independent. RoMa v2 maps (tag v2ft) come on the native
640 grid. PX = 2/560 and TAU_PX, and BLOCK = 8 at 560, stay fixed: cc_moved* means the
same physical displacement and a block the same frame fraction for every model, so
v2 numbers compare with r3's. Masks are sized from the maps' own grid
(resize_mask_to_grid(mask, maps["cert_ab"].shape[0])).
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from roma_v1_probe import (  # noqa: E402, F401  (FIELDS re-exported for the instruments)
    CERT_THRESH,
    FIELDS,
    pair_stats,
    rows_from_manifest,
)

DATA_ROOT = Path(os.environ.get("GCONBENCH_DATA_ROOT", str(REPO / "data")))
RUNS_ROOT = Path(os.environ.get("GCONBENCH_RUNS_ROOT", str(REPO / "runs")))
SENS_ROOT = RUNS_ROOT / "geowarp" / "sens"
R3_CKPT = RUNS_ROOT / "geowarp" / "geowarp_r3" / "ckpt_step002000.pt"
DEV_VOLUMES = ("ai_001_", "ai_006_", "ai_011_", "ai_016_", "ai_021_")
REFPX = 256.0
GRID = 560
PX = 2.0 / GRID  # one coarse-grid pixel in normalized units

# "v2" is RoMa v2 (untrained), served by the isolated-venv bridge in scripts/geowarp_sens_v2.py;
# its value here is only a placeholder so the tag list stays in one place.
# "v2ft" is a RoMa v2 2.0.1 checkpoint read EXACTLY as
# the shipped metric geowarp_consistency reads it: the checkpoint the metric selects
# (GCONBENCH_GEOWARP_V2_CKPT + GCONBENCH_GEOWARP_V2_SHA256, or =untrained-2.0.1), its checks
# (gconbench.metrics.geowarp_v2.tag_info: hash pin, base, EMA, train_res) and its producer
# (gconbench.metrics.romav2_native, NATIVE 640 grid, v1 out-of-bounds rule). Its maps are
# 640 x 640 per half, not GRID; a placeholder value here too.
CHECKPOINTS = {"base": None, "r3": R3_CKPT, "v2": None, "v2ft": None}

# Spatial statistics defaults (pre-registered in the sensitivity map, section 06).
BLOCK = 8  # block side in coarse pixels
BLOCK_MIN_CONF = 0.75  # a block counts only if this fraction of its pixels is confident
TAU_PX = 3.0  # "moved" threshold for connected components, in coarse pixels


# ----------------------------------------------------------------------------- model


def load_model(tag: str, device: str = "cuda"):
    """RoMa indoor with the coarse 560 warp (upsample_preds=False), optionally the r3 weights.

    Mirrors scripts/geowarp_spikein.py::load_model so every instrument scores
    exactly like the shipped wrapper (src/gconbench/metrics/roma_warp.py).
    """
    if tag not in CHECKPOINTS:
        raise ValueError(f"unknown checkpoint tag {tag!r}; use one of {sorted(CHECKPOINTS)}")
    if tag == "v2":
        from geowarp_sens_v2 import V2Bridge

        return V2Bridge(device)
    if tag == "v2ft":
        from gconbench.metrics import geowarp_v2 as gv2

        info = gv2.tag_info(gv2.resolve_checkpoint())  # raises on an unset or refused pin
        print(
            f"v2ft: matcher {info.tag} (checkpoint {info.checkpoint or gv2.UNTRAINED}), "
            f"native {info.res} grid",
            flush=True,
        )
        return gv2.open_producer(info, device)
    from romatch import roma_indoor

    model = roma_indoor(device=device)
    model.upsample_preds = False
    ckpt = CHECKPOINTS[tag]
    if ckpt is not None:
        if not ckpt.is_file():
            raise FileNotFoundError(f"checkpoint not found: {ckpt}")
        ck = torch.load(ckpt, map_location=device, weights_only=True)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model.load_state_dict(sd, strict=True)
        print(f"loaded {ckpt}; all keys strict-matched", flush=True)
    model.eval()
    return model


def bind_outputs(model, out_csv: Path, maps_dir: Path | None = None, *, has_rows: bool) -> None:
    """Bind a run's outputs (``out_csv`` and ``maps_dir``) to the model's matcher tag.

    The instruments name and resume their outputs by ``--tag`` alone (the CSV's done ids).
    ``v2ft`` serves whichever checkpoint the environment pins, so two checkpoints would end
    up mixed in one CSV and one map directory without an error. A model that carries a
    matcher tag (``model.info.tag``, the native v2 producer; the tag embeds the weights
    hash and the grid) gets ``<out_csv>.matcher.json``: written on a fresh start, compared
    on a resume. Outputs that already hold rows or maps but no binding are refused. Models
    without a matcher tag (romatch for base and r3, the V2Bridge for v2) name one fixed
    checkpoint per tag; for them this is a no-op.
    """
    tag = getattr(getattr(model, "info", None), "tag", None)
    if tag is None:
        return
    info = model.info
    side = Path(f"{out_csv}.matcher.json")
    if side.is_file():
        have = json.loads(side.read_text(encoding="utf-8")).get("matcher")
        if have != tag:
            raise RuntimeError(
                f"{out_csv} belongs to matcher {have!r}; this run is {tag!r}. Use another --out-dir"
            )
        return
    started = has_rows or (maps_dir is not None and maps_dir.is_dir() and any(maps_dir.iterdir()))
    if started:
        raise RuntimeError(
            f"{out_csv} or {maps_dir} holds results without {side.name}; they cannot be "
            "attributed to a checkpoint. Use another --out-dir"
        )
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(
        json.dumps(
            {
                "matcher": tag,
                "checkpoint": info.checkpoint,
                "weights_sha256": info.weights_sha256,
                "res": info.res,
            }
        ),
        encoding="utf-8",
    )


def match(model, im_a: Image.Image, im_b: Image.Image, device: str):
    """The single romatch call: symmetric warp (1,H,2W,4) and certainty (1,H,2W).

    The v2 bridge returns the same layout on the 560 grid (scripts/geowarp_sens_v2.py)."""
    if hasattr(model, "last_info"):  # V2Bridge
        return model.match(im_a, im_b, device)
    with torch.no_grad():
        return model.match(im_a.convert("RGB"), im_b.convert("RGB"), device=device)


# ----------------------------------------------------------------------------- maps


def maps_from_match(warp: torch.Tensor, cert: torch.Tensor) -> dict[str, np.ndarray]:
    """Per-pixel maps as float32 numpy, both halves.

    disp_ab (H,W,2): matched-B minus A-grid, normalized units, on A's grid.
    cert_ab (H,W):   certainty of the A->B half.
    disp_ba (H,W,2): matched-A minus B-grid, on B's grid. The right half of the
                     warp is laid out (matched-A, B-grid), so the backward flow is
                     warp[..., w:, :2] minus warp[..., w:, 2:].
    cert_ba (H,W):   certainty of the B->A half.
    """
    w = warp.shape[2] // 2
    ab = warp[0, :, :w, :]
    ba = warp[0, :, w:, :]
    return {
        "disp_ab": (ab[..., 2:] - ab[..., :2]).float().cpu().numpy(),
        "cert_ab": cert[0, :, :w].float().cpu().numpy(),
        "disp_ba": (ba[..., :2] - ba[..., 2:]).float().cpu().numpy(),
        "cert_ba": cert[0, :, w:].float().cpu().numpy(),
    }


def save_maps(path: Path, maps: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: v.astype(np.float32) for k, v in maps.items()})


def load_maps(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------- scalar stats


def scalar_stats(warp: torch.Tensor, cert: torch.Tensor) -> dict[str, str]:
    """Exactly the probe CSV columns (roma_v1_probe.pair_stats), for parity."""
    return pair_stats(warp, cert)


def shipped_readout(maps: dict[str, np.ndarray]) -> tuple[float, float]:
    """(median |disp_ab| over cert_ab > 0.5, coverage_ab): the metric's value and coverage."""
    mag = np.linalg.norm(maps["disp_ab"], axis=-1)
    conf = maps["cert_ab"] > CERT_THRESH
    cov = float(conf.mean())
    med = float(np.median(mag[conf])) if conf.any() else float("nan")
    return med, cov


# ----------------------------------------------------------------------------- spatial stats


def _largest_component_frac(mask: np.ndarray) -> float:
    """Area fraction (of the whole grid) of the largest 8-connected True region."""
    from scipy import ndimage

    if not mask.any():
        return 0.0
    lab, _n = ndimage.label(mask, structure=np.ones((3, 3), dtype=int))
    sizes = np.bincount(lab.ravel())[1:]
    return float(sizes.max() / mask.size)


def block_median_q(
    mag: np.ndarray,
    conf: np.ndarray,
    block: int = BLOCK,
    min_conf: float = BLOCK_MIN_CONF,
    q: float = 0.90,
) -> tuple[float, int]:
    """q-quantile over blocks of the per-block median displacement.

    Only blocks with at least ``min_conf`` of their pixels confident count, and
    the block median is taken over the confident pixels. Returns (value, n_blocks).
    A relight's spurious displacements are scattered pixels, which a block median
    suppresses; a moved object is a compact region, which survives. NaN if no block
    qualifies.

    ``block`` is in coarse px of the 560 grid (r3's units). On another grid (RoMa v2's
    native 640) the blocks cover the SAME frame fractions, so the statistic means the
    same for every model: see _block_median_q_by_fraction.
    """
    h, w = mag.shape
    if (h, w) != (GRID, GRID):
        return _block_median_q_by_fraction(mag, conf, block, min_conf, q)
    hb, wb = h // block, w // block
    m = mag[: hb * block, : wb * block].reshape(hb, block, wb, block).transpose(0, 2, 1, 3)
    c = conf[: hb * block, : wb * block].reshape(hb, block, wb, block).transpose(0, 2, 1, 3)
    m = m.reshape(hb * wb, block * block)
    c = c.reshape(hb * wb, block * block)
    frac = c.mean(axis=1)
    keep = frac >= min_conf
    if not keep.any():
        return float("nan"), 0
    meds = np.array([np.median(mm[cc]) for mm, cc in zip(m[keep], c[keep], strict=False)])
    return float(np.quantile(meds, q)), int(keep.sum())


def _block_median_q_by_fraction(
    mag: np.ndarray,
    conf: np.ndarray,
    block: int = BLOCK,
    min_conf: float = BLOCK_MIN_CONF,
    q: float = 0.90,
) -> tuple[float, int]:
    """block_median_q with block edges at the frame fractions of the 560 blocks: edge k at
    round(k * block * size / GRID). On the 560 grid this is exactly the reshape path
    (edges 0, 8, 16, ...; tested); on 640 the blocks are 9 or 10 px."""
    h, w = mag.shape
    n = GRID // block
    ey = [round(k * block * h / GRID) for k in range(n + 1)]
    ex = [round(k * block * w / GRID) for k in range(n + 1)]
    meds = []
    for i in range(n):
        for j in range(n):
            c = conf[ey[i] : ey[i + 1], ex[j] : ex[j + 1]]
            if c.size == 0 or c.mean() < min_conf:
                continue
            meds.append(np.median(mag[ey[i] : ey[i + 1], ex[j] : ex[j + 1]][c]))
    if not meds:
        return float("nan"), 0
    return float(np.quantile(np.array(meds), q)), len(meds)


def spatial_stats(maps: dict[str, np.ndarray]) -> dict[str, float]:
    """The spatially coherent family, both halves where it applies.

    block_q90_ab      q0.90 over 8x8-block medians of |disp_ab| (confident blocks only)
    cc_moved3_ab      largest connected region of confident pixels with |disp_ab| > 3 coarse px,
                      as a fraction of the grid (a moved object is one region; relight noise is dust)
    cc_moved1_ab      the same at 1 coarse px
    cc_hole_ab        largest connected region of NON-confident pixels in the A->B half
    cc_hole_ba        the same in the B->A half (added content sits here)
    hole_ab, hole_ba  1 - coverage of each half (the plain deficits, for reference)
    """
    mag = np.linalg.norm(maps["disp_ab"], axis=-1)
    conf = maps["cert_ab"] > CERT_THRESH
    conf_ba = maps["cert_ba"] > CERT_THRESH
    bq, nb = block_median_q(mag, conf)
    return {
        "block_q90_ab": bq,
        "block_n_ab": nb,
        "cc_moved3_ab": _largest_component_frac(conf & (mag > TAU_PX * PX)),
        "cc_moved1_ab": _largest_component_frac(conf & (mag > 1.0 * PX)),
        "cc_hole_ab": _largest_component_frac(~conf),
        "cc_hole_ba": _largest_component_frac(~conf_ba),
        "hole_ab": float((~conf).mean()),
        "hole_ba": float((~conf_ba).mean()),
    }


# ----------------------------------------------------------------------------- mask stats


def resize_mask_to_grid(mask: np.ndarray, size: int = GRID) -> np.ndarray:
    """Nearest-neighbour resize of a boolean mask (native H,W) to the coarse grid."""
    im = Image.fromarray(mask.astype(np.uint8) * 255)
    return np.array(im.resize((size, size), Image.NEAREST)) > 127


def mask_stats(
    maps: dict[str, np.ndarray], mask_a: np.ndarray | None = None, mask_b: np.ndarray | None = None
) -> dict[str, float]:
    """Certainty and displacement inside and outside a region, per half.

    mask_a: boolean on the coarse grid in A's frame (pixels of A that were
            removed, occluded, moved, or recoloured).
    mask_b: boolean on the coarse grid in B's frame (pixels of B that are new,
            pasted, or the destination of a move).
    Values: mean certainty inside/outside, confident fraction inside, median
    |disp| inside (confident pixels) and over all inside pixels.
    """
    out: dict[str, float] = {}
    for half, mask in (("ab", mask_a), ("ba", mask_b)):
        if mask is None:
            continue
        cert = maps[f"cert_{half}"]
        mag = np.linalg.norm(maps[f"disp_{half}"], axis=-1)
        inside = mask.astype(bool)
        if inside.shape != cert.shape:
            raise ValueError(f"mask shape {inside.shape} != map shape {cert.shape}")
        conf = cert > CERT_THRESH
        out[f"area_{half}"] = float(inside.mean())
        out[f"cert_in_{half}"] = float(cert[inside].mean()) if inside.any() else float("nan")
        out[f"cert_out_{half}"] = float(cert[~inside].mean()) if (~inside).any() else float("nan")
        out[f"conf_frac_in_{half}"] = float(conf[inside].mean()) if inside.any() else float("nan")
        ci = inside & conf
        out[f"med_in_conf_{half}"] = float(np.median(mag[ci])) if ci.any() else float("nan")
        out[f"med_in_all_{half}"] = float(np.median(mag[inside])) if inside.any() else float("nan")
        co = (~inside) & conf
        out[f"med_out_conf_{half}"] = float(np.median(mag[co])) if co.any() else float("nan")
    return out


# ----------------------------------------------------------------------------- populations


def dev_tasks_from_probe(tag: str = "geowarp_r3_s002000") -> list[dict]:
    """The DEV probe rows, in the probe file's order, rebuilt from the manifests.

    Reads the pair ids from runs/geowarp/probe_scores_{tag}.csv so the dump
    scores exactly the 838 rows the frontier was measured on, and joins them to
    the multilum_test and hypersim_ladder_v2 manifests for the image paths.
    """
    probe = RUNS_ROOT / "geowarp" / f"probe_scores_{tag}.csv"
    with probe.open(newline="", encoding="utf-8") as fh:
        ids = [r["pair_id"] for r in csv.DictReader(fh)]
    rows = {}
    for run in ("multilum_test", "hypersim_ladder_v2"):
        for t in rows_from_manifest(RUNS_ROOT / run / "manifest.jsonl", run):
            rows[t["pair_id"]] = t
    # A list id that left the manifest because its cell was regenerated under a new id
    # (DEV_ID_MAP) stands for that cell. The list id stays the key of the row: the dump's
    # check, its map files and the threshold sweep are keyed by the ids of the probe file.
    # An id that is in the manifests is never touched by the map.
    remap = dev_id_map()
    out, missing = [], []
    for i in ids:
        if i in rows:
            out.append(rows[i])
        elif remap.get(i) in rows:
            out.append({**rows[remap[i]], "pair_id": i, "manifest_pair_id": remap[i]})
        else:
            missing.append(i)
    if missing:
        raise KeyError(f"{len(missing)} probe pair ids not in the manifests, e.g. {missing[:3]}")
    return out


# Original development pair ID to regenerated pair ID.
DEV_ID_MAP = REPO / "configs" / "qc" / "multilum_test_dev_id_map.json"


def dev_id_map() -> dict[str, str]:
    if not DEV_ID_MAP.is_file():
        return {}
    return dict(json.loads(DEV_ID_MAP.read_text(encoding="utf-8"))["map"])


def multilum_dev_scenes() -> list[str]:
    """The 23 multilum 14n_* scenes (the DEV building; everett_* is quote-once)."""
    root = DATA_ROOT / "multilum" / "train"
    return sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith("14n_"))


def multilum_controls() -> list[dict]:
    """The 192 real_real tripod relights of multilum_test (the appearance floor)."""
    return [
        t
        for t in rows_from_manifest(RUNS_ROOT / "multilum_test" / "manifest.jsonl", "multilum_test")
        if t["pair_kind"] == "real_real"
    ]


def multilum_dev_edits() -> list[dict]:
    """All valid multilum_test model edits (QC mask applied), 153 in the DEV probe subsample."""
    bad = set(
        json.loads(
            (REPO / "configs" / "qc" / "multilum_test_invalid.json").read_text(encoding="utf-8")
        )["cells"].keys()
    )
    return [
        t
        for t in rows_from_manifest(RUNS_ROOT / "multilum_test" / "manifest.jsonl", "multilum_test")
        if t["pair_kind"] == "model_edit" and t["pair_id"] not in bad
    ]


def hypersim_dev_scenes() -> list[str]:
    """Hypersim scenes on disk in the DEV volumes (ai_001/006/011/016/021)."""
    root = DATA_ROOT / "hypersim"
    return sorted(p.name for p in root.iterdir() if p.is_dir() and p.name.startswith(DEV_VOLUMES))


# ----------------------------------------------------------------------------- csv


class CsvAppender:
    """Append rows with skip-done on a key column, so a killed job resumes."""

    def __init__(self, path: Path, fields: list[str], key: str = "pair_id") -> None:
        self.path, self.fields, self.key = path, fields, key
        self.done: set[str] = set()
        if path.is_file():
            # A killed process can leave a partial last line; drop it so the
            # resume neither skips that pair nor appends a row after a broken one.
            raw = path.read_bytes()
            if raw and not raw.endswith(b"\n"):
                raw = raw[: raw.rfind(b"\n") + 1]
                path.write_bytes(raw)
            with path.open(newline="", encoding="utf-8") as fh:
                self.done = {r[key] for r in csv.DictReader(fh)}
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = path.open("a", newline="", encoding="utf-8")
        self._w = csv.DictWriter(self._fh, fieldnames=fields, extrasaction="ignore")
        if not self.done and self._fh.tell() == 0:
            self._w.writeheader()

    def write(self, row: dict) -> None:
        self._w.writerow({k: row.get(k, "") for k in self.fields})
        self.done.add(str(row[self.key]))

    def flush(self) -> None:
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()
