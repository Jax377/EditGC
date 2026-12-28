"""ScanNet++ CROSSED cell: a real appearance change with real geometry.

The ablations found the crossed cell is the main teacher of invariance, not
merely a shortcut blocker: dropping it made the homography validation loss 3.4x
worse and every floor about 2x worse. But every crossed cell in the recipe is
SYNTHETIC. Hypersim's is an intrinsic rebuild of a render, the homography cell is
a parametric warp of a relight, and multilum's relights come from one fixed rig.
The model has never been shown a real appearance change with real geometry.

This cell is that: the same room, an iPhone video frame against a DSLR
photograph, different sensor, different optics, different exposure, different
capture session, with the transform between them known from the laser scan
rather than assumed.

Emits RoMa's sample contract, identical to the other cells, with one difference
that matters: K1 and K2 DIFFER, because the two cameras do. `gtwarp.reproject`
grew a `k_dst` for the same reason, and RoMa's own `warp_kpts` already takes K0
and K1 separately, so nothing downstream needs changing.

Depth is supplied for BOTH sides. RoMa's `warp_kpts` forms its valid mask as
`nonzero * covisible * consistent`, and `consistent` compares the warped source
depth against the TARGET depth at the warped location; a zero target depth makes
the relative error 1.0 everywhere and the mask empty, i.e. a cell that trains on
nothing. The iPhone is the source because its 67 deg field of view sits inside
the DSLR's 124 deg.

Reads the cache from `scannetpp_crossed_prep.py`; scenes come from the `train`
key of configs/scannetpp_eval_scenes.json.

Per-pair label gate. The iPhone and DSLR
poses come from different reconstructions, and their absolute disagreement puts a
pose error into every crossed label. Each pair was
checked against an independent image match by
`scripts/gt_audit/scannetpp_crossed_pair_residuals.py`, which writes
`<scene>/crossed/label_agreement.csv` next to the index: per pair, the median angle
between the DSLR ray through the label point and the DSLR ray through the SIFT match,
over the label-valid USAC_MAGSAC inliers. With ``crossed_pair_gate`` in the config
(or a ``gate`` dict), a pair is kept iff ``n_valid_label_inliers >= min_valid_inliers``
and ``med_deg <= max_median_deg``; pairs below the inlier minimum are unverifiable
and dropped. A scene with an index but no csv, an index row without a residual row,
a residual row without an index row, or a duplicate residual row raises.
``gate=None`` builds the ungated pair list, bit for bit as before the gate existed.

Cache provenance (review of 2026-10-13). Every csv row also carries the sha256 of the
index.npz it was measured on and the depth resize mode of its labels. A cache rebuilt
with the same pair selection keeps its keys but changes its labels; np.savez stamps
the write time into the archive, so the rebuilt index hashes differently and the
dataset raises instead of gating new labels on old residuals. A csv measured under
another depth resize than the dataset's raises too. ``gate_fingerprint`` gives the
trainers a sha256 per csv for the checkpoint's ``code_sha256``. A config without the
key builds ungated but says so in the log and in ``gate_note``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from depth_resize import (
    LOADER_DEFAULT,
    MASK_RESIZE_DEFAULT,
    check_mask_mode,
    check_mode,
    depth_tuple_ops,
    resize_nomatch_mask,
)
from PIL import Image
from romatch.utils import get_tuple_transform_ops
from sampling import VAL_SEED, item_rng, paste_foreign
from training_exclusions import load_exclusions, log_removed

CACHE_DIR = "_train_cache"
LABEL_AGREEMENT = "label_agreement.csv"
_FROM_CONFIG = "config"
GATE_KEYS = ("max_median_deg", "min_valid_inliers")
PROVENANCE = ("index_sha256", "depth_resize")


def index_sha256(path: Path) -> str:
    """sha256 of one crossed index.npz (a cache build stamp: np.savez writes the
    archive time into it, so a re-render hashes differently even with equal rows)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_label_agreement(
    path: Path,
) -> tuple[dict[tuple[str, str], tuple[float, int]], set[tuple[str, str]]]:
    """({(iphone_name, dslr_name): (med_deg, n_valid_label_inliers)}, provenance) from
    one scene's residual csv; an empty ``med_deg`` (no label-valid inlier) reads as
    NaN; provenance is the set of (index_sha256, depth_resize) over its rows."""
    if not path.is_file():
        raise FileNotFoundError(
            f"crossed pair gate is on but {path} is missing; run "
            "scripts/gt_audit/scannetpp_crossed_pair_residuals.py or pass gate=None"
        )
    out: dict[tuple[str, str], tuple[float, int]] = {}
    prov: set[tuple[str, str]] = set()
    with path.open(newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        absent = [c for c in PROVENANCE if c not in (rd.fieldnames or [])]
        if absent:
            raise ValueError(
                f"{path} has no {', '.join(absent)} column: written before the cache "
                "provenance check; rerun scripts/gt_audit/scannetpp_crossed_pair_residuals.py"
            )
        for row in rd:
            key = (row["iphone_name"], row["dslr_name"])
            if key in out:
                raise ValueError(f"{path}: duplicate residual row for {key}")
            med = float(row["med_deg"]) if row["med_deg"] != "" else math.nan
            out[key] = (med, int(row["n_valid_label_inliers"]))
            prov.add((row["index_sha256"], row["depth_resize"]))
    return out, prov


def gated_scenes(
    root: Path,
    scenes: list[str],
    config_path: Path | None = None,
    exclusions: Path | str | None = None,
) -> list[str]:
    """The scenes whose csv a gated ``ScanNetPPCrossed(root, scenes=...)`` reads:
    not in crossed_exclude, not on the shared exclusion list, with a cached index;
    [] when the config has no gate."""
    cfg = json.loads(Path(config_path or _default_config()).read_text(encoding="utf-8"))
    if cfg.get("crossed_pair_gate") is None:
        return []
    excluded = set(cfg.get("crossed_exclude", [])) | set(load_exclusions("scannetpp", exclusions))
    return [
        sid
        for sid in scenes
        if sid not in excluded
        and (Path(root) / CACHE_DIR / sid / "crossed" / "index.npz").is_file()
    ]


def gate_fingerprint(
    root: Path,
    scenes: list[str],
    config_path: Path | None = None,
    exclusions: Path | str | None = None,
) -> dict[str, str]:
    """{data-root-relative csv path: sha256} for every residual csv the config's gate
    reads over ``scenes``; merged into the trainers' ``code_sha256``, so a --force
    rerun that changes the pair set changes the checkpoint fingerprint."""
    root = Path(root)
    out = {}
    for sid in gated_scenes(root, scenes, config_path, exclusions):
        path = root / CACHE_DIR / sid / "crossed" / LABEL_AGREEMENT
        key = f"{root.name}/{CACHE_DIR}/{sid}/crossed/{LABEL_AGREEMENT}"
        out[key] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "missing"
    return dict(sorted(out.items()))


def _default_config() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "scannetpp_eval_scenes.json"


def gate_keeps(med_deg: float, n_valid: int, gate: dict) -> bool:
    """The gate rule: enough label-valid inliers AND a small enough median angle
    (both bounds inclusive; NaN never passes)."""
    return n_valid >= int(gate["min_valid_inliers"]) and med_deg <= float(gate["max_median_deg"])


def crossed_val_sets(root: Path, *, scenes: list[str], **kw) -> dict:
    """The crossed val cells: the gated set (what the cell now trains on) and the
    UNGATED set, whose loss stays comparable with runs before the gate.
    Each draws from (VAL_SEED, its own name)."""
    kw = {"paste_p": 0.0, "seed": VAL_SEED, **kw}
    return {
        "scannetpp_crossed": ScanNetPPCrossed(
            root, scenes=scenes, stream="scannetpp_crossed", **kw
        ),
        "scannetpp_crossed_ungated": ScanNetPPCrossed(
            root, scenes=scenes, gate=None, stream="scannetpp_crossed_ungated", **kw
        ),
    }


class ScanNetPPCrossed(torch.utils.data.Dataset):
    """iPhone frame (source, with depth) against a pose-matched DSLR photograph. The
    paste draws of item n come from ``sampling.item_rng(seed, stream, n)``."""

    def __init__(
        self,
        root: Path,
        *,
        scenes: list[str] | None = None,
        config_path: Path | None = None,
        ht: int = 560,
        wt: int = 560,
        paste_p: float = 0.15,
        seed: int = 0,
        stream: str = "scannetpp_crossed",
        normalize: bool = True,
        depth_resize: str = LOADER_DEFAULT,
        gate: dict | str | None = _FROM_CONFIG,
        mask_resize: str = MASK_RESIZE_DEFAULT,
        exclusions: Path | str | None = None,
    ) -> None:
        self.depth_resize = check_mode(depth_resize)  # see depth_resize.py
        self.mask_resize = check_mask_mode(mask_resize)  # nomatch_B resize, depth_resize.py
        self.root = Path(root)
        # cached indexes store DATA-ROOT-relative paths; derive the root from our
        # own (data_root()/"scannetpp") rather than importing gconbench, which is
        # not installed in the WSL training venv (that env has RoMa only).
        self._data_root = Path(root).parent
        self.ht, self.wt = int(ht), int(wt)
        self.paste_p = float(paste_p)
        self.seed, self.stream = int(seed), str(stream)  # item draws: sampling.item_rng
        cfg_path = config_path or _default_config()
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        if scenes is None:
            scenes = list(cfg["train"])
        # scenes with a known-bad cross-sensor calibration (0452249a1e, audit
        # 2026-10-11 D3) are dropped even if a stale cache for them exists
        excluded = set(cfg.get("crossed_exclude", []))
        scenes = [sid for sid in scenes if sid not in excluded]
        # per-pair label gate: "config" reads crossed_pair_gate (key
        # absent -> ungated, logged as OFF), a dict is used as given, None disables it
        gate_absent = False
        if isinstance(gate, str):
            if gate != _FROM_CONFIG:
                raise ValueError(f"gate must be a dict, None or {_FROM_CONFIG!r}; got {gate!r}")
            gate = cfg.get("crossed_pair_gate")
            gate_absent = gate is None
        self.gate = dict(gate) if gate is not None else None
        if self.gate is not None:
            lacking = [k for k in GATE_KEYS if k not in self.gate]
            if lacking:
                raise ValueError(f"crossed pair gate {self.gate} lacks {', '.join(lacking)}")
        self.n_ungated = 0
        self.n_unverifiable = 0
        self.gate_kept_per_scene: dict[str, tuple[int, int]] = {}

        self.items: list[dict] = []
        # configs/training_exclusions.json "scannetpp": the shared split's test slice
        shared_excluded = load_exclusions("scannetpp", exclusions)
        removed = [sid for sid in scenes if sid in shared_excluded]
        n_removed = 0
        for sid in scenes:
            idx = self.root / CACHE_DIR / sid / "crossed" / "index.npz"
            if not idx.is_file():
                continue
            z = np.load(idx, allow_pickle=False)
            depth_dir = self.root / CACHE_DIR / sid / "crossed" / "depth"
            dslr_depth_dir = self.root / CACHE_DIR / sid / "crossed" / "depth_dslr"
            n_rows = len(z["iphone_image"])
            if sid in shared_excluded:
                n_removed += n_rows
                continue
            self.n_ungated += n_rows
            keep = [True] * n_rows
            if self.gate is not None:
                keep = self._gate_scene(sid, idx.parent / LABEL_AGREEMENT, z)
                self.gate_kept_per_scene[sid] = (sum(keep), n_rows)
            for i in range(n_rows):
                if not keep[i]:
                    continue
                self.items.append(
                    {
                        "scene": sid,
                        "ip_image": str(z["iphone_image"][i]),
                        "dslr_image": str(z["dslr_image"][i]),
                        "depth": depth_dir / f"{z['iphone_name'][i]!s}.npy",
                        "depth_b": dslr_depth_dir / f"{z['dslr_name'][i]!s}.npy",
                        "ip_pose": z["iphone_pose"][i],
                        "dslr_pose": z["dslr_pose"][i],
                        "k_ip": z["k_iphone"],
                        "k_dslr": z["k_dslr"],
                    }
                )
        log_removed(
            "scannetpp",
            removed,
            len(scenes),
            n_removed,
            n_removed + self.n_ungated,
            unit="crossed pairs (before the gate)",
        )
        self.gate_note = ""
        if self.gate is not None:
            max_deg = float(self.gate["max_median_deg"])
            min_inl = int(self.gate["min_valid_inliers"])
            print(
                f"[crossed gate] kept {len(self.items)} of {self.n_ungated} pairs "
                f"(<= {max_deg:.2f} deg, >= {min_inl} inliers), "
                f"{self.n_unverifiable} unverifiable dropped",
                flush=True,
            )
            self.gate_note = f", gated: kept {len(self.items)} of {self.n_ungated}"
        elif gate_absent:
            print(
                f"[crossed gate] OFF: no crossed_pair_gate in {cfg_path}, "
                f"all {len(self.items)} pairs kept",
                flush=True,
            )
            self.gate_note = ", UNGATED: no crossed_pair_gate in the config"
        if not self.items:
            raise RuntimeError(f"no cached crossed pairs under {self.root / CACHE_DIR}")

        self.im_ops = get_tuple_transform_ops(resize=(self.ht, self.wt), normalize=normalize)
        self.depth_ops = depth_tuple_ops((self.ht, self.wt), self.depth_resize)

    def _gate_scene(self, sid: str, path: Path, z) -> list[bool]:
        """Keep flags for one scene's index rows; raises on any key or provenance
        mismatch."""
        res, prov = read_label_agreement(path)
        want = (index_sha256(path.parent / "index.npz"), self.depth_resize)
        if prov != {want}:
            got = ", ".join(f"index_sha256 {h[:12]} depth_resize {m}" for h, m in sorted(prov))
            raise ValueError(
                f"{sid}: {path} was measured on [{got or 'no rows'}], but the cache has "
                f"index_sha256 {want[0][:12]} and this dataset uses depth_resize {want[1]}; "
                "rerun scripts/gt_audit/scannetpp_crossed_pair_residuals.py (it redoes "
                "stale scenes), or pass gate=None"
            )
        keys = [(str(a), str(b)) for a, b in zip(z["iphone_name"], z["dslr_name"], strict=True)]
        missing = [k for k in keys if k not in res]
        if missing:
            raise ValueError(
                f"{sid}: {len(missing)} crossed index rows without a residual in {path} "
                f"(first {missing[0]}); the csv is stale or partial"
            )
        extra = sorted(set(res) - set(keys))
        if extra:
            raise ValueError(
                f"{sid}: {len(extra)} residual rows without an index row in {path} "
                f"(first {extra[0]}); the csv belongs to another cache build"
            )
        min_inl = int(self.gate["min_valid_inliers"])
        self.n_unverifiable += sum(1 for k in keys if res[k][1] < min_inl)
        return [gate_keeps(*res[k], self.gate) for k in keys]

    def __len__(self) -> int:
        return len(self.items)

    @staticmethod
    def _depths(it: dict) -> tuple[np.ndarray, np.ndarray]:
        depth = np.nan_to_num(
            np.load(it["depth"]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        depth_b = np.nan_to_num(
            np.load(it["depth_b"]).astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0
        )
        return depth, depth_b

    def _label_inputs(self, it: dict, depth: np.ndarray, depth_b: np.ndarray):
        """(K1, K2, T_1to2, d_a, d_b) on the (ht, wt) grid: exactly the tensors the
        sample carries and the loss turns into labels."""
        h, w = depth.shape
        hb, wb = depth_b.shape
        t_a = torch.tensor(it["ip_pose"], dtype=torch.float)
        t_b = torch.tensor(it["dslr_pose"], dtype=torch.float)
        t_1to2 = t_b @ torch.linalg.inv(t_a)

        # the cached depth is in the iPhone camera at its own scale; the DSLR K
        # must be rescaled from ITS native size to the common (ht, wt) grid
        k1 = torch.tensor(it["k_ip"], dtype=torch.float).clone()
        k1[0] *= self.wt / w
        k1[1] *= self.ht / h
        k_d = np.array(it["k_dslr"], dtype=np.float64).copy()
        k2 = torch.tensor(k_d, dtype=torch.float)
        k2[0] *= self.wt / wb
        k2[1] *= self.ht / hb
        d_a, d_b = self.depth_ops(
            (torch.from_numpy(depth)[None, None], torch.from_numpy(depth_b)[None, None])
        )
        return k1, k2, t_1to2, d_a[0, 0], d_b[0, 0]

    def label_geometry(self, n: int) -> dict:
        """Depths, intrinsics and relative pose of pair ``n`` exactly as ``__getitem__``
        returns them, without decoding images (the residual audit reuses this)."""
        it = self.items[n]
        k1, k2, t_1to2, d_a, d_b = self._label_inputs(it, *self._depths(it))
        return {"d_a": d_a, "d_b": d_b, "K1": k1, "K2": k2, "T_1to2": t_1to2, "item": it}

    def __getitem__(self, n: int):
        it = self.items[n]
        depth, depth_b = self._depths(it)
        h, w = depth.shape
        hb, wb = depth_b.shape

        im_a = (
            Image.open(self._data_root / it["ip_image"])
            .convert("RGB")
            .resize((w, h), Image.BILINEAR)
        )
        im_b = (
            Image.open(self._data_root / it["dslr_image"])
            .convert("RGB")
            .resize((wb, hb), Image.BILINEAR)
        )

        nomatch_b = np.zeros((hb, wb), dtype=np.float32)
        rng = item_rng(self.seed, self.stream, n)
        if rng.random() < self.paste_p:
            donor_it = self.items[rng.randrange(len(self.items))]
            donor = (
                Image.open(self._data_root / donor_it["dslr_image"])
                .convert("RGB")
                .resize((wb, hb), Image.BILINEAR)
            )
            paste_foreign(rng, im_b, donor, nomatch_b)

        k1, k2, t_1to2, d_a, d_b = self._label_inputs(it, depth, depth_b)
        im_a, im_b = self.im_ops((im_a, im_b))
        nomatch_t = resize_nomatch_mask(nomatch_b, self.ht, self.wt, self.mask_resize)
        return {
            "im_A": im_a,
            "im_B": im_b,
            "im_A_depth": d_a,
            "im_B_depth": d_b,
            "nomatch_B": nomatch_t,
            "K1": k1,
            "K2": k2,
            "T_1to2": t_1to2,
            "im_A_identifier": f"{it['scene']}_iphone_{Path(it['ip_image']).stem}",
            "im_B_identifier": f"{it['scene']}_dslr_{Path(it['dslr_image']).stem}",
        }
