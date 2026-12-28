"""Label-level audit of four depth-resize ops against a no-resize reference.

Question: which op for resizing depth before romatch's ``get_gt_warp`` produces the fewest
wrong labels at the 560 training grid, per training source? Measurement only: no loader,
no data and no training code is modified.

Ops (each maps a native depth map with 0 = invalid to 560 x 560):
  shipped     romatch ``get_depth_tuple_transform_ops`` = torchvision ``Resize`` BILINEAR,
              antialias default (True in torchvision 0.20.1); what every trainer calls.
  bilinear    ``F.interpolate`` bilinear, align_corners=False, antialias=False.
  nearest     ``F.interpolate`` mode ``nearest-exact`` (no mixing of values).
  normalized  hole-aware: interp(d*m) / interp(m), bilinear antialias=True, 0 where the
              resized mask m <= 0.5 (the 2026-10-11 audit's variant).
Labels under each op: resize both depths with the op, then romatch ``get_gt_warp`` exactly
as training does (bilinear grid_sample point sampling, gate 0.05), at every loss scale.

Loss-side depth read (``--ops nearest,nearest_nnread``): upstream RobustLosses
never passed ``depth_interpolation_mode`` to ``get_gt_warp`` (robust_loss.py:126-134), so
before the depth-read patch even nearest-exact maps were read bilinearly, at the
grid point in A and at the projected point in B. ``nearest_nnread`` is the nearest-exact resize with that read switched to
``nearest``; its head-to-head anchor is ``nearest`` (same maps, bilinear read).

Loss scales. romatch's RobustLosses computes ground truth at scales 1, 2, 4, 8, 16 by calling
``get_gt_warp(..., H=560/s, W=560/s)`` on the SAME 560 depth maps (robust_loss.py:126-134).
At scale s the grid centres sit at (k + 0.5) s in 560 pixels, which for s >= 2 is a 560 pixel
BOUNDARY, so romatch's bilinear read blends two 560 neighbours for every op, nearest included.
Every row carries ``scale``; the reference is evaluated at the same coarse grid (native read at
the same continuous coordinate). The image check and the head-to-head run at scale 1 only.

REFERENCE (no depth resize at all). For each 560 pixel centre (x, y) = (j + 0.5, i + 0.5)
in romatch's half-integer convention, the native continuous coordinate is (x / sx, y / sy)
with sx = 560 / W_native, sy = 560 / H_native: the same per-axis scaling the loaders
apply to K. Depth is read from the NEAREST native pixel, floor(x / sx), floor(y / sy)
(clamped), so the value is an exact native sample with no mixing. The source-side index
is taken from torch's nearest-exact index map; ``src_tie_lines`` per row counts the 560
lines where that map differs from the exact rational floor((2j+1) n / 2R) (0 on every pair
of the 2026-10-12 run). A double-precision floor(x * W / R) does NOT work: it lands one
pixel low on exact ties (every 35th column on BlendedMVS, 768 / 560 = 48 / 35). The point is unprojected
along the 560 pixel ray with K1 at 560, moved by T_1to2 and projected with K2 at 560, using
romatch's own arithmetic (the + 1e-4 in the projection denominator included). Validity uses
romatch's three gates: source depth != 0; covisible 0 < x' < 559 and 0 < y' < 559; relative
depth error |z_B - z'| / z_B < 0.05, where z_B is the OTHER view's native depth read the
same way (nearest native pixel at the projected point).

Limitations of the reference, stated up front:
  * Coarse scales: the reference reads native pixel floor((2k + 1) s n / 2R) (exact integers),
    i.e. the native pixel holding the coarse cell's centre. At s >= 2 that centre is a 560
    pixel boundary, so no 560 op can reproduce it exactly; the coarse rows measure how much
    each op's 560 map, read between pixels, departs from the native truth there.
  * A 560 pixel covers a block of native pixels (about 1.8 x 1.4 on Hypersim, up to about
    3 x 3 on MegaDepth); nearest picks ONE of them. At a depth edge inside the block the
    reference commits to whichever surface owns the block's centre sample, and it aliases
    on inclined surfaces (the target-side read is a step function).
  * On the source side the reference reads exactly the value ``nearest-exact`` produces
    (same index rule), so the nearest op has ZERO displacement on jointly valid labels by
    construction. Its displacement columns are not evidence for it; only its gate
    disagreements (B-side bilinear sampling of the resized map vs the native nearest read)
    are. (Its residual displacement, 0.04 px max in the 2026-10-12 headline run and 0.10 px max
    in the 5x supplement, is romatch's own: get_gt_warp
    builds the grid with a float32 linspace, so the bilinear depth read at a pixel centre
    puts a weight near 1e-5 on the neighbour, visible only at depth jumps.) The MegaDepth
    image check below exists so that "which label is right" is not
    decided by this definition.
  * ScanNet++ cache depth is 373 x 560, so 560 x 560 is an upsample in y and an identity
    in x: antialiasing does nothing there and the ops differ only by interpolation.

Image evidence (MegaDepth only, as in the 2026-10-11 a2 script): high-pass (sigma 2) gray
ZNCC over a pixel SET, B sampled bilinearly at a warp and correlated with A on the same
pixels. Sets: displaced (> 1 px, jointly valid), op's warp vs reference's warp; false
no-match (reference valid, op invalid), reference's warp vs the unwarped null; false match
(op valid, reference invalid), op's warp vs the unwarped null. A set needs >= 50 pixels.

Head-to-head vs nearest (MegaDepth, scale 1, added after review): for each other op X the
pixels where X and nearest disagree, judged by the images instead of by the reference:
only-X (X valid, nearest invalid) with X's warp, only-nearest with nearest's warp, and jointly
valid labels displaced > 1 px between the two with both warps. Anchors: the unwarped null
(a wrong label) and a matched control, labels both the reference and nearest accept inside
the depth-variation band (within 3 px of a >= 5 % depth change or a hole), where these
disagreements live. Estimated real fraction of a set = (ZNCC - null) / (control - null),
clipped to [0, 1], pooled over pairs. Rough by construction (ZNCC is not linear in the
mixture), so it is quoted beside the raw ZNCCs, never alone.

Pair selection:
  hypersim   60 native pairs (strides 1, 2) from the training scenes of
             configs/hypersim_train_tranche1.json (present scenes minus the last 3, as the
             trainer splits), through the CORRECTED loader ``HypersimPairs`` (scene K_eff,
             R_eff, keyframe guard, semantic -1 kept). random.Random(0).sample of the index.
  megadepth  the a2 selection: np default_rng(0), 5 scenes of prep_scene_info[:-2], 6 pairs
             each, overlap (0.35, 0.9), shake_t=0, no flip (the trainer uses shake 32 and
             flips; both are applied after the resize and do not change the depth op).
             --md "scenes=20,per_scene=6,min=0.01,max=1.0" widens it (the trainer also
             draws from the 0.01 overlap band).
  blendedmvs 30 pairs, random.Random(0).sample of ``BlendedMVSPairs`` over the trainer's
             training scenes (all scenes minus the last 5).
  scannetpp  30 pairs, random.Random(0).sample of ``ScanNetPPPairs`` over the trainer's
             training scenes (config train list minus the last 5); NaN holes -> 0 as the
             loader does.

Run (CPU only):
  CUDA_VISIBLE_DEVICES=-1 .venv/Scripts/python.exe scripts/gt_audit/resize_ops_audit.py
Outputs under runs/gt_audit/resize_ops/: per_pair.csv, summary.csv, summary.json.

Loader parity: depth is checked against each trainer's own sample on every dataset. K and T
are checked only on Hypersim (3 pairs), where the audit builds them itself; on MegaDepth,
BlendedMVS and ScanNet++ the audit takes K and T from the loader's sample, so there is
nothing to check and summary.json reports null for them. BlendedMVS and Hypersim non-finite
depth is mapped to 0 by the loaders' own readers before the audit sees it.
"""

# ruff: noqa: N803, N806, N812  (RoMa matrix notation)
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

if not os.environ.get("CUDA_VISIBLE_DEVICES"):  # Windows drops empty env vars; -1 hides every GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from romatch.utils import get_depth_tuple_transform_ops
from romatch.utils.utils import get_gt_warp
from torchvision import transforms

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "training"))
sys.path.insert(0, str(REPO / "src"))
from gconbench.utils.paths import data_root, runs_root  # noqa: E402

R = 560
GATE = 0.05
OPS = ("shipped", "bilinear", "nearest", "normalized")  # default --ops
# Nearest-exact resize AND romatch's depth read inside get_gt_warp switched to
# nearest (upstream RobustLosses never passed depth_interpolation_mode, so runs 1-4 and the
# early experiments read bilinearly)
LOSS_READ = {"nearest_nnread": "nearest"}  # op -> get_gt_warp depth_interpolation_mode
ALL_OPS = (*OPS, *LOSS_READ)
SCALES = (1, 2, 4, 8, 16)  # romatch RobustLosses scales; GT at H = W = R / s on the 560 maps
BAND_R = 3  # depth-variation band radius (560 px) for the head-to-head control
HIST_EDGES = np.concatenate([[0.0], np.logspace(-6, 3, 1801)])
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

_SHIPPED = get_depth_tuple_transform_ops(resize=(R, R))


# ---------------- ops ----------------
def op_resize(name: str, d: torch.Tensor) -> torch.Tensor:
    """d: (H, W) float32 native depth, 0 = invalid -> (R, R)."""
    x = d[None, None]
    if name == "shipped":
        return _SHIPPED((x,))[0][0, 0]
    if name == "bilinear":
        return F.interpolate(x, size=(R, R), mode="bilinear", align_corners=False, antialias=False)[
            0, 0
        ]
    if name in ("nearest", "nearest_nnread"):
        return F.interpolate(x, size=(R, R), mode="nearest-exact")[0, 0]
    if name == "normalized":
        m = (x > 0).float()
        dr = F.interpolate(x * m, size=(R, R), mode="bilinear", align_corners=False, antialias=True)
        mr = F.interpolate(m, size=(R, R), mode="bilinear", align_corners=False, antialias=True)
        return torch.where(mr > 0.5, dr / mr.clamp_min(1e-6), torch.zeros_like(dr))[0, 0]
    raise ValueError(name)


def op_labels(name, dA, dB, K1, K2, T, scales=SCALES):
    """{scale: (xy px at 560, valid)} on the R/s grid, plus the resized A depth."""
    a, b = op_resize(name, dA), op_resize(name, dB)
    mode = LOSS_READ.get(name, "bilinear")  # bilinear = upstream RobustLosses, runs 1-4
    out = {}
    for s in scales:
        x2, p = get_gt_warp(
            a[None],
            b[None],
            T[None],
            K1[None],
            K2[None],
            depth_interpolation_mode=mode,
            H=R // s,
            W=R // s,
        )
        out[s] = ((x2[0] + 1) * R / 2, p[0] > 0)  # x2 is normalised by the 560 depth width
    return out, a


def parse_ops(spec: str | None) -> tuple[str, ...]:
    """--ops "a,b" -> ops in ALL_OPS order of the spec; None selects OPS. nearest
    must be in it: the head-to-head and the reference parity check are against it."""
    if not spec:
        return OPS
    ops = tuple(o for o in spec.split(",") if o)
    bad = [o for o in ops if o not in ALL_OPS]
    if bad:
        raise SystemExit(f"--ops: unknown {bad}; choose from {ALL_OPS}")
    if "nearest" not in ops:
        raise SystemExit("--ops must include nearest (the head-to-head anchor)")
    return ops


# ---------------- reference ----------------
def native_index(x, y, H, W):
    """560 half-integer coords -> nearest native pixel (row, col), clamped."""
    ix = torch.floor(x * (W / R))
    iy = torch.floor(y * (H / R))
    ix = torch.nan_to_num(ix, nan=0.0, posinf=W - 1, neginf=0.0).clamp(0, W - 1).long()
    iy = torch.nan_to_num(iy, nan=0.0, posinf=H - 1, neginf=0.0).clamp(0, H - 1).long()
    return iy, ix


def _ne_index(n_in: int) -> torch.Tensor:
    """Native index nearest-exact picks for each of the R output centres along one axis."""
    ramp = torch.arange(n_in, dtype=torch.float32)[None, None, None, :]
    return F.interpolate(ramp, size=(1, R), mode="nearest-exact")[0, 0, 0].long()


def exact_index(n_in: int, s: int = 1) -> torch.Tensor:
    """Native pixel holding the centre (k + 0.5) s of each cell of the R/s grid:
    floor((2k + 1) s n / 2R) in exact integer arithmetic."""
    k = torch.arange(R // s)
    return torch.div((2 * k + 1) * s * n_in, 2 * R, rounding_mode="floor")


def tie_lines(n_in: int) -> int:
    """Output lines (scale 1) where torch's nearest-exact index differs from the exact
    rational floor; 0 means the reference's source read IS the nearest op's value."""
    return int((_ne_index(n_in) != exact_index(n_in, 1)).sum())


def reference_labels(dA, dB, K1, K2, T, s=1):
    """No-resize labels on the R/s grid: (xy px at 560, valid, source depth)."""
    HA, WA = dA.shape
    HB, WB = dB.shape
    G = R // s
    c = (torch.arange(G, dtype=torch.float64) + 0.5) * s
    gy, gx = torch.meshgrid(c, c, indexing="ij")
    iy = exact_index(HA, s)[:, None].expand(G, G)
    ix = exact_index(WA, s)[None, :].expand(G, G)
    z = dA.double()[iy, ix]
    p = torch.stack([gx * z, gy * z, z], 0).reshape(3, -1)
    cam = K1.double().inverse() @ p
    cam = T.double()[:3, :3] @ cam + T.double()[:3, [3]]
    zc = cam[2]
    h = K2.double() @ cam
    xb = h[0] / (h[2] + 1e-4)
    yb = h[1] / (h[2] + 1e-4)
    cov = (xb > 0) & (xb < R - 1) & (yb > 0) & (yb < R - 1)
    jy, jx = native_index(xb, yb, HB, WB)
    zb = dB.double()[jy, jx]
    with torch.no_grad():
        rel = ((zb - zc) / zb).abs()
    valid = (z.reshape(-1) != 0) & cov & (rel < GATE)
    xy = torch.stack([xb, yb], -1).reshape(G, G, 2)
    return xy, valid.reshape(G, G), z


def depth_band(z: torch.Tensor, r: int = BAND_R) -> torch.Tensor:
    """bool map of z's (H, W) grid: within r cells of a >= GATE relative depth change
    or a hole."""
    zz = z.reshape(1, 1, *z.shape[-2:]).float()
    k = 2 * r + 1
    near_hole = F.max_pool2d((zz == 0).float(), k, 1, r) > 0
    mx = F.max_pool2d(zz, k, 1, r)
    mn = -F.max_pool2d(-torch.where(zz > 0, zz, torch.full_like(zz, float("inf"))), k, 1, r)
    return (near_hole | ((mx - mn) / mn > GATE))[0, 0]


# ---------------- image evidence ----------------
def gray(im):
    x = im * STD + MEAN
    return 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]


def gblur(x, s=2.0):
    r = int(3 * s)
    k = torch.exp(-(torch.arange(-r, r + 1, dtype=torch.float64) ** 2) / (2 * s * s))
    k = (k / k.sum()).float()
    x = x[None, None]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k[None, None, None, :])
    x = F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k[None, None, :, None])
    return x[0, 0]


def zncc(a, b, m):
    if int(m.sum()) < 50:
        return None
    a = a[m].double()
    b = b[m].double()
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def grid_centres(s: int) -> torch.Tensor:
    """(R/s, R/s, 2) xy of the scale-s grid points in 560 px: (k + 0.5) s."""
    c = (torch.arange(R // s, dtype=torch.float64) + 0.5) * s
    gy, gx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([gx, gy], -1)


def loss_read_h2h(hA, hB, xy_op, v_op, xy_n, v_n, v_ref, z_ref, s) -> dict:
    """Image head-to-head of a loss-read op vs nearest (same maps, bilinear read) on
    the scale-s grid: A is read at the grid points, B at each op's warp; the null is
    B at the same points, the control the labels both the reference and nearest accept
    inside the depth band (radius BAND_R 560 px, at least one grid cell)."""
    g = grid_centres(s)
    a = sample_px(hA, g)
    wb_op, wb_n, null = sample_px(hB, xy_op), sample_px(hB, xy_n), sample_px(hB, g)
    ctrl = v_ref & v_n & depth_band(z_ref, max(1, -(-BAND_R // s)))
    only_op, only_near, jn = v_op & ~v_n, v_n & ~v_op, v_op & v_n
    dn = jn.clone()
    dn[jn] = (xy_op - xy_n).norm(dim=-1)[jn] > 1
    return dict(
        n_ctrl_band=int(ctrl.sum()),
        zncc_ctrl_band=zncc(a, wb_n, ctrl),
        h2h_n_only_op=int(only_op.sum()),
        h2h_zncc_op_on_only_op=zncc(a, wb_op, only_op),
        h2h_zncc_null_on_only_op=zncc(a, null, only_op),
        h2h_n_only_near=int(only_near.sum()),
        h2h_zncc_near_on_only_near=zncc(a, wb_n, only_near),
        h2h_zncc_null_on_only_near=zncc(a, null, only_near),
        h2h_n_disp=int(dn.sum()),
        h2h_zncc_op_on_disp=zncc(a, wb_op, dn),
        h2h_zncc_near_on_disp=zncc(a, wb_n, dn),
        h2h_zncc_null_on_disp=zncc(a, null, dn),
    )


def sample_px(img, xy):
    g = torch.stack([2 * xy[..., 0] / R - 1, 2 * xy[..., 1] / R - 1], -1).float()
    return F.grid_sample(img[None, None], g[None], mode="bilinear", align_corners=False)[0, 0]


# ---------------- datasets ----------------
def hypersim_pairs(n, droot):
    from hypersim_pairs import HypersimPairs, _meters_per_asset_unit

    cfg = json.loads((REPO / "configs" / "hypersim_train_tranche1.json").read_text())["scenes"]
    present = [s for s in cfg if (droot / "hypersim" / s / ".downloaded").is_file()]
    train = present[:-3]
    ladder = {"001", "006", "011", "016", "021", "026", "031", "036", "041", "046"}
    assert not [s for s in train if s.split("_")[1] in ladder]
    ds = HypersimPairs(droot / "hypersim", train, ht=R, wt=R, cells={"native": 1.0}, paste_p=0.0)
    picks = random.Random(0).sample(range(len(ds)), n)
    for k, i in enumerate(picks):
        scene, cam, a, b = ds.index[i]
        sdir, _final, geom = ds._paths(scene, cam, a)
        with h5py.File(geom / f"frame.{a:04d}.depth_meters.hdf5", "r") as f:
            h, w = f["dataset"].shape
        k_eff, r_eff = ds._camera(scene, w, h)
        mpu = _meters_per_asset_unit(sdir)
        dA = torch.from_numpy(ds._depth_z(geom, a, k_eff))
        dB = torch.from_numpy(ds._depth_z(geom, b, k_eff))
        T = torch.tensor(
            ds._pose(sdir, cam, b, mpu, r_eff) @ np.linalg.inv(ds._pose(sdir, cam, a, mpu, r_eff)),
            dtype=torch.float,
        )
        K = torch.tensor(k_eff, dtype=torch.float)
        K[0] *= R / w
        K[1] *= R / h
        check = None
        if k < 3:  # loader parity: the trainer's own sample for this index
            s = ds[i]
            check = dict(
                depth=float((s["im_A_depth"] - op_resize("shipped", dA)).abs().max()),
                K=float((s["K1"] - K).abs().max()),
                T=float((s["T_1to2"] - T).abs().max()),
            )
        yield dict(
            pair=f"{scene}/{cam}/{a:04d}-{b:04d}",
            dA=dA,
            dB=dB,
            K1=K,
            K2=K.clone(),
            T=T,
            check=check,
        )


MD = dict(scenes=5, per_scene=6, min=0.35, max=0.9)  # the a2 selection; --md overrides


def megadepth_pairs(n, droot):
    from romatch.datasets.megadepth import MegadepthBuilder

    md = droot / "megadepth"
    np.random.seed(0)  # MegadepthScene uses the global rng (shake / pair cap)
    rng = np.random.default_rng(0)
    prep = sorted(p[:-4] for p in os.listdir(md / "prep_scene_info") if p.endswith(".npy"))
    scenes = sorted(str(s) for s in rng.choice(prep[:-2], int(MD["scenes"]), replace=False))
    mb = MegadepthBuilder(data_root=str(md), loftr_ignore=True, imc21_ignore=True)
    built = mb.build_scenes(
        split="custom",
        scene_names=[s + ".npy" for s in scenes],
        min_overlap=MD["min"],
        max_overlap=MD["max"],
        ht=R,
        wt=R,
        shake_t=0,
        use_horizontal_flip_aug=False,
        rot_prob=0,
    )
    assert len(built) == len(scenes), "a selected scene was dropped by the builder's ignore lists"
    out = 0
    for sc, ds in zip(scenes, built, strict=False):
        idxs = rng.choice(len(ds), min(int(MD["per_scene"]), len(ds)), replace=False)
        for pi in idxs:
            if out >= n:
                return
            d = ds[int(pi)]
            i1, i2 = ds.pairs[int(pi)]
            raw = []
            for ii in (i1, i2):
                with h5py.File(os.path.join(str(md), ds.depth_paths[ii]), "r") as f:
                    raw.append(torch.from_numpy(np.array(f["depth"])).float())
            check = dict(
                depth=max(
                    float((d["im_A_depth"] - op_resize("shipped", raw[0])).abs().max()),
                    float((d["im_B_depth"] - op_resize("shipped", raw[1])).abs().max()),
                )
            )
            gA, gB = gray(d["im_A"]), gray(d["im_B"])
            out += 1
            yield dict(
                pair=f"{sc}:{os.path.basename(ds.image_paths[i1])}|{os.path.basename(ds.image_paths[i2])}",
                dA=raw[0],
                dB=raw[1],
                K1=d["K1"],
                K2=d["K2"],
                T=d["T_1to2"],
                check=check,
                hA=gA - gblur(gA),
                hB=gB - gblur(gB),
            )


def blendedmvs_pairs(n, droot):
    from blendedmvs_pairs import BlendedMVSPairs

    root = droot / "blendedmvs"
    scenes = sorted(p.name for p in root.iterdir() if (p / "cams" / "pair.txt").is_file())
    ds = BlendedMVSPairs(root, scenes[:-5], ht=R, wt=R)
    picks = random.Random(0).sample(range(len(ds)), n)
    for i in picks:
        scene, a, b = ds.index[i]
        _, da, _, _ = ds._view(scene, a)
        _, db, _, _ = ds._view(scene, b)
        dA, dB = (
            torch.from_numpy(da),
            torch.from_numpy(db),
        )  # read_depth already maps non-finite to 0
        s = ds[i]
        check = dict(
            depth=max(
                float((s["im_A_depth"] - op_resize("shipped", dA)).abs().max()),
                float((s["im_B_depth"] - op_resize("shipped", dB)).abs().max()),
            )
        )
        yield dict(
            pair=f"{scene}:{a:08d}-{b:08d}",
            dA=dA,
            dB=dB,
            K1=s["K1"],
            K2=s["K2"],
            T=s["T_1to2"],
            check=check,
        )


def scannetpp_pairs(n, droot):
    from scannetpp_train_pairs import ScanNetPPPairs

    cfg = json.loads((REPO / "configs" / "scannetpp_eval_scenes.json").read_text(encoding="utf-8"))
    train = list(cfg["train"])[:-5]
    ds = ScanNetPPPairs(droot / "scannetpp", scenes=train, ht=R, wt=R, paste_p=0.0)
    picks = random.Random(0).sample(range(len(ds)), n)
    for i in picks:
        s_idx, a, b = ds.index[i]
        scene = ds.scenes[s_idx]
        _, da = ds._load(scene, a)
        _, db = ds._load(scene, b)
        dA, dB = torch.from_numpy(da), torch.from_numpy(db)
        s = ds[i]
        check = dict(
            depth=max(
                float((s["im_A_depth"] - op_resize("shipped", dA)).abs().max()),
                float((s["im_B_depth"] - op_resize("shipped", dB)).abs().max()),
            )
        )
        yield dict(
            pair=f"{scene['id']}:{scene['names'][a]}-{scene['names'][b]}",
            dA=dA,
            dB=dB,
            K1=s["K1"],
            K2=s["K2"],
            T=s["T_1to2"],
            check=check,
        )


SOURCES = {
    "hypersim": hypersim_pairs,
    "megadepth": megadepth_pairs,
    "blendedmvs": blendedmvs_pairs,
    "scannetpp": scannetpp_pairs,
}


# ---------------- per pair ----------------
def audit_pair(ds_name, P, hist, ops=OPS):
    args = (P["dA"], P["dB"], P["K1"], P["K2"], P["T"])
    refs = {s: reference_labels(*args, s=s) for s in SCALES}
    labels = {op: op_labels(op, *args) for op in ops}
    img = "hA" in P
    if img:
        hA, hB = P["hA"], P["hB"]
        xy_ref1, v_ref1, z_ref1 = refs[1]
        xyN, vN = labels["nearest"][0][1]
        band = depth_band(z_ref1)
        wB_ref, wB_near = sample_px(hB, xy_ref1), sample_px(hB, xyN)
        ctrl_band, ctrl_rest = v_ref1 & vN & band, v_ref1 & vN & ~band
        anchors = dict(
            n_ctrl_band=int(ctrl_band.sum()),
            zncc_ctrl_band=zncc(hA, wB_near, ctrl_band),
            n_ctrl_rest=int(ctrl_rest.sum()),
            zncc_ctrl_rest=zncc(hA, wB_near, ctrl_rest),
        )
    rows = []
    for op in ops:
        lab, a_rs = labels[op]
        for s in SCALES:
            xy_ref, v_ref, z_ref = refs[s]
            xy, v = lab[s]
            G = R // s
            n_rv, n_ri = int(v_ref.sum()), int((~v_ref).sum())
            fnm = v_ref & ~v
            fm = ~v_ref & v
            joint = v_ref & v
            disp = (xy - xy_ref).norm(dim=-1)[joint].double().numpy()
            hist[(ds_name, op, s)] += np.histogram(np.clip(disp, 0, 999.0), HIST_EDGES)[0]
            r = dict(
                dataset=ds_name,
                pair=P["pair"],
                op=op,
                scale=s,
                n_pixels=G * G,
                native_A="x".join(map(str, P["dA"].shape)),
                native_B="x".join(map(str, P["dB"].shape)),
                src_tie_lines=tie_lines(P["dA"].shape[0]) + tie_lines(P["dA"].shape[1]),
                n_ref_valid=n_rv,
                n_ref_invalid=n_ri,
                n_op_valid=int(v.sum()),
                ref_valid_frac=n_rv / (G * G),
                op_valid_frac=float(v.float().mean()),
                n_false_nomatch=int(fnm.sum()),
                n_false_match=int(fm.sum()),
                n_joint=int(joint.sum()),
                false_nomatch_rate=float(fnm.sum()) / max(n_rv, 1),
                false_match_rate=float(fm.sum()) / max(n_ri, 1),
                n_disp_gt05=int((disp > 0.5).sum()),
                n_disp_gt1=int((disp > 1).sum()),
                disp_gt05_frac=float((disp > 0.5).mean()) if disp.size else 0.0,
                disp_gt1_frac=float((disp > 1).mean()) if disp.size else 0.0,
                disp_sum=float(disp.sum()),
                disp_mean=float(disp.mean()) if disp.size else 0.0,
                disp_median=float(np.median(disp)) if disp.size else 0.0,
                disp_p99=float(np.quantile(disp, 0.99)) if disp.size else 0.0,
                disp_max=float(disp.max()) if disp.size else 0.0,
            )
            if s == 1 and op == "nearest":  # the reference's source read must equal nearest-exact
                r["ref_vs_nearest_srcdepth_maxdiff"] = float(
                    (z_ref.reshape(R, R) - a_rs.double()).abs().max()
                )
            if s == 1 and img:
                wB_op = sample_px(hB, xy)
                dsel = joint.clone()
                dsel[joint] = torch.from_numpy(disp > 1)
                r.update(
                    zncc_op_on_disp=zncc(hA, wB_op, dsel),
                    zncc_ref_on_disp=zncc(hA, wB_ref, dsel),
                    zncc_ref_on_fnm=zncc(hA, wB_ref, fnm),
                    zncc_null_on_fnm=zncc(hA, hB, fnm),
                    zncc_op_on_fm=zncc(hA, wB_op, fm),
                    zncc_null_on_fm=zncc(hA, hB, fm),
                    zncc_ref_on_refvalid=zncc(hA, wB_ref, v_ref),
                    **anchors,
                )
                if op != "nearest" and op not in LOSS_READ:  # head-to-head vs nearest
                    only_op, only_near, jn = v & ~vN, vN & ~v, v & vN
                    dn = jn.clone()
                    dn[jn] = (xy - xyN).norm(dim=-1)[jn] > 1
                    r.update(
                        h2h_n_only_op=int(only_op.sum()),
                        h2h_zncc_op_on_only_op=zncc(hA, wB_op, only_op),
                        h2h_zncc_null_on_only_op=zncc(hA, hB, only_op),
                        h2h_n_only_near=int(only_near.sum()),
                        h2h_zncc_near_on_only_near=zncc(hA, wB_near, only_near),
                        h2h_zncc_null_on_only_near=zncc(hA, hB, only_near),
                        h2h_n_disp=int(dn.sum()),
                        h2h_zncc_op_on_disp=zncc(hA, wB_op, dn),
                        h2h_zncc_near_on_disp=zncc(hA, wB_near, dn),
                        h2h_zncc_null_on_disp=zncc(hA, hB, dn),
                    )
            if img and op in LOSS_READ:  # every scale: the A-side read changes there
                xy_n, v_n = labels["nearest"][0][s]
                r.update(loss_read_h2h(hA, hB, xy, v, xy_n, v_n, v_ref, z_ref, s))
            rows.append(r)
    return rows


def hist_median(h):
    c = np.cumsum(h)
    if c[-1] == 0:
        return 0.0
    k = int(np.searchsorted(c, c[-1] / 2))
    return float(HIST_EDGES[k + 1])  # upper edge of the median bin (0.5 % relative resolution)


def wmean(df, val, w):
    m = df[val].notna() & (df[w] >= 50)
    return float((df.loc[m, val] * df.loc[m, w]).sum() / df.loc[m, w].sum()) if m.any() else None


def summarize(df, hist):
    out = []
    for (ds, op, sc), g in df.groupby(["dataset", "op", "scale"], sort=False):
        s = dict(
            dataset=ds,
            op=op,
            scale=sc,
            n_pairs=len(g),
            ref_valid_frac=g.n_ref_valid.sum() / g.n_pixels.sum(),
            op_valid_frac=g.n_op_valid.sum() / g.n_pixels.sum(),
            false_nomatch_rate=g.n_false_nomatch.sum() / g.n_ref_valid.sum(),
            false_match_rate=g.n_false_match.sum() / g.n_ref_invalid.sum(),
            disp_gt05_frac=g.n_disp_gt05.sum() / g.n_joint.sum(),
            disp_gt1_frac=g.n_disp_gt1.sum() / g.n_joint.sum(),
            disp_mean=g.disp_sum.sum() / g.n_joint.sum(),
            disp_median=hist_median(hist[(ds, op, sc)]),
            disp_max=g.disp_max.max(),
            pairs_fnm_gt1pct=int((g.false_nomatch_rate > 0.01).sum()),
            pair_median_fnm=float(g.false_nomatch_rate.median()),
        )
        if "zncc_ref_on_refvalid" in g.columns and g.zncc_ref_on_refvalid.notna().any():
            s.update(
                zncc_op_on_disp=wmean(g, "zncc_op_on_disp", "n_disp_gt1"),
                zncc_ref_on_disp=wmean(g, "zncc_ref_on_disp", "n_disp_gt1"),
                ref_wins_on_disp=int((g.zncc_ref_on_disp > g.zncc_op_on_disp).sum()),
                comparable_on_disp=int(
                    (g.zncc_ref_on_disp.notna() & g.zncc_op_on_disp.notna()).sum()
                ),
                zncc_ref_on_fnm=wmean(g, "zncc_ref_on_fnm", "n_false_nomatch"),
                zncc_null_on_fnm=wmean(g, "zncc_null_on_fnm", "n_false_nomatch"),
                zncc_op_on_fm=wmean(g, "zncc_op_on_fm", "n_false_match"),
                zncc_null_on_fm=wmean(g, "zncc_null_on_fm", "n_false_match"),
                zncc_ref_on_refvalid=wmean(g, "zncc_ref_on_refvalid", "n_ref_valid"),
                zncc_ctrl_band=wmean(g, "zncc_ctrl_band", "n_ctrl_band"),
                zncc_ctrl_rest=wmean(g, "zncc_ctrl_rest", "n_ctrl_rest"),
            )
        out.append(s)
    return pd.DataFrame(out)


# ---------------- head-to-head vs nearest (image datasets, scale 1) ----------------
H2H_SETS = (  # (count column, zncc column, null column)
    ("h2h_n_only_op", "h2h_zncc_op_on_only_op", "h2h_zncc_null_on_only_op"),
    ("h2h_n_only_near", "h2h_zncc_near_on_only_near", "h2h_zncc_null_on_only_near"),
    ("h2h_n_disp", "h2h_zncc_op_on_disp", "h2h_zncc_null_on_disp"),
    ("h2h_n_disp", "h2h_zncc_near_on_disp", "h2h_zncc_null_on_disp"),
)


def _frac_real(z, null, ctrl):
    if z is None or null is None or ctrl is None or ctrl - null <= 0:
        return None
    return float(np.clip((z - null) / (ctrl - null), 0.0, 1.0))


def h2h_estimate(g: pd.DataFrame) -> dict:
    """Pooled head-to-head of one op vs nearest over the pair rows g (scale 1, one op).
    Counts as fractions of ALL 560 pixels; 'real' via the band-control mixture estimate."""
    npix = float(g.n_pixels.sum())
    ctrl = wmean(g, "zncc_ctrl_band", "n_ctrl_band")
    z = {zc: wmean(g, zc, nc) for nc, zc, _ in H2H_SETS}
    nul = {zc: wmean(g, nl, nc) for nc, zc, nl in H2H_SETS}
    f = {zc: _frac_real(z[zc], nul[zc], ctrl) for _, zc, _ in H2H_SETS}
    n_oo, n_on, n_d = (
        g.h2h_n_only_op.sum() / npix,
        g.h2h_n_only_near.sum() / npix,
        g.h2h_n_disp.sum() / npix,
    )
    f_oo, f_on = f["h2h_zncc_op_on_only_op"], f["h2h_zncc_near_on_only_near"]
    f_dop, f_dnear = f["h2h_zncc_op_on_disp"], f["h2h_zncc_near_on_disp"]
    if n_d == 0:  # no label displaced between the two: no displaced-label error either
        f_dop = f_dnear = 1.0
    out = dict(
        ctrl_band_zncc=ctrl,
        only_op_frac=n_oo,
        only_near_frac=n_on,
        disp_frac=n_d,
        **{f"zncc:{k}": v for k, v in z.items()},
        **{f"null:{k}": v for k, v in nul.items()},
        **{f"real:{k}": v for k, v in f.items()},
        near_wins_on_disp=int((g.h2h_zncc_near_on_disp > g.h2h_zncc_op_on_disp).sum()),
        comparable_on_disp=int(
            (g.h2h_zncc_near_on_disp.notna() & g.h2h_zncc_op_on_disp.notna()).sum()
        ),
    )
    if None in (f_oo, f_on, f_dop, f_dnear):
        return out
    out.update(
        op_wrong_accept=n_oo * (1 - f_oo),
        near_wrong_accept=n_on * (1 - f_on),
        op_wrong_disp=n_d * (1 - f_dop),
        near_wrong_disp=n_d * (1 - f_dnear),
        op_drops_real=n_on * f_on,
        near_drops_real=n_oo * f_oo,
    )
    out["op_wrong"] = out["op_wrong_accept"] + out["op_wrong_disp"]
    out["near_wrong"] = out["near_wrong_accept"] + out["near_wrong_disp"]
    out["wrong_diff_op_minus_near"] = out["op_wrong"] - out["near_wrong"]
    out["dropped_diff_op_minus_near"] = out["op_drops_real"] - out["near_drops_real"]
    out["all_errors_diff_op_minus_near"] = (
        out["wrong_diff_op_minus_near"] + out["dropped_diff_op_minus_near"]
    )
    return out


def head_to_head(df: pd.DataFrame, n_boot: int = 2000) -> list[dict]:
    out = []
    keys = (
        "wrong_diff_op_minus_near",
        "dropped_diff_op_minus_near",
        "all_errors_diff_op_minus_near",
    )
    if "h2h_n_only_op" not in df.columns:
        return out
    # resize ops carry h2h columns at scale 1, loss-read ops at every scale
    for (ds, op, sc), g in df[df.op != "nearest"].groupby(["dataset", "op", "scale"], sort=False):
        if g.h2h_n_only_op.isna().all():
            continue
        g = g.reset_index(drop=True)
        e = dict(dataset=ds, op=op, scale=int(sc), vs="nearest", n_pairs=len(g))
        e.update(h2h_estimate(g))
        scene = g.pair.str.split(":").str[0]
        e["n_scenes"] = int(scene.nunique())
        rng = np.random.default_rng(0)
        for unit, groups in (
            ("pair", [[i] for i in range(len(g))]),
            ("scene", [list(ix) for ix in g.groupby(scene).indices.values()]),
        ):
            bs = {k: [] for k in keys}
            for _ in range(n_boot):
                pick = rng.integers(0, len(groups), len(groups))
                b = h2h_estimate(g.iloc[[i for j in pick for i in groups[j]]])
                for k in keys:
                    if k in b:
                        bs[k].append(b[k])
            for k in keys:
                if bs[k]:
                    e[f"{k}_ci95_{unit}"] = [
                        float(np.quantile(bs[k], 0.025)),
                        float(np.quantile(bs[k], 0.975)),
                    ]
        out.append(e)
    return out


def op_equality_check(d: torch.Tensor) -> dict:
    """Shipped op (romatch) vs torchvision Resize default and F.interpolate variants."""
    x = d[None, None]
    shipped = _SHIPPED((x,))[0]
    tv = transforms.Resize((R, R), transforms.InterpolationMode.BILINEAR)(x)
    aa = F.interpolate(x, size=(R, R), mode="bilinear", align_corners=False, antialias=True)
    na = F.interpolate(x, size=(R, R), mode="bilinear", align_corners=False, antialias=False)
    return dict(
        native_shape=list(d.shape),
        vs_torchvision_resize_default=float((shipped - tv).abs().max()),
        vs_interpolate_antialias_true=float((shipped - aa).abs().max()),
        vs_interpolate_antialias_false=float((shipped - na).abs().max()),
    )


def _maxkey(v, key):
    vals = [c[key] for c in v if key in c]
    return max(vals) if vals else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="hypersim,megadepth,blendedmvs,scannetpp")
    ap.add_argument("--n", default="hypersim=60,megadepth=30,blendedmvs=30,scannetpp=30")
    ap.add_argument(
        "--md",
        default=None,
        help='MegaDepth selection override, e.g. "scenes=20,per_scene=6,min=0.01,max=1.0"',
    )
    ap.add_argument(
        "--out", default=None, help="output dir (default: runs_root()/gt_audit/resize_ops)"
    )
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument(
        "--ops",
        default=None,
        help=f"comma list from {ALL_OPS} (default: {OPS}); must include "
        "nearest. nearest_nnread = nearest-exact resize + nearest depth read in the loss "
        "(depth-read comparison)",
    )
    args = ap.parse_args()
    ops = parse_ops(args.ops)
    torch.set_num_threads(args.threads)
    assert not torch.cuda.is_available(), "run with CUDA_VISIBLE_DEVICES=-1 (CPU only)"
    ns = {k: int(v) for k, v in (kv.split("=") for kv in args.n.split(","))}
    if args.md:
        MD.update({k: float(v) for k, v in (kv.split("=") for kv in args.md.split(","))})
    out = Path(args.out) if args.out else runs_root() / "gt_audit" / "resize_ops"
    out.mkdir(parents=True, exist_ok=True)
    droot = data_root()
    rows, checks, eq, timing = [], {}, {}, {}
    hist = {
        (d, o, s): np.zeros(len(HIST_EDGES) - 1, np.int64)
        for d in SOURCES
        for o in ops
        for s in SCALES
    }
    for name in args.datasets.split(","):
        t0 = time.time()
        checks[name] = []
        for P in SOURCES[name](ns[name], droot):
            if name not in eq:
                eq[name] = op_equality_check(P["dA"])
            rows += audit_pair(name, P, hist, ops)
            checks[name].append(dict(pair=P["pair"], **(P["check"] or {})))
            print(
                f"[{name}] {len(checks[name])}/{ns[name]} {P['pair']} {time.time() - t0:.0f}s",
                flush=True,
            )
        timing[name] = time.time() - t0
        pd.DataFrame(rows).to_csv(out / "per_pair.csv", index=False)  # checkpoint per dataset
    df = pd.DataFrame(rows)
    summ = summarize(df, hist)
    h2h = head_to_head(df)
    df.to_csv(out / "per_pair.csv", index=False)
    summ.to_csv(out / "summary.csv", index=False)
    loader_parity = {
        k: dict(
            n_depth_checked=sum(1 for c in v if "depth" in c),
            max_depth_diff=_maxkey(v, "depth"),
            n_KT_checked=sum(1 for c in v if "K" in c),
            max_K_diff=_maxkey(v, "K"),
            max_T_diff=_maxkey(v, "T"),
        )
        for k, v in checks.items()
    }
    near = df[(df.op == "nearest") & (df.scale == 1)]
    with open(out / "summary.json", "w") as fh:
        json.dump(
            dict(
                R=R,
                gate=GATE,
                ops=ops,
                scales=SCALES,
                torch=torch.__version__,
                torchvision=__import__("torchvision").__version__,
                n_pairs={k: len(v) for k, v in checks.items()},
                megadepth_selection=MD,
                runtime_s=timing,
                shipped_op_equality=eq,
                loader_parity=loader_parity,
                reference_vs_nearest_srcdepth_maxdiff=float(
                    near.ref_vs_nearest_srcdepth_maxdiff.max()
                ),
                max_src_tie_lines=int(df.src_tie_lines.max()),
                head_to_head_vs_nearest=h2h,
                summary=summ.to_dict(orient="records"),
            ),
            fh,
            indent=1,
            default=float,
        )
    with pd.option_context(
        "display.width", 250, "display.max_columns", 40, "display.max_rows", 200
    ):
        print(summ[summ.scale == 1])
    for e in h2h:
        print(json.dumps(e, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
