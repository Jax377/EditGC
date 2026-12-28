"""Fine-tune RoMa v1 on the training cells below. The base is roma_indoor.

Cells and target shares (renormalized if a source is absent):
  replay_megadepth  0.20   MegadepthBuilder on the local subset (RoMa's recipe:
                           two overlap bands 0.01/0.35, flip aug, shake 32)
  replay_bmvs       0.15   BlendedMVS low-res pairs (blendedmvs_pairs.py)
  hs_native         0.20   Hypersim strided trajectory pairs
  hs_zero + mm_zero 0.15   intrinsic rebuilds (incl. texture swap) + multilum
                           real fixed-camera relights, GT = identity
  hs_crossed + homography 0.20  rebuild-on-motion + multilum relight x homography
  (unmatchable ~10% arrives via paste_p=0.15 inside the non-replay cells)

Every batch is HOMOGENEOUS in cell (a weighted scheduler picks the cell per
step): per-cell loss curves stay clean and batches never mix key sets
(replay items have no nomatch_B).

Splits (plan §3): Hypersim = tranche scenes only (--hypersim-tranches, default 1
and 2), last 3 of each tranche held out as val; multilum = train scenes minus the 14n_* DEV building (extra_cells),
last 30 as val; MegaDepth = local subset minus the last 2 scenes (val).
Eval volumes/scenes never enter here by construction.

Checkpoints land in runs/geowarp/{run_id}/ckpt_step*.pt every --ckpt-every
steps. Score them with scripts/geowarp_probe.py.
--resume continues from the newest checkpoint in the run dir.

Objective provenance (Audit D, docs/metric_fidelity.md): the romatch that WSL
imports is external/clones/roma_v1 (gitignored), upstream RoMa commit 77f8d68
plus the two GeoWarp commits in scripts/training/romatch_geowarp_nomatchB.patch
(the nomatch_B block in romatch/losses/robust_loss.py). Every run 1-4 trained
against that tree (torch 2.11.0+cu130, fused-local-corr 0.3.211). The guard
below refuses to train against an unpatched romatch.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import inspect
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent))

import depth_resize as dz
import geowarp_v2_lib as lib  # torch-only at import; code_fingerprint for provenance
import label_fixes as lfx
import romatch
from blendedmvs_pairs import BlendedMVSPairs
from extra_cells import (
    MULTILUM_PAIR_MODES,
    HomographyPlanarPairs,
    MultilumZeroMotion,
    list_train_scenes,
)
from hypersim_pairs import HypersimPairs
from multilum_drift import DRIFT_CONFIG, load_drift
from romatch import roma_indoor
from romatch.losses.robust_loss import RobustLosses
from romatch.train.train import train_k_steps
from romatch.utils.utils import to_cuda
from sampling import (
    ITEM_KEYS,
    SCHEMES,
    VAL_SEED,
    CellIndexStream,
    KeyedGlobalRng,
    check_stream_resume,
    consumed_batches,
    sampling_state,
    schedule_cell,
)
from scannetpp_crossed_dataset import ScanNetPPCrossed, crossed_val_sets, gate_fingerprint
from scannetpp_train_pairs import ScanNetPPPairs
from tqdm import tqdm
from training_exclusions import load_exclusions, log_removed

# GeoWarp patches of the romatch clone (RoMa 77f8d68 + scripts/training/*.patch)
ROMATCH_PATCHES = {
    "nomatch_B": ("romatch_geowarp_nomatchB.patch", '"nomatch_B" in batch'),
    "loss_depth_read": (
        "romatch_geowarp_loss_depth_read.patch",
        "depth_interpolation_mode=self.depth_interpolation_mode",
    ),
}


def missing_romatch_patches(losses_cls) -> list[str]:
    """The ROMATCH_PATCHES whose code is not in losses_cls.forward ([] = patched)."""
    src = inspect.getsource(losses_cls.forward)
    return [f"{k} ({f})" for k, (f, needle) in ROMATCH_PATCHES.items() if needle not in src]


if missing := missing_romatch_patches(RobustLosses):
    raise SystemExit(
        f"romatch RobustLosses lacks the GeoWarp patches {missing} (scripts/training/, on "
        "RoMa 77f8d68); training would silently use a different objective. Imported from "
        f"{romatch.__file__}"
    )

REPO = Path(__file__).resolve().parents[2]
# build_cells / build_val_cells / build_train_loaders read args.item_key and
# args.multilum_pairs (stream_kw); train_geowarp_v2's recipe code checks this
SUPPORTS_ITEM_KEY = True
HS_VAL_PER_TRANCHE = 3
# The Hypersim training tranches by number (configs/), each a {"scenes": [...]} list in
# ascending scene id; --hypersim-tranches and the v2 recipe key hypersim_tranches pick
# from them. Early runs trained on 1 and 2 (HS_TRANCHES_DEFAULT).
HS_TRANCHE_FILES = {
    1: "hypersim_train_tranche1.json",
    2: "hypersim_train_tranche2.json",
    3: "hypersim_train_tranche3.json",
}
HS_TRANCHES_DEFAULT = (1, 2)
# Hypersim index pairs that fail audit C7 (semantic -1 depth that disagrees across frames,
# 2026-10-17), dropped from the Hypersim train
# cells at index build when the run asks for it (--hypersim-pair-exclusions, v2 recipe key
# hypersim_pair_exclusions); off reproduces every run before it
HS_PAIR_EXCLUSIONS = REPO / "configs" / "hypersim_pair_exclusions.json"
MM_VAL = 30
MD_VAL = 2
BMVS_VAL = 5
SPP_VAL = 5  # last N ScanNet++ TRAIN scenes held out for val (the `test` key is
# a disjoint set of scenes downloaded solely to stay held out; never touched here)


def cell_note(name: str, share: float, dataset) -> str:
    """One cell of the run header: share and size; a gated cell (the ScanNet++
    crossed pair gate) also names its ungated size."""
    return f"{name}={share:.3f} (n={len(dataset)}{getattr(dataset, 'gate_note', '')})"


def build_crossed_train(data_root: Path, cfg_dir: str | Path, *, seed: int, **kw):
    """(train cell, val scenes, gate fingerprint) of the ScanNet++ crossed cell. The
    split, crossed_exclude and crossed_pair_gate all come from --cfg-dir; the
    fingerprint holds a sha256 per label_agreement.csv of the train AND val scenes,
    for the checkpoint's code_sha256. Shared with train_geowarp_v2."""
    cfg_path = Path(cfg_dir) / "scannetpp_eval_scenes.json"
    x_all = list(json.loads(cfg_path.read_text(encoding="utf-8"))["train"])
    x_train, x_val = x_all[:-SPP_VAL], x_all[-SPP_VAL:]
    root = Path(data_root) / "scannetpp"
    ds = ScanNetPPCrossed(
        root,
        scenes=x_train,
        config_path=cfg_path,
        paste_p=0.15,
        seed=seed,
        stream="scannetpp_crossed",
        **kw,
    )
    return ds, x_val, gate_fingerprint(root, x_all, config_path=cfg_path)


def build_crossed_val(data_root: Path, cfg_dir: str | Path, scenes: list[str], **kw) -> dict:
    """The gated crossed val cell plus the UNGATED one, comparable with runs before
    the per-pair label gate; gate from --cfg-dir."""
    cfg_path = Path(cfg_dir) / "scannetpp_eval_scenes.json"
    return crossed_val_sets(
        Path(data_root) / "scannetpp", scenes=scenes, config_path=cfg_path, **kw
    )


# replay_scannetpp defaults to 0.0 so runs 1-3 reproduce exactly; run 4 turns it
# on through --shares. A cell whose share is 0
# is never constructed.
CELL_SHARES = {
    "replay_scannetpp": 0.0,
    "scannetpp_crossed": 0.0,
    "replay_megadepth": 0.20,
    "replay_bmvs": 0.15,
    "hs_native": 0.20,
    "hs_zero": 0.075,
    "mm_zero": 0.075,
    "hs_crossed": 0.10,
    "homography": 0.10,
}


def run_code_files(
    cfg_dir: str | Path, tranches=HS_TRANCHES_DEFAULT, pair_exclusions: bool = False
) -> list[Path]:
    """Every file whose content defines a v1 run, hashed into each checkpoint
    (`code_sha256`), same set as train_geowarp_v2.run_code_files: the training
    package, the patched romatch loss, the repo configs the loaders read
    (training_exclusions, hypersim_cameras, and hypersim_pair_exclusions when the run
    drops listed pairs) and the --cfg-dir split configs, among them the tranche file of
    every Hypersim tranche the run reads.
    git rev + dirty alone cannot identify untracked or edited loader code.
    From the gitignored romatch clone: the patched loss plus the label code it
    calls (utils.py get_gt_warp / warp_kpts and the transform ops the cells use),
    the MegaDepth replay loader and train_k_steps (audit c1-provenance-gaps). The
    GeoWarp patch files next to this script name what the clone is meant to carry."""
    here = Path(__file__).resolve().parent
    files = sorted(here.glob("*.py")) + [here / f for f, _ in ROMATCH_PATCHES.values()]
    pkg = Path(romatch.__file__).resolve().parent
    files += [
        pkg / rel
        for rel in (
            "losses/robust_loss.py",
            "utils/utils.py",
            "datasets/megadepth.py",
            "train/train.py",
        )
    ]
    files += [REPO / "configs" / n for n in ("training_exclusions.json", "hypersim_cameras.json")]
    if pair_exclusions:  # only a run that reads it: the default set stays the one before
        files += [HS_PAIR_EXCLUSIONS]
    files += [DRIFT_CONFIG]  # multilum drift labels
    files += hypersim_tranche_paths(cfg_dir, tranches)
    files += [Path(cfg_dir) / "scannetpp_eval_scenes.json"]
    return files


# sha256 of the two base weight files roma_indoor() loads from the torch hub cache,
# the Audit D pins of tests/unit/test_weight_integrity.py (UPSTREAM_WEIGHTS).
V1_BASE_WEIGHTS = {
    "roma_indoor.pth": "4d3dca889ae1ef245123dc62aab914475c7bbf41f2c8002606450fb6cf2d91e6",
    "dinov2_vitl14_pretrain.pth": "d5383ea8f4877b2472eb973e0fd72d557c7da5d3611bd527ceeb1d7162cbf428",
}


def verify_v1_base_weights(hub_dir: str | Path | None = None) -> dict[str, str]:
    """sha256 of every V1_BASE_WEIGHTS file under {hub_dir}/checkpoints (default
    torch.hub.get_dir(), what roma_indoor() read); SystemExit on a missing file or
    a mismatch. torch.hub verifies nothing for these URLs (audit
    c3-gap-weights-unverified); train_geowarp_v2 refuses the same way for romav2."""
    root = Path(hub_dir if hub_dir is not None else torch.hub.get_dir()) / "checkpoints"
    out = {}
    for name, want in V1_BASE_WEIGHTS.items():
        p = root / name
        if not p.is_file():
            raise SystemExit(f"{p} missing: cannot verify base weight {name}")
        got = lib.sha256_file(p)
        if got != want:
            raise SystemExit(f"{p} sha256 {got} != pinned {want} ({name})")
        out[name] = got
    return out


def romatch_clone_state() -> dict:
    """HEAD and porcelain cleanliness of the romatch tree this process imported
    (the gitignored clone, outside the repo's git rev); "unknown" / None when git
    cannot answer. The clone is a Windows checkout (autocrlf, no exec bits): WSL
    git needs autocrlf and filemode off to not report every file as modified, and
    --no-optional-locks keeps status from rewriting the clone's index."""
    root = Path(romatch.__file__).resolve().parents[1]
    cfg = ["-c", "safe.directory=*", "-c", "core.autocrlf=true", "-c", "core.filemode=false"]

    def git(*a: str) -> str | None:
        try:
            r = subprocess.run(
                ["git", "--no-optional-locks", *cfg, "-C", str(root), *a],
                capture_output=True,
                text=True,
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    return {
        "path": str(root),
        "head": head.strip() if head else "unknown",
        "clean": None if status is None else status.strip() == "",
    }


def run_env() -> dict:
    """Versions and numerics flags of this process (audit c3-tf32-flags-unrecorded,
    c3-gap-env-unrecorded): v1 sets no flag, so torch's defaults apply; printed in
    the run header so the log names them."""
    import PIL

    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        **lib.torch_flags(),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "romatch_clone": romatch_clone_state(),
    }


def freeze_bn(model) -> int:
    """Keep the pretrained BatchNorm running statistics; let the affine weights train.

    RoMa has 62 BatchNorm modules: the 45 in the conv refiners use momentum 0.01,
    the 12 in the VGG19 encoder and the 5 projections use the default 0.1
    (corrected 2026-10-10; earlier text said 0.01 for the projections). Training at
    batch 2 re-estimates every running statistic from two-image batches, and
    (1-0.01)^N is numerically zero within a few thousand steps, so the pretrained
    statistics (computed upstream at batch 32) are gone. Inference then uses those
    batch-2 statistics in eval mode, at a different resolution than training.
    Measured on run 2 step 8000: median 14.5% relative drift, max 299%.
    Freezing the buffers makes train and test see the same normalisation.

    `train_k_steps` calls `model.train(True)` every step, so the modules' `train`
    is neutered rather than merely calling `.eval()` once.
    """
    n = 0
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.eval()
            m.train = lambda mode=True, _m=m: _m  # nn.Module.train returns self
            n += 1
    return n


GRAD_LOG_HEADER = ["step", "grad_norm_preclip", "clip", "clipped", "scale", "skipped"]


def train_k_steps_accum(
    n_0,
    k,
    dataloader,
    model,
    objective,
    optimizer,
    lr_scheduler,
    grad_scaler,
    *,
    accum,
    clip,
    grad_log=None,
):
    """Upstream `train_step`, with `accum` micro-batches per optimizer step.

    Gradient accumulation is the only way to reach RoMa's effective batch (32 over
    4 GPUs upstream; 2 here) on one 24 GB card. The micro-batches keep sampling a
    cell each, so one update is a mixed-cell gradient rather than a single-cell
    one: cells are never mixed INSIDE a forward (the key sets differ, replay items
    carry no nomatch_B), only summed across forwards, which is exactly the
    multi-task gradient the cell grid is meant to express.

    `romatch.STEP_SIZE` is set to the effective batch before the optimizer is
    built, so upstream's `STEP_SIZE * lr / 8` formula scales the LR correctly.

    grad_log (a csv writerow, columns GRAD_LOG_HEADER) gets one row per optimizer
    step: the pre-clip total grad norm clip_grad_norm_ returns, whether it was
    clipped, the loss scale the step used, and whether GradScaler skipped the
    step (a non-finite norm = found_inf). Audit c3-v1-no-grad-logging.
    """
    for i in tqdm(range(n_0, n_0 + k), mininterval=5.0):
        optimizer.zero_grad(set_to_none=True)
        for _ in range(accum):
            batch = to_cuda(next(dataloader))
            model.train(True)
            loss = objective(model(batch), batch) / accum
            grad_scaler.scale(loss).backward()
        grad_scaler.unscale_(optimizer)
        total = float(torch.nn.utils.clip_grad_norm_(model.parameters(), clip))
        scale = float(grad_scaler.get_scale())
        grad_scaler.step(optimizer)
        grad_scaler.update()
        if grad_scaler._scale < 1.0:
            grad_scaler._scale = torch.tensor(1.0).to(grad_scaler._scale)
        romatch.GLOBAL_STEP += romatch.STEP_SIZE
        lr_scheduler.step()
        if grad_log is not None:
            finite = math.isfinite(total)
            grad_log(
                [
                    i + 1,
                    f"{total:.6g}",
                    clip,
                    int(finite and total > clip),
                    f"{scale:g}",
                    int(not finite),
                ]
            )


def parse_tranches(text: str) -> tuple[int, ...]:
    """--hypersim-tranches "1,2,3": distinct tranche numbers in ascending order, each
    one of HS_TRANCHE_FILES (one spelling per set, as the v2 recipe key)."""
    try:
        out = tuple(int(t) for t in text.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r}: comma-separated tranche numbers") from None
    if not out or any(t not in HS_TRANCHE_FILES for t in out) or list(out) != sorted(set(out)):
        raise argparse.ArgumentTypeError(
            f"{text!r}: distinct ascending tranche numbers from {sorted(HS_TRANCHE_FILES)}"
        )
    return out


def hypersim_tranches(args) -> tuple[int, ...]:
    """The run's Hypersim tranches (--hypersim-tranches, or the v2 recipe key); a
    namespace without them gets HS_TRANCHES_DEFAULT, as stream_kw does."""
    return tuple(getattr(args, "hypersim_tranches", HS_TRANCHES_DEFAULT))


def hypersim_pair_exclusions_path(args) -> Path | None:
    """The pair-exclusions file the Hypersim train cells read, or None (the flag or recipe
    key off, or a namespace without it: every run before 2026-10-17 18:07)."""
    return HS_PAIR_EXCLUSIONS if getattr(args, "hypersim_pair_exclusions", False) else None


def hypersim_tranche_paths(cfg_dir: str | Path, tranches=HS_TRANCHES_DEFAULT) -> list[Path]:
    """The tranche files of `tranches` under cfg_dir, in the given order; SystemExit on
    a tranche number HS_TRANCHE_FILES does not know."""
    unknown = [t for t in tranches if t not in HS_TRANCHE_FILES]
    if unknown:
        raise SystemExit(f"hypersim tranches {unknown} unknown; known: {sorted(HS_TRANCHE_FILES)}")
    return [Path(cfg_dir) / HS_TRANCHE_FILES[t] for t in tranches]


def hypersim_scene_split(data_root: Path, cfg_dir: Path, tranches=HS_TRANCHES_DEFAULT):
    """(train scenes, val scenes) of the selected tranches, in tranche then file order:
    per tranche the scenes present under data_root/hypersim (.downloaded sentinel),
    the last HS_VAL_PER_TRANCHE of them val, the rest train. The default reads tranches
    1 and 2, what this function read in the original runs."""
    train, val = [], []
    for path in hypersim_tranche_paths(cfg_dir, tranches):
        scenes = json.loads(path.read_text())["scenes"]
        present = [s for s in scenes if (data_root / "hypersim" / s / ".downloaded").is_file()]
        train += present[:-HS_VAL_PER_TRANCHE]
        val += present[-HS_VAL_PER_TRANCHE:]
    return train, val


def hypersim_missing_scenes(
    data_root: str | Path, cfg_dir: str | Path, tranches, exclusions: Path | str | None = None
) -> list[str]:
    """Scenes of the selected tranches without their .downloaded sentinel under
    data_root/hypersim that configs/training_exclusions.json does not exclude.
    hypersim_scene_split skips them silently and moves the val cut with them, so a
    download still running would train a smaller set; train_geowarp_v2 refuses to
    start on any."""
    excluded = load_exclusions("hypersim", exclusions)
    root = Path(data_root) / "hypersim"
    return [
        s
        for path in hypersim_tranche_paths(cfg_dir, tranches)
        for s in json.loads(path.read_text(encoding="utf-8"))["scenes"]
        if s not in excluded and not (root / s / ".downloaded").is_file()
    ]


def build_megadepth(
    md_root: Path,
    ht: int,
    wt: int,
    scenes: list[str] | None = None,
    depth_resize: str = dz.LOADER_DEFAULT,
    pool_seed: int | None = None,
    exclusions: Path | str | None = None,
):
    """RoMa's replay recipe on the local subset; returns (train_ds, val_ds, weights).
    scenes pins the pool (the local subset GROWS while fetches run; comparable
    runs must not silently pick up different pools). depth_resize overrides every
    MegadepthScene's depth_transform_ops (romatch builds them bilinear internally;
    the clone stays unedited), train and val alike; "bilinear" leaves them as
    shipped (runs 1-4).

    pool_seed: romatch's MegadepthScene keeps a random max_num_pairs (100,000)
    subset of every band above the cap with the GLOBAL np.random.choice, which
    the trainers never seeded, so before the 2026-10-13 audit (c1-md-numpy-unseeded)
    about 1.0M of the 1.75M training pairs were a fresh draw on every launch.
    With a seed the draw runs under np.random.seed(pool_seed) and the global
    numpy state is restored afterwards; None keeps the old unseeded draw.

    exclusions: configs/training_exclusions.json "megadepth" (the shared split's
    drawn test slice) is dropped after the train/val split, so val does not shift."""
    from romatch.datasets.megadepth import MegadepthBuilder
    from torch.utils.data import ConcatDataset

    prep = md_root / "prep_scene_info"
    if not prep.is_dir() or not any(prep.glob("*.npy")):
        return None, None, None
    mega = MegadepthBuilder(data_root=str(md_root), loftr_ignore=True, imc21_ignore=True)
    all_local = sorted(p.name for p in prep.glob("*.npy"))
    if scenes:
        want = {s if s.endswith(".npy") else s + ".npy" for s in scenes}
        missing = want - set(all_local)
        if missing:
            raise SystemExit(f"--md-scenes not on disk: {sorted(missing)}")
        all_local = sorted(want)
    train_names, val_names = all_local[:-MD_VAL] or all_local, all_local[-MD_VAL:]
    excluded = {f"{s}.npy" for s in load_exclusions("megadepth", exclusions)}
    split_names = list(dict.fromkeys(train_names + val_names))
    removed = [n[: -len(".npy")] for n in split_names if n in excluded]
    log_removed("megadepth", removed, len(split_names))  # pairs unknown before romatch builds
    train_names = [n for n in train_names if n not in excluded]
    val_names = [n for n in val_names if n not in excluded]
    kw = dict(ht=ht, wt=wt, shake_t=32, use_horizontal_flip_aug=True, rot_prob=0)
    np_state = np.random.get_state()
    if pool_seed is not None:
        np.random.seed(pool_seed)
    try:
        train = ConcatDataset(
            mega.build_scenes(split="custom", scene_names=train_names, min_overlap=0.01, **kw)
            + mega.build_scenes(split="custom", scene_names=train_names, min_overlap=0.35, **kw)
        )
        val = None
        if len(all_local) > MD_VAL:
            val = ConcatDataset(
                mega.build_scenes(split="custom", scene_names=val_names, min_overlap=0.35, **kw)
            )
    finally:
        if pool_seed is not None:
            np.random.set_state(np_state)
    print(
        f"[md pool] seed {pool_seed}  train pairs {len(train)}  "
        f"digest {megadepth_pool_digest(train)}",
        flush=True,
    )
    n_dz = dz.override_megadepth_depth_ops(train, depth_resize)
    n_dz += dz.override_megadepth_depth_ops(val, depth_resize)
    print(f"[depth_resize] megadepth: {depth_resize} ({n_dz} scene objects overridden)", flush=True)
    weights = mega.weight_scenes(train, alpha=0.75)
    return train, val, weights


def megadepth_pool_digest(dataset) -> str:
    """sha256 (12 hex) over every MegadepthScene's name and selected pair array,
    in ConcatDataset order: names the replay pool a run trained on."""
    h = hashlib.sha256()
    for scene in getattr(dataset, "datasets", dataset):
        pairs = np.ascontiguousarray(scene.pairs)
        h.update(scene.scene_name.encode())
        h.update(str(pairs.dtype).encode() + str(pairs.shape).encode())
        h.update(pairs.tobytes())
    return h.hexdigest()[:12]


def make_train_loader(
    name: str,
    dataset,
    workers: int,
    *,
    batch_size: int,
    seed: int,
    md_weights=None,
    item_key: str = "index",
):
    """One training cell's loader (shared with train_geowarp_v2): batches of
    consecutive positions of the cell's endless index stream (sampling.CellIndexStream,
    keyed on the run seed and the cell name); MegaDepth replay draws by romatch's scene
    weights, every other cell permutes per epoch. The items are pure functions of
    their index, so the worker count changes nothing but speed and the
    workers need no seeding. item_key "epoch" hands the cell sampling.Draw
    keys, so every pass redraws; a cell that cannot take them is refused here, before
    a worker would fail on its first scheduled batch."""
    if item_key == "epoch" and not getattr(dataset, "accepts_draws", False):
        raise SystemExit(
            f"{name}: --item-key epoch hands every train cell sampling.Draw keys, which "
            f"{type(getattr(dataset, 'dataset', dataset)).__name__} cannot take (the "
            "ScanNet++ cells are not keyed on the epoch); drop the cell or use "
            "--item-key index"
        )
    weights = md_weights if name == "replay_megadepth" else None
    sampler = CellIndexStream(
        len(dataset), seed=seed, stream=name, weights=weights, item_key=item_key
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=workers,
        drop_last=True,
        persistent_workers=workers > 0,
    )


def val_loader(dataset, batch_size: int, n_batches: int):
    """The first n_batches of one val cell, in one fixed index order (torch generator
    seed 123). The val cells draw from (VAL_SEED, cell name, index), so
    every val event sees the same batches; before keyed sampling hs_zero, mm_zero,
    homography and MegaDepth val redrew their content on every pass."""
    dl = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        generator=torch.Generator().manual_seed(123),
    )
    return islice(iter(dl), n_batches)


def loss_log_step(opt_step: int, accum: int) -> int:
    """loss_log.csv's step column (recording_forward) counts objective calls, one
    per micro-batch; checkpoints count optimizer steps. A resume at optimizer step
    opt_step continues the column at opt_step * accum (train_geowarp_v2 does the
    same); accum 1 runs upstream train_k_steps, one call per step."""
    return opt_step * max(accum, 1)


def save_checkpoint(payload: dict, path: Path) -> None:
    """Write a checkpoint atomically (lib.save_atomic: {name}.tmp then os.replace),
    so the probe watcher and --resume (both glob ckpt_step*.pt) never see a
    half-written file under the final name (audit c3-save-nonatomic)."""
    lib.save_atomic(payload, path)


def mixed_iter(loaders: dict, shares: dict[str, float], seed: int, state: dict, start: int = 0):
    """The training stream, one micro-batch per next(): micro-step m comes from cell
    sampling.schedule_cell(seed, ..., m), each cell's batches from its own index
    stream (make_train_loader). A resume passes start = the micro-steps already
    trained; every cell's stream skips the batches it served before that, counted
    from the schedule without loading data, so the resumed stream equals the
    uninterrupted one from `start` on. state["cell"] names the cell of the
    batch just yielded (the loss log reads it)."""
    names = list(loaders)
    weights = [shares[n] for n in names]
    for n, done in consumed_batches(seed, names, weights, start).items():
        if not isinstance(loaders[n].sampler, CellIndexStream):
            raise TypeError(f"{n}: loader not built by make_train_loader (no keyed index stream)")
        loaders[n].sampler.seek(done * loaders[n].batch_size)
    iters: dict = {}  # a cell's workers start when it is first scheduled
    m = start
    while True:
        cell = schedule_cell(seed, names, weights, m)
        m += 1
        if cell not in iters:
            iters[cell] = iter(loaders[cell])
        state["cell"] = cell
        yield next(iters[cell])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="geowarp_r1")
    ap.add_argument(
        "--data-root", default=os.environ.get("GCONBENCH_DATA_ROOT") or str(REPO / "data")
    )
    ap.add_argument("--cfg-dir", default=str(REPO / "configs"))
    ap.add_argument(
        "--runs-root", default=os.environ.get("GCONBENCH_RUNS_ROOT") or str(REPO / "runs")
    )
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument(
        "--accum-steps",
        type=int,
        default=1,
        help="micro-batches per optimizer step; effective batch = batch-size * this",
    )
    ap.add_argument(
        "--freeze-bn",
        action="store_true",
        help="keep the pretrained BatchNorm running stats instead of re-estimating "
        "them from batch-size images (see freeze_bn docstring)",
    )
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--val-batches", type=int, default=40)
    ap.add_argument("--ht", type=int, default=448)
    ap.add_argument("--wt", type=int, default=448)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--no-lr-drop",
        action="store_true",
        help="constant LR: skip the x0.2 drop at 80%% of --steps. Run 3 (10000 steps) "
        "dropped at 8000, so its first 3000 steps ran at constant LR; a 3000-step run "
        "without this flag drops at 2400 (what run 4 did)",
    )
    ap.add_argument(
        "--drop-cells",
        default="",
        help="comma-separated cell names to remove (pre-registered ablations)",
    )
    ap.add_argument(
        "--replay-scale",
        type=float,
        default=1.0,
        help="multiply replay shares before renormalizing (ablations)",
    )
    ap.add_argument(
        "--md-scenes", default="", help="comma-separated MegaDepth scene ids to pin the replay pool"
    )
    ap.add_argument(
        "--shares", default="", help="override cell shares: name=w,name=w (logged recipes)"
    )
    ap.add_argument(
        "--depth-resize",
        choices=dz.DEPTH_RESIZE_MODES,
        default=dz.TRAINER_DEFAULT,
        help="op that resizes every label depth map to --ht x --wt (depth_resize.py): "
        "nearest-exact keeps native values and holes (current recipe); bilinear is romatch's "
        "antialiased op, what runs 1-4 trained with",
    )
    ap.add_argument(
        "--allow-depth-resize-change",
        action="store_true",
        help="--resume normally stops when the checkpoint used another --depth-resize; "
        "this lets the run switch the label op mid-run (logged as a WARNING)",
    )
    ap.add_argument(
        "--mask-resize",
        choices=dz.MASK_RESIZE_MODES,
        default=dz.MASK_RESIZE_TRAINER_DEFAULT,
        help="op that resizes the native-resolution nomatch_B paste mask (hs_* and the "
        "ScanNet++ cells): nearest-exact = pixel-centre registered; "
        "nearest = runs 1-4 and the early runs, half a pixel off the image grid "
        "(depth_resize.py)",
    )
    ap.add_argument(
        "--epsilon-rescale",
        choices=lfx.EPSILON_RESCALE_MODES,
        default=lfx.EPSILON_RESCALE_TRAINER_DEFAULT,
        help="on: every cell's depths and translation x 2^16, which removes romatch's "
        "+1e-4 projection epsilon from the labels and changes nothing else ("
        "label_fixes.py); off = runs 1-4 and the early runs",
    )
    ap.add_argument(
        "--loss-depth-read",
        choices=lfx.LOSS_DEPTH_READ_MODES,
        default=lfx.LOSS_DEPTH_READ_TRAINER_DEFAULT,
        help="how the loss reads depth when it builds the labels (get_gt_warp's "
        "depth_interpolation_mode, runs/gt_audit/loss_read): nearest keeps "
        "labels at depth edges that a mixed read drops; bilinear = runs 1-4 and the scouts",
    )
    ap.add_argument(
        "--multilum-drift",
        choices=lfx.MULTILUM_DRIFT_MODES,
        default=lfx.MULTILUM_DRIFT_TRAINER_DEFAULT,
        help="the multilum train scenes excluded for camera drift: relabel = train the ones "
        "whose fit validated with their measured drift as the label (configs/"
        "multilum_drift.json); exclude = runs 1-4 and the scouts",
    )
    ap.add_argument(
        "--item-key",
        choices=ITEM_KEYS,
        default="index",
        help="what an item's draws are keyed on (sampling.py): index = (seed, "
        "cell, index), every pass over a cell repeats its items byte for byte ("
        "the scouts); epoch = pass e of index i draws fresh from (seed, cell, i, e), "
        "pass 0 unchanged; the checkpoint names the scheme and --resume refuses another",
    )
    ap.add_argument(
        "--multilum-pairs",
        choices=MULTILUM_PAIR_MODES,
        default="slots24",
        help="items per multilum scene in mm_zero and homography: slots24 = "
        "24 items each drawing an illumination pair (runs 1-4, the scouts); all = one "
        "item per unordered illumination pair (300 for 25), direction drawn per item",
    )
    ap.add_argument(
        "--hypersim-tranches",
        type=parse_tranches,
        default=HS_TRANCHES_DEFAULT,
        help="Hypersim training tranches, comma-separated: tranche n is "
        "configs/hypersim_train_tranche{n}.json, its last 3 present scenes val; default "
        "1,2 = runs 1-4 and the scouts",
    )
    ap.add_argument(
        "--hypersim-pair-exclusions",
        action="store_true",
        help="drop the Hypersim index pairs listed in configs/hypersim_pair_exclusions.json "
        "(audit C7, semantic -1 depth that disagrees across frames, 2026-10-17) from the "
        "Hypersim train cells; default off = every run before it",
    )
    ap.add_argument("--git-rev", default="unknown", help="passed by the launcher")
    ap.add_argument("--git-dirty", default="unknown", help="passed by the launcher")
    return ap.parse_args(argv)


def apply_shares(args) -> dict[str, float]:
    """CELL_SHARES with --shares applied (name=w,name=w); an unknown name stops."""
    shares = dict(CELL_SHARES)
    for kv in filter(None, args.shares.split(",")):
        k, v = kv.split("=")
        if k not in CELL_SHARES:
            raise SystemExit(f"--shares: unknown cell {k!r}")
        shares[k] = float(v)
    return shares


def multilum_drift_kw(args) -> dict:
    """The multilum cells' drift labels under --multilum-drift."""
    return dict(drift=load_drift() if args.multilum_drift == "relabel" else None)


def stream_kw(args) -> dict:
    """The data-stream settings, {item_key, multilum_pairs}, from args; a
    namespace without the flags (train_geowarp_v2's parser) gets the original keyed stream.
    Both trainers pass this to sampling.sampling_state and check_stream_resume."""
    kw = {
        "item_key": getattr(args, "item_key", "index"),
        "multilum_pairs": getattr(args, "multilum_pairs", "slots24"),
    }
    if kw["item_key"] not in ITEM_KEYS:
        raise SystemExit(f"item_key {kw['item_key']!r} not in {ITEM_KEYS}")
    if kw["multilum_pairs"] not in MULTILUM_PAIR_MODES:
        raise SystemExit(f"multilum_pairs {kw['multilum_pairs']!r} not in {MULTILUM_PAIR_MODES}")
    return kw


def build_cells(args, cell_shares: dict[str, float]):
    """The train cells of one run (shared with train_geowarp_v2): (datasets, shares,
    md_weights, val_ctx). A cell whose share is 0 is never constructed; shares are
    renormalized over the cells present. Every cell draws from (args.seed, its cell
    name, item index): one run seed, distinct streams by name, so no cell
    of one run replays a cell of another (the seed+k scheme before it did). val_ctx
    feeds build_val_cells; its gate_fp joins the checkpoint's code_sha256.
    the multilum cells take args.multilum_pairs; args.item_key reaches the loaders
    (build_train_loaders); the header names both and the cell lengths."""
    sk = stream_kw(args)
    data_root = Path(args.data_root)
    tranches = hypersim_tranches(args)
    hs_train, hs_val_scenes = hypersim_scene_split(data_root, Path(args.cfg_dir), tranches)
    mm_all = list_train_scenes(data_root / "multilum" / "train")
    mm_train, mm_val = mm_all[:-MM_VAL], mm_all[-MM_VAL:]
    hw = dict(ht=args.ht, wt=args.wt)
    dzk = dict(depth_resize=args.depth_resize)  # every loader that resizes depth
    mk = dict(mask_resize=args.mask_resize)  # nomatch_B resize of the native-res pasters
    mmk = dict(**multilum_drift_kw(args), pair_mode=sk["multilum_pairs"])
    seed = args.seed
    hs = data_root / "hypersim"
    mm = data_root / "multilum" / "train"
    hs_kw = dict(
        paste_p=0.15,
        seed=seed,
        pair_exclusions=hypersim_pair_exclusions_path(args),
        **hw,
        **dzk,
        **mk,
    )
    ds = {
        "hs_native": HypersimPairs(
            hs, hs_train, cells={"native": 1.0}, stream="hs_native", **hs_kw
        ),
        "hs_zero": HypersimPairs(
            hs, hs_train, cells={"zero_appearance": 1.0}, stream="hs_zero", **hs_kw
        ),
        "hs_crossed": HypersimPairs(
            hs, hs_train, cells={"crossed": 1.0}, stream="hs_crossed", **hs_kw
        ),
        "mm_zero": MultilumZeroMotion(
            mm, scenes=mm_train, paste_p=0.15, seed=seed, stream="mm_zero", **hw, **mmk
        ),
        "homography": HomographyPlanarPairs(
            mm,
            scenes=mm_train,
            relight_p=0.7,
            paste_p=0.15,
            seed=seed,
            stream="homography",
            **hw,
            **mmk,
        ),
    }
    spp_val_scenes = x_val_scenes = None
    gate_fp: dict[str, str] = {}
    if cell_shares.get("replay_scannetpp", 0.0) > 0:
        spp_cfg = json.loads(
            (Path(args.cfg_dir) / "scannetpp_eval_scenes.json").read_text(encoding="utf-8")
        )
        spp_all = list(spp_cfg["train"])
        spp_train, spp_val_scenes = spp_all[:-SPP_VAL], spp_all[-SPP_VAL:]
        ds["replay_scannetpp"] = ScanNetPPPairs(
            data_root / "scannetpp",
            scenes=spp_train,
            paste_p=0.15,
            seed=seed,
            stream="replay_scannetpp",
            **hw,
            **dzk,
            **mk,
        )
    if cell_shares.get("scannetpp_crossed", 0.0) > 0:
        # split, exclusions and pair gate from --cfg-dir; gate_fp joins code_sha256
        ds["scannetpp_crossed"], x_val_scenes, gate_fp = build_crossed_train(
            data_root, args.cfg_dir, seed=seed, **hw, **dzk, **mk
        )
    md_train, md_val, md_weights = build_megadepth(
        data_root / "megadepth",
        args.ht,
        args.wt,
        scenes=[s for s in args.md_scenes.split(",") if s] or None,
        depth_resize=args.depth_resize,
        pool_seed=seed,
    )
    if md_train is not None:
        ds["replay_megadepth"] = KeyedGlobalRng(md_train, seed=seed, stream="replay_megadepth")
    bmvs_root = data_root / "blendedmvs"
    bmvs_scenes = (
        sorted(p.name for p in bmvs_root.iterdir() if (p / "cams" / "pair.txt").is_file())
        if bmvs_root.is_dir()
        else []
    )
    bmvs_val_ds = None
    if bmvs_scenes:
        ds["replay_bmvs"] = BlendedMVSPairs(bmvs_root, bmvs_scenes[:-BMVS_VAL], **hw, **dzk)
        if len(bmvs_scenes) > BMVS_VAL:
            bmvs_val_ds = BlendedMVSPairs(bmvs_root, bmvs_scenes[-BMVS_VAL:], **hw, **dzk)
    for cell in filter(None, args.drop_cells.split(",")):
        if ds.pop(cell, None) is None:
            raise SystemExit(f"--drop-cells: unknown cell {cell!r}")
    shares = {k: v for k, v in cell_shares.items() if k in ds and v > 0}
    ds = lfx.wrap_cells({k: v for k, v in ds.items() if k in shares}, args.epsilon_rescale)
    for k in shares:
        if k.startswith("replay"):
            shares[k] *= args.replay_scale
    tot = sum(shares.values())
    shares = {k: v / tot for k, v in shares.items()}
    print(
        f"sampling: item_key={sk['item_key']} ({SCHEMES[sk['item_key']]})  "
        f"multilum_pairs={sk['multilum_pairs']}",
        flush=True,
    )
    print(
        f"hypersim: tranches {list(tranches)}  scenes train {len(hs_train)} val "
        f"{len(hs_val_scenes)} ({','.join(hs_val_scenes)})",
        flush=True,
    )
    print("cells: " + "  ".join(cell_note(k, shares[k], ds[k]) for k in ds), flush=True)
    val_ctx = dict(
        hs_val_scenes=hs_val_scenes,
        mm_val=mm_val,
        spp_val_scenes=spp_val_scenes,
        x_val_scenes=x_val_scenes,
        gate_fp=gate_fp,
        md_val=md_val,
        bmvs_val_ds=bmvs_val_ds,
        cells=set(ds),
    )
    return ds, shares, md_weights, val_ctx


CELL_WORKERS = {"hs_native": 2, "replay_megadepth": 2}  # every other cell: 1


def build_train_loaders(ds: dict, args, md_weights) -> dict:
    """One loader per cell (make_train_loader), CELL_WORKERS workers each, all on
    args.item_key (stream_kw)."""
    item_key = stream_kw(args)["item_key"]
    return {
        k: make_train_loader(
            k,
            d,
            CELL_WORKERS.get(k, 1),
            batch_size=args.batch_size,
            seed=args.seed,
            md_weights=md_weights,
            item_key=item_key,
        )
        for k, d in ds.items()
    }


def build_val_cells(args, ctx: dict) -> dict:
    """The val cells (loss under no_grad), each drawing from (VAL_SEED, its name), so
    every val event of every run sees the same items. val_loader hands out
    plain indices, so val is pass 0 under either item key; the multilum val
    cells take args.multilum_pairs like the train cells."""
    sk = stream_kw(args)
    data_root = Path(args.data_root)
    hw = dict(ht=args.ht, wt=args.wt)
    dzk = dict(depth_resize=args.depth_resize)
    mm = data_root / "multilum" / "train"
    vk = dict(paste_p=0.0, seed=VAL_SEED)
    val_ds = {}
    if ctx["hs_val_scenes"]:
        for name, cell in (("hs_native", "native"), ("hs_zero", "zero_appearance")):
            val_ds[name] = HypersimPairs(
                data_root / "hypersim",
                ctx["hs_val_scenes"],
                cells={cell: 1.0},
                stream=name,
                **vk,
                **hw,
                **dzk,
            )
    mmk = dict(**multilum_drift_kw(args), pair_mode=sk["multilum_pairs"])
    val_ds["mm_zero"] = MultilumZeroMotion(
        mm, scenes=ctx["mm_val"], stream="mm_zero", **vk, **hw, **mmk
    )
    val_ds["homography"] = HomographyPlanarPairs(
        mm, scenes=ctx["mm_val"], relight_p=0.7, stream="homography", **vk, **hw, **mmk
    )
    if "scannetpp_crossed" in ctx["cells"]:
        # gated val cell plus the UNGATED one
        val_ds.update(build_crossed_val(data_root, args.cfg_dir, ctx["x_val_scenes"], **hw, **dzk))
    if "replay_scannetpp" in ctx["cells"]:
        val_ds["replay_scannetpp"] = ScanNetPPPairs(
            data_root / "scannetpp",
            scenes=ctx["spp_val_scenes"],
            stream="replay_scannetpp",
            **vk,
            **hw,
            **dzk,
        )
    if ctx["md_val"] is not None:
        val_ds["replay_megadepth"] = KeyedGlobalRng(
            ctx["md_val"], seed=VAL_SEED, stream="replay_megadepth"
        )
    if ctx["bmvs_val_ds"] is not None:
        val_ds["replay_bmvs"] = ctx["bmvs_val_ds"]
    return lfx.wrap_cells(val_ds, args.epsilon_rescale)


def build_objective(args) -> RobustLosses:
    """The patched RobustLosses of both trainers: lib.LOSS_KWARGS (the run-1 settings)
    plus the --loss-depth-read mode."""
    return RobustLosses(**lib.LOSS_KWARGS, depth_interpolation_mode=args.loss_depth_read)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cell_shares = apply_shares(args)

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    wandb.init(mode="disabled")
    romatch.RANK = 0
    romatch.LOCAL_RANK = 0
    romatch.GLOBAL_STEP = 0
    romatch.STEP_SIZE = args.batch_size * args.accum_steps  # upstream's LR scale
    romatch.DEBUG_MODE = False
    device = "cuda"
    run_dir = Path(args.runs_root) / "geowarp" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    code_sha256 = lib.code_fingerprint(
        run_code_files(
            args.cfg_dir, args.hypersim_tranches, pair_exclusions=args.hypersim_pair_exclusions
        ),
        REPO,
    )
    print(
        f"git {args.git_rev} dirty={args.git_dirty}  "
        f"code {lib.fingerprint_digest(code_sha256)} ({len(code_sha256)} files)",
        flush=True,
    )
    print("argv " + " ".join(sys.argv[1:]), flush=True)
    print("env " + json.dumps(run_env(), sort_keys=True), flush=True)

    model = roma_indoor(device=device)
    print("base weights sha256 " + json.dumps(verify_v1_base_weights()), flush=True)
    model.train(True)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    dino_trainable = [
        n for n, p in model.named_parameters() if p.requires_grad and "dino" in n.lower()
    ]
    n_bn = freeze_bn(model) if args.freeze_bn else 0
    print(
        f"base=roma_indoor  trainable {n_train / 1e6:.1f}M  frozen {n_frozen / 1e6:.1f}M  "
        f"dino-named trainable: {dino_trainable or 'NONE'}",
        flush=True,
    )
    print(
        f"train res {args.ht}x{args.wt} (inference runs the coarse 560 warp)  "
        f"micro-batch {args.batch_size} x accum {args.accum_steps} = effective "
        f"{romatch.STEP_SIZE}  bn_frozen={n_bn}  steps {args.steps}  "
        f"depth_resize={args.depth_resize}  mask_resize={args.mask_resize}  "
        f"epsilon_rescale={args.epsilon_rescale}  loss_depth_read={args.loss_depth_read}  "
        f"multilum_drift={args.multilum_drift}  "
        f"hypersim_pair_exclusions={args.hypersim_pair_exclusions}",
        flush=True,
    )

    # ---- datasets ----
    ds, shares, md_weights, val_ctx = build_cells(args, cell_shares)
    if val_ctx["gate_fp"]:  # crossed pair gate csvs, before resume and checkpoints
        gate_fp = val_ctx["gate_fp"]
        code_sha256.update(gate_fp)
        print(
            f"[crossed gate] {len(gate_fp)} residual csvs fingerprinted "
            f"({lib.fingerprint_digest(gate_fp)}); code+gate "
            f"{lib.fingerprint_digest(code_sha256)} ({len(code_sha256)} files)",
            flush=True,
        )
    loaders = build_train_loaders(ds, args, md_weights)

    # ---- objective with per-cell loss recording ----
    objective = build_objective(args)
    state = {"cell": "?", "step": 0}
    loss_log = (run_dir / "loss_log.csv").open("a", newline="", encoding="utf-8")
    loss_writer = csv.writer(loss_log)
    if loss_log.tell() == 0:
        loss_writer.writerow(["step", "cell", "loss", "secs"])
    grad_log_fh = (run_dir / "grad_log.csv").open("a", newline="", encoding="utf-8")
    grad_writer = csv.writer(grad_log_fh)
    if grad_log_fh.tell() == 0:
        grad_writer.writerow(GRAD_LOG_HEADER)
    running: dict[str, list[float]] = {}
    t_last = [time.time()]
    _orig = objective.forward

    def recording_forward(corresps, batch):
        loss = _orig(corresps, batch)
        state["step"] += 1
        now = time.time()
        loss_writer.writerow(
            [state["step"], state["cell"], f"{float(loss.detach()):.5f}", f"{now - t_last[0]:.2f}"]
        )
        t_last[0] = now
        running.setdefault(state["cell"], []).append(float(loss.detach()))
        if state["step"] % 100 == 0:
            means = {c: f"{sum(v) / len(v):.3f}({len(v)})" for c, v in sorted(running.items())}
            print(
                f"step {state['step']}: " + "  ".join(f"{c}={m}" for c, m in means.items()),
                flush=True,
            )
            loss_log.flush()
            running.clear()
        return loss

    objective.forward = recording_forward

    # ---- optimizer (upstream formula), scheduler, scaler ----
    enc = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("encoder")]
    dec = [
        p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("encoder")
    ]
    optimizer = torch.optim.AdamW(
        [
            {"params": enc, "lr": romatch.STEP_SIZE * 5e-6 / 8},
            {"params": dec, "lr": romatch.STEP_SIZE * 1e-4 / 8},
        ],
        weight_decay=0.01,
    )
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[] if args.no_lr_drop else [int(args.steps * 0.8)], gamma=0.2
    )
    print(
        f"lr x0.2 drop at step: {sorted(lr_scheduler.milestones) or 'never (constant LR)'}",
        flush=True,
    )
    grad_scaler = torch.cuda.amp.GradScaler(growth_interval=1_000_000)

    start = 0
    if args.resume:
        ckpts = sorted(run_dir.glob("ckpt_step*.pt"))
        if ckpts:
            ck = torch.load(ckpts[-1], map_location=device, weights_only=True)
            # the stream must be this checkpoint's
            check_stream_resume(ck, args.seed, **stream_kw(args))
            lfx.check_resume(ck, args)  # and its label fixes
            model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            lr_scheduler.load_state_dict(ck["lr_scheduler"])
            grad_scaler.load_state_dict(ck["grad_scaler"])
            start = ck["step"]
            state["step"] = loss_log_step(start, args.accum_steps)
            romatch.GLOBAL_STEP = start * romatch.STEP_SIZE
            print(
                f"resumed from {ckpts[-1]} at step {start}; data stream fast-forwarded to "
                f"micro-step {state['step']}",
                flush=True,
            )
            old_fp = ck.get("code_sha256", {})
            changed = sorted(
                k for k in set(old_fp) | set(code_sha256) if old_fp.get(k) != code_sha256.get(k)
            )
            if changed:
                print(f"WARNING code/config changed since {ckpts[-1].name}: {changed}", flush=True)
            dz_warn = dz.check_resume(ck, args.depth_resize, args.allow_depth_resize_change)
            if dz_warn:
                print(f"{dz_warn} ({ckpts[-1].name})", flush=True)

    val_ds = build_val_cells(args, val_ctx)

    def run_val(step: int) -> None:
        from romatch.utils.utils import to_cuda

        model.train(True)  # loss expects training-mode corresps; no_grad keeps it read-only
        rows = []
        with torch.no_grad():
            for name, d in val_ds.items():
                losses = []
                for b in val_loader(d, args.batch_size, args.val_batches):
                    b = to_cuda(b)
                    losses.append(float(_orig(model(b), b)))
                rows.append((step, name, sum(losses) / max(len(losses), 1)))
        vp = run_dir / "val_log.csv"
        new = not vp.is_file()
        with vp.open("a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["step", "cell", "val_loss"])
            w.writerows(rows)
        print(f"val @{step}: " + "  ".join(f"{n}={v:.3f}" for _, n, v in rows), flush=True)

    def save(step: int) -> None:
        out = run_dir / f"ckpt_step{step:06d}.pt"
        save_checkpoint(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "lr_scheduler": lr_scheduler.state_dict(),
                "grad_scaler": grad_scaler.state_dict(),
                "step": step,
                "steps": step,
                "run_id": args.run_id,
                "base": "roma_indoor",
                "git_rev": args.git_rev,
                "git_dirty": args.git_dirty,
                "code_sha256": code_sha256,
                "depth_resize": args.depth_resize,
                **lfx.label_fix_state(args),
                **sampling_state(args.seed, **stream_kw(args)),
            },
            out,
        )
        print(f"CKPT {out}", flush=True)

    # the stream starts at the micro-step the loss log continues at (0 on a fresh run)
    mix = mixed_iter(loaders, shares, args.seed, state, start=state["step"])
    n = start
    while n < args.steps:
        k = min(args.ckpt_every, args.steps - n)
        if args.accum_steps > 1:
            train_k_steps_accum(
                n,
                k,
                mix,
                model,
                objective,
                optimizer,
                lr_scheduler,
                grad_scaler,
                accum=args.accum_steps,
                clip=0.01,
                grad_log=grad_writer.writerow,
            )
        else:
            train_k_steps(
                n,
                k,
                mix,
                model,
                objective,
                optimizer,
                lr_scheduler,
                grad_scaler,
                grad_clip_norm=0.01,
            )
        n += k
        grad_log_fh.flush()
        save(n)
        run_val(n)
    loss_log.close()
    grad_log_fh.close()
    (run_dir / "TRAIN_DONE").write_text(f"step {n}\n")  # stops the probe watcher
    print(f"TRAIN_DONE {args.run_id} at step {n}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
