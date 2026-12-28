"""Fine-tune RoMa v2 (romav2 2.0.1) with a frozen DINOv3 ViT-L/16.

Every setting that changes training comes from ONE recipe file,
configs/recipes/<name>.json: a flat JSON object checked against RECIPE_SCHEMA below
(an unknown, missing or mistyped key stops; there are no trainer defaults), see
scripts/README.md for the recipe used in the thesis. The command line carries only the recipe
path, the run id, the seed, --resume, the data root, the git provenance and
--override key=value (repeatable, validated like the file). The header prints the
recipe path, the sha256 of its canonical JSON (sorted keys, no whitespace) and the
recipe itself; every checkpoint stores the recipe dict, its hash, the file's hash and
the overrides, and --resume refuses any other recipe (geowarp_v2_lib.
check_recipe_hash_resume) and any other data stream (sampling.check_stream_resume).

Same cells, sampler, objective and checkpoint cadence as the v1 trainer
(train_geowarp.py); what differs:
  * model: RoMaV2(Cfg(setting="base", compile=False)), built exactly once per
    process (geowarp_v2_lib.build_romav2); DINOv3 frozen, matcher (multi-view ViT
    + DPT head) + refiners + VGG19BN fine features trainable (trainable "full"), or
    the matcher frozen and out of the optimizer (trainable "refiners");
  * forward: geowarp_v2_lib.forward_train, the lr-only one-direction branch of
    RoMaV2.forward without the inference decorator and its assert;
  * objective (recipe key objective, build_train_objective; validation uses the same
    one): v1robust = V1's patched RobustLosses, fed by geowarp_v2_lib.v2_corresps with
    keys 16 (matcher, stride 4), 4, 2, 1 (refiner_4/2/1); key 16 is forced by the
    prev_epe seeding rule, see the lib. v2 = v2's own objective rebuilt
    (geowarp_v2_objective), attention NLL weighted by attn_weight
    (1 in the recipes, 0 only as a labelled ablation; v1robust requires 0);
  * input: the cells emit ImageNet-normalised tensors; v2 normalises internally, so
    images are un-normalised (x * std + mean) on the GPU first;
  * LR: linear rule from v2's batches, per group base_lr * lr_mult * effective batch
    / matcher_batch (matcher) or / refine_batch (refiners), VGG features x
    feat_lr_mult (geowarp_v2_lib.group_lrs). The B scouts: base 4e-4 at batch 8; the
    v2 rounds: base 5e-5 at batch 64, the same per-step LRs (2.5e-5, 5e-5, 5e-6);
  * optimizer: AdamW with the recipe's weight_decay; grad clip per group or joint
    (clip_mode, clip); constant LR unless lr_drop (x0.2 at 80 % of steps);
  * EMA (ema_decay > 0): an fp32 shadow of every trainable parameter,
    initialised at the base weights, updated after every optimizer step. Checkpoints
    store the EMA as `model` (so the probe and load_v2_weights read it unchanged),
    the trained weights as `model_raw`, model_kind "ema" and the shadow as `ema` for
    an exact resume; frozen BatchNorm buffers are the model's in both. ema_decay 0: no
    EMA, `model` holds the trained weights, model_kind "raw". Val runs on the EMA
    weights (val_loss) and on the trained ones (val_loss_raw, empty without EMA);
  * no GradScaler (bf16 autocast inside the modules, fp32 parameters): a
    non-finite pre-clip grad norm SKIPS the step (no EMA update) and is logged;
    max_nonfinite consecutive skips abort (v1's scaler did this skip silently);
  * per-group pre- AND post-clip grad norms go to grad_log.csv, and on every
    update_ratio_every-th optimizer step the per-group update ratio |dp|/|p|
    (upd_ratio_* columns, empty on other and on skipped steps); loss_log.csv keeps
    v1's schema (step = objective-call counter, as v1), and every term the objective
    reports goes to terms_log.csv (step, cell, term, value; v1robust: RobustLosses'
    per-scale wandb values, v2: the raw terms and their pixel counts);
  * validation runs in model.eval() (v1 ran it in train mode, which moved the BN
    running stats); local correlation forced to the native kernel (the probe venv
    has no fused kernel) unless local_corr says fused;
  * checkpoints: v1's ckpt_step{N:06d}.pt layout without the frozen DINOv3 (f.*),
    plus base tag/sha256, train res, kernel, torch flags, git rev, code_sha256
    (sha256 of every training file and config, run_code_files) and the recipe.
    Written atomically (tmp + os.replace), refused if a BN buffer is non-finite;
    slim_old_ckpts drops the resume-only state of the previous checkpoint (best
    effort, the weights hash the probe pins is unchanged). Resume and the probe load
    through geowarp_v2_lib.load_v2_weights (strict on everything but f.*). On CUDA
    every checkpoint line is followed by this process's peak VRAM.

The cells, loaders, validation batches and data stream use the v1 functions
(train_geowarp.build_cells, build_train_loaders, build_val_cells, val_loader,
mixed_iter), every draw keyed on (seed, cell, index); the recipe keys
item_key, multilum_pairs and hypersim_tranches reach them as
args attributes. Checkpoints name the stream (sampling.sampling_state of the item key,
seed and pair mode), and --resume refuses another. Before any cell is built, the run
refuses to start while a scene of a selected Hypersim tranche lacks its .downloaded
sentinel and is not excluded in configs/training_exclusions.json.

Outside the recipe on purpose (they do not change what is trained): the configs the
cells read are this checkout's configs/ (hashed into code_sha256); runs land under
$GCONBENCH_RUNS_ROOT (default runs/); GEOWARP_CPU_DRY=1 is a plumbing
check on CPU with the GPU hidden (CUDA_VISIBLE_DEVICES=-1, checked at import; override
ht, wt and steps to tiny values and point GCONBENCH_RUNS_ROOT at a scratch dir; the
numbers are meaningless).
"""

# ruff: noqa: N806  (img_A, H, W, A, B, K: romav2 / geometry names)
from __future__ import annotations

import os
import sys

if os.environ.get("GEOWARP_CPU_DRY") == "1":  # hide the GPU BEFORE torch / romav2 pick one
    # "-1", not "": on Windows an empty value deletes the variable and every GPU stays visible
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse
import contextlib
import csv
import random
import time
from pathlib import Path

import torch
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent))

import depth_resize as dz
import geowarp_v2_lib as lib
import geowarp_v2_objective as gobj
import label_fixes as lfx
import romatch
import sampling as smp
import train_geowarp as v1  # import runs v1's guard on the romatch clone patches
from tqdm import tqdm

REPO = Path(__file__).resolve().parents[2]
RUNS_ROOT_DEFAULT = str(REPO / "runs")
CPU_DRY = os.environ.get("GEOWARP_CPU_DRY") == "1"
if CPU_DRY and torch.cuda.is_available():
    raise SystemExit(
        "GEOWARP_CPU_DRY=1 but torch still sees a GPU (CUDA_VISIBLE_DEVICES="
        f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}); refusing to touch it"
    )

OBJECTIVES = ("v1robust", "v2")
ITEM_KEYS = ("index", "epoch")
MULTILUM_PAIRS = ("slots24", "all")
# what v1's cell builders do while they do not read item_key / multilum_pairs
# Newer loaders expose train_geowarp.SUPPORTS_ITEM_KEY.
BUILDER_DEFAULTS = {"item_key": "index", "multilum_pairs": "slots24"}

_pos_int = lib.r_int(lambda v: v >= 1, "an int >= 1")
_nonneg_int = lib.r_int(lambda v: v >= 0, "an int >= 0")
_pos_float = lib.r_float(lambda v: v > 0, "a number > 0")
_nonneg_float = lib.r_float(lambda v: v >= 0, "a number >= 0")

# Every key a recipe must carry, nothing else (scripts/README.md).
RECIPE_SCHEMA = {
    # data: cell shares (all nine named; 0 = cell not built), MegaDepth pool, item keys
    "shares": lib.r_shares(tuple(v1.CELL_SHARES)),
    "md_scenes": lib.r_str_list(),
    "item_key": lib.r_choice(ITEM_KEYS),
    "multilum_pairs": lib.r_choice(MULTILUM_PAIRS),
    "hypersim_tranches": lib.r_ascending_ints(v1.HS_TRANCHE_FILES),
    # drop the audit-C7 Hypersim pairs (configs/hypersim_pair_exclusions.json, 2026-10-17)
    "hypersim_pair_exclusions": lib.r_bool(),
    # labels (label_fixes.LEGACY = what the scouts ran)
    "depth_resize": lib.r_choice(dz.DEPTH_RESIZE_MODES),
    "mask_resize": lib.r_choice(dz.MASK_RESIZE_MODES),
    "epsilon_rescale": lib.r_choice(lfx.EPSILON_RESCALE_MODES),
    "loss_depth_read": lib.r_choice(lfx.LOSS_DEPTH_READ_MODES),
    "multilum_drift": lib.r_choice(lfx.MULTILUM_DRIFT_MODES),
    # resolution, batch, length, cadence
    "ht": _pos_int,
    "wt": _pos_int,
    "batch_size": _pos_int,  # micro-batch
    "accum_steps": _pos_int,
    "steps": _pos_int,
    "ckpt_every": _pos_int,
    "val_batches": _nonneg_int,
    # objective and model
    "objective": lib.r_choice(OBJECTIVES),
    "attn_weight": _nonneg_float,
    "trainable": lib.r_choice(lib.TRAINABLE_MODES),
    "freeze_bn": lib.r_bool(),
    # learning rates (lib.group_lrs)
    "base_lr": _pos_float,
    "lr_mult": _pos_float,
    "feat_lr_mult": _pos_float,
    "matcher_batch": _pos_int,
    "refine_batch": _pos_int,
    "lr_drop": lib.r_bool(),
    # optimizer, clip, EMA
    "weight_decay": _nonneg_float,
    "clip": _pos_float,
    "clip_mode": lib.r_choice(lib.CLIP_MODES),
    "ema_decay": lib.r_float(lambda v: 0 <= v < 1, "a number in [0, 1)"),
    # runtime and logging
    "local_corr": lib.r_choice(("native", "fused")),
    "cudnn_tf32": lib.r_bool(),
    "b_feats_grad": lib.r_bool(),
    "max_nonfinite": _pos_int,
    "update_ratio_every": _nonneg_int,
    "slim_old_ckpts": lib.r_bool(),
}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="train_geowarp_v2.py",
        description="GeoWarp fine-tune of RoMa v2. Every training setting comes from the "
        "recipe file (scripts/README.md); the command line carries only run "
        "bookkeeping.",
    )
    ap.add_argument("--recipe", required=True, help="configs/recipes/<name>.json")
    ap.add_argument("--run-id", required=True, help="run directory runs/geowarp/<run id>")
    ap.add_argument("--seed", type=int, required=True, help="run seed (cells, sampler, torch)")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="continue the newest checkpoint of the run; refuses another recipe or seed",
    )
    ap.add_argument(
        "--allow-effective-batch",
        action="store_true",
        help="skip the batch_size x accum_steps == 64 rule (measurement jobs only)",
    )
    ap.add_argument(
        "--data-root", default=os.environ.get("GCONBENCH_DATA_ROOT") or str(REPO / "data")
    )
    ap.add_argument("--git-rev", default="unknown", help="passed by the launcher")
    ap.add_argument("--git-dirty", default="unknown", help="passed by the launcher")
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="replace one recipe key (value read as JSON, else as a string); validated "
        "like the file, printed in the header and stored in every checkpoint, so a "
        "resume repeats it",
    )
    return ap


def parse_args(argv=None) -> argparse.Namespace:
    cli = build_parser().parse_args(argv)
    recipe, file_sha = lib.load_recipe(cli.recipe, cli.override, RECIPE_SCHEMA)
    exempt = lib.is_batch_rule_exempt(cli.recipe)
    if exempt:
        print(
            f"!!! EFFECTIVE-BATCH RULE SKIPPED: {Path(cli.recipe).name} is a known scout recipe",
            flush=True,
        )
    check_recipe(recipe, allow_effective_batch=cli.allow_effective_batch, round1=not exempt)
    return training_args(recipe, cli, file_sha)


def check_recipe(recipe: dict, allow_effective_batch: bool = False, round1: bool = True) -> None:
    """Rules across keys, on top of the per-key schema."""
    lib.check_effective_batch(recipe, allow=allow_effective_batch, enforce=round1)
    if recipe["attn_weight"] != 0.0 and recipe["objective"] != "v2":
        raise SystemExit(
            "recipe: attn_weight must be 0 unless objective is v2 (the attention NLL is "
            "part of v2's own objective)"
        )
    if recipe["ht"] % 16 or recipe["wt"] % 16:
        raise SystemExit("recipe: ht and wt must be multiples of 16 (DINOv3 patch, matcher.py:150)")


def training_args(recipe: dict, cli: argparse.Namespace, file_sha: str) -> argparse.Namespace:
    """The namespace the trainer and v1's cell builders read: every recipe key as an
    attribute (md_scenes as v1's comma string), the command-line values, the recipe
    record, and the run environment outside the recipe (module docstring)."""
    path = Path(cli.recipe).resolve()
    try:
        shown = path.relative_to(REPO).as_posix()
    except ValueError:
        shown = path.as_posix()
    ns = {
        **recipe,
        "shares": dict(recipe["shares"]),
        "md_scenes": ",".join(recipe["md_scenes"]),
        "run_id": cli.run_id,
        "seed": cli.seed,
        "resume": cli.resume,
        "data_root": cli.data_root,
        "git_rev": cli.git_rev,
        "git_dirty": cli.git_dirty,
        "recipe": recipe,
        "recipe_sha256": lib.recipe_sha256(recipe),
        "recipe_file_sha256": file_sha,
        "recipe_path": shown,
        "recipe_overrides": list(cli.override),
        "allow_effective_batch": cli.allow_effective_batch,
        "cfg_dir": (REPO / "configs").as_posix(),
        "runs_root": os.environ.get("GCONBENCH_RUNS_ROOT") or RUNS_ROOT_DEFAULT,
        "cpu_dry": CPU_DRY,
        # v1.build_cells reads these two; the recipe names all nine shares instead
        "drop_cells": "",
        "replay_scale": 1.0,
    }
    return argparse.Namespace(**ns)


def check_wired(args) -> None:
    """Recipe values the schema accepts but this checkout cannot train yet; refused
    before anything is built."""
    if not getattr(v1, "SUPPORTS_ITEM_KEY", False):
        off = [
            f"{k}={getattr(args, k)}" for k, v in BUILDER_DEFAULTS.items() if getattr(args, k) != v
        ]
        if off:
            raise SystemExit(
                f"recipe {', '.join(off)}: train_geowarp.build_cells does not read item_key "
                "or multilum_pairs yet (train_geowarp.SUPPORTS_ITEM_KEY), so the run "
                f"would silently train {BUILDER_DEFAULTS}. Update the loader, or set these "
                "keys to those values."
            )


build_val_cells = v1.build_val_cells
build_objective = v1.build_objective  # v1robust: the one RobustLosses of both trainers


def build_train_objective(args):
    """The recipe's objective behind contract C4 of geowarp_v2_objective,
    obj(preds, batch) -> (loss, terms), for training and validation alike:
    v1robust = CurrentObjective around build_objective(args) (the patched RobustLosses
    fed by lib.v2_corresps; its loss and gradients are bit for bit the trainer's before
    this dispatch, the terms are read off its wandb logging); v2 = v2's own objective
    rebuilt, with the recipe's loss_depth_read and attn_weight."""
    if args.objective == "v2":
        return gobj.build_objective_v2(gobj.ObjectiveCfg.from_args(args))
    return gobj.CurrentObjective(build_objective(args))


def recording_objective(core, state: dict, loss_writer, terms_writer, flush):
    """The objective the training loop calls, objective(preds, batch) -> loss: core's
    loss unchanged, plus per call one loss_log.csv row (v1's schema; step = objective-
    call counter, as v1) and one terms_log.csv row (step, cell, term, value) per term
    core reports; every 100th call prints the per-cell means and calls flush()."""
    running: dict[str, list[float]] = {}
    t_last = [time.time()]

    def objective(preds, batch) -> torch.Tensor:
        loss, terms = core(preds, batch)
        state["step"] += 1
        now = time.time()
        value = float(loss.detach())
        step, cell = state["step"], state["cell"]
        loss_writer.writerow([step, cell, f"{value:.5f}", f"{now - t_last[0]:.2f}"])
        terms_writer.writerows([step, cell, k, f"{v:.8g}"] for k, v in terms.items())
        t_last[0] = now
        running.setdefault(cell, []).append(value)
        if step % 100 == 0:
            means = {c: f"{sum(v) / len(v):.3f}({len(v)})" for c, v in sorted(running.items())}
            print(f"step {step}: " + "  ".join(f"{c}={m}" for c, m in means.items()), flush=True)
            flush()
            running.clear()
        return loss

    return objective


def check_hypersim_downloaded(args) -> None:
    """Refuse to build cells while a scene of a selected Hypersim tranche lacks its
    .downloaded sentinel under the data root and configs/training_exclusions.json does
    not exclude it: v1's split skips such a scene silently and shifts the val cut, so
    a run started during a download would train a smaller, different set."""
    tranches = v1.hypersim_tranches(args)
    missing = v1.hypersim_missing_scenes(args.data_root, args.cfg_dir, tranches)
    if missing:
        raise SystemExit(
            f"hypersim_tranches {list(tranches)}: {len(missing)} scene(s) without .downloaded "
            f"under {Path(args.data_root) / 'hypersim'} and not excluded in "
            f"configs/training_exclusions.json, e.g. {missing[:8]}. Finish the download (or "
            "exclude the scene with its reason), or train on other tranches."
        )


def build_cells(args, cell_shares: dict):
    """v1's train cells and their loaders (train_geowarp.build_cells and
    build_train_loaders), after the Hypersim download check. Returns (loaders, shares,
    val_ctx)."""
    check_hypersim_downloaded(args)
    ds, shares, md_weights, val_ctx = v1.build_cells(args, cell_shares)
    lib.check_built_cells(cell_shares, shares)  # a missing data dir is a refusal, not a renormalise
    return v1.build_train_loaders(ds, args, md_weights), shares, val_ctx


def run_code_files(args) -> list[Path]:
    """Every file whose content defines a run, hashed into each checkpoint
    (`code_sha256`): git rev + dirty cannot identify untracked or edited code.
    The training package, the patched V1 loss, and the configs the cells read
    (every tranche file of hypersim_tranches, the pair-exclusions list when the recipe
    reads it). The same set as v1 (including the romatch label code), by construction."""
    return v1.run_code_files(
        args.cfg_dir, v1.hypersim_tranches(args), pair_exclusions=args.hypersim_pair_exclusions
    )


def v2_images(batch: dict, *, check: bool) -> tuple[torch.Tensor, torch.Tensor]:
    img_A = lib.unnormalize_imagenet(batch["im_A"])
    img_B = lib.unnormalize_imagenet(batch["im_B"])
    if check:
        lib.check_unit_range(img_A)
        lib.check_unit_range(img_B)
    return img_A, img_B


def setup_model(args):
    """Hash check, kernel, numerics flags, then the single model build."""
    weights = lib.verify_base_weights()
    corr = lib.set_local_corr(args.local_corr)
    flags = lib.pin_torch_flags(cudnn_tf32=args.cudnn_tf32)
    from romav2.device import device as rv2_device

    if rv2_device.type != "cuda" and not args.cpu_dry:
        raise SystemExit(f"romav2 picked device {rv2_device}; the trainer needs CUDA")
    model = lib.build_romav2(setting="base", compile=False)
    env = {
        "weights": str(weights),
        "local_corr": corr,
        "torch_flags": flags,
        "code_sha256": lib.code_fingerprint(run_code_files(args), REPO),
    }
    return model, env, rv2_device


def to_device(batch: dict, device) -> dict:
    """romatch's to_cuda, device-agnostic (in place, tensors only)."""
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device)
    return batch


def checkpoint_dict(
    model, optimizer, lr_scheduler, ema, step: int, args, env: dict, skipped: int
) -> dict:
    """v1's checkpoint layout minus the frozen DINOv3 (f.*), plus provenance and the
    recipe. `model` holds the EMA weights on an EMA run (model_kind "ema", trained
    weights in `model_raw`, shadow in `ema`) and the trained weights otherwise
    (model_kind "raw"). Every value is a tensor, container, str, int, float or bool,
    so the file loads with torch.load(weights_only=True)."""
    raw = lib.strip_excluded(model.state_dict())
    ck = {
        "model": raw if ema is None else ema.averaged_state_dict(raw),
        "model_kind": "raw" if ema is None else "ema",
        "ema_decay": float(args.ema_decay),
        "optimizer": optimizer.state_dict(),
        "lr_scheduler": lr_scheduler.state_dict(),
        "step": step,
        "steps": step,
        "run_id": args.run_id,
        "base": lib.BASE_TAG,
        "base_sha256": lib.ROMAV2_SHA256,
        "excluded_prefixes": list(lib.EXCLUDED_PREFIXES),
        "train_res": [args.ht, args.wt],
        "local_corr": env["local_corr"],
        "torch": str(torch.__version__),
        "torch_flags": env["torch_flags"],
        "git_rev": args.git_rev,
        "git_dirty": args.git_dirty,
        "code_sha256": env.get("code_sha256", {}),
        "recipe": args.recipe,
        "recipe_sha256": args.recipe_sha256,
        "recipe_file_sha256": args.recipe_file_sha256,
        "recipe_path": args.recipe_path,
        "recipe_overrides": list(args.recipe_overrides),
        "allow_effective_batch": args.allow_effective_batch,
        "nonfinite_skipped": skipped,
        # the stream's scheme (item_key), seed and multilum pair mode; resume checks them
        **smp.sampling_state(args.seed, **v1.stream_kw(args)),
    }
    if ema is not None:
        ck["model_raw"] = raw
        ck["ema"] = ema.state_dict()
    return ck


def restore_checkpoint(ck: dict, model, optimizer, lr_scheduler, ema, name: str) -> None:
    """Trained weights, EMA shadow, optimizer and scheduler state from a checkpoint
    whose recipe and stream the caller has already checked."""
    kind = ck.get("model_kind", "raw")
    need = ["optimizer", "lr_scheduler"] + (["model_raw", "ema"] if kind == "ema" else [])
    missing = [k for k in need if k not in ck]
    if missing:
        raise SystemExit(f"{name} lacks {missing} (slimmed?); cannot resume from it")
    if (kind == "ema") != (ema is not None):
        has = "an" if ema is not None else "no"
        raise SystemExit(f"{name} holds model_kind {kind!r}, but this recipe trains {has} EMA")
    lib.load_v2_weights(model, {**ck, "model": ck["model_raw"]} if kind == "ema" else ck)
    if ema is not None:
        ema.load_state_dict(ck["ema"])
    optimizer.load_state_dict(ck["optimizer"])
    lr_scheduler.load_state_dict(ck["lr_scheduler"])


def open_log(path: Path, header: list[str], logs: contextlib.ExitStack):
    """Append handle and csv writer for one of the run's logs; a file with another
    header (an older schema) is moved to {stem}.old{k}.csv first."""
    if path.is_file() and path.stat().st_size:
        with path.open(encoding="utf-8") as fh:
            first = fh.readline().strip()
        if first != ",".join(header):
            k = 0
            while (old := path.with_name(f"{path.stem}.old{k}{path.suffix}")).exists():
                k += 1
            path.rename(old)
            print(f"{path.name} had another header; moved to {old.name}", flush=True)
    fh = logs.enter_context(path.open("a", newline="", encoding="utf-8"))
    writer = csv.writer(fh)
    if fh.tell() == 0:
        writer.writerow(header)
    return fh, writer


def print_recipe_header(args) -> None:
    print(f"recipe {args.recipe_path} sha256 {args.recipe_sha256}", flush=True)
    if args.recipe_overrides:
        print(
            f"recipe overrides {' '.join(args.recipe_overrides)} "
            f"(file sha256 {args.recipe_file_sha256})",
            flush=True,
        )
    if args.allow_effective_batch:
        print(
            "allow_effective_batch=True (bypass flag set; recorded in every checkpoint)", flush=True
        )
    print(f"recipe json {lib.canonical_json(args.recipe)}", flush=True)
    if args.objective == "v2" and args.attn_weight == 0:
        print(
            "ABLATION: objective v2 with attn_weight 0, the attention NLL is logged but not "
            "trained (v2's own objective weighs it 1)",
            flush=True,
        )
    if args.cpu_dry:
        print("CPU DRY RUN (GEOWARP_CPU_DRY=1): plumbing check, numbers meaningless", flush=True)


def main(argv=None) -> int:
    args = parse_args(argv)
    check_wired(args)
    print_recipe_header(args)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    wandb.init(mode="disabled")
    romatch.RANK = 0
    romatch.LOCAL_RANK = 0
    romatch.GLOBAL_STEP = 0
    romatch.STEP_SIZE = args.batch_size * args.accum_steps
    romatch.DEBUG_MODE = False
    run_dir = Path(args.runs_root) / "geowarp" / args.run_id
    if not args.resume and any(run_dir.glob("ckpt_step*.pt")):
        raise SystemExit(f"{run_dir} holds checkpoints; pass --resume or use another run id")
    run_dir.mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as logs:
        return train(args, run_dir, logs)


def train(args, run_dir: Path, logs: contextlib.ExitStack) -> int:
    model, env, device = setup_model(args)
    model.train(True)
    n_bn = v1.freeze_bn(model) if args.freeze_bn else 0
    lib.apply_trainable(model, args.trainable)  # refiners: matcher.* requires_grad False
    groups = lib.partition_params(model.named_parameters())
    prefixes = {"matcher": "matcher.", "refiners": "refiners.", "features": "refiner_features."}
    sizes = {
        g: sum(p.numel() for n, p in model.named_parameters() if n.startswith(prefixes[g]))
        for g in lib.PARAM_GROUPS
    }
    n_frozen = sum(p.numel() for n, p in model.named_parameters() if not p.requires_grad)
    lrs = lib.group_lrs(
        romatch.STEP_SIZE,
        base_lr=args.base_lr,
        matcher_batch=args.matcher_batch,
        refine_batch=args.refine_batch,
        feat_lr_mult=args.feat_lr_mult,
        lr_mult=args.lr_mult,
    )
    print(
        f"base={lib.BASE_TAG}  "
        + "  ".join(
            f"{g} {sizes[g] / 1e6:.2f}M " + (f"lr {lrs[g]:.2e}" if groups[g] else "frozen")
            for g in lib.PARAM_GROUPS
        )
        + f"  frozen {n_frozen / 1e6:.1f}M (f.* trainable: 0)",
        flush=True,
    )
    print(
        f"train res {args.ht}x{args.wt}  micro-batch {args.batch_size} x accum {args.accum_steps} = "
        f"effective {romatch.STEP_SIZE}  bn_frozen={n_bn}  steps {args.steps}  "
        f"objective={args.objective}  attn_weight={args.attn_weight:g}  "
        f"clip {args.clip} clip_mode={args.clip_mode}  "
        f"trainable={args.trainable}  lr_mult={args.lr_mult:g}  lr_drop={args.lr_drop}  "
        f"weight_decay={args.weight_decay:g}  ema_decay={args.ema_decay:g}  "
        f"item_key={args.item_key} ({smp.SCHEMES[args.item_key]})  "
        f"multilum_pairs={args.multilum_pairs}  "
        f"hypersim_tranches={list(v1.hypersim_tranches(args))}  "
        f"hypersim_pair_exclusions={args.hypersim_pair_exclusions}  "
        f"update_ratio_every={args.update_ratio_every}  "
        f"local_corr={env['local_corr']}  flags={env['torch_flags']}  "
        f"depth_resize={args.depth_resize}  mask_resize={args.mask_resize}  "
        f"epsilon_rescale={args.epsilon_rescale}  loss_depth_read={args.loss_depth_read}  "
        f"multilum_drift={args.multilum_drift}  "
        f"gates(px)={lib.gate_thresholds_px(args.wt)}  val=EVAL mode (v1: train mode)  "
        f"git {args.git_rev} dirty={args.git_dirty}  "
        f"code {lib.fingerprint_digest(env['code_sha256'])} ({len(env['code_sha256'])} files)",
        flush=True,
    )

    loaders, shares, val_ctx = build_cells(args, dict(args.shares))
    if val_ctx["gate_fp"]:  # crossed pair gate csvs, before resume and checkpoints
        env["code_sha256"].update(val_ctx["gate_fp"])
        print(
            f"[crossed gate] {len(val_ctx['gate_fp'])} residual csvs fingerprinted "
            f"({lib.fingerprint_digest(val_ctx['gate_fp'])}); code+gate "
            f"{lib.fingerprint_digest(env['code_sha256'])} ({len(env['code_sha256'])} files)",
            flush=True,
        )

    # ---- objective (recipe key objective) with per-call recording: loss_log.csv keeps
    # v1's schema, the per-term values go to terms_log.csv ----
    core = build_train_objective(args)  # training and val alike
    state = {"cell": "?", "step": 0}
    loss_log, loss_writer = open_log(
        run_dir / "loss_log.csv", ["step", "cell", "loss", "secs"], logs
    )
    terms_log, terms_writer = open_log(
        run_dir / "terms_log.csv", ["step", "cell", "term", "value"], logs
    )
    norm_cols = (*lib.PARAM_GROUPS, "total")
    grad_header = (
        ["opt_step", "cells", "clip_mode"]
        + [f"pre_{g}" for g in norm_cols]
        + [f"post_{g}" for g in norm_cols]
        + [f"upd_ratio_{g}" for g in lib.PARAM_GROUPS]
        + ["clipped", "skipped"]
    )
    grad_log, grad_writer = open_log(run_dir / "grad_log.csv", grad_header, logs)
    val_log, val_writer = open_log(
        run_dir / "val_log.csv", ["step", "cell", "val_loss", "val_loss_raw"], logs
    )

    def flush_logs() -> None:
        for fh in (loss_log, terms_log, grad_log):
            fh.flush()

    objective = recording_objective(core, state, loss_writer, terms_writer, flush_logs)

    # ---- optimizer, scheduler, EMA ----
    optimizer = lib.make_optimizer(groups, lrs, args.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=[int(args.steps * 0.8)] if args.lr_drop else [], gamma=0.2
    )
    print(
        f"lr x0.2 drop at step: {sorted(lr_scheduler.milestones) or 'never (constant LR)'}",
        flush=True,
    )
    trainable = [np_ for g in lib.PARAM_GROUPS for np_ in groups[g]]
    ema = lib.ParamEMA(trainable, args.ema_decay) if args.ema_decay > 0 else None
    if ema is None:
        print("ema: off (ema_decay 0); checkpoints hold the trained weights", flush=True)
    else:
        n_ema = sum(p.numel() for _, p in trainable)
        print(
            f"ema: decay {args.ema_decay:g} over {len(trainable)} trainable tensors "
            f"({n_ema / 1e6:.1f}M, fp32 shadow from {lib.BASE_TAG}); checkpoint `model` = EMA, "
            "`model_raw` = trained",
            flush=True,
        )
    guard = lib.NonFiniteGuard(max_consecutive=args.max_nonfinite)

    start = 0
    if args.resume:
        ckpts = sorted(run_dir.glob("ckpt_step*.pt"))
        if not ckpts:
            print(f"--resume: no checkpoint in {run_dir}, starting at step 0", flush=True)
        else:
            ck = torch.load(ckpts[-1], map_location=device, weights_only=True)
            lib.check_recipe_hash_resume(ck, args.recipe)
            # the stream must be this checkpoint's: scheme (item_key), seed, multilum pairs
            smp.check_stream_resume(ck, args.seed, **v1.stream_kw(args))
            restore_checkpoint(ck, model, optimizer, lr_scheduler, ema, ckpts[-1].name)
            start = ck["step"]
            state["step"] = start * args.accum_steps
            romatch.GLOBAL_STEP = start * romatch.STEP_SIZE
            print(f"resumed from {ckpts[-1]} at step {start}", flush=True)
            old_fp = ck.get("code_sha256", {})
            changed = sorted(
                k
                for k in set(old_fp) | set(env["code_sha256"])
                if old_fp.get(k) != env["code_sha256"].get(k)
            )
            if changed:
                print(f"WARNING code/config changed since {ckpts[-1].name}: {changed}", flush=True)

    val_ds = build_val_cells(args, val_ctx)

    def val_losses() -> list[float]:
        model.eval()  # deliberate deviation from v1: BN running stats untouched
        out = []
        with torch.no_grad():
            for d in val_ds.values():
                losses = []
                for b in v1.val_loader(d, args.batch_size, args.val_batches):
                    b = to_device(b, device)
                    img_A, img_B = v2_images(b, check=False)
                    preds = lib.forward_train(model, img_A, img_B)
                    losses.append(float(core(preds, b)[0]))  # the training objective
                out.append(sum(losses) / max(len(losses), 1))
        model.train(True)
        return out

    def run_val(step: int) -> None:
        if ema is None:
            main_vals, raw_vals = val_losses(), None
        else:
            with ema.swapped():
                main_vals = val_losses()
            raw_vals = val_losses()
        for i, name in enumerate(val_ds):
            val_writer.writerow([step, name, main_vals[i], "" if raw_vals is None else raw_vals[i]])
        val_log.flush()
        tag = "ema" if ema is not None else "raw"
        print(
            f"val @{step} ({tag}): "
            + "  ".join(f"{n}={v:.3f}" for n, v in zip(val_ds, main_vals, strict=True))
            + (
                ""
                if raw_vals is None
                else "  | raw: "
                + "  ".join(f"{n}={v:.3f}" for n, v in zip(val_ds, raw_vals, strict=True))
            ),
            flush=True,
        )

    def save(step: int) -> None:
        # Poisoned BN running stats (a non-finite forward) never trip the
        # grad-norm guard; refuse to write them. Resume from the previous ckpt.
        bad = lib.nonfinite_tensors(model.named_buffers())
        if bad:
            raise RuntimeError(f"non-finite buffers at step {step}, not saving: {bad[:10]}")
        out = run_dir / f"ckpt_step{step:06d}.pt"
        prev = sorted(p for p in run_dir.glob("ckpt_step*.pt") if p != out)
        # Atomic: a crash or full disk mid-write must not leave a truncated
        # newest ckpt (resume picks the newest, and the one before is slimmed).
        lib.save_atomic(
            checkpoint_dict(
                model, optimizer, lr_scheduler, ema, step, args, env, guard.total_skipped
            ),
            out,
        )
        print(f"CKPT {out}", flush=True)
        vram = lib.cuda_peak_memory(device)
        if vram is not None:
            print(f"vram peak (this process) {vram}", flush=True)
        if args.slim_old_ckpts and prev:
            p = prev[-1]
            try:
                if lib.slim_checkpoint(p):
                    print(f"slimmed {p.name} (resume-only state dropped)", flush=True)
            except OSError as exc:
                # Best effort: the Windows probe may hold the file open (EACCES on
                # replace). An unslimmed ckpt only costs disk, so never die here.
                print(f"WARNING could not slim {p.name}: {exc}", flush=True)

    # the stream starts at the micro-step the loss log continues at (0 on a fresh run)
    mix = v1.mixed_iter(loaders, shares, args.seed, state, start=state["step"])
    # Range-check the first micro-batches OF EACH CELL (double-normalisation
    # guard); a global first-20 window can miss the rare cells entirely.
    check_left: dict[str, int] = {}
    n = start
    pbar = tqdm(total=args.steps, initial=start, mininterval=5.0)
    while n < args.steps:
        optimizer.zero_grad(set_to_none=True)
        cells = []
        for _ in range(args.accum_steps):
            batch = to_device(next(mix), device)
            cells.append(state["cell"])
            model.train(True)
            left = check_left.setdefault(state["cell"], 5)
            img_A, img_B = v2_images(batch, check=left > 0)
            check_left[state["cell"]] = left - 1
            preds = lib.forward_train(model, img_A, img_B, b_feats_no_grad=not args.b_feats_grad)
            loss = objective(preds, batch) / args.accum_steps
            loss.backward()
        norms = lib.group_grad_norms(groups)  # pre-clip
        ok = guard.check(norms["total"])  # raises after max_nonfinite in a row
        clipped = False
        ratio = None  # empty upd_ratio_* cells unless measured
        if ok:
            post, clipped = lib.clip_grads(groups, args.clip, args.clip_mode)
            # the effective per-group step size; weights copied only when due
            ratio = lib.step_with_update_ratio(
                optimizer, groups, lib.update_ratio_due(n + 1, args.update_ratio_every)
            )
            if ema is not None:
                ema.update()
        else:
            post = dict.fromkeys(norm_cols, float("nan"))
            optimizer.zero_grad(set_to_none=True)
            print(f"SKIP step {n + 1}: non-finite grad norm {norms} cells {cells}", flush=True)
        grad_writer.writerow(
            [n + 1, "+".join(cells), args.clip_mode]
            + [f"{norms[g]:.6g}" for g in norm_cols]
            + [f"{post[g]:.6g}" for g in norm_cols]
            + lib.update_ratio_cells(ratio)
            + [int(clipped), int(not ok)]
        )
        romatch.GLOBAL_STEP += romatch.STEP_SIZE
        lr_scheduler.step()
        n += 1
        pbar.update(1)
        if n % args.ckpt_every == 0 or n == args.steps:
            save(n)
            run_val(n)
    pbar.close()
    (run_dir / "TRAIN_DONE").write_text(f"step {n}\n")  # stops the probe watcher
    print(
        f"TRAIN_DONE {args.run_id} at step {n} (non-finite skips: {guard.total_skipped})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
