"""Trainer of the scorer head on a map cache.

Per-pixel binary cross-entropy with the no-loss cells masked out, averaged over the
directions the arm uses; the matcher is not in the loop at all (its maps were cached
by scripts/scorer_build_cache.py), so it is frozen by construction. Batches are
homogeneous per recipe, as in the matcher trainer: each step draws a recipe by
weight, then ``batch`` pairs of it. Default weight = the recipe's share of the cache, so
every cached pair is equally likely; ``recipe_weights`` overrides it.
Seeds are fixed; two runs with the same config give the same weights on CPU.

``cache`` and ``val_cache`` may each name several caches (one matcher); their pairs are
pooled as if one cache, a stem present in two caches counting once.

``without`` names violation types (the ``violation`` field of the cache records: add,
remove, duplicate, move, stretch, bend) whose pairs are left out of training: the
leave-one-type-out heads. The validation cache is not filtered; its loss
is a log, nothing is selected on it.

Outputs in ``out``: ``head.pt`` (head checkpoint, gconbench.scorer.head), ``config.json``,
``train_log.csv`` (one row per logged step) and, with a validation cache,
``val_log.csv``.

Usage::

    python -m gconbench.scorer.train --cache scorer/cache/train_v1raw \
        --val-cache scorer/cache/val_v1raw --out scorer/tracer_v1raw --steps 4000 --batch 8

Relative paths are under the runs root (gconbench.scorer.paths.runs_path).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from gconbench.scorer.cache import IGNORE, read_entry, read_index
from gconbench.scorer.head import KINDS, HeadConfig, ScorerHead, n_parameters, save_head
from gconbench.scorer.homography import FIT_VERSION
from gconbench.scorer.paths import runs_path
from gconbench.scorer.readout import ARMS
from gconbench.utils.device import resolve_device


@dataclass
class TrainConfig:
    cache: str | list[str]
    out: str
    steps: int = 4000
    batch: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup: int = 200
    seed: int = 0
    workers: int = 4
    device: str | None = None
    log_every: int = 25
    val_cache: str | list[str] | None = None
    val_every: int = 500
    val_max: int = 256
    recipe_weights: dict[str, float] | None = None
    without: list[str] | None = None
    head: HeadConfig = field(default_factory=HeadConfig)
    # decay of an exponential moving average of the weights; 0 = off.
    # On, head.pt holds the average and head_raw.pt the last weights; training is unchanged.
    ema: float = 0.0


def masked_bce(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Mean BCE over cells whose target is not IGNORE (0 if there is none)."""
    valid = target != IGNORE
    if not bool(valid.any()):
        return logits.sum() * 0.0
    return F.binary_cross_entropy_with_logits(logits[valid], target[valid].float())


class CacheDataset(torch.utils.data.Dataset):
    """Pairs given as index records carrying their cache directory (``_cache``)."""

    def __init__(self, records: list[dict]) -> None:
        self.entries = [(Path(r["_cache"]), r["stem"]) for r in records]

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        e = read_entry(*self.entries[i])
        return {k: torch.from_numpy(v) for k, v in e.items()}


def _as_list(caches: str | list[str]) -> list[str]:
    return [caches] if isinstance(caches, str) else list(caches)


def read_caches(caches: str | list[str]) -> list[dict]:
    """Index records of one or several caches, each with its directory in ``_cache``;
    a stem already seen in an earlier cache is skipped (same key, same pair)."""
    out, seen = [], set()
    for c in _as_list(caches):
        path = runs_path(c)
        for r in read_index(path):
            if r["stem"] not in seen:
                seen.add(r["stem"])
                out.append(dict(r, _cache=str(path)))
    return out


def recipe_plan(
    recipes: list[str], batch: int, steps: int, weights: dict[str, float] | None, seed: int
) -> list[tuple[str, list[int]]]:
    """(recipe, indices) per step: homogeneous batches, recipe drawn by weight."""
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(recipes):
        groups.setdefault(r, []).append(i)
    names = sorted(groups)
    if weights is None:
        w = np.array([len(groups[n]) for n in names], float)
    else:
        w = np.array([weights.get(n, 0.0) for n in names], float)
    if w.sum() <= 0:
        raise ValueError(f"recipe weights {weights} select none of the cache's recipes {names}")
    w = w / w.sum()
    rng = np.random.default_rng(seed)
    plan = []
    for _ in range(steps):
        r = names[int(rng.choice(len(names), p=w))]
        g = groups[r]
        idx = rng.choice(len(g), size=batch, replace=len(g) < batch)
        plan.append((r, [g[int(k)] for k in idx]))
    return plan


def _loss(head: ScorerHead, b: dict[str, torch.Tensor], device: str) -> torch.Tensor:
    t = {k: v.to(device, non_blocking=True) for k, v in b.items()}
    la, lb = head(t["disp_ab"], t["cert_ab"], t["disp_ba"], t["cert_ba"])
    parts = []
    if la is not None:
        parts.append(masked_bce(la, t["target_ab"]))
    if lb is not None:
        parts.append(masked_bce(lb, t["target_ba"]))
    return torch.stack(parts).mean()


def drop_types(index: list[dict], without: list[str] | None) -> list[dict]:
    """The records whose violation type is not in ``without``; a type that no record of
    the caches has is an error (a typo would otherwise train the full recipe)."""
    if not without:
        return index
    present = {r.get("violation") for r in index} - {None, ""}
    unknown = sorted(set(without) - present)
    if unknown:
        raise ValueError(f"no pair of violation type {unknown} in the caches ({sorted(present)})")
    return [r for r in index if r.get("violation") not in without]


def _lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup:
        return cfg.lr * (step + 1) / cfg.warmup
    p = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
    return cfg.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p)))


def _matcher_of(index: list[dict], cache) -> str:
    tags = {r.get("matcher") for r in index}
    if len(tags) != 1 or None in tags:
        raise ValueError(
            f"cache {cache} mixes matcher tags {sorted(map(str, tags))}: one head per matcher"
        )
    return str(tags.pop())


def _check_fit_version(index: list[dict], cache) -> None:
    """The targets of a cache rest on the frame's best-fit homography and are frozen in
    when the cache is built. A head is trained and validated only on targets of the
    current fit. Version 1 caches lack this field and use a fit that can yield
    incorrect targets for large moved regions."""
    versions = sorted({int(r.get("fit_version", 1)) for r in index})
    if versions != [FIT_VERSION]:
        raise ValueError(
            f"cache {cache} holds targets of fit version {versions}, the code is at "
            f"{FIT_VERSION} (gconbench.scorer.homography.FIT_VERSION); retarget it with "
            "scripts/scorer_retarget_cache.py"
        )


@torch.no_grad()
def ema_decay_at(step: int, decay: float) -> float:
    """The EMA decay at ``step`` (0-based), warmed up as (1 + step) / (10 + step)."""
    return min(decay, (1 + step) / (10 + step))


@torch.no_grad()
def ema_update(avg: dict[str, torch.Tensor], model: nn.Module, decay: float) -> None:
    """avg <- decay * avg + (1 - decay) * weights, in place; non-float entries copied."""
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            avg[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
        else:
            avg[k].copy_(v)


def _val_loss(head: ScorerHead, ds: CacheDataset, device: str) -> float:
    head.eval()
    losses = [
        float(_loss(head, {k: v[None] for k, v in ds[i].items()}, device)) for i in range(len(ds))
    ]
    head.train()
    return float(np.mean(losses))


def train(cfg: TrainConfig) -> Path:
    device = resolve_device(cfg.device)
    out = runs_path(cfg.out)
    out.mkdir(parents=True, exist_ok=True)
    index = read_caches(cfg.cache)
    if not index:
        raise ValueError(f"empty cache: {cfg.cache}")
    matcher = _matcher_of(index, cfg.cache)
    _check_fit_version(index, cfg.cache)
    index = drop_types(index, cfg.without)
    val_ds = None
    if cfg.val_cache:
        # by the hash part of the stem, so a capped validation set mixes the recipes
        by_hash = sorted(read_caches(cfg.val_cache), key=lambda r: r["stem"].rsplit("-", 1)[-1])
        vidx = by_hash[: cfg.val_max]
        if _matcher_of(vidx, cfg.val_cache) != matcher:
            raise ValueError("validation cache was dumped with another matcher")
        _check_fit_version(vidx, cfg.val_cache)
        val_ds = CacheDataset(vidx)
    (out / "config.json").write_text(
        json.dumps(asdict(cfg), indent=2, default=str), encoding="utf-8"
    )

    torch.manual_seed(cfg.seed)
    head = ScorerHead(cfg.head).to(device)
    head.train()
    ema_head = copy.deepcopy(head) if cfg.ema > 0 else None  # no RNG drawn: training unchanged
    avg = ema_head.state_dict() if ema_head is not None else None  # shares ema_head's storage
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    plan = recipe_plan(
        [r["recipe"] for r in index], cfg.batch, cfg.steps, cfg.recipe_weights, cfg.seed
    )
    ds = CacheDataset(index)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_sampler=[idx for _, idx in plan],
        num_workers=cfg.workers,
        pin_memory=device == "cuda",
        persistent_workers=cfg.workers > 0,
    )
    log_f = (out / "train_log.csv").open("w", newline="", encoding="utf-8")
    log = csv.writer(log_f)
    log.writerow(["step", "recipe", "loss", "lr", "secs"])
    val_rows: list[list] = []
    t0 = time.time()
    last = float("nan")
    try:
        for step, ((recipe, _), batch) in enumerate(zip(plan, dl, strict=True)):
            lr = _lr_at(step, cfg)
            for g in opt.param_groups:
                g["lr"] = lr
            loss = _loss(head, batch, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            if avg is not None:
                ema_update(avg, head, ema_decay_at(step, cfg.ema))
            last = float(loss)
            if step % cfg.log_every == 0 or step == cfg.steps - 1:
                log.writerow([step, recipe, f"{last:.6f}", f"{lr:.6g}", f"{time.time() - t0:.1f}"])
                log_f.flush()
            if val_ds is not None and ((step + 1) % cfg.val_every == 0 or step == cfg.steps - 1):
                row = [step + 1, f"{_val_loss(head, val_ds, device):.6f}"]
                if ema_head is not None:
                    row.append(f"{_val_loss(ema_head, val_ds, device):.6f}")
                val_rows.append(row)
    finally:
        log_f.close()
    if val_rows:
        with (out / "val_log.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["step", "val_loss", *(["val_loss_ema"] if ema_head is not None else [])])
            w.writerows(val_rows)
    ckpt = out / "head.pt"
    meta = {
        "train_config": json.loads(json.dumps(asdict(cfg), default=str)),
        "n_parameters": n_parameters(head),
        "n_pairs": len(index),
        "fit_version": FIT_VERSION,
        "recipes": dict(Counter(r["recipe"] for r in index)),
        "without": list(cfg.without or []),
        "final_train_loss": last,
        "final_val_loss": float(val_rows[-1][1]) if val_rows else None,
        "secs": time.time() - t0,
    }
    if ema_head is None:
        save_head(ckpt, head.cpu(), matcher=matcher, meta=meta)
        return ckpt
    save_head(out / "head_raw.pt", head.cpu(), matcher=matcher, meta={**meta, "weights": "raw"})
    ema_meta = {**meta, "weights": "ema", "ema": cfg.ema}
    ema_meta["final_val_loss"] = float(val_rows[-1][2]) if val_rows else None
    save_head(ckpt, ema_head.cpu(), matcher=matcher, meta=ema_meta)
    return ckpt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cache", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-cache", nargs="+")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--arm", default="SYM", choices=ARMS)
    ap.add_argument("--kind", default="unet_attn", choices=KINDS, help="architecture")
    ap.add_argument(
        "--without", nargs="+", help="violation types left out of training (leave-one-type-out)"
    )
    ap.add_argument("--device")
    ap.add_argument("--val-max", type=int, default=256, help="validation pairs at most")
    ap.add_argument("--recipe-weights", help="e.g. add_rect=1,relight=2 (default: cache shares)")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights; 0 = off")
    a = ap.parse_args(argv)
    weights = None
    if a.recipe_weights:
        weights = {k: float(v) for k, v in (kv.split("=") for kv in a.recipe_weights.split(","))}
    cfg = TrainConfig(
        cache=a.cache,
        out=a.out,
        val_cache=a.val_cache,
        val_max=a.val_max,
        steps=a.steps,
        batch=a.batch,
        lr=a.lr,
        seed=a.seed,
        workers=a.workers,
        device=a.device,
        recipe_weights=weights,
        without=a.without,
        head=HeadConfig(arm=a.arm, kind=a.kind),
        ema=a.ema,
    )
    print(f"wrote {train(cfg)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
