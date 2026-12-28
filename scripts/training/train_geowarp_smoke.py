"""GeoWarp smoke run: fine-tune RoMa v1 on the factorized Hypersim cells for a few
hundred steps. Purpose: prove the full loop (dataset -> matcher forward -> patched
RobustLosses -> optimizer -> checkpoint) runs and the loss decreases. Not a real
training run; hyperparameters are placeholders.

Run with the patched RoMa installation from the training environment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent))

import romatch
from hypersim_pairs import HypersimPairs
from romatch import roma_outdoor
from romatch.losses.robust_loss import RobustLosses
from romatch.train.train import train_k_steps

REPO = Path(__file__).resolve().parents[2]
VAL_HOLDOUT = 3  # last N tranche scenes reserved as in-distribution val (tier 2)


def cycle(dl):
    while True:
        yield from dl


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-root",
        default=str(Path(os.environ.get("GCONBENCH_DATA_ROOT") or REPO / "data") / "hypersim"),
    )
    ap.add_argument("--tranche", default=str(REPO / "configs" / "hypersim_train_tranche1.json"))
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument(
        "--out",
        default=str(
            Path(os.environ.get("GCONBENCH_RUNS_ROOT") or REPO / "runs")
            / "geowarp_smoke"
            / "ckpt_smoke.pt"
        ),
    )
    args = ap.parse_args()

    wandb.init(mode="disabled")
    romatch.RANK = 0
    romatch.LOCAL_RANK = 0
    romatch.GLOBAL_STEP = 0
    romatch.STEP_SIZE = args.batch_size
    romatch.DEBUG_MODE = False
    device = "cuda"

    model = roma_outdoor(device=device)
    model.train(True)

    # freeze audit: DINOv2 must not train; report what does.
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    dino_trainable = [
        n for n, p in model.named_parameters() if p.requires_grad and "dino" in n.lower()
    ]
    print(
        f"trainable params: {n_train / 1e6:.1f}M  frozen: {n_frozen / 1e6:.1f}M  "
        f"dino-named trainable: {dino_trainable or 'NONE'}",
        flush=True,
    )

    scenes = json.loads(Path(args.tranche).read_text())["scenes"]
    train_scenes = scenes[:-VAL_HOLDOUT]
    ds = HypersimPairs(
        Path(args.data_root),
        train_scenes,
        cells={"native": 2, "zero_appearance": 1, "crossed": 2},
        paste_p=0.15,
    )
    print(f"{len(train_scenes)} scenes, {len(ds)} pairs", flush=True)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        drop_last=True,
        persistent_workers=True,
    )

    objective = RobustLosses(
        ce_weight=0.01,
        local_dist={1: 4, 2: 4, 4: 8, 8: 8},
        local_largest_scale=8,
        depth_interpolation_mode="bilinear",
        alpha=0.5,
        c=1e-4,
    )
    losses: list[float] = []
    _orig = objective.forward

    def recording_forward(corresps, batch):
        loss = _orig(corresps, batch)
        losses.append(float(loss.detach()))
        return loss

    objective.forward = recording_forward

    params = [
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and n.startswith("encoder")
            ],
            "lr": 5e-7,
        },
        {
            "params": [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and not n.startswith("encoder")
            ],
            "lr": 1e-5,
        },
    ]
    optimizer = torch.optim.AdamW(params, weight_decay=0.01)
    lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[10**9])
    grad_scaler = torch.cuda.amp.GradScaler(growth_interval=1_000_000)

    train_k_steps(
        0,
        args.steps,
        cycle(dl).__iter__(),
        model,
        objective,
        optimizer,
        lr_scheduler,
        grad_scaler,
        grad_clip_norm=0.01,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "steps": args.steps, "losses": losses}, out)
    q = max(1, len(losses) // 5)
    print(
        f"loss first-{q} mean {sum(losses[:q]) / q:.4f}  last-{q} mean {sum(losses[-q:]) / q:.4f}",
        flush=True,
    )
    print(f"SMOKE_DONE wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
