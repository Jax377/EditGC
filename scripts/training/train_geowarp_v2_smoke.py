"""Smoke test of the RoMa v2 GeoWarp trainer's model path (train_geowarp_v2.py): the
forward it trains through and the gradients its objective sends back, for one recipe
file (configs/recipes/<name>.json) plus --override key=value, exactly as the
trainer reads them.

Writes <out-dir>/smoke_report.json (smoke_report_cpu.json with --cpu-dry) after every
step, so a crash keeps the steps before it:
  0  env: romav2 2.0.1, stdlib dataclasses, kernel, numerics flags, sha256 of the
     resolved base weights, device, trainable/frozen counts per group, f.* trainable
     == 0, the recipe path and hash (the trainer's setup_model builds the model)
  1  parity: forward_train vs RoMaV2.forward (eval, no_grad, lr only, one direction) at
     the recipe's ht x wt, max abs diff of warp/confidence, measured shapes per stage;
     fused-vs-native local correlation (informational, CUDA only)
  2  gradient check, micro-batch 1, one backward of the recipe's objective
     (train_geowarp_v2.build_train_objective: v1robust or v2) in the recipe's training
     mode (freeze_bn, trainable): critical tensors must get a finite non-None grad,
     every f.* grad is None, per-group norms, the objective's terms; the same with the
     B-side VGG graph built (b_feats_no_grad=False) must agree per tensor within
     --grad-rtol * |g| + --grad-atol * |group| (the absolute floor absorbs CUDA kernel
     nondeterminism on small-gradient tensors); a trainable tensor with a None grad is
     fatal, an unexpected all-zero grad is a printed WARNING

Steps 1 and 2 use one real hs_native item of the recipe's cells (the first index, the
trainer's own cell build) or, with --synthetic, a synthetic identity batch.

Reduced 2026-10-17 (round 0 integration) from six steps to these three: the old steps
3 to 5 measured peak VRAM, s/step and 200 watched steps outside the trainer. The
trainer now measures all of that on the production code path: every checkpoint line of
a CUDA run prints the process's peak VRAM, loss_log.csv's secs column times every
micro-batch, grad_log.csv holds the per-group pre/post-clip norms and update ratios,
NonFiniteGuard aborts on non-finite steps, and the resume path round-trips the
checkpoint. On the cluster scripts/cluster/measure_job.sbatch measures VRAM, s/step and
the data-loading share at micro-batch 4, 8 and 16. A short trainer run (overrides
steps, ckpt_every, accum_steps) is the GPU smoke.

CPU (with CUDA_VISIBLE_DEVICES=-1):
  ... train_geowarp_v2_smoke.py --cpu-dry --recipe <recipe> --override ht=224 \
      --override wt=224 [--synthetic]
"""

# ruff: noqa: N803, N806  (img_A, H, W, A, B, K: romav2 / geometry names)
from __future__ import annotations

import os
import sys

if "--cpu-dry" in sys.argv:  # hide the GPU BEFORE torch / romav2 pick a device
    # "-1", not "": on Windows an empty value deletes the variable and every GPU stays visible
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import argparse
import importlib.metadata
import json
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import geowarp_v2_lib as lib

if "--cpu-dry" in sys.argv and torch.cuda.is_available():
    raise SystemExit(
        "--cpu-dry but torch still sees a GPU (CUDA_VISIBLE_DEVICES="
        f"{os.environ.get('CUDA_VISIBLE_DEVICES')!r}); refusing to touch it"
    )

CRITICAL = (
    "matcher.mv_vit.projector.weight",
    "matcher.head.scratch.output_conv2.2.weight",
    "refiners.4.warp_head.weight",
    "refiners.4.confidence_head.weight",
    "refiners.4.block1.conv_depthwise.weight",
    "refiners.2.warp_head.weight",
    "refiners.2.confidence_head.weight",
    "refiners.2.block1.conv_depthwise.weight",
    "refiners.1.warp_head.weight",
    "refiners.1.confidence_head.weight",
    "refiners.1.block1.conv_depthwise.weight",
    "refiner_features.layers.0.weight",
)

# Zero gradient by construction in the RELEASED weights: DPT branch 4's
# scratch.layer4_rn output is strictly negative on real images (max about -140
# on two multilum pairs at 560, CPU check 2026-10-12), and refinenet4's in-place
# ReLU zeroes it, so nothing upstream of that ReLU receives gradient.
EXPECTED_ZERO_GRAD = (
    "matcher.head.projects.3.weight",
    "matcher.head.projects.3.bias",
    "matcher.head.resize_layers.3.weight",
    "matcher.head.resize_layers.3.bias",
    "matcher.head.scratch.layer4_rn.weight",
    "matcher.head.scratch.refinenet4.resConfUnit2.conv1.weight",
)


class Report:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict = {"started": time.strftime("%Y-%m-%d %H:%M:%S")}
        path.parent.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        self.path.write_text(json.dumps(self.data, indent=2, default=str), encoding="utf-8")
        print(f"[smoke] {key}: {json.dumps(value, default=str)[:2000]}", flush=True)


def sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


def synthetic_batch(b: int, H: int, W: int, device) -> dict:
    """Smooth random texture, identity pose, constant depth: GT warp = identity.
    Cell-tensor convention (ImageNet-normalised) so the un-normalise path runs."""
    g = torch.Generator().manual_seed(0)
    lo = torch.rand(b, 3, H // 16, W // 16, generator=g)
    img = torch.nn.functional.interpolate(lo, size=(H, W), mode="bicubic", align_corners=False)
    img = img.clamp(0, 1)
    K = torch.tensor([[float(W), 0, W / 2], [0, float(H), H / 2], [0, 0, 1]])
    batch = {
        "im_A": lib.imagenet_normalize(img),
        "im_B": lib.imagenet_normalize(img.clone()),
        "im_A_depth": torch.full((b, H, W), 1000.0),
        "im_B_depth": torch.full((b, H, W), 1000.0),
        "nomatch_B": torch.zeros(b, H, W),
        "K1": K.expand(b, 3, 3).clone(),
        "K2": K.expand(b, 3, 3).clone(),
        "T_1to2": torch.eye(4).expand(b, 4, 4).clone(),
        "im_A_identifier": [f"synthetic_{i}" for i in range(b)],
    }
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def grads_by_name(model) -> dict:
    return {
        n: (None if p.grad is None else p.grad.detach().clone())
        for n, p in model.named_parameters()
    }


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--recipe", required=True, help="configs/recipes/<name>.json")
    ap.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="the trainer's --override (repeatable), e.g. ht=224",
    )
    ap.add_argument("--seed", type=int, default=0, help="the cells' run seed")
    ap.add_argument(
        "--data-root",
        default=os.environ.get("GCONBENCH_DATA_ROOT")
        or str(Path(__file__).resolve().parents[2] / "data"),
    )
    ap.add_argument(
        "--out-dir",
        default="",
        help="default: $GCONBENCH_RUNS_ROOT/geowarp_v2_smoke",
    )
    ap.add_argument("--only", default="0,1,2", help="comma list of steps to run (0 always runs)")
    ap.add_argument("--grad-rtol", type=float, default=2e-3)
    ap.add_argument(
        "--grad-atol", type=float, default=1e-3, help="absolute floor, fraction of the group norm"
    )
    ap.add_argument("--synthetic", action="store_true", help="steps 1-2 on a synthetic batch")
    ap.add_argument("--cpu-dry", action="store_true", help="no GPU (CUDA_VISIBLE_DEVICES=-1)")
    return ap


def parse_args(argv=None) -> tuple[argparse.Namespace, argparse.Namespace]:
    """(smoke args, trainer args): the trainer's namespace comes from its own recipe
    parser (train_geowarp_v2.parse_args) with run id geowarp_v2_smoke."""
    import train_geowarp_v2 as v2t

    a = build_parser().parse_args(argv)
    targv = ["--recipe", a.recipe, "--run-id", "geowarp_v2_smoke", "--seed", str(a.seed)]
    targv += ["--data-root", a.data_root]
    for o in a.override:
        targv += ["--override", o]
    targs = v2t.parse_args(targv)
    targs.cpu_dry = a.cpu_dry  # setup_model accepts a CPU device only then
    if not a.out_dir:
        a.out_dir = str(Path(targs.runs_root) / "geowarp_v2_smoke")
    return a, targs


def one_real_batch(targs, device) -> dict:
    """The first hs_native item of the recipe's cells (pass 0, index 0), as a batch of
    1, after the trainer's Hypersim download check."""
    import train_geowarp as v1
    import train_geowarp_v2 as v2t

    v2t.check_hypersim_downloaded(targs)
    ds, _, _, _ = v1.build_cells(targs, dict(targs.shares))
    batch = torch.utils.data.default_collate([ds["hs_native"][0]])
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def main(argv=None) -> int:
    a, targs = parse_args(argv)
    only = {int(x) for x in a.only.split(",") if x}
    rep = Report(Path(a.out_dir) / ("smoke_report_cpu.json" if a.cpu_dry else "smoke_report.json"))
    rep.put("args", vars(a))

    import romatch
    import train_geowarp as v1
    import train_geowarp_v2 as v2t
    import wandb

    wandb.init(mode="disabled")
    romatch.GLOBAL_STEP, romatch.STEP_SIZE = 0, targs.batch_size * targs.accum_steps

    # ---- step 0: environment and the model, built by the trainer's setup -------------
    import dataclasses

    model, env_t, device = v2t.setup_model(targs)
    groups = lib.partition_params(model.named_parameters())
    f_trainable = sum(
        p.numel() for n, p in model.named_parameters() if n.startswith("f.") and p.requires_grad
    )
    env = {
        "romav2": importlib.metadata.version("romav2"),
        "dataclasses_stdlib": dataclasses.__file__.startswith(sys.base_prefix),
        "local_corr": env_t["local_corr"],
        "torch": str(torch.__version__),
        "torch_flags": env_t["torch_flags"],
        "weights": env_t["weights"],
        "weights_sha256_ok": True,  # verify_base_weights raises otherwise
        "code": lib.fingerprint_digest(env_t["code_sha256"]),
        "recipe": targs.recipe_path,
        "recipe_sha256": targs.recipe_sha256,
        "recipe_overrides": targs.recipe_overrides,
        "objective": targs.objective,
        "res": [targs.ht, targs.wt],
        "device": str(device),
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "params_M": {
            g: round(sum(p.numel() for _, p in groups[g]) / 1e6, 3) for g in lib.PARAM_GROUPS
        },
        "frozen_M": round(
            sum(p.numel() for p in model.parameters() if not p.requires_grad) / 1e6, 2
        ),
        "f_trainable": f_trainable,
    }
    rep.put("step0_env", env)
    if env["romav2"] != lib.ROMAV2_VERSION or not env["dataclasses_stdlib"] or f_trainable:
        raise SystemExit("step 0 failed (version / dataclasses / frozen descriptor)")

    H, W = targs.ht, targs.wt
    cache: dict = {}

    def get_batch() -> dict:
        if a.synthetic:
            return synthetic_batch(1, H, W, device)
        if "batch" not in cache:
            cache["batch"] = one_real_batch(targs, device)
        return cache["batch"]

    def images(batch):
        return v2t.v2_images(batch, check=True)

    # ---- step 1: parity --------------------------------------------------------
    if 1 in only:
        batch = get_batch()
        A, B = images(batch)
        model.eval()
        with torch.no_grad():
            mine = lib.forward_train(model, A, B)
        ref = model(A, B)  # shipped forward: inference_mode, base = lr only, one direction
        shapes = {
            "matcher_warp": list(mine["matcher"]["warp_AB"].shape),
            "matcher_conf": list(mine["matcher"]["confidence_AB"].shape),
            "attn_logits": list(mine["matcher"]["attn_AB_logits"].shape),
        }
        for s in lib.REFINER_STRIDES:
            r = mine[f"refiner_{s}_AB"]
            shapes[f"refiner_{s}"] = [list(r["warp"].shape), list(r["confidence"].shape)]
        out = {
            "res": [H, W],
            "warp_maxabs": float((mine["warp_AB"] - ref["warp_AB"]).abs().max()),
            "conf_maxabs": float((mine["confidence_AB"] - ref["confidence_AB"]).abs().max()),
            "matcher_warp_maxabs": float(
                (mine["matcher"]["warp_AB"] - ref["matcher"]["warp_AB"]).abs().max()
            ),
            "shapes": shapes,
            "corresps": {k: list(v["flow"].shape) for k, v in lib.v2_corresps(mine).items()},
        }
        if device.type == "cuda":
            out["fused_vs_native"] = fused_vs_native(device, H)
        rep.put("step1_parity", out)
        if out["warp_maxabs"] > 1e-4 or out["conf_maxabs"] > 1e-3:
            raise SystemExit("step 1: forward_train does not reproduce the shipped forward")

    # ---- step 2: gradient check, the recipe's objective and training mode ------------
    if 2 in only:
        batch = get_batch()
        objective = v2t.build_train_objective(targs)
        model.train(True)
        n_bn = v1.freeze_bn(model) if targs.freeze_bn else 0
        lib.apply_trainable(model, targs.trainable)
        groups = lib.partition_params(model.named_parameters())
        trainable = {n for g in lib.PARAM_GROUPS for n, _ in groups[g]}

        def backward_once(b_no_grad: bool) -> tuple[dict, float, dict]:
            model.zero_grad(set_to_none=True)
            model.train(True)
            A, B = images(batch)
            preds = lib.forward_train(model, A, B, b_feats_no_grad=b_no_grad)
            loss, terms = objective(preds, batch)
            loss.backward()
            return grads_by_name(model), float(loss.detach()), terms

        g1, loss1, terms1 = backward_once(True)
        critical = [n for n in CRITICAL if n in trainable]  # trainable "refiners": no matcher
        bad = [n for n in critical if g1[n] is None or not torch.isfinite(g1[n]).all()]
        f_grads = [n for n, g in g1.items() if n.startswith("f.") and g is not None]
        none_grads = sorted(n for n in trainable if g1[n] is None)
        zero_grads = sorted(
            n for n in trainable if g1[n] is not None and float(g1[n].abs().max()) == 0.0
        )
        norms = lib.group_grad_norms(groups)  # of g1 (p.grad holds g1 here)
        name_group = {n: g for g in lib.PARAM_GROUPS for n, _ in groups[g]}
        g2, loss2, _ = backward_once(False)
        rel = {}
        for n in trainable:
            if g1[n] is None or g2[n] is None:
                if (g1[n] is None) != (g2[n] is None):
                    rel[n] = float("inf")
                continue
            diff = float((g1[n] - g2[n]).norm())
            gn = float(g1[n].norm())
            tol = a.grad_rtol * gn + a.grad_atol * norms[name_group[n]]
            if diff > tol:
                rel[n] = {"diff": diff, "norm": gn, "tol": tol}
        unexpected_zero = [n for n in zero_grads if n not in EXPECTED_ZERO_GRAD]
        out = {
            "objective": targs.objective,
            "attn_weight": targs.attn_weight,
            "bn_frozen": n_bn,
            "trainable": targs.trainable,
            "loss": loss1,
            "loss_b_graph": loss2,
            "terms": terms1,
            "critical_missing_or_nonfinite": bad,
            "f_with_grad": f_grads[:10],
            "none_grad_trainable": none_grads,
            "zero_grad_trainable": zero_grads[:50],
            "unexpected_zero_grads": unexpected_zero,
            "group_norms": norms,
            "b_feats_no_grad_mismatch": rel,
        }
        rep.put("step2_grads", out)
        if unexpected_zero:
            print(
                "[smoke] WARNING step 2: all-zero grad outside the dead DPT branch 4: "
                f"{unexpected_zero[:10]} (read before launching)",
                flush=True,
            )
        if bad or f_grads or rel or none_grads:
            raise SystemExit("step 2 failed: see step2_grads in the report")
        model.zero_grad(set_to_none=True)

    rep.put("done", f"steps {sorted(only | {0})} ({'cpu dry run' if a.cpu_dry else device})")
    return 0


def fused_vs_native(device, res: int) -> dict:
    """refiner_4-shaped correlation (c=192, stride 4, radius 3) through both kernels."""
    try:
        import local_corr as fused_mod
    except ImportError:
        return {"fused": "not importable"}
    import romav2.local_correlation as lc

    h = w = res // 4
    g = torch.Generator(device="cpu").manual_seed(1)
    f0 = torch.randn(2, 192, h, w, generator=g).to(device)
    f1 = torch.randn(2, 192, h, w, generator=g).to(device)
    warp = lib.normalized_grid(h, w, device=device).expand(2, h, w, 2) + 0.01 * torch.randn(
        2, h, w, 2, generator=g
    ).to(device)
    sf = torch.tensor((res / 512, res / 512), device=device)
    out, times = {}, {}
    saved = lc.local_corr
    try:
        for name, mod in (("native", None), ("fused", fused_mod)):
            lc.local_corr = mod
            with torch.no_grad():
                lc.local_correlation(f0, f1, 3, warp, sf)
                sync(device)
                t0 = time.time()
                for _ in range(5):
                    out[name] = lc.local_correlation(f0, f1, 3, warp, sf)
                sync(device)
                times[name] = (time.time() - t0) / 5
        return {
            "maxabs": float((out["native"] - out["fused"]).abs().max()),
            "native_s": round(times["native"], 4),
            "fused_s": round(times["fused"], 4),
        }
    except Exception as exc:  # informational only
        return {"error": f"{type(exc).__name__}: {exc}"[:300]}
    finally:
        lc.local_corr = saved


if __name__ == "__main__":
    raise SystemExit(main())
