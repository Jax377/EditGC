"""EMA weights and the optimizer of the RoMa v2 GeoWarp trainer: an fp32
shadow of every trainable parameter, initialised at the base weights and updated
after every optimizer step; checkpoints keep the EMA under `model` (what every probe
loads through geowarp_v2_lib.load_v2_weights) and the trained weights under
`model_raw`; AdamW weight decay comes from the recipe (0 in the v2 rounds).

CPU only, tiny synthetic modules. The lib tests need torch only; the checkpoint
tests import the trainer (patched RoMa clone) and skip without it.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "training"))

import geowarp_v2_lib as lib  # noqa: E402

ROUND1 = REPO / "configs" / "recipes" / "v2_round1_current.json"


class TinyRoMa(nn.Module):
    """RoMaV2's top-level names: f (frozen DINOv3), matcher, refiners and
    refiner_features (with a BatchNorm, so the checkpoint carries buffers)."""

    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.f = nn.Linear(3, 3)
        self.f.requires_grad_(False)
        self.matcher = nn.Linear(3, 2)
        self.refiners = nn.ModuleDict({"4": nn.Linear(2, 2)})
        self.refiner_features = nn.Sequential(nn.Conv2d(3, 2, 1), nn.BatchNorm2d(2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.refiner_features(x).mean((2, 3))
        return self.refiners["4"](self.matcher(x.mean((2, 3))) + feats)


def trainable(model: nn.Module) -> list[tuple[str, nn.Parameter]]:
    groups = lib.partition_params(model.named_parameters())
    return [np_ for g in lib.PARAM_GROUPS for np_ in groups[g]]


def train_steps(model, optimizer, ema, k: int) -> None:
    """k optimizer steps on a fixed batch; the EMA follows every step."""
    g = torch.Generator().manual_seed(7)
    x = torch.rand(4, 3, 5, 5, generator=g)
    y = torch.rand(4, 2, generator=g)
    for _ in range(k):
        optimizer.zero_grad(set_to_none=True)
        ((model(x) - y) ** 2).mean().backward()
        optimizer.step()
        ema.update()


def base_ck(model_state) -> dict:
    return {
        "model": model_state,
        "base": lib.BASE_TAG,
        "base_sha256": lib.ROMAV2_SHA256,
        "excluded_prefixes": list(lib.EXCLUDED_PREFIXES),
    }


# the EMA itself
def test_ema_starts_at_the_base_weights():
    m = TinyRoMa()
    base = {k: v.clone() for k, v in lib.strip_excluded(m.state_dict()).items()}
    ema = lib.ParamEMA(trainable(m), 0.999)
    assert ema.updates == 0
    avg = ema.averaged_state_dict(lib.strip_excluded(m.state_dict()))
    assert set(avg) == set(base)
    for k, v in base.items():
        assert torch.equal(avg[k], v), k
    assert all(t.dtype == torch.float32 for t in ema.shadow.values())


@pytest.mark.parametrize("decay", [0.9, 0.999])
def test_ema_after_k_steps_of_a_constant_update_is_the_closed_form(decay):
    # SGD with a constant gradient moves p by delta per step: p_t = p_0 + t delta.
    # e_0 = p_0 and e_t = d e_{t-1} + (1 - d) p_t give
    # e_k = p_k - delta d (1 - d^k) / (1 - d).
    p0 = torch.tensor([0.5, -1.0, 2.0])
    delta = torch.tensor([1e-2, -3e-3, 5e-4])
    p = nn.Parameter(p0.clone())
    opt = torch.optim.SGD([p], lr=1.0)
    ema = lib.ParamEMA([("refiners.w", p)], decay)
    k = 200
    for _ in range(k):
        p.grad = -delta.clone()
        opt.step()
        ema.update()
    closed = p0 + k * delta - delta * decay * (1 - decay**k) / (1 - decay)
    assert torch.allclose(p.detach(), p0 + k * delta, atol=1e-5)
    assert torch.allclose(ema.shadow["refiners.w"], closed, rtol=1e-4, atol=1e-6)
    assert ema.updates == k


def test_ema_of_a_constant_target_decays_geometrically():
    # one jump to c, then constant: e_k = c + (p_0 - c) d^k
    p = nn.Parameter(torch.zeros(4))
    ema = lib.ParamEMA([("matcher.w", p)], 0.99)
    with torch.no_grad():
        p.fill_(1.0)
    for _ in range(50):
        ema.update()
    assert torch.allclose(ema.shadow["matcher.w"], torch.full((4,), 1 - 0.99**50), atol=1e-6)


def test_ema_shadow_is_fp32_for_a_low_precision_parameter():
    p = nn.Parameter(torch.tensor([1.0, 2.0], dtype=torch.bfloat16))
    ema = lib.ParamEMA([("matcher.w", p)], 0.999)
    assert ema.shadow["matcher.w"].dtype == torch.float32
    out = ema.averaged_state_dict({"matcher.w": p.detach()})
    assert out["matcher.w"].dtype == torch.bfloat16


@pytest.mark.parametrize("decay", [0.0, 1.0, -0.1, float("nan")])
def test_ema_refuses_a_decay_outside_the_open_unit_interval(decay):
    with pytest.raises(ValueError, match="decay"):
        lib.ParamEMA([("matcher.w", nn.Parameter(torch.zeros(1)))], decay)


def test_resumed_ema_continues_exactly():
    # uninterrupted: 6 steps. Interrupted: 3 steps, a torch.save round trip of model,
    # optimizer and EMA state, a fresh model built at base, then 3 more steps.
    a = TinyRoMa()
    opt_a = torch.optim.AdamW([p for _, p in trainable(a)], lr=1e-2, weight_decay=0.0)
    ema_a = lib.ParamEMA(trainable(a), 0.9)
    train_steps(a, opt_a, ema_a, 6)

    b = TinyRoMa()
    opt_b = torch.optim.AdamW([p for _, p in trainable(b)], lr=1e-2, weight_decay=0.0)
    ema_b = lib.ParamEMA(trainable(b), 0.9)
    train_steps(b, opt_b, ema_b, 3)
    buf = io.BytesIO()
    torch.save(
        {"model": b.state_dict(), "optimizer": opt_b.state_dict(), "ema": ema_b.state_dict()},
        buf,
    )
    buf.seek(0)
    ck = torch.load(buf, weights_only=True)
    c = TinyRoMa()
    opt_c = torch.optim.AdamW([p for _, p in trainable(c)], lr=1e-2, weight_decay=0.0)
    ema_c = lib.ParamEMA(trainable(c), 0.9)
    c.load_state_dict(ck["model"])
    opt_c.load_state_dict(ck["optimizer"])
    ema_c.load_state_dict(ck["ema"])
    assert ema_c.updates == 3
    train_steps(c, opt_c, ema_c, 3)

    assert ema_c.updates == ema_a.updates == 6
    for n in ema_a.shadow:
        assert torch.equal(ema_c.shadow[n], ema_a.shadow[n]), n
    for (n, pa), (_, pc) in zip(trainable(a), trainable(c), strict=True):
        assert torch.equal(pa, pc), n


def test_ema_load_refuses_another_decay_or_parameter_set():
    m = TinyRoMa()
    ema = lib.ParamEMA(trainable(m), 0.999)
    with pytest.raises(ValueError, match="decay"):
        lib.ParamEMA(trainable(m), 0.99).load_state_dict(ema.state_dict())
    other = lib.ParamEMA(trainable(m)[:-1], 0.999)
    with pytest.raises(ValueError, match="parameter"):
        other.load_state_dict(ema.state_dict())


def test_averaged_weights_load_through_load_v2_weights_and_equal_the_ema():
    m = TinyRoMa()
    opt = torch.optim.AdamW([p for _, p in trainable(m)], lr=1e-2)
    ema = lib.ParamEMA(trainable(m), 0.9)
    train_steps(m, opt, ema, 5)
    raw = lib.strip_excluded(m.state_dict())
    ck = base_ck(ema.averaged_state_dict(raw))
    fresh = TinyRoMa(seed=99)  # other init, so every restored tensor is checked
    lib.load_v2_weights(fresh, ck)
    for n, p in fresh.named_parameters():
        if n.startswith("f."):
            continue
        assert torch.equal(p, ema.shadow[n]), n
        assert not torch.equal(p, dict(m.named_parameters())[n]), n  # EMA, not raw
    for n, b in fresh.named_buffers():
        assert torch.equal(b, dict(m.named_buffers())[n]), n  # buffers as in the model


def test_swapped_runs_on_the_ema_and_restores_the_raw_weights_exactly():
    m = TinyRoMa()
    opt = torch.optim.AdamW([p for _, p in trainable(m)], lr=1e-2)
    ema = lib.ParamEMA(trainable(m), 0.9)
    train_steps(m, opt, ema, 4)
    raw = {n: p.detach().clone() for n, p in m.named_parameters()}
    with ema.swapped():
        for n, p in trainable(m):
            assert torch.equal(p, ema.shadow[n]), n
    for n, p in m.named_parameters():
        assert torch.equal(p, raw[n]), n


# weight decay from the recipe
@pytest.mark.parametrize(("weight_decay", "moves"), [(0.0, False), (0.01, True)])
def test_weight_decay_zero_leaves_an_unused_parameter_unchanged(weight_decay, moves):
    # An unused parameter that still sits in the graph gets a zero gradient: Adam's
    # step is 0/(0 + eps) = 0, so only the decoupled decay can move it.
    used = nn.Parameter(torch.ones(3))
    unused = nn.Parameter(torch.full((3,), 2.0))
    groups = {"matcher": [("matcher.used", used), ("matcher.unused", unused)]}
    groups.update(refiners=[], features=[])
    opt = lib.make_optimizer(groups, {"matcher": 1e-2}, weight_decay)
    assert all(g["weight_decay"] == weight_decay for g in opt.param_groups)
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        ((used - 3.0) ** 2 + 0.0 * unused).sum().backward()
        assert torch.equal(unused.grad, torch.zeros(3))
        opt.step()
    assert torch.equal(unused.detach(), torch.full((3,), 2.0)) != moves
    assert not torch.equal(used.detach(), torch.ones(3))


# checkpoint layout (trainer)
@pytest.fixture
def trainer():
    sys.path.insert(0, str(REPO / "external" / "clones" / "roma_v1"))
    pytest.importorskip("romatch", reason="romatch not installed")
    return pytest.importorskip("train_geowarp_v2", reason="trainer needs the patched RoMa clone")


def _ck(trainer, ema_decay: float):
    argv = ["--recipe", str(ROUND1), "--run-id", "t", "--seed", "0"]
    args = trainer.parse_args([*argv, "--override", f"ema_decay={ema_decay}"])
    m = TinyRoMa()
    groups = lib.partition_params(m.named_parameters())
    lrs = {"matcher": 1e-2, "refiners": 1e-2, "features": 1e-2}
    opt = lib.make_optimizer(groups, lrs, args.weight_decay)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[], gamma=0.2)
    ema = lib.ParamEMA(trainable(m), args.ema_decay) if args.ema_decay > 0 else None
    if ema is not None:
        train_steps(m, opt, ema, 3)
    env = {"local_corr": "native", "torch_flags": {}, "code_sha256": {}}
    return m, ema, trainer.checkpoint_dict(m, opt, sched, ema, 3, args, env, 0)


def test_checkpoint_model_is_the_ema_and_model_raw_the_trained_weights(trainer):
    m, ema, ck = _ck(trainer, 0.9)
    assert ck["model_kind"] == "ema" and ck["ema_decay"] == 0.9
    raw = lib.strip_excluded(m.state_dict())
    assert set(ck["model"]) == set(ck["model_raw"]) == set(raw)
    for k, v in raw.items():
        assert torch.equal(ck["model_raw"][k], v), k
        want = ema.shadow.get(k, v)
        assert torch.equal(ck["model"][k], want), k
    assert ck["ema"]["updates"] == 3 and ck["ema"]["decay"] == 0.9
    buf = io.BytesIO()
    torch.save(ck, buf)  # weights_only-loadable, as the probe loads it
    buf.seek(0)
    loaded = torch.load(buf, weights_only=True)
    fresh = TinyRoMa(seed=5)
    lib.load_v2_weights(fresh, loaded)
    for n, p in trainable(fresh):
        assert torch.equal(p, ema.shadow[n]), n


def test_ema_decay_zero_checkpoints_the_raw_weights(trainer):
    m, ema, ck = _ck(trainer, 0.0)
    assert ema is None
    assert ck["model_kind"] == "raw" and ck["ema_decay"] == 0.0
    assert "model_raw" not in ck and "ema" not in ck
    raw = lib.strip_excluded(m.state_dict())
    assert set(ck["model"]) == set(raw)
    assert all(torch.equal(ck["model"][k], v) for k, v in raw.items())


def test_slimming_drops_the_ema_state_and_keeps_both_weight_sets(trainer, tmp_path):
    _, _, ck = _ck(trainer, 0.9)
    p = tmp_path / "ckpt_step000003.pt"
    torch.save(ck, p)
    before = lib.state_dict_sha256(ck["model"])
    assert lib.slim_checkpoint(p)
    slim = torch.load(p, weights_only=True)
    assert not {"optimizer", "lr_scheduler", "ema"} & set(slim)
    assert "model_raw" in slim and lib.state_dict_sha256(slim["model"]) == before
