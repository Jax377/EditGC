"""EMA of the head's weights in the trainer.

Off by default, so every existing training command trains the same weights. On, head.pt holds the
moving average and head_raw.pt the last weights, and the raw trajectory is the one EMA off trains.
CPU, 64 x 64 synthetic maps, a few dozen steps.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gconbench.scorer.cache import write_entry
from gconbench.scorer.head import HeadConfig, load_head
from gconbench.scorer.homography import FIT_VERSION
from gconbench.scorer.train import TrainConfig, ema_decay_at, ema_update, train

G = 64


def _pair(rng: np.random.Generator, violated: bool):
    disp = rng.normal(0, 0.0008, size=(G, G, 2)).astype(np.float32)
    cert = rng.uniform(0.85, 1.0, size=(G, G)).astype(np.float32)
    tgt = np.zeros((G, G), np.uint8)
    if violated:
        sl = (slice(10, 26), slice(20, 34))
        cert[sl] = rng.uniform(0.0, 0.2, size=(16, 14))
        disp[sl] = rng.normal(0, 0.2, size=(16, 14, 2))
        tgt[sl] = 1
    return {"disp_ab": disp, "cert_ab": cert, "disp_ba": -disp, "cert_ba": cert.copy()}, tgt


@pytest.fixture
def cache(tmp_path):
    rng = np.random.default_rng(0)
    c = tmp_path / "cache"
    for i in range(16):
        maps, tgt = _pair(rng, i % 2 == 0)
        recipe = "add_rect" if i % 2 == 0 else "relight"
        meta = {
            "key": f"k{i}",
            "recipe": recipe,
            "matcher": "romav1_raw",
            "fit_version": FIT_VERSION,
        }
        write_entry(c, f"{recipe}-{i:04d}", maps, tgt, tgt.copy(), meta)
    return c


def _cfg(cache, out, ema: float = 0.0) -> TrainConfig:
    return TrainConfig(
        cache=str(cache),
        out=str(out),
        steps=30,
        batch=4,
        lr=2e-3,
        warmup=5,
        seed=0,
        workers=0,
        device="cpu",
        log_every=5,
        val_cache=str(cache),
        val_every=10,
        val_max=8,
        ema=ema,
        head=HeadConfig(widths=(8, 16, 16, 24, 32), arm="AB", kind="unet_plain"),
    )


def _state(path):
    return torch.load(path, weights_only=True)["state_dict"]


def test_ema_decay_warms_up_and_caps():
    assert ema_decay_at(0, 0.999) == pytest.approx(0.1)
    assert ema_decay_at(10, 0.999) == pytest.approx(11 / 20)
    assert ema_decay_at(100_000, 0.999) == 0.999


def test_ema_update_is_the_moving_average():
    m = torch.nn.Linear(2, 1)
    with torch.no_grad():
        m.weight.fill_(1.0)
        m.bias.fill_(0.0)
    avg = {k: torch.zeros_like(v) for k, v in m.state_dict().items()}
    ema_update(avg, m, 0.75)
    assert torch.allclose(avg["weight"], torch.full((1, 2), 0.25))
    ema_update(avg, m, 0.75)
    assert torch.allclose(avg["weight"], torch.full((1, 2), 0.25 * 0.75 + 0.25))
    assert torch.equal(avg["bias"], torch.zeros(1))


def test_off_by_default_writes_one_head(cache, tmp_path):
    assert TrainConfig(cache="x", out="y").ema == 0.0
    out = tmp_path / "off"
    train(_cfg(cache, out))
    assert (out / "head.pt").is_file() and not (out / "head_raw.pt").exists()
    assert "weights" not in load_head(out / "head.pt").meta


def test_on_keeps_the_raw_trajectory_and_saves_the_average(cache, tmp_path):
    off, on = tmp_path / "off", tmp_path / "on"
    train(_cfg(cache, off))
    train(_cfg(cache, on, ema=0.9))
    raw, plain, avg = _state(on / "head_raw.pt"), _state(off / "head.pt"), _state(on / "head.pt")
    assert raw.keys() == plain.keys() == avg.keys()
    assert all(torch.equal(raw[k], plain[k]) for k in raw)  # EMA does not perturb training
    assert any(not torch.equal(avg[k], raw[k]) for k in raw if raw[k].is_floating_point())
    ck = load_head(on / "head.pt")  # the average loads through the unchanged loader
    assert ck.meta["weights"] == "ema" and ck.meta["ema"] == 0.9
    assert load_head(on / "head_raw.pt").meta["weights"] == "raw"
    rows = (on / "val_log.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0] == "step,val_loss,val_loss_ema" and len(rows) == 4
