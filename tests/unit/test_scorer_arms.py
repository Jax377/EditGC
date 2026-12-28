"""Check the scorer head variants on synthetic maps.

Verify which inputs each variant uses, whether its streams interact and
whether earlier checkpoints can still be loaded.
"""

from __future__ import annotations

import csv
import hashlib

import numpy as np
import pytest
import torch

from gconbench.scorer.cache import read_entry, read_index, write_entry
from gconbench.scorer.head import (
    FORMAT,
    KINDS,
    HeadConfig,
    ScorerHead,
    load_head,
    n_parameters,
    probabilities,
    save_head,
    score_maps,
)
from gconbench.scorer.homography import FIT_VERSION
from gconbench.scorer.paths import runs_path
from gconbench.scorer.train import TrainConfig, _loss, train

G = 64
SMALL = {"widths": (8, 16, 16, 24, 32), "attn_layers": 1, "attn_heads": 2}


def _maps(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "disp_ab": rng.normal(0, 0.01, size=(G, G, 2)).astype(np.float32),
        "cert_ab": rng.uniform(0.0, 1.0, size=(G, G)).astype(np.float32),
        "disp_ba": rng.normal(0, 0.01, size=(G, G, 2)).astype(np.float32),
        "cert_ba": rng.uniform(0.0, 1.0, size=(G, G)).astype(np.float32),
    }


def _head(arm: str, kind: str = "unet_attn", seed: int = 0) -> ScorerHead:
    torch.manual_seed(seed)
    return ScorerHead(HeadConfig(arm=arm, kind=kind, **SMALL)).eval()


# single directions


@pytest.mark.parametrize(("arm", "used", "other"), [("AB", "ab", "ba"), ("BA", "ba", "ab")])
def test_a_single_direction_head_never_reads_the_other_map(arm, used, other):
    """An AB head with the B->A maps replaced by NaN gives the same A->B logits, the same
    loss and the same gradients: nothing of the other direction enters the network."""
    head = _head(arm)
    maps = _maps(1)
    poisoned = dict(maps)
    poisoned[f"disp_{other}"] = np.full((G, G, 2), np.nan, np.float32)
    poisoned[f"cert_{other}"] = np.full((G, G), np.nan, np.float32)

    p, q = probabilities(head, maps), probabilities(head, poisoned)
    i = ("ab", "ba").index(used)
    assert p[1 - i] is None and q[1 - i] is None
    assert np.isfinite(q[i]).all() and np.array_equal(p[i], q[i])

    def batch(m):
        b = {k: torch.from_numpy(v)[None] for k, v in m.items()}
        tgt = torch.zeros(1, G, G, dtype=torch.uint8)
        tgt[0, 10:20, 10:20] = 1
        # the unused direction's target is poisoned too: the loss must not read it
        b[f"target_{used}"] = tgt
        b[f"target_{other}"] = torch.full((1, G, G), 1, dtype=torch.uint8)
        return b

    head.train()
    grads = []
    for m in (maps, poisoned):
        head.zero_grad()
        loss = _loss(head, batch(m), "cpu")
        loss.backward()
        assert torch.isfinite(loss)
        grads.append([p.grad.clone() for p in head.parameters()])
    assert all(torch.equal(a, b) for a, b in zip(*grads, strict=True))


@pytest.mark.parametrize(("arm", "other"), [("AB", "ba"), ("BA", "ab")])
def test_a_single_direction_readout_takes_its_area_from_its_own_map(arm, other):
    head = _head(arm)
    maps, alt = _maps(1), _maps(2)
    swapped = dict(maps)
    swapped[f"disp_{other}"], swapped[f"cert_{other}"] = alt[f"disp_{other}"], alt[f"cert_{other}"]
    r, s = score_maps(head, maps), score_maps(head, swapped)
    assert r.local_area_pct == s.local_area_pct
    own = r.local_area_ab_pct if arm == "AB" else r.local_area_ba_pct
    unused = r.local_area_ba_pct if arm == "AB" else r.local_area_ab_pct
    assert own == r.local_area_pct and unused is None


# FUSE


def test_fuse_streams_exchange_information_and_sym_streams_do_not():
    maps, alt = _maps(1), _maps(2)
    changed = dict(maps, disp_ba=alt["disp_ba"], cert_ba=alt["cert_ba"])
    sym, fuse = _head("SYM"), _head("FUSE")
    assert np.array_equal(probabilities(sym, maps)[0], probabilities(sym, changed)[0])
    pa, pb = probabilities(fuse, maps)
    qa, qb = probabilities(fuse, changed)
    assert pa.shape == pb.shape == (G, G)
    assert not np.array_equal(pa, qa)  # the A->B output now depends on the B->A map
    assert not np.array_equal(pb, qb)


@pytest.mark.parametrize("kind", ["unet_attn", "hier_tf"])
def test_fuse_is_the_symmetric_head_plus_one_stream_embedding(kind):
    sym, fuse = _head("SYM", kind), _head("FUSE", kind)
    c = SMALL["widths"][-1]
    assert n_parameters(fuse) == n_parameters(sym) + 2 * c
    s, f = sym.state_dict(), fuse.state_dict()
    assert set(f) == set(s) | {"role"} and f["role"].shape == (2, c)
    # the shared stream starts from the same weights in every arm at a given seed
    assert all(torch.equal(s[k], f[k]) for k in s)
    assert all(torch.equal(s[k], v) for k, v in _head("AB", kind).state_dict().items())


def test_fuse_without_the_other_stream_cannot_be_asked_of_a_plain_unet():
    with pytest.raises(ValueError, match="FUSE"):
        HeadConfig(arm="FUSE", kind="unet_plain")
    with pytest.raises(ValueError, match="kind"):
        HeadConfig(kind="resnet")


def test_fuse_readout_is_the_max_of_the_two_areas_like_sym():
    r = score_maps(_head("FUSE"), _maps(3))
    assert r.local_area_pct == max(r.local_area_ab_pct, r.local_area_ba_pct)


# kinds


def test_the_variants_have_the_size_of_the_default_head():
    """Matched size: every kind within 5 % of the default's parameters, and
    the default itself unchanged."""
    base = n_parameters(ScorerHead(HeadConfig()))
    assert base == 1_098_289
    for kind in KINDS:
        n = n_parameters(ScorerHead(HeadConfig(kind=kind)))
        assert abs(n - base) / base < 0.05, (kind, n)
    assert n_parameters(ScorerHead(HeadConfig(arm="FUSE"))) == base + 2 * 128


def test_the_plain_unet_has_no_attention_and_the_default_has():
    def has_attention(head):
        return any(isinstance(m, torch.nn.MultiheadAttention) for m in head.modules())

    assert has_attention(_head("SYM", "unet_attn")) and has_attention(_head("SYM", "hier_tf"))
    assert not has_attention(_head("SYM", "unet_plain"))


@pytest.mark.parametrize(
    ("arm", "kind"), [*(("SYM", k) for k in KINDS), ("FUSE", "unet_attn"), ("FUSE", "hier_tf")]
)
def test_every_kind_writes_one_logit_per_cell_whatever_the_batch(arm, kind):
    """No batch statistics, and FUSE joins the tokens of one pair only: a pair scores the
    same alone and beside another pair."""
    head = _head(arm, kind)
    a, b = _maps(1), _maps(2)
    t = {k: torch.from_numpy(np.stack([a[k], b[k]])) for k in a}
    with torch.no_grad():
        la, lb = head(t["disp_ab"], t["cert_ab"], t["disp_ba"], t["cert_ba"])
        sa, sb = head(
            *(torch.from_numpy(a[k])[None] for k in ("disp_ab", "cert_ab", "disp_ba", "cert_ba"))
        )
    assert la.shape == lb.shape == (2, G, G)
    assert torch.allclose(la[0], sa[0], atol=1e-5) and torch.allclose(lb[0], sb[0], atol=1e-5)


# checkpoints


def test_head_without_kind_loads_and_scores(tmp_path):
    """The checkpoint format is unchanged: a file whose config has no ``kind`` is the default kind, loaded strictly."""
    head = _head("SYM")
    old_config = {
        "widths": [8, 16, 16, 24, 32],
        "attn_layers": 1,
        "attn_heads": 2,
        "mlp_ratio": 2,
        "arm": "SYM",
        "cut": 0.5,
    }
    path = tmp_path / "old_head.pt"
    torch.save(
        {
            "format": FORMAT,
            "config": old_config,
            "matcher": "romav2_201_raw640",
            "state_dict": head.state_dict(),
            "meta": {"fit_version": 2},
        },
        path,
    )
    ck = load_head(path)
    assert ck.head.cfg.kind == "unet_attn" and ck.matcher == "romav2_201_raw640"
    assert not any(k.startswith("role") for k in ck.head.state_dict())
    maps = _maps(4)
    assert score_maps(ck.head, maps) == score_maps(head, maps)


# The state dict keys, shapes and seeded values must match the original SYM head.
# A round trip alone would miss changes to parameter ordering or initialization.
DEFAULT_KEYS_SHA = "0d05f021f1bd40ce1413192ce33c78a5d07e6617ec7a5479f6a578255cb6b5a7"
DEFAULT_INIT_SHA = "faddf909700b27e870cf0a56a8a759dacf2a92ac57f280b986ae5a33c3e3ab2a"


def test_the_default_head_is_still_the_model_of_the_existing_heads():
    torch.manual_seed(0)
    sd = ScorerHead(HeadConfig()).state_dict()
    assert len(sd) == 116
    names = "\n".join(f"{k} {tuple(v.shape)}" for k, v in sd.items())
    assert hashlib.sha256(names.encode()).hexdigest() == DEFAULT_KEYS_SHA
    m = hashlib.sha256()
    for k, v in sd.items():
        m.update(k.encode())
        m.update(v.numpy().tobytes())
    # The reference values depend on the CPU initialisers in the locked torch build.
    assert m.hexdigest() == DEFAULT_INIT_SHA


@pytest.mark.integration
def test_real_legacy_head_loads_strictly_when_present():
    path = runs_path("scorer/real_v2raw640_f2/head.pt")
    if not path.is_file():
        pytest.skip("no trained head on this machine")
    ck = load_head(path)
    assert (ck.head.cfg.arm, ck.head.cfg.kind) == ("SYM", "unet_attn")
    assert len(ck.head.state_dict()) == 116 and ck.matcher == "romav2_201_raw640"


@pytest.mark.parametrize(
    ("arm", "kind"), [("FUSE", "unet_attn"), ("SYM", "unet_plain"), ("SYM", "hier_tf")]
)
def test_new_arms_and_kinds_round_trip_through_a_checkpoint(arm, kind, tmp_path):
    head = _head(arm, kind)
    save_head(tmp_path / "h.pt", head, matcher="romav2_201_raw640")
    ck = load_head(tmp_path / "h.pt")
    assert (ck.head.cfg.arm, ck.head.cfg.kind) == (arm, kind)
    maps = _maps(5)
    assert score_maps(ck.head, maps) == score_maps(head, maps)


# trainer


def _fixture_pair(rng: np.random.Generator, violated: bool):
    disp = rng.normal(0, 0.0008, size=(G, G, 2)).astype(np.float32)
    cert = rng.uniform(0.85, 1.0, size=(G, G)).astype(np.float32)
    tgt = np.zeros((G, G), np.uint8)
    if violated:
        y0, x0 = rng.integers(4, G - 24, size=2)
        hh, ww = rng.integers(8, 20, size=2)
        sl = (slice(y0, y0 + hh), slice(x0, x0 + ww))
        cert[sl] = rng.uniform(0.0, 0.2, size=(hh, ww))
        disp[sl] = rng.normal(0, 0.2, size=(hh, ww, 2))
        tgt[sl] = 1
    maps = {"disp_ab": disp, "cert_ab": cert, "disp_ba": -disp, "cert_ba": cert.copy()}
    return maps, tgt


@pytest.fixture
def tiny_cache(tmp_path):
    """24 pairs: 8 add_rect and 4 move (violated), 12 relight (preserved)."""
    rng = np.random.default_rng(0)
    cache = tmp_path / "cache"
    for i in range(24):
        violated = i % 2 == 0
        maps, tgt = _fixture_pair(rng, violated)
        recipe = ("move" if i % 6 == 0 else "add_rect") if violated else "relight"
        rec = {
            "recipe": recipe,
            "violation": {"add_rect": "add", "move": "move"}.get(recipe),
            "matcher": "romav2_201_raw640",
            "fit_version": FIT_VERSION,
        }
        write_entry(cache, f"{recipe}-{i:04d}", maps, tgt, tgt.copy(), rec)
    return cache


@pytest.mark.parametrize(
    ("arm", "kind"),
    [
        ("AB", "unet_attn"),
        ("BA", "unet_attn"),
        ("FUSE", "unet_attn"),
        ("SYM", "unet_plain"),
        ("SYM", "hier_tf"),
    ],
)
def test_every_arm_and_kind_trains_and_loads_back(arm, kind, tiny_cache, tmp_path):
    out = tmp_path / "run"
    cfg = TrainConfig(
        cache=str(tiny_cache),
        out=str(out),
        steps=60,
        batch=4,
        lr=2e-3,
        warmup=5,
        seed=0,
        workers=0,
        device="cpu",
        log_every=1,
        head=HeadConfig(arm=arm, kind=kind, **SMALL),
    )
    ckpt = train(cfg)
    with (out / "train_log.csv").open(newline="", encoding="utf-8") as fh:
        losses = [float(r["loss"]) for r in csv.DictReader(fh)]
    assert np.mean(losses[-10:]) < 0.6 * np.mean(losses[:10])
    loaded = load_head(ckpt)
    assert (loaded.head.cfg.arm, loaded.head.cfg.kind) == (arm, kind)
    maps = read_entry(tiny_cache, read_index(tiny_cache)[0]["stem"])
    fresh = ScorerHead(loaded.head.cfg)
    fresh.load_state_dict(torch.load(ckpt, weights_only=True)["state_dict"])
    assert score_maps(loaded.head, maps) == score_maps(fresh.eval(), maps)


def test_a_head_trained_without_a_type_never_sees_its_pairs(tiny_cache, tmp_path):
    """Leave-one-type-out: ``without`` drops every pair of the named
    violation types before the batches are planned; an unknown type is an error."""

    def cfg(without, name):
        return TrainConfig(
            cache=str(tiny_cache),
            out=str(tmp_path / name),
            steps=4,
            batch=2,
            workers=0,
            device="cpu",
            without=without,
            head=HeadConfig(**SMALL),
        )

    meta = load_head(train(cfg(["move"], "no_move"))).meta
    assert meta["recipes"] == {"add_rect": 8, "relight": 12} and meta["n_pairs"] == 20
    assert meta["without"] == ["move"]
    with (tmp_path / "no_move" / "train_log.csv").open(newline="", encoding="utf-8") as fh:
        assert "move" not in {r["recipe"] for r in csv.DictReader(fh)}
    assert load_head(train(cfg(None, "all"))).meta["n_pairs"] == 24
    with pytest.raises(ValueError, match="bend"):
        train(cfg(["bend"], "typo"))
