"""Trainer smoke test (spec: Trainer and ablation runner: smoke test only).

Loss falls on a tiny fixture cache, and a saved head loads back and scores
identically. CPU, 64 x 64 synthetic maps, a few dozen steps.
"""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest
import torch

from gconbench.scorer.cache import read_entry, read_index, write_entry
from gconbench.scorer.head import (
    HeadConfig,
    ScorerHead,
    load_head,
    probabilities,
    save_head,
    score_maps,
)
from gconbench.scorer.homography import FIT_VERSION
from gconbench.scorer.train import TrainConfig, masked_bce, train

G = 64


def _fixture_pair(rng: np.random.Generator, violated: bool):
    """Maps whose violated cells look like pasted content: low certainty, random flow."""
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
    else:  # content-only: scattered certainty dips that are not violations
        dips = rng.random((G, G)) < 0.05
        cert[dips] = rng.uniform(0.3, 0.6, size=int(dips.sum()))
    tgt[0, :3] = 255  # a few no-loss cells
    maps = {"disp_ab": disp, "cert_ab": cert, "disp_ba": -disp, "cert_ba": cert.copy()}
    return maps, tgt


@pytest.fixture
def tiny_cache(tmp_path):
    rng = np.random.default_rng(0)
    cache = tmp_path / "cache"
    for i in range(24):
        violated = i % 2 == 0
        maps, tgt = _fixture_pair(rng, violated)
        recipe = "add_rect" if violated else "relight"
        write_entry(
            cache,
            f"{recipe}-{i:04d}",
            maps,
            tgt,
            tgt.copy(),
            {"key": f"k{i}", "recipe": recipe, "matcher": "romav1_raw", "fit_version": FIT_VERSION},
        )
    return cache


def test_cache_round_trip(tiny_cache):
    idx = read_index(tiny_cache)
    assert len(idx) == 24 and {r["recipe"] for r in idx} == {"add_rect", "relight"}
    e = read_entry(tiny_cache, idx[0]["stem"])
    assert e["disp_ab"].dtype == np.float32 and e["target_ab"].dtype == np.uint8
    assert e["disp_ab"].shape == (G, G, 2) and e["target_ba"].shape == (G, G)


def test_masked_bce_ignores_no_loss_cells():
    logits = torch.zeros(1, 2, 2)
    tgt = torch.tensor([[[1, 0], [255, 255]]], dtype=torch.uint8)
    assert float(masked_bce(logits, tgt)) == pytest.approx(math.log(2.0))
    logits[0, 1] = 50.0  # wildly wrong, but on no-loss cells
    assert float(masked_bce(logits, tgt)) == pytest.approx(math.log(2.0))


def test_loss_falls_and_saved_head_scores_identically(tiny_cache, tmp_path):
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
        head=HeadConfig(widths=(8, 16, 16, 24, 32), attn_layers=1, attn_heads=2),
    )
    ckpt = train(cfg)
    with (out / "train_log.csv").open(newline="", encoding="utf-8") as fh:
        losses = [float(r["loss"]) for r in csv.DictReader(fh)]
    assert len(losses) == 60
    assert np.mean(losses[-10:]) < 0.5 * np.mean(losses[:10])

    loaded = load_head(ckpt)
    assert loaded.matcher == "romav1_raw"
    assert loaded.meta["fit_version"] == FIT_VERSION  # the fit the targets rest on
    maps = read_entry(tiny_cache, read_index(tiny_cache)[0]["stem"])
    trained = torch.load(out / "head.pt", weights_only=True)
    fresh = ScorerHead(loaded.head.cfg)
    fresh.load_state_dict(trained["state_dict"])
    fresh.eval()
    pa1, pb1 = probabilities(loaded.head, maps)
    pa2, pb2 = probabilities(fresh, maps)
    assert np.array_equal(pa1, pa2) and np.array_equal(pb1, pb2)
    assert score_maps(loaded.head, maps) == score_maps(fresh, maps)

    again = tmp_path / "again.pt"
    save_head(again, loaded.head, matcher=loaded.matcher, meta=loaded.meta)
    assert score_maps(load_head(again).head, maps) == score_maps(loaded.head, maps)


def test_training_is_deterministic(tiny_cache, tmp_path):
    def run(name):
        cfg = TrainConfig(
            cache=str(tiny_cache),
            out=str(tmp_path / name),
            steps=6,
            batch=4,
            seed=3,
            workers=0,
            device="cpu",
            head=HeadConfig(widths=(8, 16, 16, 24, 32), attn_layers=1, attn_heads=2),
        )
        return torch.load(train(cfg), weights_only=True)["state_dict"]

    a, b = run("a"), run("b")
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_mixed_matcher_cache_is_refused(tmp_path):
    rng = np.random.default_rng(1)
    cache = tmp_path / "mixed"
    for i, m in enumerate(("romav1_raw", "romav2_raw")):
        maps, tgt = _fixture_pair(rng, True)
        rec = {"recipe": "add_rect", "matcher": m, "fit_version": FIT_VERSION}
        write_entry(cache, f"add_rect-{i}", maps, tgt, tgt, rec)
    cfg = TrainConfig(
        cache=str(cache), out=str(tmp_path / "r"), steps=1, batch=1, workers=0, device="cpu"
    )
    with pytest.raises(ValueError, match="matcher"):
        train(cfg)


def test_cache_of_another_fit_version_is_refused(tiny_cache, tmp_path):
    """The targets rest on the homography fit: a cache built
    under another fit version is never trained on or validated on. A record without
    the field is version 1."""
    rng = np.random.default_rng(3)
    for name, versions in (("old", (None, None)), ("mixed", (FIT_VERSION, None))):
        cache = tmp_path / name
        for i, v in enumerate(versions):
            maps, tgt = _fixture_pair(rng, True)
            rec = {"recipe": "add_rect", "matcher": "romav1_raw"}
            if v is not None:
                rec["fit_version"] = v
            write_entry(cache, f"add_rect-{i}", maps, tgt, tgt, rec)
        cfg = TrainConfig(
            cache=str(cache),
            out=str(tmp_path / f"r_{name}"),
            steps=1,
            batch=1,
            workers=0,
            device="cpu",
        )
        with pytest.raises(ValueError, match="fit version"):
            train(cfg)
    cfg = TrainConfig(
        cache=str(tiny_cache),
        val_cache=str(tmp_path / "old"),
        out=str(tmp_path / "r_val"),
        steps=1,
        batch=1,
        workers=0,
        device="cpu",
    )
    with pytest.raises(ValueError, match="fit version"):
        train(cfg)


def test_recipe_plan_is_homogeneous_and_follows_cache_shares():
    from gconbench.scorer.train import recipe_plan

    recipes = ["a"] * 30 + ["b"] * 10
    plan = recipe_plan(recipes, batch=4, steps=4000, weights=None, seed=0)
    for r, idx in plan:
        assert {recipes[i] for i in idx} == {r}
    share_a = sum(r == "a" for r, _ in plan) / len(plan)
    assert share_a == pytest.approx(0.75, abs=0.03)
    only_b = recipe_plan(recipes, batch=4, steps=50, weights={"b": 1.0}, seed=0)
    assert {r for r, _ in only_b} == {"b"}


def test_two_caches_train_like_one_cache_holding_both(tiny_cache, tmp_path):
    """Train on the tracer cache and the displacement cache together: the
    pooled pairs give the same weights as one cache that holds all of them."""
    idx = read_index(tiny_cache)
    first, second, both = tmp_path / "c1", tmp_path / "c2", tmp_path / "both"
    for k, r in enumerate(idx):
        e = read_entry(tiny_cache, r["stem"])
        maps = {m: e[m] for m in ("disp_ab", "cert_ab", "disp_ba", "cert_ba")}
        rec = {kk: v for kk, v in r.items() if kk != "stem"}
        for c in (first if k < 10 else second, both):
            write_entry(c, r["stem"], maps, e["target_ab"], e["target_ba"], rec)

    def run(caches, name):
        cfg = TrainConfig(
            cache=caches,
            out=str(tmp_path / name),
            steps=6,
            batch=4,
            seed=3,
            workers=0,
            device="cpu",
            val_cache=caches,
            val_every=3,
            head=HeadConfig(widths=(8, 16, 16, 24, 32), attn_layers=1, attn_heads=2),
        )
        return torch.load(train(cfg), weights_only=True)

    a = run([str(first), str(second)], "two")
    b = run(str(both), "one")
    assert all(torch.equal(a["state_dict"][k], b["state_dict"][k]) for k in a["state_dict"])
    assert a["meta"]["n_pairs"] == 24
    assert a["meta"]["final_val_loss"] == b["meta"]["final_val_loss"]


def test_training_reads_several_caches_as_one(tiny_cache, tmp_path):
    """Recipes added in later tickets are cached separately and trained on together
    with the earlier caches; a stem present in two caches is read once."""
    rng = np.random.default_rng(2)
    second = tmp_path / "second"
    for i in range(6):
        maps, tgt = _fixture_pair(rng, True)
        rec = {"recipe": "remove", "matcher": "romav1_raw", "fit_version": FIT_VERSION}
        write_entry(second, f"remove-{i:04d}", maps, tgt, tgt, rec)
    dup = read_index(tiny_cache)[0]
    write_entry(
        second,
        dup["stem"],
        read_entry(tiny_cache, dup["stem"]),
        np.zeros((G, G), np.uint8),
        np.zeros((G, G), np.uint8),
        {"recipe": dup["recipe"], "matcher": "romav1_raw", "fit_version": FIT_VERSION},
    )
    cfg = TrainConfig(
        cache=[str(tiny_cache), str(second)],
        out=str(tmp_path / "multi"),
        steps=4,
        batch=2,
        workers=0,
        device="cpu",
        val_cache=[str(tiny_cache), str(second)],
        val_every=2,
        head=HeadConfig(widths=(8, 16, 16, 24, 32), attn_layers=1, attn_heads=2),
    )
    meta = load_head(train(cfg)).meta
    assert meta["n_pairs"] == 24 + 6
    assert meta["recipes"] == {"add_rect": 12, "relight": 12, "remove": 6}
