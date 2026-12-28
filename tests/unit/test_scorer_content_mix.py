"""Content-mix sources and their plan.

A tiny Multi-Illumination tree and a tiny HoliCity tree; no model, no GPU.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from gconbench.scorer.builder import build_example, get_source
from gconbench.scorer.builder.sources import content_mix as cm
from gconbench.scorer.plans import CONTENT_TRAIN_COUNTS, content_plan, train_plan

W, H = 60, 40


def _exclusions(tmp_path: Path) -> Path:
    p = tmp_path / "exclusions.json"
    p.write_text(json.dumps({}), encoding="utf-8")
    return p


def _jpg(path: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    # smooth colour fields: random noise would hide a chroma rotation behind jpeg loss
    yy, xx = np.mgrid[0:H, 0:W]
    arr = np.stack(
        [(xx * 4 + seed * 7) % 256, (yy * 6 + seed * 13) % 256, rng.integers(60, 200) + 0 * xx], -1
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path, quality=95)


def _multilum(root: Path) -> None:
    from gconbench.scorer.builder.sources import multilum as mm

    for k in range(mm.VAL_SCENES + 2):
        for i in range(3):
            _jpg(root / "multilum" / "train" / f"a_scene{k:02d}" / f"dir_{i}_mip2.jpg", 10 * k + i)


def test_chain_is_one_to_three_kinds_with_the_relight_first():
    seen = Counter()
    for seed in range(400):
        chain = cm.chain_of_seed(seed, can_relight=True)
        assert 1 <= len(chain) <= 3 and len(set(chain)) == len(chain)
        assert set(chain) <= set(cm.KINDS)
        if "relight" in chain:  # a source relights B itself, so nothing can come before it
            assert chain[0] == "relight"
        seen[chain] += 1
        assert cm.chain_of_seed(seed, can_relight=True) == chain
    assert {len(c) for c in seen} == {1, 2, 3}
    assert ("recolor",) in seen and ("retexture", "recolor") in seen
    # a source that cannot relight still gets the two other kinds
    assert all("relight" not in cm.chain_of_seed(s, can_relight=False) for s in range(50))


def test_content_source_keeps_scenes_items_and_geometry_of_the_wrapped_source(tmp_path):
    _multilum(tmp_path)
    excl = _exclusions(tmp_path)
    plain = get_source("multilum")(split="train", data_root=tmp_path, exclusions=excl)
    mix = get_source("multilum_content")(split="train", data_root=tmp_path, exclusions=excl)
    assert mix.dataset == "multilum" and mix.items() == plain.items()
    assert mix.removed == plain.removed
    item = "a_scene00/dir_0/dir_2"
    a, b = plain.load(item), mix.load(item)
    assert np.array_equal(a.image_a, b.image_a) and np.array_equal(a.image_b, b.image_b)
    # the content-only recipe: B under the chain of its seed, an all-zero target
    ex = build_example(mix, item, "relight", seed=5, exclusions=excl)
    assert ex.image_b.shape == (H, W, 3)
    assert not ex.target_ab.violated.any() and not ex.target_ba.violated.any()
    assert not np.array_equal(ex.image_b, a.image_b)
    again = build_example(mix, item, "relight", seed=5, exclusions=excl)
    assert np.array_equal(ex.image_b, again.image_b)
    assert ex.meta["relight_seed"] == again.meta["relight_seed"]


def test_every_chain_gives_another_image_than_the_plain_relight(tmp_path):
    _multilum(tmp_path)
    excl = _exclusions(tmp_path)
    plain = get_source("multilum")(split="train", data_root=tmp_path, exclusions=excl)
    mix = get_source("multilum_content")(split="train", data_root=tmp_path, exclusions=excl)
    item = "a_scene01/dir_0/dir_1"
    pb, mb = plain.load(item), mix.load(item)
    kinds = set()
    for seed in range(40):
        chain = cm.chain_of_seed(seed, can_relight=True)
        kinds.add(chain)
        img = mb.relit_image(seed)
        assert img.shape == pb.image_b.shape and img.dtype == np.uint8
        if chain == ("relight",):  # the wrapped source's own relight of the same draw
            continue
        assert not np.array_equal(img, pb.image_b), chain
    assert len(kinds) >= 6


def test_violation_recipes_start_from_the_changed_b(tmp_path):
    _multilum(tmp_path)
    excl = _exclusions(tmp_path)
    mix = get_source("multilum_content")(split="train", data_root=tmp_path, exclusions=excl)
    item = "a_scene00/dir_0/dir_1"
    ex = build_example(
        mix, item, "remove", seed=1, params={"area": 0.1, "relit": True}, exclusions=excl
    )
    assert ex.meta["relit"] is True
    assert ex.target_ab.violated.any() or ex.target_ba.violated.any()


def test_content_plan_forces_the_changed_b_and_shares_no_key_with_a_training_plan(tmp_path):
    _multilum(tmp_path)
    excl = _exclusions(tmp_path)
    mix = get_source("multilum_content")(split="train", data_root=tmp_path, exclusions=excl)
    counts = {"relight": 6, "remove": 4, "wp_shift": 3}
    plan = content_plan(mix, counts, seed=19)
    assert Counter(e["recipe"] for e in plan) == counts
    assert all(e["params"] == {} for e in plan if e["recipe"] == "relight")
    assert all(e["params"] == {"relit": True} for e in plan if e["recipe"] != "relight")
    # same draws as train_plan, only the parameters differ
    ref = train_plan(mix, counts, seed=19)
    assert [(e["item"], e["recipe"], e["seed"]) for e in plan] == [
        (e["item"], e["recipe"], e["seed"]) for e in ref
    ]
    assert {e["seed"] for e in plan}.isdisjoint(
        {e["seed"] for e in train_plan(mix, counts, seed=0)}
    )


def test_content_counts_hold_the_content_only_recipe_and_every_violation():
    from gconbench.scorer.plans import _REAL_VIOLATIONS, _REAL_WHOLE_PICTURE

    assert set(CONTENT_TRAIN_COUNTS) == {"relight", *_REAL_VIOLATIONS, *_REAL_WHOLE_PICTURE}
    assert "identity" not in CONTENT_TRAIN_COUNTS  # an unchanged B is in the shipped caches
    assert {"hypersim_content", "multilum_content", "holicity_content"} == set(cm.CONTENT_SOURCES)


def test_cache_cli_refuses_the_new_plans_with_the_old_seed_or_another_source():
    import sys

    import pytest

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import scorer_build_cache as cli

    def run(*args: str) -> None:
        cli.main(
            [*args, "--split", "train", "--out", "scorer/cache/never_written", "--device", "cpu"]
        )

    with pytest.raises(SystemExit, match="plan seed of its own"):
        run("--plan", "train_content", "--source", "multilum_content")
    with pytest.raises(SystemExit, match="plan seed of its own"):
        run("--plan", "train_relights", "--source", "multilum")
    with pytest.raises(SystemExit, match="train_content goes with"):
        run("--plan", "train_content", "--source", "multilum", "--seed", "19")
    with pytest.raises(SystemExit, match="train_content goes with"):
        run("--plan", "train", "--source", "hypersim_content")
    with pytest.raises(SystemExit, match="train_relights has counts"):
        run("--plan", "train_relights", "--source", "holicity", "--seed", "19")


def test_relight_counts_are_real_relights_only():
    from gconbench.scorer.plans import REAL_RELIGHT_COUNTS

    assert REAL_RELIGHT_COUNTS == {"multilum": {"identity": 8000}}


def test_weak_plan_reads_below_the_other_heldout_plans_on_their_frames(tmp_path):
    from gconbench.scorer.plans import (
        HELDOUT_MOVE_REFPX,
        HELDOUT_PEAKS,
        WEAK_AREAS,
        WEAK_REFPX,
        heldout_displacement_plan,
        heldout_weak_plan,
    )

    _multilum(tmp_path)
    src = get_source("multilum")(
        split="train", data_root=tmp_path, exclusions=_exclusions(tmp_path)
    )
    plan = heldout_weak_plan(src, frames_per_scene=1, seed=0)
    assert plan == heldout_weak_plan(src, frames_per_scene=1, seed=0)
    ref = heldout_displacement_plan(src, frames_per_scene=1, seed=0)
    twins = [e for e in plan if e["recipe"] in ("relight", "identity")]
    assert twins == [
        e for e in ref if e["recipe"] in ("relight", "identity")
    ]  # same frames, same twins
    frames = {e["item"] for e in plan}
    per = len(WEAK_AREAS) * len(WEAK_REFPX) * 2
    by = Counter(e["recipe"] for e in plan)
    assert by["stretch"] == by["bend"] == by["move"] == per * len(frames)
    assert {e["params"]["peak"] for e in plan if e["recipe"] == "stretch"} == set(WEAK_REFPX)
    assert {e["params"]["distance_refpx"] for e in plan if e["recipe"] == "move"} == set(WEAK_REFPX)
    assert max(WEAK_REFPX) < min(HELDOUT_PEAKS) and min(WEAK_REFPX) < min(HELDOUT_MOVE_REFPX)
    for e in plan:  # a relit violation shares its frame's twin lighting
        if e["recipe"] not in ("relight", "identity"):
            twin = next(t for t in twins if t["item"] == e["item"] and t["recipe"] == "relight")
            assert e["params"]["relight_seed"] == twin["params"]["relight_seed"]
    ex = build_example(
        src,
        plan[2]["item"],
        plan[2]["recipe"],
        0,
        plan[2]["params"],
        exclusions=_exclusions(tmp_path),
    )
    assert ex.target_ab.violated.any() or ex.target_ba.violated.any()
