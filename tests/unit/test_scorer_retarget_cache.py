"""scripts/scorer_retarget_cache.py: a cache built under fit version 1 gets the targets of
the current fit in a new directory.

A tiny synthetic cache (64 x 64 grid, no matcher, zero maps): an identity pair, a small
moved object and a moved object of 25 % of the frame whose version-1 target is pulled.
"""

from __future__ import annotations

import functools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

from gconbench.scorer import homography
from gconbench.scorer.builder import Base, Truth, build_example, file_stem
from gconbench.scorer.cache import INDEX, read_entry, read_index, write_entry
from gconbench.scorer.maps import MAP_KEYS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import scorer_retarget_cache as cli

N = 64  # native size = grid size
MOVE = {"distance_refpx": 8.0, "relit": False, "region": "object"}


class _Source:
    """Two textured single frames with one square object each: ``big`` 32 x 32 (25 %
    of the frame, centred), ``small`` 12 x 12."""

    dataset = "hypersim"

    def items(self) -> list[str]:
        return ["s1/big", "s1/small"]

    def scene_of(self, item: str) -> str:
        return item.split("/")[0]

    def load(self, item: str) -> Base:
        side = 32 if item.endswith("big") else 12
        lo = (N - side) // 2
        inst = np.zeros((N, N), dtype=np.int64)
        inst[lo : lo + side, lo : lo + side] = 1
        img = np.random.default_rng(side).integers(0, 256, size=(N, N, 3), dtype=np.uint8)
        return Base(
            "hypersim", "s1", item, img, img.copy(), Truth.identity(N), objects=lambda: inst
        )


def _exclusions(tmp_path: Path) -> Path:
    p = tmp_path / "exclusions.json"
    p.write_text(json.dumps({"hypersim": []}), encoding="utf-8")
    return p


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A version-1 cache of three pairs, and the script wired to the synthetic source."""
    build = functools.partial(build_example, exclusions=_exclusions(tmp_path))
    monkeypatch.setattr(cli, "build_example", build)
    monkeypatch.setattr(cli, "_source", lambda dataset, split: _Source())
    src = tmp_path / "cache_v1"
    maps = {
        k: np.zeros((N, N, 2) if k.startswith("disp") else (N, N), np.float32) for k in MAP_KEYS
    }
    for item, recipe, params in (
        ("s1/small", "identity", {}),
        ("s1/small", "move", MOVE),
        ("s1/big", "move", MOVE),
    ):
        ex = build(_Source(), item, recipe, 0, params)
        t_ab, t_ba = cli.targets_v1(ex.truth)
        rec = {
            "key": ex.key,
            "dataset": ex.dataset,
            "scene": ex.scene,
            "item": item,
            "recipe": recipe,
            "seed": 0,
            "params": params,
            "split": "train",
            "measured_band": "no_loss",
            "violated_ab": float((t_ab == 1).mean()),
            "violated_ba": float((t_ba == 1).mean()),
            "ignore_ab": float((t_ab == 255).mean()),
            "ignore_ba": float((t_ba == 255).mean()),
        }
        write_entry(src, file_stem(ex.key, recipe), maps, t_ab, t_ba, rec)
    return src


def _by_item(index: list[dict]) -> dict:
    return {(r["item"], r["recipe"]): r for r in index}


def test_retarget_links_the_unchanged_pairs_and_rebuilds_the_pulled_one(cache, tmp_path):
    old = _by_item(read_index(cache))
    big = old[("s1/big", "move")]
    # the fixture really is the defect: version 1 marks most of the frame of the big move
    assert big["violated_ab"] + big["ignore_ab"] > 0.9
    assert old[("s1/small", "move")]["violated_ab"] < 0.2
    before = {p.name: p.read_bytes() for p in cache.iterdir()}

    out = tmp_path / "cache_v2"
    counts = cli.retarget(cache, out, workers=1)
    assert counts["pairs"] == 3 and counts["linked"] == 2 and counts["rebuilt"] == 1
    assert counts["pairs_changed"] == 1 and counts["cells_changed"] > N * N

    assert {p.name: p.read_bytes() for p in cache.iterdir()} == before  # source untouched
    new = _by_item(read_index(out))
    assert all(r["fit_version"] == homography.FIT_VERSION for r in new.values())
    assert all(r["retargeted_from"] == "cache_v1" for r in new.values())
    for key in (("s1/small", "identity"), ("s1/small", "move")):
        stem = new[key]["stem"]
        assert os.path.samefile(cache / f"{stem}.npz", out / f"{stem}.npz")
        assert new[key]["violated_ab"] == old[key]["violated_ab"]

    stem = big["stem"]
    assert not os.path.samefile(cache / f"{stem}.npz", out / f"{stem}.npz")
    got, was = read_entry(out, stem), read_entry(cache, stem)
    for k in MAP_KEYS:
        assert np.array_equal(got[k], was[k])
    # the object and its new place: at most 2 x 25 % plus the erased ring, in both directions
    for d in ("ab", "ba"):
        t = got[f"target_{d}"]
        assert 0.2 < (t == 1).mean() < 0.5
        assert (t == 0).mean() > 0.45
        assert new[("s1/big", "move")][f"violated_{d}"] == pytest.approx(float((t == 1).mean()))


def test_retarget_refuses_a_second_run_measured_truth_and_a_foreign_truth(cache, tmp_path):
    out = tmp_path / "cache_v2"
    cli.retarget(cache, out, workers=1)
    with pytest.raises(SystemExit, match="already has an index"):
        cli.retarget(cache, out, workers=1)
    with pytest.raises(SystemExit, match="already holds targets"):
        cli.retarget(out, tmp_path / "cache_v3", workers=1)

    # a stored target that the rebuilt truth does not reproduce under version 1
    index = read_index(cache)
    stem = _by_item(index)[("s1/big", "move")]["stem"]
    with np.load(cache / f"{stem}.npz") as z:
        arrays = {k: np.asarray(z[k]) for k in z.files}
    arrays["target_ab"] = np.ones_like(arrays["target_ab"])
    np.savez_compressed(cache / f"{stem}.npz", **arrays)
    with pytest.raises(SystemExit, match="could not be retargeted"):
        cli.retarget(cache, tmp_path / "cache_v4", workers=1)
    assert not (tmp_path / "cache_v4" / INDEX).is_file()

    camera = [dict(index[0], recipe="camera")]
    (cache / INDEX).write_text("\n".join(json.dumps(r) for r in camera) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="measured truth"):
        cli.retarget(cache, tmp_path / "cache_v5", workers=1)


def test_cache_cli_never_resumes_under_another_fit_version(tmp_path):
    """Targets are frozen into a cache when it is built: a cache built under another
    fit version (a cache without a version counts as version 1) is never resumed."""
    import scorer_build_cache as build_cli

    plan = [{"item": "s1/big", "recipe": "move", "seed": 0, "params": {}}]
    p = tmp_path / "plan.json"
    build_cli.check_resume(p, plan, "no_loss", fit_version=homography.FIT_VERSION)  # no cache yet
    p.write_text(json.dumps({"args": {"plan": "train_mask"}, "plan": plan}))
    build_cli.check_resume(p, plan, "no_loss")  # a caller that states no version is not checked
    with pytest.raises(SystemExit, match="fit version"):
        build_cli.check_resume(p, plan, "no_loss", fit_version=homography.FIT_VERSION)
    args = {"plan": "train_mask", "fit_version": homography.FIT_VERSION}
    p.write_text(json.dumps({"args": args, "plan": plan}))
    build_cli.check_resume(p, plan, "no_loss", fit_version=homography.FIT_VERSION)
    with pytest.raises(SystemExit, match="fit version"):
        build_cli.check_resume(p, plan, "no_loss", fit_version=homography.FIT_VERSION + 1)
