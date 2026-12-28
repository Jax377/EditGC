"""Real-photo sources of the learned scorer: multilum tripod sets and HoliCity crops.

Spec test point 2: the builder draws only from scenes the shared split allows. Tiny
on-disk trees with a test exclusion list; the last tests read the real data and the
shipped list, and skip when the data is not on disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gconbench.scorer.builder import ExcludedSceneError, build_example, get_source
from gconbench.scorer.plans import train_plan

REPO = Path(__file__).resolve().parents[2]
W, H = 60, 40


def _exclusions(tmp_path: Path, by_dataset: dict[str, list[str]]) -> Path:
    p = tmp_path / "exclusions.json"
    data = {
        ds: [{"scene": s, "reason": "test", "date": "2026-10-15"} for s in scenes]
        for ds, scenes in by_dataset.items()
    }
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def _jpg(path: Path, seed: int, size: tuple[int, int] = (W, H)) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, quality=95)


# multilum


def _multilum_tree(root: Path, scenes: list[str], illums: int = 3) -> None:
    for k, s in enumerate(scenes):
        for i in range(illums):
            _jpg(root / "multilum" / "train" / s / f"dir_{i}_mip2.jpg", 100 * k + i)


def _mm_scenes(n_train: int, n_dev: int = 2) -> list[str]:
    return [f"a_scene{i:02d}" for i in range(n_train)] + [f"14n_room{i}" for i in range(n_dev)]


def test_multilum_splits_follow_the_matcher_trainer_rule(tmp_path):
    from gconbench.scorer.builder.sources import multilum as mm

    scenes = _mm_scenes(mm.VAL_SCENES + 4)
    _multilum_tree(tmp_path, scenes)
    excl = _exclusions(tmp_path, {"multilum": []})
    src = get_source("multilum")
    train = src(split="train", data_root=tmp_path, exclusions=excl)
    val = src(split="val", data_root=tmp_path, exclusions=excl)
    dev = src(split="dev", data_root=tmp_path, exclusions=excl)
    trainable = sorted(s for s in scenes if not s.startswith("14n_"))
    # train_geowarp.py: mm_all = list_train_scenes(...); mm_all[:-MM_VAL], mm_all[-MM_VAL:]
    assert train.scenes == trainable[: -mm.VAL_SCENES]
    assert val.scenes == trainable[-mm.VAL_SCENES :]
    assert dev.scenes == ["14n_room0", "14n_room1"]
    # every ordered pair of two different illuminations is an item
    assert len(train.items()) == 4 * 3 * 2
    assert all(i.split("/")[1] != i.split("/")[2] for i in train.items())


def test_multilum_refuses_the_test_split_under_train(tmp_path):
    _multilum_tree(tmp_path, ["a_scene00", "everett_kitchen1"])
    with pytest.raises(ValueError, match="everett"):
        get_source("multilum")(
            split="train", data_root=tmp_path, exclusions=_exclusions(tmp_path, {})
        )


def test_multilum_drops_and_refuses_an_excluded_scene(tmp_path):
    from gconbench.scorer.builder.sources import multilum as mm

    scenes = _mm_scenes(mm.VAL_SCENES + 4)
    _multilum_tree(tmp_path, scenes)
    excl = _exclusions(tmp_path, {"multilum": ["a_scene01"]})
    src = get_source("multilum")(split="train", data_root=tmp_path, exclusions=excl)
    # the excluded scene leaves the train part without shifting the val split
    assert src.scenes == ["a_scene00", "a_scene02", "a_scene03"]
    assert src.removed == ["a_scene01"]
    assert not any(i.startswith("a_scene01/") for i in src.items())
    with pytest.raises(ExcludedSceneError, match="a_scene01"):
        build_example(src, "a_scene01/dir_0/dir_1", "identity", seed=0, exclusions=excl)
    # donors come only from allowed scenes of the same split
    for seed in range(12):
        ex = build_example(
            src,
            "a_scene00/dir_0/dir_1",
            "add_rect",
            seed=seed,
            params={"area": 0.1},
            exclusions=excl,
        )
        assert ex.meta["donor_scene"] in {"a_scene02", "a_scene03"}


def test_multilum_identity_is_a_real_relight_with_an_all_zero_target(tmp_path):
    from gconbench.scorer.builder.sources import multilum as mm

    _multilum_tree(tmp_path, _mm_scenes(mm.VAL_SCENES + 2))
    excl = _exclusions(tmp_path, {})
    src = get_source("multilum")(split="train", data_root=tmp_path, exclusions=excl)
    ex = build_example(src, "a_scene00/dir_0/dir_2", "identity", seed=0, exclusions=excl)
    a = np.asarray(Image.open(tmp_path / "multilum/train/a_scene00/dir_0_mip2.jpg"))
    b = np.asarray(Image.open(tmp_path / "multilum/train/a_scene00/dir_2_mip2.jpg"))
    assert np.array_equal(ex.image_a, a) and np.array_equal(ex.image_b, b)
    assert not ex.target_ab.violated.any() and not ex.target_ba.violated.any()
    assert not ex.target_ab.ignore.any() and not ex.target_ba.ignore.any()
    # relight draws another illumination of the same scene, never A's own
    rel = build_example(src, "a_scene00/dir_0/dir_2", "relight", seed=3, exclusions=excl)
    assert not np.array_equal(rel.image_b, a)
    assert not rel.target_ab.violated.any() and not rel.target_ba.violated.any()


def test_multilum_violation_recipes_build(tmp_path):
    from gconbench.scorer.builder.sources import multilum as mm

    _multilum_tree(tmp_path, _mm_scenes(mm.VAL_SCENES + 2))
    excl = _exclusions(tmp_path, {})
    src = get_source("multilum")(split="train", data_root=tmp_path, exclusions=excl)
    item = "a_scene00/dir_0/dir_1"
    for recipe, params in (
        ("remove", {"area": 0.1}),
        ("move", {"area": 0.05, "distance_refpx": 32.0}),
        ("stretch", {"area": 0.1, "peak": 16.0}),
        ("wp_shift", {"shift": 16.0}),
    ):
        ex = build_example(src, item, recipe, seed=1, params=params, exclusions=excl)
        assert ex.image_b.shape == (H, W, 3)
        if recipe != "wp_shift":
            assert ex.target_ab.violated.any() or ex.target_ba.violated.any()


# HoliCity


def _crop(pano: str, k: int) -> str:
    return f"{pano}_LD_{100 + k:03d}_{10 + k:02d}"


def _holicity_tree(root: Path, panos: list[str], crops: int = 2) -> list[str]:
    ids = []
    for n, p in enumerate(panos):
        for k in range(crops):
            c = _crop(p, k)
            date = "2019-04" if n % 2 else "2008-07"
            _jpg(
                root / "holicity/perspective/image-v1/image-v1" / date / f"{c}_imag.jpg", n * 10 + k
            )
            ids.append(c)
    return ids


def test_holicity_scene_is_the_panorama_and_splits_are_disjoint(tmp_path):
    panos = [f"pano-{i:03d}_x" for i in range(200)]
    _holicity_tree(tmp_path, panos, crops=1)
    excl = _exclusions(tmp_path, {"holicity": []})
    src = get_source("holicity")
    train = src(split="train", data_root=tmp_path, exclusions=excl)
    val = src(split="val", data_root=tmp_path, exclusions=excl)
    assert train.scene_of(_crop("pano-003_x", 1)) == "pano-003_x"
    assert set(train.scenes).isdisjoint(val.scenes)
    assert sorted(train.scenes + val.scenes) == sorted(panos)
    assert 0 < len(val.scenes) < len(train.scenes)
    assert len(train.items()) == len(train.scenes)
    with pytest.raises(ValueError, match="split"):
        src(split="dev", data_root=tmp_path, exclusions=excl)


def test_holicity_drops_and_refuses_an_excluded_panorama(tmp_path):
    panos = [f"pano-{i:02d}_x" for i in range(40)]
    _holicity_tree(tmp_path, panos)
    excl = _exclusions(tmp_path, {"holicity": ["pano-05_x"]})
    src = get_source("holicity")(split="train", data_root=tmp_path, exclusions=excl)
    assert "pano-05_x" not in src.scenes
    assert not any(src.scene_of(i) == "pano-05_x" for i in src.items())
    with pytest.raises(ExcludedSceneError, match="pano-05_x"):
        build_example(src, _crop("pano-05_x", 0), "identity", seed=0, exclusions=excl)
    item = src.items()[0]
    ex = build_example(src, item, "identity", seed=0, exclusions=excl)
    assert np.array_equal(ex.image_a, ex.image_b)
    assert not ex.target_ab.violated.any() and not ex.target_ba.violated.any()
    for seed in range(12):
        add = build_example(
            src, item, "add_seamless", seed=seed, params={"area": 0.1}, exclusions=excl
        )
        assert add.meta["donor_scene"] not in {"pano-05_x", src.scene_of(item)}
        assert add.meta["donor_scene"] in src.scenes


def test_holicity_relight_is_a_global_photometric_change(tmp_path):
    from gconbench.scorer.builder.sources import holicity as hc

    _holicity_tree(tmp_path, [f"pano-{i:02d}_x" for i in range(40)])
    excl = _exclusions(tmp_path, {})
    src = get_source("holicity")(split="train", data_root=tmp_path, exclusions=excl)
    item = src.items()[0]
    rel = build_example(src, item, "relight", seed=0, exclusions=excl)
    a = rel.image_a.astype(np.float64)
    assert rel.image_b.shape == rel.image_a.shape and not np.array_equal(rel.image_b, rel.image_a)
    assert not rel.target_ab.violated.any() and not rel.target_ba.violated.any()
    # per channel one gain in linear light: wherever neither image clips, the ratio of
    # the linearised values is the same constant for every pixel
    lin_a = (a / 255.0) ** hc.GAMMA
    lin_b = (rel.image_b.astype(np.float64) / 255.0) ** hc.GAMMA
    for c in range(3):
        ok = (rel.image_a[..., c] > 40) & (rel.image_b[..., c] > 40) & (rel.image_b[..., c] < 250)
        ratio = lin_b[..., c][ok] / lin_a[..., c][ok]
        lo, hi = hc.RELIGHT_GAIN_RANGE
        assert lo - 0.05 < np.median(ratio) < hi + 0.05
        assert np.percentile(np.abs(ratio / np.median(ratio) - 1.0), 90) < 0.05
    # a violation recipe starts from the relit B half the time, sharing the twin's B
    twin = build_example(src, item, "relight", seed=0, params={"relight_seed": 7}, exclusions=excl)
    rm = build_example(
        src,
        item,
        "remove",
        seed=0,
        params={"area": 0.1, "relit": True, "relight_seed": 7},
        exclusions=excl,
    )
    outside = ~(rm.meta_arrays["mask_b"] | rm.meta_arrays["ring_b"])
    assert np.array_equal(rm.image_b[outside], twin.image_b[outside])
    assert rm.meta["relit"] is True


def test_sources_refuse_a_scene_of_another_split(tmp_path):
    from gconbench.scorer.builder.sources import multilum as mm

    _multilum_tree(tmp_path, _mm_scenes(mm.VAL_SCENES + 2))
    excl = _exclusions(tmp_path, {})
    train = get_source("multilum")(split="train", data_root=tmp_path, exclusions=excl)
    # a DEV tripod scene and a val scene are not on the exclusion list, so the source
    # itself refuses them
    for item in ("14n_room0/dir_0/dir_1", f"{_mm_scenes(mm.VAL_SCENES + 2)[-3]}/dir_0/dir_1"):
        with pytest.raises(ValueError, match="not in the train split"):
            build_example(train, item, "identity", seed=0, exclusions=excl)
    panos = [f"pano-{i:03d}_x" for i in range(200)]
    _holicity_tree(tmp_path, panos, crops=1)
    hc_train = get_source("holicity")(split="train", data_root=tmp_path, exclusions=excl)
    hc_val = get_source("holicity")(split="val", data_root=tmp_path, exclusions=excl)
    with pytest.raises(ValueError, match="not in the train split"):
        build_example(hc_train, hc_val.items()[0], "identity", seed=0, exclusions=excl)


def test_cache_cli_refuses_a_training_plan_on_dev():
    import sys

    sys.path.insert(0, str(REPO / "scripts"))
    import scorer_build_cache as cli

    for plan in ("train_real", "train", "train_mask"):
        with pytest.raises(SystemExit, match="not 'dev'"):
            cli.main(["--plan", plan, "--source", "multilum", "--split", "dev", "--out", "x"])


def test_multilum_split_constants_match_the_matcher_trainer():
    """Drift pin: the val count of scripts/training/train_geowarp.py and the DEV
    building of scripts/training/extra_cells.py (neither imports in this venv)."""
    import ast

    from gconbench.scorer.builder.sources import multilum as mm

    def const(path: Path, name: str):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == name for t in node.targets
            ):
                return ast.literal_eval(node.value)
        raise AssertionError(f"{name} not in {path}")

    training = REPO / "scripts" / "training"
    assert const(training / "train_geowarp.py", "MM_VAL") == mm.VAL_SCENES
    assert const(training / "extra_cells.py", "DEV_SCENE_PREFIX") == mm.DEV_PREFIX
    src = (training / "train_geowarp.py").read_text(encoding="utf-8")
    assert "mm_all[:-MM_VAL], mm_all[-MM_VAL:]" in src


# the real data against the shipped split


def _shipped_test_slices(dataset: str) -> set[str]:
    split = json.loads((REPO / "configs" / "shared_split.json").read_text(encoding="utf-8"))
    return {s for sl in split["slices"] if sl["dataset"] == dataset for s in sl["scenes"]}


def _shipped_excluded(dataset: str) -> set[str]:
    data = json.loads((REPO / "configs" / "training_exclusions.json").read_text(encoding="utf-8"))
    return {e["scene"] for e in data.get(dataset, [])}


@pytest.mark.parametrize("dataset", ["multilum", "holicity"])
@pytest.mark.integration
def test_real_training_plans_draw_only_from_allowed_scenes(dataset):
    from gconbench.scorer.plans import REAL_TRAIN_COUNTS
    from gconbench.utils import paths

    root = paths.data_root() / dataset
    if not root.is_dir():
        pytest.skip(f"{root} not on disk")
    train = get_source(dataset)(split="train")
    val = get_source(dataset)(split="val")
    banned = _shipped_excluded(dataset)
    assert _shipped_test_slices(dataset) <= banned
    plan = train_plan(train, REAL_TRAIN_COUNTS[dataset], seed=0)
    scenes = {train.scene_of(e["item"]) for e in plan}
    assert scenes and scenes.isdisjoint(banned)
    assert scenes.isdisjoint(val.scenes)
    assert set(train.scenes).isdisjoint(banned)
    assert set(val.scenes).isdisjoint(banned)
    if dataset == "multilum":
        dev = get_source(dataset)(split="dev")
        # the DEV tripod relights (14n_*) are never a training or validation scene
        assert dev.scenes and all(s.startswith("14n_") for s in dev.scenes)
        assert scenes.isdisjoint(dev.scenes) and set(val.scenes).isdisjoint(dev.scenes)
        assert not any(s.startswith(("14n_", "everett_")) for s in train.scenes)
    # the first draw of every recipe builds, and its donor scene is allowed too
    first = {}
    for e in plan:
        first.setdefault(e["recipe"], e)
    for e in first.values():
        ex = build_example(train, e["item"], e["recipe"], e["seed"], e["params"])
        assert ex.scene not in banned
        d = ex.meta.get("donor_scene")
        assert d is None or (d not in banned and d in set(train.scenes))


def test_real_train_counts_cover_every_recipe_so_far():
    from gconbench.scorer.builder import recipe_names
    from gconbench.scorer.plans import (
        CAMERA_RECIPE,
        COMPOSED_RECIPES,
        COMPOSED_TRAIN_COUNTS,
        REAL_TRAIN_COUNTS,
    )

    for ds, counts in REAL_TRAIN_COUNTS.items():
        assert set(counts) <= set(recipe_names()), ds
    mm, hc = REAL_TRAIN_COUNTS["multilum"], REAL_TRAIN_COUNTS["holicity"]
    # every registered construction runs on both; the camera recipe is a camera-pair
    # source's own B and means nothing on a single capture; the composed
    # recipes have a plan of their own (COMPOSED_TRAIN_COUNTS), so that this
    # plan stays as its caches were built
    constructions = set(recipe_names()) - {CAMERA_RECIPE} - set(COMPOSED_RECIPES)
    assert set(mm) == constructions
    assert set(hc) == constructions
    for ds in ("multilum", "holicity"):
        assert set(COMPOSED_TRAIN_COUNTS[ds]) == set(COMPOSED_RECIPES), ds
    # the tripod relights (identity on multilum) are the largest multilum draw
    assert mm["identity"] == max(mm.values())
