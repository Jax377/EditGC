"""Training-example builder of the learned scorer (spec: test point 2).

A synthetic paste gives the exact per-direction target, a relight gives an all-zero
target, and an excluded scene is refused, whether it is the base scene or the donor
scene. Tiny synthetic sources and a tiny on-disk Hypersim tree; no real data, no model.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from gconbench.scorer.builder import (
    Base,
    ExcludedSceneError,
    Truth,
    build_example,
    get_recipe,
    get_source,
    recipe_names,
    source_names,
)
from gconbench.scorer.grid import GRID, cell_centers

W, H = 200, 150


def _image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)


def _exclusions(tmp_path: Path, scenes: list[str]) -> Path:
    p = tmp_path / "exclusions.json"
    entries = [{"scene": s, "reason": "test", "date": "2026-10-14"} for s in scenes]
    p.write_text(json.dumps({"hypersim": entries}), encoding="utf-8")
    return p


class _ShiftedPairSource:
    """Two-scene in-memory source. Item "s1/0" is a single frame (B = A); item
    "s1/shift" is a pair whose B shows A's content ``dx`` native px further right,
    so its truth is a pure shift (cells leaving the frame have no counterpart)."""

    dataset = "hypersim"

    def __init__(self, dx: int = 0) -> None:
        self.dx = dx

    def items(self) -> list[str]:
        return ["s1/0", "s1/shift", "s2/0"]

    def scene_of(self, item: str) -> str:
        return item.split("/")[0]

    def load(self, item: str) -> Base:
        scene = self.scene_of(item)
        a = _image(1 if scene == "s1" else 2)
        if item.endswith("shift"):
            b = np.zeros_like(a)
            b[:, self.dx :] = a[:, : W - self.dx]
            d = 2.0 * self.dx / W
            m_ab = cell_centers(GRID).copy()
            m_ab[..., 0] += d
            m_ab[m_ab[..., 0] > 1.0] = np.nan
            m_ba = cell_centers(GRID).copy()
            m_ba[..., 0] -= d
            m_ba[m_ba[..., 0] < -1.0] = np.nan
            truth = Truth(match_ab=m_ab, match_ba=m_ba)
        else:
            b = a.copy()
            truth = Truth.identity()
        return Base(
            dataset=self.dataset,
            scene=scene,
            item=item,
            image_a=a,
            image_b=b,
            truth=truth,
            relight=lambda rng: np.clip(
                a.astype(np.float32) * rng.uniform(0.5, 0.9), 0, 255
            ).astype(np.uint8),
            donor=lambda rng: (_image(7), "s2", "s2/0"),
        )


def _rect_on_grid(box: tuple[int, int, int, int]) -> np.ndarray:
    """Cells whose centre falls on a native pixel inside box, computed independently."""
    x0, y0, bw, bh = box
    j = np.arange(GRID)
    px = np.floor((j + 0.5) * W / GRID).astype(int)
    py = np.floor((j + 0.5) * H / GRID).astype(int)
    in_x = (px >= x0) & (px < x0 + bw)
    in_y = (py >= y0) & (py < y0 + bh)
    return in_y[:, None] & in_x[None, :]


def test_recipes_and_sources_are_discovered():
    assert {"add_rect", "add_seamless", "relight", "identity"} <= set(recipe_names())
    assert "hypersim" in source_names()
    assert get_recipe("add_rect").violation == "add"
    assert get_recipe("relight").violation is None


def test_rect_paste_gives_exact_target_in_both_directions(tmp_path):
    ex = build_example(
        _ShiftedPairSource(),
        "s1/0",
        "add_rect",
        seed=3,
        params={"area": 0.05, "relit": False},
        exclusions=_exclusions(tmp_path, []),
    )
    box = tuple(ex.meta["box"])
    want = _rect_on_grid(box)
    # B->A: the pasted pixels of B have no origin; A->B: the pixels of A they hide
    # have no counterpart. Same canvas, so both are the rectangle.
    assert np.array_equal(ex.target_ba.violated, want)
    assert np.array_equal(ex.target_ab.violated, want)
    assert not ex.target_ab.ignore.any() and not ex.target_ba.ignore.any()
    changed = (ex.image_b != ex.image_a).any(axis=-1)
    x0, y0, bw, bh = box
    assert not changed[:y0].any() and not changed[y0 + bh :].any()
    assert not changed[:, :x0].any() and not changed[:, x0 + bw :].any()
    assert abs(ex.meta["area_frac"] - 0.05) < 0.01
    assert ex.meta["donor_scene"] == "s2"


def test_seamless_paste_target_is_its_mask_and_only_the_mask_changes(tmp_path):
    ex = build_example(
        _ShiftedPairSource(),
        "s1/0",
        "add_seamless",
        seed=5,
        params={"area": 0.08, "relit": False},
        exclusions=_exclusions(tmp_path, []),
    )
    mask = ex.meta_arrays["mask_b"]
    assert mask.shape == (H, W)
    changed = (ex.image_b != ex.image_a).any(axis=-1)
    assert not changed[~mask].any()
    assert changed[mask].mean() > 0.5
    j = np.arange(GRID)
    px = np.floor((j + 0.5) * W / GRID).astype(int)
    py = np.floor((j + 0.5) * H / GRID).astype(int)
    want = mask[py[:, None], px[None, :]]
    assert np.array_equal(ex.target_ba.violated, want)
    assert np.array_equal(ex.target_ab.violated, want)
    assert abs(ex.meta["area_frac"] - 0.08) < 0.01


def test_paste_on_a_shifted_pair_hides_the_a_cells_that_map_into_it(tmp_path):
    """Direction matters once B is not A: the A->B target is the set of A cells whose
    counterpart lands in the pasted region, not the region itself."""
    dx = 20
    ex = build_example(
        _ShiftedPairSource(dx=dx),
        "s1/shift",
        "add_rect",
        seed=11,
        params={"area": 0.05, "relit": False},
        exclusions=_exclusions(tmp_path, []),
    )
    box = tuple(ex.meta["box"])
    x0, y0, bw, bh = box
    d = 2.0 * dx / W
    # the strips the shift carries across the border carry no loss (derived rule):
    # A content leaving B's frame, and B content entering from outside A's frame
    leaves_ab = cell_centers(GRID)[..., 0] + d > 1.0
    enters_ba = cell_centers(GRID)[..., 0] - d < -1.0
    assert np.array_equal(ex.target_ba.violated, _rect_on_grid(box) & ~enters_ba)
    assert np.array_equal(ex.target_ba.ignore, enters_ba)
    assert np.array_equal(ex.target_ab.violated, _rect_on_grid((x0 - dx, y0, bw, bh)))
    assert np.array_equal(ex.target_ab.ignore, leaves_ab)


def test_relight_gives_an_all_zero_target(tmp_path):
    ex = build_example(
        _ShiftedPairSource(), "s1/0", "relight", seed=0, exclusions=_exclusions(tmp_path, [])
    )
    assert not ex.target_ab.violated.any() and not ex.target_ba.violated.any()
    assert not ex.target_ab.ignore.any() and not ex.target_ba.ignore.any()
    assert (ex.image_b != ex.image_a).any()


def test_relit_paste_shares_the_twin_relight(tmp_path):
    excl = _exclusions(tmp_path, [])
    src = _ShiftedPairSource()
    twin = build_example(
        src, "s1/0", "relight", seed=0, params={"relight_seed": 42}, exclusions=excl
    )
    ex = build_example(
        src,
        "s1/0",
        "add_rect",
        seed=0,
        params={"area": 0.03, "relit": True, "relight_seed": 42},
        exclusions=excl,
    )
    outside = ~ex.meta_arrays["mask_b"]
    assert np.array_equal(ex.image_b[outside], twin.image_b[outside])


def test_build_is_deterministic(tmp_path):
    excl = _exclusions(tmp_path, [])
    a = build_example(_ShiftedPairSource(), "s1/0", "add_seamless", seed=9, exclusions=excl)
    b = build_example(_ShiftedPairSource(), "s1/0", "add_seamless", seed=9, exclusions=excl)
    assert a.key == b.key
    assert np.array_equal(a.image_b, b.image_b)
    assert np.array_equal(a.target_ba.violated, b.target_ba.violated)


def test_excluded_base_scene_is_refused(tmp_path):
    with pytest.raises(ExcludedSceneError, match="s1"):
        build_example(
            _ShiftedPairSource(),
            "s1/0",
            "relight",
            seed=0,
            exclusions=_exclusions(tmp_path, ["s1"]),
        )


def test_excluded_donor_scene_is_refused(tmp_path):
    with pytest.raises(ExcludedSceneError, match="s2"):
        build_example(
            _ShiftedPairSource(),
            "s1/0",
            "add_rect",
            seed=0,
            exclusions=_exclusions(tmp_path, ["s2"]),
        )


# the Hypersim source on a tiny on-disk tree


def _write_h5(path: Path, arr: np.ndarray) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset", data=arr)


def _hypersim_tree(root: Path, scenes: list[str], frames: int = 2) -> None:
    rng = np.random.default_rng(0)
    for s in scenes:
        sdir = root / "hypersim" / s
        fdir = sdir / "images" / "scene_cam_00_final_hdf5"
        fdir.mkdir(parents=True)
        (sdir / ".downloaded").write_text("ok")
        for i in range(frames):
            refl = rng.uniform(0.1, 0.9, size=(24, 32, 3)).astype(np.float32)
            illum = rng.uniform(0.2, 1.5, size=(24, 32, 3)).astype(np.float32)
            resid = np.zeros((24, 32, 3), np.float32)
            _write_h5(fdir / f"frame.{i:04d}.diffuse_reflectance.hdf5", refl)
            _write_h5(fdir / f"frame.{i:04d}.diffuse_illumination.hdf5", illum)
            _write_h5(fdir / f"frame.{i:04d}.residual.hdf5", resid)
            _write_h5(fdir / f"frame.{i:04d}.color.hdf5", refl * illum + resid)


def _tranches(cfg: Path, t1: list[str], t2: list[str]) -> Path:
    cfg.mkdir()
    for name, sc in (("hypersim_train_tranche1.json", t1), ("hypersim_train_tranche2.json", t2)):
        (cfg / name).write_text(json.dumps({"purpose": "test", "scenes": sc}), encoding="utf-8")
    return cfg


def test_hypersim_split_matches_the_matcher_trainer_rule(tmp_path):
    t1 = [f"ai_002_00{i}" for i in range(1, 6)]
    t2 = [f"ai_003_00{i}" for i in range(1, 6)]
    dev = ["ai_001_001", "ai_006_002"]
    _hypersim_tree(tmp_path, t1 + t2 + dev)
    cfg = _tranches(tmp_path / "cfg", t1, t2)
    excl = _exclusions(tmp_path, [])
    src = get_source("hypersim")
    train = src(split="train", data_root=tmp_path, cfg_dir=cfg, exclusions=excl)
    val = src(split="val", data_root=tmp_path, cfg_dir=cfg, exclusions=excl)
    dv = src(split="dev", data_root=tmp_path, cfg_dir=cfg, exclusions=excl)
    # scripts/training/train_geowarp.py::hypersim_scene_split: the last 3 present
    # scenes of each tranche validate, the rest train
    assert train.scenes == t1[:2] + t2[:2]
    assert val.scenes == t1[2:] + t2[2:]
    assert dv.scenes == dev
    assert len(train.items()) == 4 * 2


def test_hypersim_source_drops_and_refuses_an_excluded_scene(tmp_path):
    t1 = [f"ai_002_00{i}" for i in range(1, 6)]
    t2 = [f"ai_003_00{i}" for i in range(1, 6)]
    _hypersim_tree(tmp_path, t1 + t2)
    cfg = _tranches(tmp_path / "cfg", t1, t2)
    src = get_source("hypersim")(
        split="train",
        data_root=tmp_path,
        cfg_dir=cfg,
        exclusions=_exclusions(tmp_path, ["ai_002_001"]),
    )
    assert "ai_002_001" not in src.scenes
    assert not any(i.startswith("ai_002_001/") for i in src.items())
    with pytest.raises(ExcludedSceneError, match="ai_002_001"):
        build_example(
            src,
            "ai_002_001/cam_00/0000",
            "relight",
            seed=0,
            exclusions=_exclusions(tmp_path, ["ai_002_001"]),
        )


def test_hypersim_relight_and_paste_build_on_disk_frames(tmp_path):
    t1 = [f"ai_002_00{i}" for i in range(1, 6)]
    t2 = [f"ai_003_00{i}" for i in range(1, 6)]
    _hypersim_tree(tmp_path, t1 + t2)
    cfg = _tranches(tmp_path / "cfg", t1, t2)
    excl = _exclusions(tmp_path, [])
    src = get_source("hypersim")(split="train", data_root=tmp_path, cfg_dir=cfg, exclusions=excl)
    item = src.items()[0]
    rel = build_example(src, item, "relight", seed=1, exclusions=excl)
    assert rel.image_a.shape == (24, 32, 3) and rel.image_b.dtype == np.uint8
    assert not rel.target_ab.violated.any() and not rel.target_ba.violated.any()
    add = build_example(src, item, "add_rect", seed=1, params={"area": 0.1}, exclusions=excl)
    assert add.meta["donor_scene"] != add.scene
    assert add.target_ba.violated.any()


def test_heldout_plan_pairs_every_paste_with_twins_of_its_frame():
    from gconbench.scorer.plans import HELDOUT_AREAS, heldout_plan, train_plan

    src = _ShiftedPairSource()
    plan = heldout_plan(src, frames_per_scene=1, seed=0)
    assert plan == heldout_plan(src, frames_per_scene=1, seed=0)
    items = {e["item"] for e in plan}
    assert len(items) == 2  # one frame per scene
    for item in items:
        mine = [e for e in plan if e["item"] == item]
        twin = [e for e in mine if e["recipe"] == "relight"]
        assert len(twin) == 1 and sum(e["recipe"] == "identity" for e in mine) == 1
        adds = [e for e in mine if e["recipe"].startswith("add_")]
        assert len(adds) == 2 * len(HELDOUT_AREAS) * 2
        assert {e["params"]["relight_seed"] for e in adds} == {twin[0]["params"]["relight_seed"]}
    tp = train_plan(src, {"add_rect": 5, "relight": 3}, seed=1)
    assert [e["recipe"] for e in tp].count("add_rect") == 5 and len(tp) == 8
    assert len({(e["item"], e["recipe"], e["seed"]) for e in tp}) == 8


def test_hypersim_split_constants_match_their_sources():
    """Compare the validation rule from
    scripts/training/train_geowarp.py::hypersim_scene_split and the DEV volumes of the
    sensitivity instruments (the matcher trainer cannot be imported in this venv)."""
    import re
    import sys

    from gconbench.scorer.builder.sources import hypersim as hs

    repo = Path(__file__).resolve().parents[2]
    src = (repo / "scripts" / "training" / "train_geowarp.py").read_text(encoding="utf-8")
    m = re.search(r"^HS_VAL_PER_TRANCHE = (\d+)", src, re.M)
    assert m and int(m.group(1)) == hs.VAL_PER_TRANCHE
    assert all(name in src for name in hs.TRANCHES)
    assert "present[:-HS_VAL_PER_TRANCHE]" in src and "present[-HS_VAL_PER_TRANCHE:]" in src
    sys.path.insert(0, str(repo / "scripts"))
    common = pytest.importorskip("geowarp_sens_common")
    assert tuple(common.DEV_VOLUMES) == hs.DEV_VOLUMES
