"""Mask recipes of the learned scorer: remove, duplicate, move.

Spec test point 2: each recipe on a synthetic image gives the exact per-direction
target. The fixture frame is 560 x 560, so native pixel (i, j) is grid cell (i, j)
and every expected target is written down as plain array slices, independent of the
builder's own mask sampling. The object is a square of instance id 1 on a
background of id 0 (the largest instance, never a candidate).
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from gconbench.scorer.builder import Base, Truth, build_example, get_recipe
from gconbench.scorer.grid import GRID, cell_centers

N = GRID  # native size = grid size: pixel (i, j) is cell (i, j)
Y0, X0, S = 252, 100, 56  # the object square: rows Y0..Y0+S, cols X0..X0+S
OBJ_AREA = S * S / (N * N)  # 1 % of the frame


def _texture(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(N, N, 3), dtype=np.uint8)


def _sq(y0: int, x0: int, h: int = S, w: int = S) -> np.ndarray:
    m = np.zeros((N, N), dtype=bool)
    m[max(y0, 0) : y0 + h, max(x0, 0) : x0 + w] = True
    return m


OBJ = _sq(Y0, X0)


def _exclusions(tmp_path: Path) -> Path:
    p = tmp_path / "exclusions.json"
    p.write_text(json.dumps({"hypersim": []}), encoding="utf-8")
    return p


class _ObjectSource:
    """One textured single frame (B = A, identity truth) with an instance map, or
    none (``objects=False``), or a pair whose B shows A shifted ``dx`` px right."""

    dataset = "hypersim"

    def __init__(self, objects: bool = True, dx: int = 0) -> None:
        self.objects, self.dx = objects, dx

    def items(self) -> list[str]:
        return ["s1/0"]

    def scene_of(self, item: str) -> str:
        return item.split("/")[0]

    def load(self, item: str) -> Base:
        a = _texture(1)
        inst = np.zeros((N, N), dtype=np.int32)
        inst[OBJ] = 1
        inst[:4, :4] = -1  # unlabelled pixels: never a candidate
        if self.dx:
            b = np.zeros_like(a)
            b[:, self.dx :] = a[:, : N - self.dx]
            inst_b = np.full_like(inst, -1)
            inst_b[:, self.dx :] = inst[:, : N - self.dx]
            d = 2.0 * self.dx / N
            m_ab = cell_centers().copy()
            m_ab[..., 0] += d
            m_ab[m_ab[..., 0] > 1.0] = np.nan
            m_ba = cell_centers().copy()
            m_ba[..., 0] -= d
            m_ba[m_ba[..., 0] < -1.0] = np.nan
            truth = Truth(match_ab=m_ab, match_ba=m_ba)
        else:
            b, inst_b, truth = a.copy(), inst, Truth.identity()
        return Base(
            dataset=self.dataset,
            scene="s1",
            item=item,
            image_a=a,
            image_b=b,
            truth=truth,
            relight=lambda rng: (a * rng.uniform(0.5, 0.9)).astype(np.uint8),
            objects=(lambda: inst_b) if self.objects else None,
        )


def _build(tmp_path, recipe, src=None, seed=0, **params):
    params.setdefault("relit", False)
    return build_example(
        src or _ObjectSource(),
        "s1/0",
        recipe,
        seed=seed,
        params=params,
        exclusions=_exclusions(tmp_path),
    )


def _ring_bounds_ok(ring: np.ndarray, obj: np.ndarray, y0: int, x0: int) -> None:
    """The dilation ring of a square object is a thin band: it holds the square grown
    by 1 px minus the object and lies inside the square grown by 2 px."""
    assert not (ring & obj).any()
    assert (_sq(y0 - 1, x0 - 1, S + 2, S + 2) & ~obj <= ring).all()
    assert (ring <= _sq(y0 - 2, x0 - 2, S + 4, S + 4)).all()


def test_mask_recipes_are_registered_with_their_violation_type():
    assert get_recipe("remove").violation == "remove"
    assert get_recipe("duplicate").violation == "duplicate"
    assert get_recipe("move").violation == "move"


def test_remove_marks_the_object_in_both_directions_and_the_ring_as_no_loss(tmp_path):
    ex = _build(tmp_path, "remove", area=OBJ_AREA)
    assert ex.meta["region"] == "object" and ex.meta["instance_id"] == 1
    ring = ex.meta_arrays["ring_b"]
    _ring_bounds_ok(ring, OBJ, Y0, X0)
    # A->B: the removed object has no counterpart; B->A: the inpainted area has no origin
    assert np.array_equal(ex.target_ab.violated, OBJ)
    assert np.array_equal(ex.target_ba.violated, OBJ)
    # the resynthesised background ring around it is ambiguous in both halves
    assert np.array_equal(ex.target_ab.ignore, ring)
    assert np.array_equal(ex.target_ba.ignore, ring)
    changed = (ex.image_b != ex.image_a).any(axis=-1)
    assert not changed[~(OBJ | ring)].any()
    assert changed[OBJ].mean() > 0.9
    assert ex.meta["area_frac"] == pytest.approx(OBJ_AREA)


def test_duplicate_marks_only_the_copy_where_it_has_no_origin(tmp_path):
    ex = _build(tmp_path, "duplicate", area=OBJ_AREA, seed=3)
    dx, dy = ex.meta["offset_px"]
    dest = _sq(Y0 + dy, X0 + dx)
    assert (dx, dy) != (0, 0) and not (dest & _sq(Y0 - 2, X0 - 2, S + 4, S + 4)).any()
    # B->A: the copy has no origin; A->B: the A content it covers has no counterpart.
    # The original stays where it was: preserved in both directions.
    assert np.array_equal(ex.target_ba.violated, dest)
    assert np.array_equal(ex.target_ab.violated, dest)
    assert not ex.target_ab.ignore.any() and not ex.target_ba.ignore.any()
    assert np.array_equal(ex.image_b[dest], ex.image_a[OBJ])
    changed = (ex.image_b != ex.image_a).any(axis=-1)
    assert not changed[~dest].any()


@pytest.mark.parametrize("distance", [2.0, 16.0, 64.0])
def test_move_marks_the_old_and_the_new_place(tmp_path, distance):
    ex = _build(tmp_path, "move", area=OBJ_AREA, distance_refpx=distance, seed=5)
    dx, dy = ex.meta["offset_px"]
    assert ex.meta["shift_refpx"] == pytest.approx(np.hypot(dx, dy) * 512 / N)
    assert abs(ex.meta["shift_refpx"] - distance) <= 512 / N
    dest = _sq(Y0 + dy, X0 + dx)
    ring = ex.meta_arrays["ring_b"]
    _ring_bounds_ok(ring, OBJ, Y0, X0)
    # A->B: the object moved (residual = the shift) and the A content now under its
    # new place has no counterpart: old place + new place
    assert np.array_equal(ex.target_ab.violated, OBJ | dest)
    # B->A: the object at its new place came from elsewhere, and the vacated part of
    # the old place has no origin: new place + old place
    assert np.array_equal(ex.target_ba.violated, dest | OBJ)
    # resynthesised background not covered by the moved object: no loss
    assert np.array_equal(ex.target_ab.ignore, ring & ~dest)
    assert np.array_equal(ex.target_ba.ignore, ring & ~dest)
    assert np.array_equal(ex.image_b[dest], ex.image_a[OBJ])
    changed = (ex.image_b != ex.image_a).any(axis=-1)
    assert not changed[~(OBJ | ring | dest)].any()


def test_move_truth_carries_the_exact_shift(tmp_path):
    """The moved object's B->A correspondence is its old place, to float precision."""
    ex = _build(tmp_path, "move", area=OBJ_AREA, distance_refpx=16.0, seed=5)
    dx, dy = ex.meta["offset_px"]
    dest = _sq(Y0 + dy, X0 + dx)
    want = cell_centers() - np.array([2.0 * dx / N, 2.0 * dy / N])
    np.testing.assert_allclose(ex.truth.match_ba[dest], want[dest], atol=1e-12)
    want_ab = cell_centers() + np.array([2.0 * dx / N, 2.0 * dy / N])
    np.testing.assert_allclose(ex.truth.match_ab[OBJ], want_ab[OBJ], atol=1e-12)


def test_move_on_a_shifted_pair_is_the_move_on_top_of_the_whole_picture_shift(tmp_path):
    """On a camera-shifted pair the frame's homography absorbs the base shift; the
    local target is the move alone (old place in A's frame, new place in B's)."""
    shift = 10
    src = _ObjectSource(dx=shift)
    ex = _build(tmp_path, "move", src=src, area=OBJ_AREA, distance_refpx=16.0, seed=5)
    dx, dy = ex.meta["offset_px"]
    obj_b = _sq(Y0, X0 + shift)
    dest_b = _sq(Y0 + dy, X0 + shift + dx)
    ring = ex.meta_arrays["ring_b"]
    inner = _sq(0, 2 * shift, N, N - 4 * shift)  # away from both entering/leaving strips
    assert np.array_equal(ex.target_ba.violated & inner, (dest_b | obj_b) & inner)
    obj_a, dest_in_a = OBJ, _sq(Y0 + dy, X0 + dx)
    assert np.array_equal(ex.target_ab.violated & inner, (obj_a | dest_in_a) & inner)
    assert not (ex.target_ba.ignore & inner & ~ring).any()


def test_relit_remove_shares_the_twin_relight_outside_the_edit(tmp_path):
    twin = build_example(
        _ObjectSource(),
        "s1/0",
        "relight",
        seed=0,
        params={"relight_seed": 42},
        exclusions=_exclusions(tmp_path),
    )
    ex = _build(tmp_path, "remove", area=OBJ_AREA, relit=True, relight_seed=42)
    outside = ~(OBJ | ex.meta_arrays["ring_b"])
    assert np.array_equal(ex.image_b[outside], twin.image_b[outside])
    assert np.array_equal(ex.target_ab.violated, OBJ)


@pytest.mark.parametrize("recipe", ["remove", "duplicate", "move"])
def test_without_instance_masks_the_region_is_an_ellipse(tmp_path, recipe):
    ex = _build(tmp_path, recipe, src=_ObjectSource(objects=False), area=0.02, seed=7)
    assert ex.meta["region"] == "ellipse"
    m = ex.meta_arrays["mask_b"]
    assert m.mean() == pytest.approx(0.02, rel=0.1)
    assert not ex.meta_arrays["ring_b"].any()  # no anti-aliased boundary to cover
    if recipe == "remove":
        assert np.array_equal(ex.target_ab.violated, m)
        assert np.array_equal(ex.target_ba.violated, m)
    else:
        dest = ex.meta_arrays["dest_b"]
        if recipe == "duplicate":
            assert np.array_equal(ex.target_ba.violated, dest)
        else:
            assert np.array_equal(ex.target_ba.violated, dest | m)
            assert np.array_equal(ex.target_ab.violated, dest | m)


@pytest.mark.parametrize("area", [0.22, 0.24, 0.25])
def test_a_duplicate_too_large_to_copy_shrinks_until_it_fits(tmp_path, area):
    """On a source without object
    masks, an ellipse near the top of AREA_RANGE plus a copy that must not touch it
    often has no room, and the recipe raised "no placeable region". It now shrinks
    the ellipse until the copy fits: the copy lies inside the frame and off the
    original, the target is still exactly the copy, and the meta keeps the drawn area
    beside the delivered one."""
    for seed in range(40):
        ex = _build(tmp_path, "duplicate", src=_ObjectSource(objects=False), area=area, seed=seed)
        m, dest = ex.meta_arrays["mask_b"], ex.meta_arrays["dest_b"]
        assert m.any() and dest.sum() == m.sum()
        assert not (dest & m).any()
        assert np.array_equal(ex.target_ba.violated, dest)
        assert ex.meta["area_target"] == area
        assert ex.meta["area_frac"] <= area * 1.1
        if ex.meta.get("area_placed") is not None:
            assert ex.meta["area_placed"] < area


def test_an_object_far_from_the_area_draw_is_still_taken_before_an_ellipse(tmp_path):
    ex = _build(tmp_path, "remove", area=0.2)
    assert ex.meta["region"] == "object" and ex.meta["area_frac"] == pytest.approx(OBJ_AREA)


def test_no_candidate_object_falls_back_to_an_ellipse(tmp_path):
    class _OnlyBackground(_ObjectSource):
        def load(self, item):
            base = super().load(item)
            return Base(**{**base.__dict__, "objects": lambda: np.zeros((N, N), np.int32)})

    ex = _build(tmp_path, "duplicate", src=_OnlyBackground(), area=0.02, seed=1)
    assert ex.meta["region"] == "ellipse"


@pytest.mark.parametrize("recipe", ["remove", "duplicate", "move"])
def test_mask_recipes_are_deterministic(tmp_path, recipe):
    a = _build(tmp_path, recipe, seed=9)
    b = _build(tmp_path, recipe, seed=9)
    assert np.array_equal(a.image_b, b.image_b)
    assert np.array_equal(a.target_ab.violated, b.target_ab.violated)
    assert np.array_equal(a.target_ba.ignore, b.target_ba.ignore)


# the Hypersim source hands out its instance maps


def _write_h5(path: Path, arr: np.ndarray) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset", data=arr)


def test_hypersim_source_offers_the_frame_instance_map(tmp_path):
    from gconbench.scorer.builder import get_source

    rng = np.random.default_rng(0)
    scenes = [f"ai_002_00{i}" for i in range(1, 6)] + [f"ai_003_00{i}" for i in range(1, 6)]
    for s in scenes:
        sdir = tmp_path / "hypersim" / s
        fdir = sdir / "images" / "scene_cam_00_final_hdf5"
        gdir = sdir / "images" / "scene_cam_00_geometry_hdf5"
        fdir.mkdir(parents=True)
        gdir.mkdir(parents=True)
        (sdir / ".downloaded").write_text("ok")
        refl = rng.uniform(0.1, 0.9, size=(48, 64, 3)).astype(np.float32)
        illum = rng.uniform(0.2, 1.5, size=(48, 64, 3)).astype(np.float32)
        for lay, arr in (
            ("diffuse_reflectance", refl),
            ("diffuse_illumination", illum),
            ("residual", np.zeros_like(refl)),
            ("color", refl * illum),
        ):
            _write_h5(fdir / f"frame.0000.{lay}.hdf5", arr)
        inst = np.full((48, 64), -1, np.int32)
        inst[8:40, :] = 0
        inst[12:20, 10:20] = 5
        _write_h5(gdir / "frame.0000.semantic_instance.hdf5", inst)
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    for name, sc in (
        ("hypersim_train_tranche1.json", scenes[:5]),
        ("hypersim_train_tranche2.json", scenes[5:]),
    ):
        (cfg / name).write_text(json.dumps({"scenes": sc}), encoding="utf-8")
    excl = _exclusions(tmp_path)
    src = get_source("hypersim")(split="train", data_root=tmp_path, cfg_dir=cfg, exclusions=excl)
    item = src.items()[0]
    base = src.load(item)
    assert base.objects is not None and np.array_equal(base.objects(), inst)
    ex = build_example(src, item, "remove", seed=0, params={"area": 0.03}, exclusions=excl)
    assert ex.meta["region"] == "object" and ex.meta["instance_id"] == 5


# plans: the held-out mask set shares the tracer's frames and twins


def test_heldout_mask_plan_shares_frames_and_twins_with_the_paste_plan():
    from gconbench.scorer.plans import (
        HELDOUT_AREAS,
        HELDOUT_MASK_RECIPES,
        HELDOUT_MOVE_REFPX,
        heldout_plan,
    )

    class _Two(_ObjectSource):
        def items(self):
            return ["s1/0", "s1/1", "s2/0"]

    src = _Two()
    paste = heldout_plan(src, frames_per_scene=1, seed=3)
    mask = heldout_plan(src, frames_per_scene=1, seed=3, recipes=HELDOUT_MASK_RECIPES)

    def twins(plan):
        return [e for e in plan if e["recipe"] in ("relight", "identity")]

    assert twins(paste) == twins(mask)
    n_area = len(HELDOUT_AREAS)
    for item in {e["item"] for e in mask}:
        mine = [e for e in mask if e["item"] == item]
        assert sum(e["recipe"] == "remove" for e in mine) == n_area * 2
        assert sum(e["recipe"] == "duplicate" for e in mine) == n_area * 2
        moves = [e for e in mine if e["recipe"] == "move"]
        assert len(moves) == n_area * len(HELDOUT_MOVE_REFPX) * 2
        assert {e["params"]["distance_refpx"] for e in moves} == set(HELDOUT_MOVE_REFPX)
