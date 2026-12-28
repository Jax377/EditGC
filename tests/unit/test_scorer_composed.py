"""Composed recipes: a local violation, then a whole-picture move.

The shipped head reads nothing local when the pair also carries a whole-picture move above
about 3 ref-px, because no training pair composes the two (the wp_* targets are empty). The
recipes "<local>+<kind>" (builder/recipes/composed.py) do: the local recipe runs, then the
homography moves its result. Checked here: registration, that the recipe is exactly that
composition, the targets it gives (the fit recovers the homography, the violated cells are
the local region carried by it), the bounds of its draws, the wp-only twin, the plans, and
that nothing that existed before changed (golden hashes, recorded on commit 3905253 before
any code of this change, Windows, numpy 2 / OpenCV 4; a platform with another OpenCV build
may render other bytes). Tiny synthetic images; no data, no model, no GPU.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from gconbench.scorer.builder import Base, Truth, build_example, get_recipe, recipe_names
from gconbench.scorer.builder.displace import (
    homography_move,
    mean_move_refpx,
    move_truth,
    normalized_homography,
    px_matrix,
    render,
)
from gconbench.scorer.builder.regions import AREA_RANGE
from gconbench.scorer.builder.targets import CUT_REFPX, FLOAT_TOL_REFPX, direction_target
from gconbench.scorer.grid import GRID, REFPX, cell_centers, in_frame, native_index, sample_mask
from gconbench.scorer.homography import apply_homography

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

W, H = 200, 150
LOCALS = ("add_rect", "add_seamless", "bend", "duplicate", "move", "remove", "stretch")
KINDS = ("shift", "zoom", "rotate", "tilt")
COMPOSED = tuple(f"{loc}+{k}" for loc in LOCALS for k in KINDS)
EXISTING = (
    "add_rect",
    "add_seamless",
    "remove",
    "duplicate",
    "move",
    "stretch",
    "bend",
    "wp_shift",
    "wp_zoom",
    "wp_rotate",
    "wp_tilt",
)
MASK_RECIPES = ("remove", "duplicate", "move")


def _image(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)


def _instances() -> np.ndarray:
    """Background (id 0, the largest, never a candidate) and three rectangles."""
    inst = np.zeros((H, W), dtype=np.int32)
    inst[10:25, 12:32] = 1  # 1 %
    inst[60:100, 30:90] = 2  # 8 %
    inst[30:115, 110:180] = 3  # about 20 %
    return inst


class _Source:
    """One-frame source: B = A, identity truth, relight by a gain, a donor of scene s2,
    optional object masks."""

    dataset = "hypersim"

    def __init__(self, objects: bool = False) -> None:
        self.objects = objects

    def items(self) -> list[str]:
        return ["s1/0"]

    def scene_of(self, item: str) -> str:
        return item.split("/")[0]

    def load(self, item: str) -> Base:
        a = _image(1)
        inst = _instances()
        return Base(
            dataset=self.dataset,
            scene="s1",
            item=item,
            image_a=a,
            image_b=a.copy(),
            truth=Truth.identity(),
            relight=lambda rng: np.clip(a * rng.uniform(0.5, 0.9), 0, 255).astype(np.uint8),
            donor=lambda rng: (_image(7), "s2", "s2/0"),
            objects=(lambda: inst) if self.objects else None,
        )


class _PlanSource:
    """Seven scenes with four to six frames each; enough for every plan function."""

    dataset = "hypersim"

    def __init__(self) -> None:
        self.removed: list[str] = []
        self._items = [f"s{k}/{i}" for k in range(7) for i in range(4 + k % 3)]
        self._src = _Source()

    def items(self) -> list[str]:
        return list(self._items)

    def scene_of(self, item: str) -> str:
        return item.split("/")[0]

    def load(self, item: str) -> Base:
        b = self._src.load(item)
        return Base(**{**b.__dict__, "scene": self.scene_of(item), "item": item})


def _excl(tmp_path: Path) -> Path:
    p = tmp_path / "exclusions.json"
    p.write_text(json.dumps({"hypersim": []}), encoding="utf-8")
    return p


@pytest.fixture(scope="module")
def comp():
    return importlib.import_module("gconbench.scorer.builder.recipes.composed")


def _hn(meta: dict) -> np.ndarray:
    return np.array(meta["wp_homography_norm"], dtype=np.float64).reshape(3, 3)


def _inv(hn: np.ndarray) -> np.ndarray:
    m = np.linalg.inv(hn)
    return m / m[2, 2]


def _truth_equal(a: Truth, b: Truth) -> bool:
    def same(x, y):
        if x is None or y is None:
            return x is None and y is None
        return np.array_equal(x, y, equal_nan=True)

    return (
        same(a.match_ab, b.match_ab)
        and same(a.match_ba, b.match_ba)
        and same(a.unknown_ab, b.unknown_ab)
        and same(a.unknown_ba, b.unknown_ba)
        and a.measured == b.measured
    )


def _by_hand(comp, local: str, kind: str, base: Base, rng, **params):
    """The composition written out: the homography's draws, the area's draw, the plain
    local recipe on the same generator, then the homography applied to its result."""
    h, w = base.image_b.shape[:2]
    h_px, _ = comp.draw_homography(
        rng,
        kind,
        w,
        h,
        size=params.pop("wp_size", None),
        params=params.pop("wp_params", None),
        move=params.pop("wp_move", None),
    )
    cap = None
    if "area" not in params:
        kept = comp.kept_share(normalized_homography(h_px, w, h))
        cap = comp.area_cap(kept)
        params["area"] = min(comp.log_uniform(rng, *AREA_RANGE), cap)
    state = rng.bit_generator.state
    local_res = get_recipe(local).fn(base, rng, **params)
    if (
        cap is not None
        and local in MASK_RECIPES
        and params.get("region") is None
        and local_res.meta["area_frac"] > 1.05 * cap
    ):  # the object above the cap gives way to an ellipse
        rng.bit_generator.state = state
        local_res = get_recipe(local).fn(base, rng, **{**params, "region": "ellipse"})
    return local_res, h_px


def _sample_cells(flag: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Nearest-cell sample of a (g, g) flag at normalized points; False outside."""
    g = flag.shape[0]
    ix, iy = native_index(xy[..., 0], g), native_index(xy[..., 1], g)
    ok = (ix >= 0) & (iy >= 0)
    out = np.zeros(xy.shape[:-1], dtype=bool)
    out[ok] = flag[iy[ok], ix[ok]]
    return out


def _expected_ab(local: Truth, hn: np.ndarray):
    """The A->B target of the composed pair written out from the local truth and the true
    homography (targets.py's rule, without a fit). Returns violated, ignore and the cells
    too close to a decision edge to compare (residual at the cut or at the band's lower
    edge to 1e-4 ref-px, or a point within 1e-9 of the frame edge)."""
    c = cell_centers(GRID)
    pred = apply_homography(hn, c)
    m = local.match_ab
    fin = np.isfinite(m).all(-1)
    moved_to = np.full_like(m, np.nan)
    moved_to[fin] = apply_homography(hn, m[fin])
    lands = in_frame(moved_to)
    unknown = (
        np.zeros(fin.shape, dtype=bool) if local.unknown_ab is None else local.unknown_ab.copy()
    )
    has = fin & lands & ~unknown
    resid = np.full(fin.shape, np.nan)
    resid[has] = np.linalg.norm(moved_to[has] - pred[has], axis=-1) * REFPX
    with np.errstate(invalid="ignore"):
        moved = has & (resid >= CUT_REFPX)
        band = has & (resid > FLOAT_TOL_REFPX) & ~moved
        near = has & ((np.abs(resid - CUT_REFPX) < 1e-4) | (np.abs(resid - FLOAT_TOL_REFPX) < 1e-6))
    none = ~(fin & lands) & ~unknown
    leaves = none & ~in_frame(pred)
    with np.errstate(invalid="ignore"):
        edge = (np.abs(np.abs(pred) - 1.0) < 1e-9).any(-1) | (
            np.abs(np.abs(moved_to) - 1.0) < 1e-9
        ).any(-1)
    return moved | (none & ~leaves), unknown | band | leaves, near | edge


# golden hashes of what existed before (recorded before any code of this change)


def _example_hash(ex) -> str:
    h = hashlib.sha256()
    for arr in (ex.image_b, ex.target_ab.as_uint8(), ex.target_ba.as_uint8()):
        h.update(np.ascontiguousarray(arr).tobytes())
    h.update(json.dumps(ex.meta, sort_keys=True, default=repr).encode("utf-8"))
    return h.hexdigest()


def _recipe_cases() -> list[tuple[str, bool, int]]:
    cases = [(r, True, s) for r in (*EXISTING, "identity", "relight") for s in (3, 11)]
    return cases + [(r, False, 5) for r in MASK_RECIPES]


def recipe_hashes(tmp_path: Path) -> dict[str, str]:
    excl = _excl(tmp_path)
    out = {}
    for recipe, objects, seed in _recipe_cases():
        ex = build_example(_Source(objects), "s1/0", recipe, seed=seed, exclusions=excl)
        out[f"{recipe}/objects={objects}/seed={seed}"] = _example_hash(ex)
    return out


def _existing_plans() -> dict[str, list]:
    import scorer_build_cache as cli
    from gconbench.scorer import plans as pl

    src = _PlanSource()

    def scaled(counts, k):
        return {r: max(1, round(v * k)) for r, v in counts.items()}

    return {
        "train": pl.train_plan(src, cli.TRAIN_COUNTS, seed=0),
        "val": pl.train_plan(src, scaled(cli.TRAIN_COUNTS, 0.05), seed=0),
        "train_displace": pl.train_plan(src, cli.DISPLACE_COUNTS, seed=0),
        "train_mask": pl.train_plan(src, cli.MASK_COUNTS, seed=0),
        "train_real_multilum": pl.train_plan(src, pl.REAL_TRAIN_COUNTS["multilum"], seed=0),
        "train_real_holicity": pl.train_plan(src, pl.REAL_TRAIN_COUNTS["holicity"], seed=0),
        "train_content": pl.content_plan(src, pl.CONTENT_TRAIN_COUNTS, seed=20),
        "train_relights": pl.train_plan(src, pl.REAL_RELIGHT_COUNTS["multilum"], seed=19),
        "train_camera": pl.camera_plan(src, pl.CAMERA_COUNTS["scannetpp"], seed=0),
        "heldout": pl.heldout_plan(src, frames_per_scene=3, seed=0),
        "heldout_mask": pl.heldout_plan(
            src, frames_per_scene=3, seed=0, recipes=pl.HELDOUT_MASK_RECIPES
        ),
        "heldout_displace": pl.heldout_displacement_plan(src, frames_per_scene=3, seed=0),
        "heldout_weak": pl.heldout_weak_plan(src, frames_per_scene=2, seed=0),
        "dev_camera": pl.every_item_plan(src),
    }


def plan_hashes() -> dict[str, str]:
    return {
        k: hashlib.sha256(json.dumps(v, sort_keys=True).encode("utf-8")).hexdigest()
        for k, v in _existing_plans().items()
    }


GOLDEN_RECIPES: dict[str, str] = {
    "add_rect/objects=True/seed=3": "49567256bcd6347515cf2d8e5d2621897509e19633824e3b9f1e27bf8f081020",
    "add_rect/objects=True/seed=11": "4cef3ca9b58bd3c94b5ae491ca8907c057830a7a05990c6a9b86250ade3ff249",
    "add_seamless/objects=True/seed=3": "2cdbb5233bf59f836673e05c3a3de5be327a13038a8b5a6df8a54611fdb4a2af",
    "add_seamless/objects=True/seed=11": "958a76616100325ca7aa75f1c57f7e11d871d44f0b2ee7ec8830d590786fcccf",
    "remove/objects=True/seed=3": "dc9cd9947b07d7c17c670e76d8d5d4ff0f782dc23b70fda3a856192c04cf925d",
    "remove/objects=True/seed=11": "6a09aff2b86110934411b9b1277f567ca5c920a758efb27f9410cfa90fabcbcc",
    "duplicate/objects=True/seed=3": "8caa0d4fb3a572b89fc3899391e155fd1429271bee2f6c5025866e8ef8d34c20",
    "duplicate/objects=True/seed=11": "45a53baf38fcad6a9bcf4f7e28a09ba7ce1bb4e85ebb67ea54cb12d5a47b19a4",
    "move/objects=True/seed=3": "271734a90e6d4d0c6a1e2cf3c675a6f245fb761ed9a6769c89fb164cda3cd307",
    "move/objects=True/seed=11": "10808ee7ed3146f6b99afd97e77dc079535eb3d8780cc7efa1a05a8ed8e0a61a",
    "stretch/objects=True/seed=3": "802f47bb9cfa84a2b4b8dda32f890d10b63fea9f14eab15abee1ecbc1191376c",
    "stretch/objects=True/seed=11": "f4639b9958ff0fc809255b405922250ad32766183e66916a63f215d86d781fcf",
    "bend/objects=True/seed=3": "4102d5bec120b0bf11361c3452e6210fdca83368179c42e09c89ba205abc6420",
    "bend/objects=True/seed=11": "bb41af38a1a0571dc2137a32fda7d6491917e82db0ada94c3867e5ffffcdb278",
    "wp_shift/objects=True/seed=3": "57947840123b436997e85be82025cb8b7b9eb7d2c038f8aa50e334fca5f28be9",
    "wp_shift/objects=True/seed=11": "b4760961111dafb0120398388475d5e17da1320bea58a4bc989caf03806d3053",
    "wp_zoom/objects=True/seed=3": "14b0979399f43e8dbd81f77721afd64926343a2f1a1bca3b7134232f3cac9ec4",
    "wp_zoom/objects=True/seed=11": "d5ca782a32ad54b8ac6a08dd3f0ccfbc9433a456310c14af99b28f4439f77f1a",
    "wp_rotate/objects=True/seed=3": "d8637f3286e6b4734475cf9bcbd91c15bb03acdf75432d4ac1687518d8684276",
    "wp_rotate/objects=True/seed=11": "5cd6b91aa99a355ed6803393960fc8ca6c77ec5ddadf7ccc8ac81fe692e356c2",
    "wp_tilt/objects=True/seed=3": "8334078c64988d3ea076a524bfd60b0a5f734831af3f529c33c5e6fa560ccfdd",
    "wp_tilt/objects=True/seed=11": "f26fe400e7dc982aac67a413408672a1a481887565b3474fd30318dac12fbd35",
    "identity/objects=True/seed=3": "8cf3be372b82a391dd7496bcdfc8b96c72e9411db18f1f2387db57f93ced0276",
    "identity/objects=True/seed=11": "8cf3be372b82a391dd7496bcdfc8b96c72e9411db18f1f2387db57f93ced0276",
    "relight/objects=True/seed=3": "6640022caaa9984997bb7f16268b49fedc85f272cec4fe2bbf66f14331ce8d49",
    "relight/objects=True/seed=11": "3aed25d5abf8f3431078a5cd22738b5214f093dcce9c5f63b901f665750c8835",
    "remove/objects=False/seed=5": "09b7b2475564d33f2934642340ff76d94d96f52a06557c76833f1b573f5c8603",
    "duplicate/objects=False/seed=5": "83bd04d9a4075633e426faa1ce3ccf9c0dde0ffbf90bdcab7d457569622c1c03",
    "move/objects=False/seed=5": "1ead33b13170452c5c90ba26cdd672475d95a844186e15d396519a862ff141ff",
}
GOLDEN_PLANS: dict[str, str] = {
    "train": "01b683a5c14bbf0058a4bbc910d39deea0260b04dc03d3ebfafb598794be7eb9",
    "val": "a8eb0f0a5972992870f0f8038d0d584f147f69f0f76d4869bc582aec17d5d114",
    "train_displace": "cb01d664c373e8ab5838a3c7d6a2b6e8083031baec31112aec9ff4547ac23ca2",
    "train_mask": "3bf5effa5ec52d845b26ba3d00ed2df1af1dded3d756bb520106cb4a42c814f9",
    "train_real_multilum": "b602c5366c8fe1e3c2571a9694d1c88e034ae742081fb8ee897a8fcfc072b686",
    "train_real_holicity": "bdbc60e1cbdc348c7876f8b7044067872c14592f0d8b79d18ec0f308b76846ae",
    "train_content": "31c7ed9eb4bfbee6b9b543f83c55e72cc488faeba4f3f07e5db7f43d07a29ed8",
    "train_relights": "663cfef4d55dc753c67551cc1cc3b9a2744a5f6640ef2248912f056b78b92599",
    "train_camera": "b95547912d2c0916b9c7c50d7f980ee353789cbae18021638830ac2a1c7d9f87",
    "heldout": "2537d00dbf6f0b1f0592f8bf562a43426b30e5211fe9ad3ddbe0a252497b48ad",
    "heldout_mask": "0b75b916d6829fd26feb3c3fb20818470097d6157a4d207537b2e77787c00f60",
    "heldout_displace": "e9830bf72d07c26e08819a8dfa8ae14baf78d358d4c439410e14c6a88895c9d9",
    "heldout_weak": "e026244c9edaaf05fac425570ecb93520a9bc4c5e96ceb8c1e9fb3c83cef68ff",
    "dev_camera": "d09f9d4f25a48563d7cf4391175cb17fe44d6ef79396a92918824b765aaa975a",
}


def test_existing_recipes_are_byte_equal(tmp_path):
    assert recipe_hashes(tmp_path) == GOLDEN_RECIPES


def test_existing_plans_are_byte_equal():
    assert plan_hashes() == GOLDEN_PLANS


# registration


def test_28_composed_recipes_with_the_local_violation_type(comp):
    names = [n for n in recipe_names() if "+" in n]
    assert sorted(names) == sorted(COMPOSED)
    for loc in LOCALS:
        for kind in KINDS:
            assert get_recipe(f"{loc}+{kind}").violation == get_recipe(loc).violation
    assert {get_recipe(n).violation for n in COMPOSED} == {
        "add",
        "remove",
        "duplicate",
        "move",
        "stretch",
        "bend",
    }


def test_the_hard_coded_table_is_the_registry(comp):
    assert set(comp.LOCAL_RECIPES) == set(LOCALS)
    assert tuple(comp.WP_KINDS) == KINDS
    for name, (fn, violation) in comp.LOCAL_RECIPES.items():
        assert get_recipe(name).fn is fn
        assert get_recipe(name).violation == violation


def test_a_built_example_is_not_marked_whole_picture(tmp_path, comp):
    ex = build_example(
        _Source(), "s1/0", "stretch+shift", seed=1, params={}, exclusions=_excl(tmp_path)
    )
    assert ex.violation == "stretch"
    assert "whole_picture" not in ex.meta
    for key in ("wp_kind", "wp_size", "wp_homography_norm", "wp_move_refpx", "wp_params"):
        assert key in ex.meta
    assert ex.meta["wp_kind"] == "shift" and ex.meta["wp_size"] in ("own", "large")
    assert ex.meta["twin"] is False
    assert ex.meta["wp_move_refpx"] == pytest.approx(mean_move_refpx(_hn(ex.meta)), rel=1e-12)
    json.dumps(ex.meta)  # json-serialisable, as the cache record needs


# the recipe is the composition


@pytest.mark.parametrize("name", COMPOSED)
def test_composed_equals_the_local_result_moved_by_the_homography(comp, name):
    loc, kind = name.split("+")
    base = _Source(objects=True).load("s1/0")
    seed = 1000 + COMPOSED.index(name)
    res = get_recipe(name).fn(base, np.random.default_rng(seed))
    local, h_px = _by_hand(comp, loc, kind, base, np.random.default_rng(seed))
    move = homography_move(h_px)
    assert np.array_equal(res.image_b, render(local.image_b, move, cv2.BORDER_CONSTANT))
    assert _truth_equal(res.truth, move_truth(local.truth, move, W, H))
    assert np.array_equal(_hn(res.meta), normalized_homography(h_px, W, H))
    for k, v in local.meta.items():  # the local meta is kept as it is
        assert res.meta[k] == v
    # the order: A->B is H after the local move
    c = cell_centers(GRID)
    m = local.truth.match_ab
    fin = np.isfinite(m).all(-1)
    want = apply_homography(_hn(res.meta), m[fin])
    keep = in_frame(want)
    assert np.abs(res.truth.match_ab[fin][keep] - want[keep]).max() < 1e-12
    assert c.shape == m.shape


# targets

TARGET_CASES = (
    ("add_rect+shift", {}),
    ("add_seamless+zoom", {}),
    ("remove+tilt", {}),
    ("duplicate+rotate", {}),
    ("move+shift", {"distance_refpx": 8.0}),
    ("stretch+zoom", {"peak": 8.0}),
    ("bend+rotate", {"peak": 8.0}),
    ("stretch+tilt", {"peak": 16.0, "wp_size": "large"}),
    ("remove+zoom", {"wp_size": "large"}),
)


def _composed_and_local(comp, name, seed, objects=False, **params):
    loc, kind = name.split("+")
    base = _Source(objects=objects).load("s1/0")
    res = get_recipe(name).fn(base, np.random.default_rng(seed), **params)
    local, _ = _by_hand(comp, loc, kind, base, np.random.default_rng(seed), **params)
    return res, local


def _check_targets(res, local) -> None:
    hn = _hn(res.meta)
    tab = direction_target(res.truth.match_ab, res.truth.unknown_ab)
    tba = direction_target(res.truth.match_ba, res.truth.unknown_ba)
    # the fit recovers the homography in both directions
    assert np.abs(tab.homography - hn).max() < 1e-8
    assert np.abs(tba.homography - _inv(hn)).max() < 1e-8
    # A->B: the local region carried by H, written out from the local truth
    v, ign, skip = _expected_ab(local.truth, hn)
    assert v.any()
    assert np.array_equal(tab.violated & ~skip, v & ~skip)
    assert np.array_equal(tab.ignore & ~skip, ign & ~skip)
    # B->A: the local B->A set, sampled where H^-1 takes each cell of the new B
    lba = direction_target(local.truth.match_ba, local.truth.unknown_ba)
    src = apply_homography(_inv(hn), cell_centers(GRID))
    s = _sample_cells(lba.violated, src)
    k = np.ones((3, 3), np.uint8)
    dil = cv2.dilate(s.astype(np.uint8), k) > 0
    ero = cv2.erode(s.astype(np.uint8), k) > 0
    assert s.any()
    assert not (tba.violated & ~dil).any()
    assert not (ero & in_frame(src) & ~tba.violated).any()


@pytest.mark.parametrize("name,params", TARGET_CASES)
def test_targets_are_the_local_violation_carried_by_the_homography(comp, name, params):
    res, local = _composed_and_local(comp, name, 40 + TARGET_CASES.index((name, params)), **params)
    _check_targets(res, local)


def test_an_added_rectangle_is_violated_where_h_keeps_it_in_the_frame(comp):
    res, _ = _composed_and_local(comp, "add_rect+zoom", 7, wp_size="own")
    hn = _hn(res.meta)
    c = cell_centers(GRID)
    x0, y0, bw, bh = res.meta["box"]
    box = np.zeros((H, W), dtype=bool)
    box[y0 : y0 + bh, x0 : x0 + bw] = True
    tab = direction_target(res.truth.match_ab, res.truth.unknown_ab)
    inside = in_frame(apply_homography(hn, c))
    assert np.array_equal(tab.violated, sample_mask(box, c) & inside)
    assert np.array_equal(tab.ignore, ~inside)


WORST = (
    ("zoom 1.2", {"wp_size": "own", "wp_params": {"scale": 1.2}}),
    ("tilt 12 deg, focal 0.6", {"wp_size": "own", "wp_params": {"angle_deg": 12.0, "focal": 0.6}}),
    ("tilt, 40 ref-px", {"wp_size": "large", "wp_move": 40.0}),
)


@pytest.mark.parametrize("label,wp", WORST, ids=[w[0] for w in WORST])
@pytest.mark.parametrize("distance", [1.0, 8.0])
def test_worst_case_move_of_area_025_capped_keeps_the_fit_on_h(comp, label, wp, distance):
    kind = "zoom" if "zoom" in label else "tilt"
    rng = np.random.default_rng(3)
    h_px, _ = comp.draw_homography(
        rng, kind, W, H, size=wp["wp_size"], params=wp.get("wp_params"), move=wp.get("wp_move")
    )
    kept = comp.kept_share(normalized_homography(h_px, W, H))
    area = min(AREA_RANGE[1], comp.area_cap(kept))
    assert area < AREA_RANGE[1]  # the cap bites
    res, local = _composed_and_local(
        comp, f"move+{kind}", 3, area=area, distance_refpx=distance, relit=False, **wp
    )
    assert np.array_equal(_hn(res.meta), normalized_homography(h_px, W, H))
    assert res.meta["area_frac"] > 0.6 * area
    _check_targets(res, local)


# bounds of the draws


@pytest.mark.parametrize("kind", KINDS)
def test_the_area_cap_holds(comp, kind):
    for seed in range(12):
        rng = np.random.default_rng(seed)
        res = get_recipe(f"stretch+{kind}").fn(_Source().load("s1/0"), rng, peak=4.0)
        m = res.meta
        kept = comp.kept_share(_hn(m))
        assert m["wp_kept"] == pytest.approx(kept)
        cap = min(0.20, 0.30 * kept)
        assert m["area_cap"] == pytest.approx(cap)
        assert m["area"] == pytest.approx(min(m["area_drawn"], cap))
        assert AREA_RANGE[0] <= m["area_drawn"] <= AREA_RANGE[1]
        assert m["area"] <= 0.20 + 1e-12
    # the ellipse region of a mask recipe takes about the capped area
    for seed in range(6):
        res = get_recipe(f"remove+{kind}").fn(_Source().load("s1/0"), np.random.default_rng(seed))
        assert res.meta["area_frac"] <= 1.1 * res.meta["area_cap"]
    # a pinned area is not capped
    res = get_recipe(f"bend+{kind}").fn(_Source().load("s1/0"), np.random.default_rng(0), area=0.24)
    assert res.meta["area"] == 0.24 and "area_cap" not in res.meta


def _square_object_base(frac: float) -> Base:
    """A base whose only object candidate is a centred square of ``frac`` of the frame
    (the background is the largest instance and never a candidate)."""
    a = _image(1)
    inst = np.zeros((H, W), np.int32)
    sw, sh = round(math.sqrt(frac) * W), round(math.sqrt(frac) * H)
    inst[(H - sh) // 2 : (H - sh) // 2 + sh, (W - sw) // 2 : (W - sw) // 2 + sw] = 1
    return Base("hypersim", "s1", "s1/0", a, a.copy(), Truth.identity(), objects=lambda: inst)


@pytest.mark.parametrize("local", MASK_RECIPES)
def test_an_object_above_the_cap_gives_way_to_an_ellipse_of_the_capped_area(comp, local):
    # Found while writing this module: the object pick takes an instance up to a factor 2
    # (objects.AREA_TOL) from the drawn area, so the cap alone did not bound the region,
    # and a centred 25 % square moved 1 or 8 ref-px under a zoom of 1.2 pulled the fit.
    base = _square_object_base(0.25)
    wp = {"wp_size": "own", "wp_params": {"scale": 1.2}}
    extra = {"distance_refpx": 8.0} if local == "move" else {}
    fell_back = 0
    for seed in range(4):
        res = get_recipe(f"{local}+zoom").fn(
            base, np.random.default_rng(seed), relit=False, **extra, **wp
        )
        cap = res.meta["area_cap"]
        assert res.meta["area_frac"] <= 1.05 * cap
        if "region_fallback" in res.meta:
            assert res.meta["region_fallback"] == "object above the area cap"
            assert res.meta["region"] == "ellipse"
            fell_back += 1
        if local == "move":
            hn = _hn(res.meta)
            tab = direction_target(res.truth.match_ab, res.truth.unknown_ab)
            assert np.abs(tab.homography - hn).max() < 1e-8
    # the square can be erased and moved; a copy of it never fits beside it, so duplicate
    # takes an ellipse by itself (objects.pick_region)
    assert fell_back == (0 if local == "duplicate" else 4)
    # a region pinned by the caller, or an area pinned by the caller, is left as it is
    res = get_recipe("move+zoom").fn(
        base, np.random.default_rng(0), relit=False, region="object", **wp
    )
    assert res.meta["region"] == "object" and res.meta["area_frac"] > 0.24
    res = get_recipe("move+zoom").fn(base, np.random.default_rng(0), relit=False, area=0.2, **wp)
    assert res.meta["region"] == "object" and "region_fallback" not in res.meta


def test_kept_share_is_the_smaller_in_frame_share(comp):
    c = cell_centers(GRID)
    hn = np.array([[1.2, 0.0, 0.0], [0.0, 1.2, 0.0], [0.0, 0.0, 1.0]])
    want = min(
        in_frame(apply_homography(hn, c)).mean(), in_frame(apply_homography(_inv(hn), c)).mean()
    )
    assert comp.kept_share(hn) == pytest.approx(want, abs=1e-15)
    assert comp.kept_share(hn) < 0.75
    assert comp.kept_share(np.eye(3)) == 1.0
    assert comp.area_cap(1.0) == 0.20 and comp.area_cap(0.5) == pytest.approx(0.15)


@pytest.mark.parametrize("kind", KINDS)
def test_large_moves_lie_in_3_to_40_ref_px(comp, kind):
    for seed in range(8):
        h_px, m = comp.draw_homography(np.random.default_rng(seed), kind, W, H, size="large")
        mv = mean_move_refpx(normalized_homography(h_px, W, H))
        assert 3.0 - 1e-9 <= mv <= 40.0 + 1e-9
        assert mv == pytest.approx(m["wp_move_target"], rel=1e-9)
        assert m["wp_move_refpx"] == pytest.approx(mv, rel=1e-12)
    h_px, m = comp.draw_homography(np.random.default_rng(0), kind, W, H, size="large", move=40.0)
    assert mean_move_refpx(normalized_homography(h_px, W, H)) == pytest.approx(40.0, rel=1e-9)
    with pytest.raises(ValueError):
        comp.draw_homography(np.random.default_rng(0), kind, W, H, size="own", move=10.0)


@pytest.mark.parametrize("kind", KINDS)
def test_own_size_repeats_the_whole_picture_recipe_draws(comp, kind):
    base = _Source().load("s1/0")
    for seed in range(5):
        ref = get_recipe(f"wp_{kind}").fn(
            base, np.random.default_rng(seed), relit=False, relight_seed=0
        )
        twin = get_recipe(f"stretch+{kind}").fn(
            base, np.random.default_rng(seed), twin=True, wp_size="own", relit=False, relight_seed=0
        )
        assert twin.meta["wp_homography_norm"] == ref.meta["homography_norm"]
        assert twin.meta["wp_move_refpx"] == ref.meta["move_refpx"]
        assert np.array_equal(twin.image_b, ref.image_b)
        assert _truth_equal(twin.truth, ref.truth)


def test_size_is_own_or_large_with_p_one_half(comp):
    sizes = Counter(
        comp.draw_homography(np.random.default_rng(s), "shift", W, H)[1]["wp_size"]
        for s in range(400)
    )
    assert set(sizes) == {"own", "large"}
    assert 0.42 <= sizes["large"] / 400 <= 0.58


def test_a_wp_seed_draws_the_homography_from_its_own_generator(comp):
    base = _Source().load("s1/0")
    a = get_recipe("move+rotate").fn(base, np.random.default_rng(1), wp_seed=77, relit=False)
    b = get_recipe("move+rotate").fn(base, np.random.default_rng(2), wp_seed=77, relit=False)
    c = get_recipe("move+rotate").fn(base, np.random.default_rng(1), wp_seed=78, relit=False)
    assert a.meta["wp_homography_norm"] == b.meta["wp_homography_norm"]
    assert a.meta["wp_homography_norm"] != c.meta["wp_homography_norm"]


# twin


@pytest.mark.parametrize("name", [f"{loc}+{k}" for loc, k in zip(LOCALS, KINDS * 2, strict=False)])
def test_twin_is_the_same_frame_and_move_without_the_violation(comp, name):
    loc, kind = name.split("+")
    base = _Source(objects=True).load("s1/0")
    seed = 500 + LOCALS.index(loc)
    res = get_recipe(name).fn(base, np.random.default_rng(seed))
    twin = get_recipe(name).fn(base, np.random.default_rng(seed), twin=True)
    assert twin.meta["twin"] is True and res.meta["twin"] is False
    assert twin.meta["wp_homography_norm"] == res.meta["wp_homography_norm"]
    assert twin.meta["relit"] == res.meta["relit"]
    assert twin.meta["relight_seed"] == res.meta["relight_seed"]
    assert "whole_picture" not in twin.meta
    hn = _hn(twin.meta)
    # B: the start image of the local recipe, moved by H
    start = base.relit_image(twin.meta["relight_seed"]) if twin.meta["relit"] else base.image_b
    n = px_matrix(W, H)
    h_px = n @ hn @ np.linalg.inv(n)
    move = homography_move(h_px / h_px[2, 2])
    assert np.array_equal(twin.image_b, render(start, move, cv2.BORDER_CONSTANT))
    # the composed B differs from it only where the local recipe changed the start image
    local, _ = _by_hand(comp, loc, kind, base, np.random.default_rng(seed))
    changed = (local.image_b != start).any(-1).astype(np.float32)
    reach = cv2.dilate((render(changed, move) > 0).astype(np.uint8), np.ones((3, 3), np.uint8))
    diff = (res.image_b != twin.image_b).any(-1)
    assert diff.any() and not (diff & (reach == 0)).any()
    # empty local target, the same homography
    for t, want in (
        (direction_target(twin.truth.match_ab, twin.truth.unknown_ab), hn),
        (direction_target(twin.truth.match_ba, twin.truth.unknown_ba), _inv(hn)),
    ):
        assert not t.violated.any()
        assert np.abs(t.homography - want).max() < 1e-8


# plans


def test_composed_train_counts():
    from gconbench.scorer import plans as pl

    assert tuple(pl.COMPOSED_RECIPES) == COMPOSED
    assert set(pl.COMPOSED_RECIPES) == {n for n in recipe_names() if "+" in n}
    want = {"hypersim": 100, "multilum": 50, "holicity": 50}
    assert set(pl.COMPOSED_TRAIN_COUNTS) == set(want)
    for src, n in want.items():
        assert pl.COMPOSED_TRAIN_COUNTS[src] == {r: n for r in COMPOSED}
    assert sum(pl.COMPOSED_TRAIN_COUNTS["hypersim"].values()) == 2800
    assert sum(pl.COMPOSED_TRAIN_COUNTS["multilum"].values()) == 1400
    assert sum(pl.COMPOSED_TRAIN_COUNTS["holicity"].values()) == 1400


def test_dev_composed_plan_pairs_each_violation_with_its_twin(tmp_path):
    from gconbench.scorer import plans as pl

    assert pl.DEV_COMPOSED_COUNTS == {"hypersim": 420, "multilum": 210, "holicity": 210}
    assert pl.DEV_COMPOSED_SPLITS == {"hypersim": "dev", "multilum": "dev", "holicity": "val"}
    src = _PlanSource()
    plan = pl.dev_composed_plan(src, 61, frames_per_scene=2, seed=0)
    assert plan == pl.dev_composed_plan(src, 61, frames_per_scene=2, seed=0)
    assert len(plan) == 122
    held = pl.heldout_plan(src, frames_per_scene=2, seed=0)
    rs = {e["item"]: e["params"]["relight_seed"] for e in held if e["recipe"] == "relight"}
    comp_e, twins = plan[0::2], plan[1::2]
    for e, t in zip(comp_e, twins, strict=True):
        assert "twin" not in e["params"] and t["params"] == {**e["params"], "twin": True}
        assert (t["item"], t["recipe"], t["seed"]) == (e["item"], e["recipe"], e["seed"])
        assert e["item"] in rs and e["params"]["relight_seed"] == rs[e["item"]]
        assert isinstance(e["params"]["wp_seed"], int)
    by = Counter(e["recipe"] for e in comp_e)
    assert set(by) <= set(COMPOSED) and max(by.values()) - min(by.values()) <= 1
    assert len(by) == 28
    assert {e["params"]["relit"] for e in comp_e} == {False, True}
    keys = {
        json.dumps([e["item"], e["recipe"], e["seed"], e["params"]], sort_keys=True) for e in plan
    }
    assert len(keys) == len(plan)
    # a pair and its twin built from the plan: same frame and move, the twin's target empty
    excl = _excl(tmp_path)
    for e, t in list(zip(comp_e, twins, strict=True))[:3]:
        a = build_example(src, e["item"], e["recipe"], e["seed"], e["params"], exclusions=excl)
        b = build_example(src, t["item"], t["recipe"], t["seed"], t["params"], exclusions=excl)
        assert a.meta["wp_homography_norm"] == b.meta["wp_homography_norm"]
        assert a.meta["relit"] == b.meta["relit"] == e["params"]["relit"]
        assert a.target_ab.violated.any() or a.target_ba.violated.any()
        assert not b.target_ab.violated.any() and not b.target_ba.violated.any()


def _cli(monkeypatch, tmp_path, *args):
    """Run the cache CLI on the stub source up to the matcher load; return plan.json."""
    import scorer_build_cache as cli

    class _StopError(Exception):
        pass

    def stop(*a, **k):
        raise _StopError

    monkeypatch.setattr(cli, "get_source", lambda name: lambda split: _PlanSource())
    monkeypatch.setattr(cli, "runs_path", lambda p: tmp_path / p)
    monkeypatch.setattr(cli, "load_matcher", stop)
    with pytest.raises(_StopError):
        cli.main([*args, "--out", "c", "--device", "cpu"])
    return json.loads((tmp_path / "c" / "plan.json").read_text(encoding="utf-8"))


def test_cache_cli_draws_the_composed_plans(monkeypatch, tmp_path):
    import scorer_build_cache as cli
    from gconbench.scorer import plans as pl

    # a fit audit without a pair above the tolerance (the audit has tests of its own below)
    clean = lambda out, plan: [None if e["params"].get("twin") else (0.0, 0.0) for e in plan]  # noqa: E731
    monkeypatch.setattr(cli, "load_fit_audit", clean)

    got = _cli(
        monkeypatch, tmp_path, "--plan", "train_composed", "--split", "train", "--seed", "21"
    )
    assert got["plan"] == pl.train_plan(
        _PlanSource(), pl.COMPOSED_TRAIN_COUNTS["hypersim"], seed=21
    )
    assert got["counts"] == pl.COMPOSED_TRAIN_COUNTS["hypersim"]
    (tmp_path / "c" / "plan.json").unlink()
    got = _cli(
        monkeypatch,
        tmp_path,
        "--plan",
        "train_composed",
        "--split",
        "val",
        "--seed",
        "21",
        "--n-scale",
        "0.05",
    )
    assert len(got["plan"]) == 28 * 5
    (tmp_path / "c" / "plan.json").unlink()
    got = _cli(
        monkeypatch, tmp_path, "--plan", "dev_composed", "--split", "dev", "--frames-per-scene", "2"
    )
    assert got["plan"] == pl.dev_composed_plan(_PlanSource(), 420, frames_per_scene=2, seed=0)


def test_cache_cli_refuses_composed_plans_off_their_rules():
    import scorer_build_cache as cli

    def run(*args: str) -> None:
        cli.main([*args, "--out", "scorer/cache/never_written", "--device", "cpu"])

    with pytest.raises(SystemExit, match="plan seed of its own"):
        run("--plan", "train_composed", "--source", "hypersim", "--split", "train")
    with pytest.raises(SystemExit, match="train_composed has counts"):
        run("--plan", "train_composed", "--source", "scannetpp", "--split", "train", "--seed", "21")
    with pytest.raises(SystemExit, match="reads the"):
        run("--plan", "train_composed", "--source", "hypersim", "--split", "dev", "--seed", "21")
    with pytest.raises(SystemExit, match="dev_composed has counts"):
        run("--plan", "dev_composed", "--source", "scannetpp", "--split", "dev")
    with pytest.raises(SystemExit, match="dev_composed on hypersim reads the dev split"):
        run("--plan", "dev_composed", "--source", "hypersim", "--split", "train")
    with pytest.raises(SystemExit, match="dev_composed on holicity reads the val split"):
        run("--plan", "dev_composed", "--source", "holicity", "--split", "train")


# Paired controls
# (1) the record of a twin carries no violation; (2) a composed pair whose target fit does
# not lie on the drawn move is dropped with its twin before any matching, counted and recorded.


def test_a_twin_has_no_violation_and_every_other_pair_keeps_its_recipes(tmp_path):
    excl = _excl(tmp_path)
    src = _Source(objects=True)
    for name in ("add_rect+shift", "move+tilt", "stretch+zoom"):
        p = {"wp_seed": 9}
        pair = build_example(src, "s1/0", name, seed=4, params=p, exclusions=excl)
        twin = build_example(src, "s1/0", name, seed=4, params={**p, "twin": True}, exclusions=excl)
        assert pair.violation and pair.violation == get_recipe(name).violation
        assert twin.meta["twin"] is True and twin.violation is None
    for recipe, objects, seed in _recipe_cases():  # what existed before keeps its label
        ex = build_example(_Source(objects), "s1/0", recipe, seed=seed, exclusions=excl)
        assert ex.violation == get_recipe(recipe).violation


def test_fit_deviation_is_the_mean_distance_of_two_homographies_in_ref_px(comp):
    shift = np.eye(3)
    shift[0, 2] = 0.01
    assert comp.FIT_TOL_REFPX == 0.01
    assert comp.fit_deviation_refpx(np.eye(3), np.eye(3)) == 0.0
    assert comp.fit_deviation_refpx(shift, np.eye(3)) == pytest.approx(0.01 * REFPX, rel=1e-12)
    assert comp.fit_deviation_refpx(np.eye(3), shift) == pytest.approx(0.01 * REFPX, rel=1e-12)


@pytest.mark.parametrize("name", ["add_rect+shift", "bend+rotate", "move+tilt", "remove+zoom"])
def test_the_fit_of_a_capped_pair_and_of_its_twin_lies_on_the_drawn_move(tmp_path, comp, name):
    excl = _excl(tmp_path)
    for twin in (False, True):
        params = {"wp_seed": 31, **({"twin": True} if twin else {})}
        ex = build_example(_Source(objects=True), "s1/0", name, 2, params, exclusions=excl)
        dev = comp.fit_deviations(ex.meta, ex.target_ab, ex.target_ba)
        assert len(dev) == 2 and max(dev) < 1e-6
        hn = _hn(ex.meta)  # A->B against H, B->A against H^-1
        want = (
            comp.fit_deviation_refpx(ex.target_ab.homography, hn),
            comp.fit_deviation_refpx(ex.target_ba.homography, _inv(hn)),
        )
        assert dev == pytest.approx(want, abs=1e-9)


def test_a_fit_that_left_the_drawn_move_is_seen(tmp_path, comp):
    from types import SimpleNamespace

    ex = build_example(
        _Source(), "s1/0", "add_rect+shift", 2, {"wp_seed": 31}, exclusions=_excl(tmp_path)
    )
    pulled = np.array(ex.target_ab.homography, dtype=np.float64)
    pulled[0, 2] += 0.05 / REFPX  # the fit 0.05 ref-px off the drawn move
    dev = comp.fit_deviations(ex.meta, SimpleNamespace(homography=pulled), ex.target_ba)
    assert dev[0] == pytest.approx(0.05, abs=1e-6) and dev[1] < 1e-6
    assert dev[0] > comp.FIT_TOL_REFPX
    lost = comp.fit_deviations(ex.meta, SimpleNamespace(homography=np.eye(3)), ex.target_ba)
    assert lost[0] == pytest.approx(ex.meta["wp_move_refpx"], rel=1e-9)  # no fit: eye(3)


def _entry(i: int, twin: bool = False, recipe: str = "add_rect+shift") -> dict:
    p = {"relit": False, "relight_seed": 1, "wp_seed": i}
    return {
        "item": f"s/{i}",
        "recipe": recipe,
        "seed": 0,
        "params": {**p, "twin": True} if twin else p,
    }


def test_composed_fit_filter_drops_a_pair_above_the_tolerance_with_its_twin():
    from gconbench.scorer import plans as pl

    plan = [_entry(i, t) for i in range(4) for t in (False, True)]
    devs = [(0.0, 1e-9), None, (0.5, 0.0), None, (0.0, float("nan")), None, (0.01, 0.01), None]
    kept, dropped = pl.composed_fit_filter(plan, devs, tol=0.01)
    assert kept == [plan[0], plan[1], plan[6], plan[7]]  # at the tolerance is kept
    assert [d["index"] for d in dropped] == [2, 3, 4, 5]
    assert [d["reason"] for d in dropped] == ["fit", "twin of a dropped pair"] * 2
    assert dropped[0]["fit_dev_refpx"] == [0.5, 0.0] and dropped[1]["fit_dev_refpx"] is None
    assert dropped[0]["item"] == "s/1" and dropped[0]["params"] == plan[2]["params"]
    # a training plan has no twins: only the pair goes
    train = [_entry(i) for i in range(3)]
    kept, dropped = pl.composed_fit_filter(train, [(0.0, 0.0), (0.0, 0.02), (0.0, 0.0)], tol=0.01)
    assert kept == [train[0], train[2]] and [d["index"] for d in dropped] == [1]
    # nothing above the tolerance: the plan as it is
    assert pl.composed_fit_filter(train, [(0.0, 0.0)] * 3, tol=0.01) == (train, [])


def test_composed_fit_filter_refuses_a_plan_it_cannot_judge():
    from gconbench.scorer import plans as pl

    plan = [_entry(0), _entry(0, True)]
    with pytest.raises(ValueError, match="one deviation per plan entry"):
        pl.composed_fit_filter(plan, [(0.0, 0.0)], tol=0.01)
    with pytest.raises(ValueError, match="without a deviation"):
        pl.composed_fit_filter(plan, [None, None], tol=0.01)
    with pytest.raises(ValueError, match="twin without its pair"):
        pl.composed_fit_filter([_entry(1), _entry(0, True)], [(0.0, 0.0), None], tol=0.01)
    with pytest.raises(ValueError, match="not a composed recipe"):
        pl.composed_fit_filter(
            [{"item": "s/0", "recipe": "add_rect", "seed": 0, "params": {}}], [(0.0, 0.0)], 0.01
        )


DEV_ARGS = ("--plan", "dev_composed", "--split", "dev", "--frames-per-scene", "2", "--limit", "8")


def _audit(monkeypatch, tmp_path, *args, devs=None) -> dict:
    """Run the fit audit of the cache CLI on the stub source (in this process); return its file."""
    import scorer_build_cache as cli

    monkeypatch.setattr(cli, "get_source", lambda name: lambda split: _PlanSource())
    monkeypatch.setattr(cli, "runs_path", lambda p: tmp_path / p)
    if devs is not None:
        monkeypatch.setattr(cli, "fit_deviations", devs)
    assert cli.main([*args, "--out", "c", "--device", "cpu", "--fit-audit", "--workers", "0"]) == 0
    assert not (tmp_path / "c" / "plan.json").exists()  # an audit builds nothing
    return json.loads((tmp_path / "c" / "fit_audit.json").read_text(encoding="utf-8"))


def test_cache_cli_fit_audit_measures_every_composed_pair(monkeypatch, tmp_path, comp):
    from gconbench.scorer import plans as pl

    full = pl.dev_composed_plan(_PlanSource(), 420, frames_per_scene=2, seed=0)[:8]
    audit = _audit(monkeypatch, tmp_path, *DEV_ARGS)
    assert audit["tol_refpx"] == comp.FIT_TOL_REFPX and audit["n_plan"] == 8
    assert [r["index"] for r in audit["pairs"]] == [0, 2, 4, 6]  # the twins are not fitted
    for r in audit["pairs"]:
        e = full[r["index"]]
        ex = build_example(_PlanSource(), e["item"], e["recipe"], e["seed"], e["params"])
        assert r["fit_dev_refpx"] == list(comp.fit_deviations(ex.meta, ex.target_ab, ex.target_ba))
        assert r["violated_ab"] == float(ex.target_ab.violated.mean())
        assert r["violated_ba"] == float(ex.target_ba.violated.mean())
        assert r["recipe"] == e["recipe"]
    assert audit["n_dropped_pairs"] == sum(
        not max(r["fit_dev_refpx"]) <= comp.FIT_TOL_REFPX for r in audit["pairs"]
    )


def test_cache_cli_builds_a_composed_plan_only_behind_its_fit_audit(monkeypatch, tmp_path):
    from gconbench.scorer import plans as pl

    full = pl.dev_composed_plan(_PlanSource(), 420, frames_per_scene=2, seed=0)[:8]
    with pytest.raises(SystemExit, match="fit audit"):  # no audit: nothing is built
        _cli(monkeypatch, tmp_path, *DEV_ARGS)
    assert not (tmp_path / "c" / "plan.json").exists()
    calls = []

    def devs(meta, target_ab, target_ba):
        calls.append(meta["twin"])
        return (0.5, 0.0) if len(calls) == 3 else (1e-9, 0.0)

    audit = _audit(monkeypatch, tmp_path, *DEV_ARGS, devs=devs)
    assert calls == [False] * 4 and audit["n_dropped_pairs"] == 1
    got = _cli(monkeypatch, tmp_path, *DEV_ARGS)
    assert got["plan"] == full[:4] + full[6:]  # the third pair and its twin are gone
    assert got["n"] == 6 and got["n_planned"] == 8
    assert [d["index"] for d in got["dropped"]] == [4, 5]
    assert got["dropped"][0]["fit_dev_refpx"] == [0.5, 0.0]
    # an audit of another plan or of another tolerance is refused
    path = tmp_path / "c" / "fit_audit.json"
    (tmp_path / "c" / "plan.json").unlink()
    path.write_text(json.dumps({**audit, "plan_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(SystemExit, match="another plan"):
        _cli(monkeypatch, tmp_path, *DEV_ARGS)
    path.write_text(json.dumps({**audit, "tol_refpx": 0.02}), encoding="utf-8")
    with pytest.raises(SystemExit, match="another tolerance"):
        _cli(monkeypatch, tmp_path, *DEV_ARGS)
    assert not (tmp_path / "c" / "plan.json").exists()


def test_cache_cli_fit_audit_is_for_composed_plans_only():
    import scorer_build_cache as cli

    with pytest.raises(SystemExit, match="--fit-audit is for the composed plans"):
        cli.main(
            [
                "--plan",
                "heldout",
                "--split",
                "dev",
                "--out",
                "scorer/cache/never_written",
                "--device",
                "cpu",
                "--fit-audit",
            ]
        )


def test_the_build_records_the_fit_deviation_and_stops_on_a_pair_the_audit_missed(monkeypatch):
    import scorer_build_cache as cli

    params = {"wp_seed": 31}
    plan = [
        {"item": "s1/0", "recipe": "add_rect+shift", "seed": 2, "params": params},
        {"item": "s1/0", "recipe": "add_rect+shift", "seed": 2, "params": {**params, "twin": True}},
        {"item": "s1/0", "recipe": "add_rect", "seed": 2, "params": {}},
    ]
    ds = cli._Examples(_PlanSource(), plan)
    pair, twin, plain = ds[0]["record"], ds[1]["record"], ds[2]["record"]
    assert len(pair["fit_dev_refpx"]) == 2 and max(pair["fit_dev_refpx"]) < 1e-6
    assert pair["violation"] == get_recipe("add_rect").violation
    assert twin["violation"] is None and "fit_dev_refpx" not in twin
    assert "fit_dev_refpx" not in plain and plain["violation"] == pair["violation"]
    monkeypatch.setattr(cli, "fit_deviations", lambda *a: (0.0, 0.5))
    with pytest.raises(RuntimeError, match="fit tolerance"):
        ds[0]
    assert "fit_dev_refpx" not in ds[1]["record"]  # a twin is not fitted against anything


# the exact twin of every built composed pair, for the training
# (the composed head read pure moves as local; the training gets, for every composed pair,
# the same frame under the same move with the same start of B and no violation)


def _pair_records(tmp_path, n: int = 6) -> tuple[list[dict], list]:
    """Index records as the cache writes them, of composed pairs drawn the training way."""
    from gconbench.scorer import plans as pl

    src = _PlanSource()
    counts = {r: 1 for r in ("add_rect+shift", "move+tilt", "stretch+zoom", "remove+rotate")}
    plan = pl.train_plan(src, counts, seed=21)[:n]
    recs, exs = [], []
    for e in plan:
        ex = build_example(
            src, e["item"], e["recipe"], e["seed"], e["params"], exclusions=_excl(tmp_path)
        )
        exs.append(ex)
        recs.append(
            {
                "dataset": ex.dataset,
                "split": "train",
                "item": ex.item,
                "recipe": ex.recipe,
                "seed": ex.seed,
                "params": e["params"],
                "violation": ex.violation,
                "meta": json.loads(json.dumps(ex.meta, default=float)),  # as read from the index
            }
        )
    return recs, exs


def test_composed_twin_plan_gives_the_exact_twin_of_each_built_pair(tmp_path, comp):
    from gconbench.scorer import plans as pl

    recs, pairs = _pair_records(tmp_path)
    plan = pl.composed_twin_plan(recs)
    assert len(plan) == len(recs) and plan == pl.composed_twin_plan(recs)
    sizes = set()
    for e, r, pair in zip(plan, recs, pairs, strict=True):
        assert (e["item"], e["recipe"], e["seed"]) == (r["item"], r["recipe"], r["seed"])
        assert e["params"]["twin"] is True
        twin = build_example(
            _PlanSource(),
            e["item"],
            e["recipe"],
            e["seed"],
            e["params"],
            exclusions=_excl(tmp_path),
        )
        sizes.add(pair.meta["wp_size"])
        assert twin.meta["twin"] is True and twin.violation is None
        # the same move, to the last bit, whatever size the pair drew
        assert twin.meta["wp_homography_norm"] == pair.meta["wp_homography_norm"]
        assert twin.meta["wp_kind"] == pair.meta["wp_kind"]
        assert twin.meta["wp_move_refpx"] == pair.meta["wp_move_refpx"]
        # the same start of B
        assert twin.meta["relit"] == pair.meta["relit"]
        assert twin.meta["relight_seed"] == pair.meta["relight_seed"]
        # no violation, the fit on the move
        assert not twin.target_ab.violated.any() and not twin.target_ba.violated.any()
        assert np.abs(twin.target_ab.homography - _hn(pair.meta)).max() < 1e-8
        # the images differ only where the local recipe changed B (at most the capped region)
        diff = (twin.image_b != pair.image_b).any(-1)
        assert diff.mean() < 0.45
        assert twin.key != pair.key
    assert len(recs) >= 4


def test_composed_twin_plan_refuses_what_is_not_a_composed_pair(tmp_path):
    from gconbench.scorer import plans as pl

    recs, _ = _pair_records(tmp_path, n=2)
    twin = {**recs[0], "meta": {**recs[0]["meta"], "twin": True}}
    with pytest.raises(ValueError, match="not a composed pair"):
        pl.composed_twin_plan([twin])
    with pytest.raises(ValueError, match="not a composed pair"):
        pl.composed_twin_plan([{**recs[0], "recipe": "add_rect"}])
    with pytest.raises(ValueError, match="no composed pair"):
        pl.composed_twin_plan([])


def test_cache_cli_draws_the_twins_of_a_built_composed_cache(monkeypatch, tmp_path):
    import scorer_build_cache as cli
    from gconbench.scorer import plans as pl

    recs, _ = _pair_records(tmp_path)
    monkeypatch.setattr(cli, "read_index", lambda path: recs if Path(path).name == "pairs" else [])
    args = ("--plan", "train_composed_twins", "--split", "train", "--pairs", "pairs")
    got = _cli(monkeypatch, tmp_path, *args)
    assert got["plan"] == pl.composed_twin_plan(recs)
    assert got["n"] == len(recs) and got["counts"] == {"twins": len(recs)}
    assert "dropped" not in got  # twins hold no violation: nothing to audit
    (tmp_path / "c" / "plan.json").unlink()
    with pytest.raises(SystemExit, match="--pairs"):  # the twins need their pairs
        _cli(monkeypatch, tmp_path, "--plan", "train_composed_twins", "--split", "train")
    with pytest.raises(SystemExit, match="--pairs"):  # and only the twins take them
        _cli(monkeypatch, tmp_path, "--plan", "heldout", "--split", "dev", "--pairs", "pairs")
    with pytest.raises(SystemExit, match="split"):  # the twins live in the split of their pairs
        _cli(
            monkeypatch,
            tmp_path,
            "--plan",
            "train_composed_twins",
            "--split",
            "val",
            "--pairs",
            "pairs",
        )
    other = [{**r, "dataset": "holicity"} for r in recs]
    monkeypatch.setattr(cli, "read_index", lambda path: other if Path(path).name == "pairs" else [])
    with pytest.raises(SystemExit, match="source"):
        _cli(monkeypatch, tmp_path, *args)
    assert not (tmp_path / "c" / "plan.json").exists()
