"""Displacement recipes of the scorer's builder.

The target is the constructed displacement minus the frame's best-fit homography,
violated from 0.25 ref-px, no loss in (0, 0.25). Checked on a local field
defined here (a Gaussian bump with its own analytic displacement), alone and on top of
a whole-picture shift; on the stretch and bend recipes against their own analytic
fields; and on every whole-picture recipe, whose local target must be all zero with
the transform as the fitted homography. Plus the pixel convention of the renderer and
the fold-free cap. Tiny synthetic images; no data, no model.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from gconbench.scorer.builder import Base, Truth, build_example, get_recipe, recipe_names
from gconbench.scorer.builder.displace import (
    LIP_MAX,
    field_move,
    homography_move,
    lipschitz,
    move_truth,
    render,
    sample_field,
    spectral_norm,
    to_norm,
    to_px,
)
from gconbench.scorer.builder.recipes.local_field import StretchField, TpsField
from gconbench.scorer.builder.targets import CUT_REFPX, FLOAT_TOL_REFPX, direction_target
from gconbench.scorer.grid import GRID, REFPX, cell_centers, in_frame
from gconbench.scorer.homography import apply_homography

W, H = 200, 150
WP = ("wp_shift", "wp_zoom", "wp_rotate", "wp_tilt")


def _image(seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(H, W, 3), dtype=np.uint8)


class _Source:
    """One-frame source: B = A, identity truth, relight by a gain."""

    dataset = "hypersim"

    def items(self) -> list[str]:
        return ["s1/0"]

    def scene_of(self, item: str) -> str:
        return item.split("/")[0]

    def load(self, item: str) -> Base:
        a = _image()
        return Base(
            dataset=self.dataset,
            scene="s1",
            item=item,
            image_a=a,
            image_b=a.copy(),
            truth=Truth.identity(),
            relight=lambda rng: np.clip(a * rng.uniform(0.5, 0.9), 0, 255).astype(np.uint8),
        )


def _excl(tmp_path: Path) -> Path:
    p = tmp_path / "exclusions.json"
    p.write_text(json.dumps({"hypersim": []}), encoding="utf-8")
    return p


def _build(tmp_path, recipe, seed=0, **params):
    return build_example(
        _Source(), "s1/0", recipe, seed=seed, params=params, exclusions=_excl(tmp_path)
    )


@dataclass(frozen=True)
class _Bump:
    """u(p) = peak * exp(-|p - c|^2 / (2 sigma^2)) * (cos t, sin t), in px."""

    c: tuple[float, float] = (90.0, 70.0)
    sigma: float = 14.0
    peak: float = 5.0
    t: float = 0.6

    def u(self, p):
        d = np.asarray(p, dtype=np.float64) - np.asarray(self.c)
        g = self.peak * np.exp(-(d**2).sum(-1) / (2 * self.sigma**2))
        return g[..., None] * np.array([math.cos(self.t), math.sin(self.t)])

    def jac(self, p):
        d = np.asarray(p, dtype=np.float64) - np.asarray(self.c)
        g = self.peak * np.exp(-(d**2).sum(-1) / (2 * self.sigma**2))
        grad = -(g / self.sigma**2)[..., None] * d
        e = np.array([math.cos(self.t), math.sin(self.t)])
        return e[:, None] * grad[..., None, :]

    def scaled(self, k):
        return replace(self, peak=self.peak * k)


def _residual_refpx(match: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.linalg.norm(match - pred, axis=-1) * REFPX


def _expected(resid: np.ndarray, extra_ignore: np.ndarray | None = None):
    """violated / ignore from residuals, the rule written out independently."""
    violated = resid >= CUT_REFPX
    band = (resid > FLOAT_TOL_REFPX) & ~violated
    if extra_ignore is not None:
        violated &= ~extra_ignore
        band |= extra_ignore
    return violated, band


# the machinery


def test_new_recipes_are_registered_with_their_types():
    assert {"stretch", "bend", *WP} <= set(recipe_names())
    assert get_recipe("stretch").violation == "stretch"
    assert get_recipe("bend").violation == "bend"
    for r in WP:
        assert get_recipe(r).violation is None


def test_sample_field_reproduces_the_identity_up_to_the_frame_edge():
    c = cell_centers(GRID)
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1.0, 1.0, size=(5000, 2))
    pts[:4] = [[-1.0, -1.0], [1.0, 1.0], [-1.0, 0.9999], [0.99999, -0.5]]
    got = sample_field(c, pts)
    assert np.abs(got - pts).max() < 1e-12
    assert np.isnan(sample_field(c, np.array([[1.01, 0.0], [np.nan, 0.0]]))).all()
    holed = c.copy()
    holed[100, 200] = np.nan
    near = c[100, 200] + 0.3 * (c[101, 201] - c[100, 200])
    assert np.isnan(sample_field(holed, near[None])).all()


def test_render_follows_the_pixel_convention_exactly():
    """A shift of exactly 3 native px moves every pixel 3 columns; the pad is black."""
    a = _image()
    h_px = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    b = render(a, homography_move(h_px))
    assert np.array_equal(b[:, 3:], a[:, :-3])
    assert not b[:, :3].any()


def test_render_of_a_local_field_samples_the_inverse_and_leaves_the_rest():
    """On a linear ramp, bilinear sampling is exact: B(y) = ramp(bwd(y)) within uint8
    rounding; far from the bump nothing changes at all."""
    xs, ys = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    ramp = np.stack([xs, ys, xs * 0 + 40], -1).astype(np.uint8)
    move = field_move(_Bump())
    b = render(ramp, move)
    src = move.bwd(np.stack([xs, ys], -1))
    want = np.stack([src[..., 0], src[..., 1]], -1)
    assert np.abs(b[..., :2].astype(float) - (want - 0.5)).max() <= 1.0 + 1e-6
    far = np.hypot(xs - 90, ys - 70) > 14 * 7
    assert np.array_equal(b[far], ramp[far])


def test_inverse_is_exact_and_jacobians_match_finite_differences():
    rng = np.random.default_rng(1)
    pts = rng.uniform(-20, 220, size=(400, 2))
    stretch = StretchField(c=(100.0, 75.0), theta=0.4, a=30.0, b=18.0, k=0.3)
    tps = TpsField.fit(
        np.array([[100.0, 75.0], [60.0, 40.0], [150.0, 40.0], [60.0, 110.0], [150.0, 110.0]]),
        np.array([[6.0, -3.0], [0, 0], [0, 0], [0, 0], [0, 0]]),
        origin=(100.0, 75.0),
        scale=86.0,
    )
    from gconbench.scorer.builder.recipes.local_field import DiscWindow

    windowed = DiscWindow(tps, c=(100.0, 75.0), radius=70.0)
    for f in (stretch, tps, windowed, _Bump()):
        eps = 1e-5
        dx, dy = np.array([eps, 0.0]), np.array([0.0, eps])
        num = np.stack(
            [
                (f.u(pts + dx) - f.u(pts - dx)) / (2 * eps),
                (f.u(pts + dy) - f.u(pts - dy)) / (2 * eps),
            ],
            axis=-1,
        )
        smooth = np.ones(len(pts), bool)
        if f is stretch:  # the stretch has kinks; compare away from them
            e = np.array([math.cos(0.4), math.sin(0.4)])
            d = pts - [100.0, 75.0]
            r, q = np.abs(d @ e) / 30.0, np.abs(d @ [-e[1], e[0]]) / 18.0
            smooth = (
                (np.abs(r - 1) > 1e-3)
                & (np.abs(r - 2) > 1e-3)
                & (np.abs(q - 1) > 1e-3)
                & (np.abs(q - 2) > 1e-3)
            )
        assert np.abs(num - f.jac(pts))[smooth].max() < 1e-6
        y = rng.uniform(0, 200, size=(300, 2))
        x = field_move(f).bwd(y)
        assert np.abs(x + f.u(x) - y).max() < 1e-9


# targets of a known local field


def test_known_local_field_gives_the_exact_residual_target():
    bump = _Bump()
    t = move_truth(Truth.identity(), field_move(bump), W, H)
    c = cell_centers(GRID)
    # A->B: each A cell moves by the bump at its own position
    want_ab = to_norm(to_px(c, W, H) + bump.u(to_px(c, W, H)), W, H)
    assert np.abs(t.match_ab - want_ab).max() < 1e-12
    tab, tba = direction_target(t.match_ab), direction_target(t.match_ba)
    assert np.abs(tab.homography - np.eye(3)).max() < 1e-9  # the bump is local
    # residuals against the fitted homography: it is the identity up to ~1e-10, which
    # only matters for the float tolerance of the band's lower edge
    v, band = _expected(_residual_refpx(t.match_ab, apply_homography(tab.homography, c)))
    assert v.any() and band.any()
    assert np.array_equal(tab.violated, v)
    assert np.array_equal(tab.ignore, band)
    # B->A: the new B's cell y shows A's content at bwd(y), with fwd(bwd(y)) = y
    back = to_norm(to_px(t.match_ba, W, H) + bump.u(to_px(t.match_ba, W, H)), W, H)
    assert np.abs(back - c).max() < 2e-9 / min(W, H)  # 1e-9 px in normalized units
    v, band = _expected(_residual_refpx(t.match_ba, apply_homography(tba.homography, c)))
    assert np.array_equal(tba.violated, v)
    assert np.array_equal(tba.ignore, band)
    # the cut sits where the bump's displacement crosses 0.25 ref-px
    r = _residual_refpx(t.match_ab, apply_homography(tab.homography, c))
    assert r[tab.violated].min() >= CUT_REFPX
    assert r[~tab.violated & ~tab.ignore].max() <= FLOAT_TOL_REFPX


def test_local_field_on_top_of_a_whole_picture_shift_keeps_only_the_local_part():
    bump = _Bump()
    dx = 7.0  # native px
    shift = np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    t = move_truth(
        move_truth(Truth.identity(), field_move(bump), W, H), homography_move(shift), W, H
    )
    c = cell_centers(GRID)
    tab = direction_target(t.match_ab)
    hn_shift = np.array([[1.0, 0.0, 2 * dx / W], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.abs(tab.homography - hn_shift).max() < 1e-9
    local = to_norm(to_px(c, W, H) + bump.u(to_px(c, W, H)), W, H)
    leaves = ~in_frame(apply_homography(hn_shift, c))  # carried out of B by the shift
    pred_local = apply_homography(np.linalg.inv(hn_shift) @ tab.homography, c)
    v, band = _expected(_residual_refpx(local, pred_local), extra_ignore=leaves)
    assert np.array_equal(tab.violated, v)
    assert np.array_equal(tab.ignore, band)


# the recipes


@pytest.mark.parametrize("recipe", WP)
def test_whole_picture_recipes_give_an_all_zero_local_target(tmp_path, recipe):
    ex = _build(tmp_path, recipe, seed=4, relit=False)
    hn = np.array(ex.meta["homography_norm"]).reshape(3, 3)
    c = cell_centers(GRID)
    assert not ex.target_ab.violated.any() and not ex.target_ba.violated.any()
    assert np.abs(ex.target_ab.homography - hn).max() < 1e-8
    inv = np.linalg.inv(hn)
    assert np.abs(ex.target_ba.homography - inv / inv[2, 2]).max() < 1e-8
    # no loss only where the transform carries a cell out of the other frame
    assert np.array_equal(ex.target_ab.ignore, ~in_frame(apply_homography(hn, c)))
    assert np.array_equal(ex.target_ba.ignore, ~in_frame(apply_homography(inv, c)))
    move = np.linalg.norm(apply_homography(hn, c) - c, axis=-1).mean() * REFPX
    assert ex.meta["move_refpx"] == pytest.approx(move, rel=1e-12)
    assert ex.meta["move_refpx"] > 0.1


def test_shift_recipe_moves_by_the_asked_ref_px(tmp_path):
    ex = _build(tmp_path, "wp_shift", shift=12.0, direction_deg=30.0, relit=False)
    hn = np.array(ex.meta["homography_norm"]).reshape(3, 3)
    assert math.hypot(hn[0, 2], hn[1, 2]) * REFPX == pytest.approx(12.0, rel=1e-12)
    assert ex.meta["move_refpx"] == pytest.approx(12.0, rel=1e-12)


@pytest.mark.parametrize("recipe", ["stretch", "bend"])
def test_local_recipes_target_is_their_displacement_beyond_the_cut(tmp_path, recipe):
    ex = _build(tmp_path, recipe, seed=2, area=0.05, peak=8.0, relit=False)
    c = cell_centers(GRID)
    for tgt, match in ((ex.target_ab, ex.truth.match_ab), (ex.target_ba, ex.truth.match_ba)):
        pred = apply_homography(tgt.homography, c)
        v, band = _expected(_residual_refpx(match, pred))
        assert np.array_equal(tgt.violated, v)
        assert np.array_equal(tgt.ignore, band)
        assert v.mean() > 0.005
    if recipe == "stretch":  # A->B is the analytic field itself, the fit the identity
        f = StretchField(
            c=tuple(ex.meta["centre"]),
            theta=ex.meta["theta"],
            a=ex.meta["half_axes"][0],
            b=ex.meta["half_axes"][1],
            k=ex.meta["scale_s"] - 1.0,
        )
        p = to_px(c, W, H)
        assert np.abs(ex.truth.match_ab - to_norm(p + f.u(p), W, H)).max() < 1e-12
        assert np.abs(ex.target_ab.homography - np.eye(3)).max() < 1e-9
    assert ex.meta["peak_refpx"] == pytest.approx(
        _residual_refpx(ex.truth.match_ab, c).max(), rel=1e-9
    )
    assert ex.meta["peak_refpx"] <= 8.0 * 1.000001


@pytest.mark.parametrize("recipe", ["stretch", "bend"])
def test_local_recipes_are_fold_free_over_random_draws(tmp_path, recipe):
    for seed in range(6):
        ex = _build(tmp_path, recipe, seed=seed)  # every parameter drawn, incl. large pushes
        assert 0.0 < ex.meta["cap"] <= 1.0  # and the inverse converged, or it would raise
        # the support is a minority of the frame: the best-fit homography is the identity
        for tgt in (ex.target_ab, ex.target_ba):
            assert np.abs(tgt.homography - np.eye(3)).max() < 1e-8
    for area in (0.25, 0.2):  # the largest supports
        ex = _build(tmp_path, recipe, seed=7, area=area, peak=32.0)
        assert np.abs(ex.target_ab.homography - np.eye(3)).max() < 1e-8


def test_cap_bounds_the_jacobian(tmp_path):
    big = _Bump(peak=80.0)  # Lipschitz 80 / 14 * exp(-1/2) = 3.5
    assert lipschitz(big, W, H) > 3
    from gconbench.scorer.builder.displace import cap_field

    capped, k = cap_field(big, W, H)
    assert k < 0.25
    assert lipschitz(capped, W, H) == pytest.approx(LIP_MAX, rel=1e-9)
    ex = _build(tmp_path, "bend", seed=0, area=0.004, peak=32.0, relit=False)
    assert ex.meta["cap"] < 1.0  # a 32 ref-px push on a tiny disc must be capped
    assert ex.meta["peak_refpx"] < 32.0


def test_local_recipe_on_relit_b_shares_the_twin_lighting(tmp_path):
    twin = _build(tmp_path, "relight", relight_seed=99)
    ex = _build(tmp_path, "stretch", seed=1, area=0.02, peak=6.0, relit=True, relight_seed=99)
    assert ex.meta["relit"] is True
    same = (ex.image_b == twin.image_b).all(axis=-1)
    assert same.mean() > 0.6  # outside the field's support B is the twin exactly


def test_spectral_norm():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(50, 2, 2))
    assert np.allclose(spectral_norm(m), np.linalg.norm(m, ord=2, axis=(1, 2)))


def test_measured_band_leaves_constructed_truth_alone_and_transforms_keep_the_flag(tmp_path):
    """Measured_band="preserved" acts on measured truth only (real camera
    pairs). A constructed field keeps its band as no loss; every truth transform keeps
    the flag, so a recipe on top of a measured truth stays measured."""
    kw = dict(area=0.05, peak=8.0, relit=False)
    a = _build(tmp_path, "stretch", seed=2, **kw)
    b = build_example(
        _Source(),
        "s1/0",
        "stretch",
        seed=2,
        params=kw,
        exclusions=_excl(tmp_path),
        measured_band="preserved",
    )
    assert not b.truth.measured
    for d in ("ab", "ba"):
        ta, tb = getattr(a, f"target_{d}"), getattr(b, f"target_{d}")
        assert (ta.ignore & ~ta.violated).any()  # the stretch has band cells
        assert np.array_equal(ta.as_uint8(), tb.as_uint8())
    m = replace(Truth.identity(), measured=True)
    region = np.zeros((H, W), dtype=bool)
    region[10:40, 10:60] = True
    ring = np.zeros((H, W), dtype=bool)
    ring[8:42, 8:62] = True
    ring &= ~region
    assert m.cover_b(region).measured
    assert m.cover_b(region, ambiguous_b=ring).measured
    assert m.move_b(region, np.roll(region, 30, axis=1), (0.3, 0.0), region | ring).measured
    assert move_truth(m, homography_move(np.eye(3)), W, H).measured
    assert not Truth.identity().measured
