"""Moves of B's content along a known displacement: the machinery of the displacement recipes.

A displacement recipe moves the content of the base's B: content at x moves
to ``fwd(x)``, so the new B shows B'(y) = B(bwd(y)) with ``bwd`` the inverse of ``fwd``.
Two kinds of :class:`Move`:

* whole-picture: one homography (shift, zoom, rotation, tilt), inverted exactly
  (:func:`homography_move`)
* local: x + u(x) for a smooth field u that the recipe defines analytically together
  with its Jacobian (:class:`LocalField`), inverted by Newton's method
  (:func:`field_move`). A local field is kept fold-free by capping the spectral norm
  of its Jacobian at ``LIP_MAX`` (:func:`cap_field`); the recipe records the amplitude
  it actually used.

Coordinates: moves act on B's native continuous pixel coordinates, pixel k covering
[k, k + 1) with its centre at k + 0.5 (the convention of grid.native_index), so the
normalized coordinate is x = 2 p / W - 1.

:func:`move_truth` composes the base's truth with a move; the targets then follow from
the one rule in targets.py: the constructed displacement minus the frame's best-fit
homography, violated from 0.25 ref-px.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

from gconbench.scorer.builder.core import Base, RecipeResult, Truth
from gconbench.scorer.grid import GRID, REFPX, cell_centers, in_frame
from gconbench.scorer.homography import apply_homography

LIP_MAX = 0.7  # cap of the Jacobian's spectral norm: det(I + Du) >= (1 - 0.7)^2 > 0
INVERT_TOL_PX = 1e-9  # |fwd(bwd(y)) - y| after inversion, native px
RENDER_STRIDE = 4  # local moves: bwd solved every 4 px for rendering, linear in between
STILL_PX = 1e-3  # pixels whose source moves less than this keep their original value
_CAP_STRIDE = 4
_CAP_MARGIN = 0.25  # the cap also checks a 25 % band around the frame (sources of B)


def to_px(xy: np.ndarray, w: int, h: int) -> np.ndarray:
    """Normalized (..., 2) -> continuous native px of a w x h frame."""
    xy = np.asarray(xy, dtype=np.float64)
    return np.stack([(xy[..., 0] + 1.0) * 0.5 * w, (xy[..., 1] + 1.0) * 0.5 * h], axis=-1)


def to_norm(p: np.ndarray, w: int, h: int) -> np.ndarray:
    """Continuous native px (..., 2) of a w x h frame -> normalized."""
    p = np.asarray(p, dtype=np.float64)
    return np.stack([2.0 * p[..., 0] / w - 1.0, 2.0 * p[..., 1] / h - 1.0], axis=-1)


def px_matrix(w: int, h: int) -> np.ndarray:
    """N with N @ (x, y, 1) = continuous px of the normalized point (x, y)."""
    return np.array([[w / 2.0, 0.0, w / 2.0], [0.0, h / 2.0, h / 2.0], [0.0, 0.0, 1.0]])


def normalized_homography(h_px: np.ndarray, w: int, h: int) -> np.ndarray:
    """The px homography of a w x h frame written in normalized coordinates."""
    n = px_matrix(w, h)
    hn = np.linalg.inv(n) @ h_px @ n
    return hn / hn[2, 2]


class LocalField(Protocol):
    """A smooth displacement u (native px) of B's frame with its Jacobian."""

    def u(self, p: np.ndarray) -> np.ndarray:
        """(..., 2) displacement at px points (..., 2)."""
        ...

    def jac(self, p: np.ndarray) -> np.ndarray:
        """(..., 2, 2) with [..., i, j] = d u_i / d p_j."""
        ...

    def scaled(self, k: float) -> LocalField:
        """The same field with k x the displacement."""
        ...


@dataclass(frozen=True)
class Move:
    """Content of B at px point x moves to ``fwd(x)``; ``bwd`` is its inverse."""

    fwd: Callable[[np.ndarray], np.ndarray]
    bwd: Callable[[np.ndarray], np.ndarray]
    render_stride: int  # 1: bwd at every pixel; > 1: solved on a stride grid, linear between


def homography_move(h_px: np.ndarray) -> Move:
    h_px = np.asarray(h_px, dtype=np.float64)
    inv = np.linalg.inv(h_px)
    return Move(
        fwd=lambda p: apply_homography(h_px, p),
        bwd=lambda p: apply_homography(inv, p),
        render_stride=1,
    )


def _solve2(j: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Batched solve of the 2 x 2 systems j @ x = r."""
    a, b, c, d = j[..., 0, 0], j[..., 0, 1], j[..., 1, 0], j[..., 1, 1]
    det = a * d - b * c
    return np.stack(
        [(d * r[..., 0] - b * r[..., 1]) / det, (a * r[..., 1] - c * r[..., 0]) / det], -1
    )


def invert_field(field: LocalField, y: np.ndarray, tol: float = INVERT_TOL_PX) -> np.ndarray:
    """x with x + u(x) = y, for every px point y (..., 2).

    Newton's method from x0 = y - u(y); points it leaves unconverged (a field may have
    kinks) finish with the fixed-point iteration x <- y - u(x), a contraction because
    the field's Lipschitz constant is below 1 (cap_field). Raises if a point does not
    converge, so a target can never rest on an inexact inverse.
    """
    y = np.asarray(y, dtype=np.float64)
    shape = y.shape
    y = y.reshape(-1, 2)
    x = y - field.u(y)
    todo = np.arange(len(y))
    eye = np.eye(2)
    for _ in range(12):
        r = x[todo] + field.u(x[todo]) - y[todo]
        bad = np.linalg.norm(r, axis=-1) >= tol
        todo = todo[bad]
        if len(todo) == 0:
            return x.reshape(shape)
        x[todo] = x[todo] - _solve2(eye + field.jac(x[todo]), r[bad])
    for _ in range(400):
        r = x[todo] + field.u(x[todo]) - y[todo]
        bad = np.linalg.norm(r, axis=-1) >= tol
        todo = todo[bad]
        if len(todo) == 0:
            return x.reshape(shape)
        x[todo] = y[todo] - field.u(x[todo])
    raise ArithmeticError(f"field inversion did not converge for {len(todo)} points")


def spectral_norm(j: np.ndarray) -> np.ndarray:
    """Largest singular value of each 2 x 2 matrix (..., 2, 2)."""
    a, b, c, d = j[..., 0, 0], j[..., 0, 1], j[..., 1, 0], j[..., 1, 1]
    s = a * a + b * b + c * c + d * d
    det = a * d - b * c
    return np.sqrt(0.5 * (s + np.sqrt(np.maximum(s * s - 4.0 * det * det, 0.0))))


def lipschitz(field: LocalField, w: int, h: int) -> float:
    """Largest Jacobian spectral norm on a stride grid over the frame plus a margin."""
    mx, my = _CAP_MARGIN * w, _CAP_MARGIN * h
    xs = np.arange(-mx, w + mx + _CAP_STRIDE, _CAP_STRIDE)
    ys = np.arange(-my, h + my + _CAP_STRIDE, _CAP_STRIDE)
    p = np.stack(np.meshgrid(xs, ys), axis=-1).reshape(-1, 2)
    return float(spectral_norm(field.jac(p)).max())


def cap_field(
    field: LocalField, w: int, h: int, lip_max: float = LIP_MAX
) -> tuple[LocalField, float]:
    """(field, 1) if its Lipschitz constant is at most ``lip_max``, else the field scaled
    down to it and the factor used."""
    lip = lipschitz(field, w, h)
    if lip <= lip_max:
        return field, 1.0
    k = lip_max / lip
    return field.scaled(k), k


def field_move(field: LocalField) -> Move:
    return Move(
        fwd=lambda p: np.asarray(p, dtype=np.float64) + field.u(p),
        bwd=lambda p: invert_field(field, p),
        render_stride=RENDER_STRIDE,
    )


def sample_field(field: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear sample of a (g, g, 2) per-cell field at normalized points (..., 2).

    Between the outermost cell centres and the frame edge the nearest two centres are
    extrapolated linearly, so a field that is linear in the coordinates (the identity
    truth) is reproduced exactly up to the frame edge. NaN outside the frame, and
    wherever one of the four neighbours is NaN (no counterpart nearby).
    """
    g = field.shape[0]
    xy = np.asarray(xy, dtype=np.float64)
    inside = in_frame(xy)
    u = np.where(inside, (xy[..., 0] + 1.0) * 0.5 * g - 0.5, 0.0)
    v = np.where(inside, (xy[..., 1] + 1.0) * 0.5 * g - 0.5, 0.0)
    i0 = np.clip(np.floor(v), 0, g - 2).astype(np.int64)
    j0 = np.clip(np.floor(u), 0, g - 2).astype(np.int64)
    fy = (v - i0)[..., None]
    fx = (u - j0)[..., None]
    out = (
        field[i0, j0] * (1 - fy) * (1 - fx)
        + field[i0, j0 + 1] * (1 - fy) * fx
        + field[i0 + 1, j0] * fy * (1 - fx)
        + field[i0 + 1, j0 + 1] * fy * fx
    )
    nan4 = (
        np.isnan(field[i0, j0]).any(-1)
        | np.isnan(field[i0, j0 + 1]).any(-1)
        | np.isnan(field[i0 + 1, j0]).any(-1)
        | np.isnan(field[i0 + 1, j0 + 1]).any(-1)
    )
    out[~inside | nan4] = np.nan
    return out


def _sample_flag(flag: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Nearest-cell sample of a (g, g) flag at normalized points; False outside."""
    g = flag.shape[0]
    inside = in_frame(xy)
    j = np.clip(np.floor((np.nan_to_num(xy[..., 0]) + 1.0) * 0.5 * g), 0, g - 1).astype(int)
    i = np.clip(np.floor((np.nan_to_num(xy[..., 1]) + 1.0) * 0.5 * g), 0, g - 1).astype(int)
    return flag[i, j] & inside


def move_truth(truth: Truth, move: Move, w: int, h: int) -> Truth:
    """The truth once B's content (a w x h frame) moved by ``move``.

    A->B: A's content at match_ab(x) in B moves on to fwd(match_ab(x)); NaN where that
    leaves B's frame. B->A: the new B's cell y shows B's content at bwd(y), whose origin
    in A is match_ba sampled there; NaN where bwd(y) lies outside B's frame (content
    with no origin, the move's padding).
    """
    g = truth.match_ab.shape[0]
    m_ab = to_norm(move.fwd(to_px(truth.match_ab, w, h)), w, h)
    m_ab[~in_frame(m_ab)] = np.nan
    src = to_norm(move.bwd(to_px(cell_centers(g), w, h)), w, h)
    m_ba = sample_field(truth.match_ba, src)
    unk_ba = None if truth.unknown_ba is None else _sample_flag(truth.unknown_ba, src)
    return Truth(m_ab, m_ba, truth.unknown_ab, unk_ba, truth.measured)


def _bwd_px(move: Move, w: int, h: int) -> np.ndarray:
    """(h, w, 2) source px of every pixel centre of the moved image."""
    s = move.render_stride
    if s == 1:
        xs, ys = np.arange(w) + 0.5, np.arange(h) + 0.5
        return move.bwd(np.stack(np.meshgrid(xs, ys), axis=-1))
    nx, ny = -(-(w - 1) // s) + 1, -(-(h - 1) // s) + 1  # coarse nodes cover pixel w-1, h-1
    xs, ys = np.arange(nx) * s + 0.5, np.arange(ny) * s + 0.5
    nodes = np.stack(np.meshgrid(xs, ys), axis=-1)
    d = (move.bwd(nodes) - nodes).astype(np.float32)
    gx = ((np.arange(w) + 0.5 - 0.5) / s).astype(np.float32)
    gy = ((np.arange(h) + 0.5 - 0.5) / s).astype(np.float32)
    mx, my = np.meshgrid(gx, gy)
    fine = cv2.remap(d, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    xs, ys = np.arange(w) + 0.5, np.arange(h) + 0.5
    return np.stack(np.meshgrid(xs, ys), axis=-1) + fine.astype(np.float64)


def render(img: np.ndarray, move: Move, border: int = cv2.BORDER_CONSTANT) -> np.ndarray:
    """``img`` with its content moved: out(y) = img(bwd(y)), bilinear.

    ``border`` fills sources outside the frame (constant black for the whole-picture
    pad, reflection for local fields). Pixels whose source moves less than STILL_PX
    keep their value exactly, so a local field leaves the untouched frame untouched.
    """
    h, w = img.shape[:2]
    src = _bwd_px(move, w, h)
    still = (
        np.linalg.norm(src - (np.stack(np.meshgrid(np.arange(w), np.arange(h)), -1) + 0.5), axis=-1)
        < STILL_PX
    )
    mapx = (src[..., 0] - 0.5).astype(np.float32)  # cv2 puts pixel centres on integers
    mapy = (src[..., 1] - 0.5).astype(np.float32)
    out = cv2.remap(img, mapx, mapy, cv2.INTER_LINEAR, borderMode=border, borderValue=0)
    out[still] = img[still]
    return out


def apply_move(base: Base, img: np.ndarray, move: Move, meta: dict, border: int) -> RecipeResult:
    """The recipe result of moving ``img`` (the base's B, possibly relit) by ``move``."""
    h, w = img.shape[:2]
    return RecipeResult(
        image_b=render(img, move, border=border),
        truth=move_truth(base.truth, move, w, h),
        meta=meta,
    )


def peak_refpx(move: Move, w: int, h: int, g: int = GRID) -> float:
    """Largest |fwd(x) - x| over the cell centres of B's grid, in ref-px."""
    c = cell_centers(g)
    d = to_norm(move.fwd(to_px(c, w, h)), w, h) - c
    return float(np.linalg.norm(d, axis=-1).max() * REFPX)


def mean_move_refpx(h_norm: np.ndarray, g: int = GRID) -> float:
    """Mean |H(x) - x| over the cell centres, in ref-px: the readout's whole-picture move
    (readout.whole_picture_move) of a frame that moved by the normalized homography H."""
    c = cell_centers(g)
    return float(np.linalg.norm(apply_homography(h_norm, c) - c, axis=-1).mean() * REFPX)
