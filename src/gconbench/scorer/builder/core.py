"""The data model the sources and recipes share.

A **source** hands out a :class:`Base`: image A, the source's own partner image B of A
(A itself for a single frame, another illumination for a tripod set, another view for
a camera pair) and the known geometry between them as a :class:`Truth`, plus optional
capabilities (re-render B under other lighting, foreign content from the same split).

A **recipe** turns a base into image B and the updated truth (:class:`RecipeResult`).
It never computes a target: :func:`gconbench.scorer.builder.targets.direction_target`
turns the truth into per-direction targets for every recipe alike.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from gconbench.scorer.builder.targets import DirectionTarget
from gconbench.scorer.grid import GRID, cell_centers, native_index, sample_mask


class ExcludedSceneError(ValueError):
    """A base or donor scene is on the shared training-exclusion list."""


@dataclass(frozen=True)
class Truth:
    """Known geometry between image A and image B on the g x g grids.

    ``match_ab[i, j]``: normalized (x, y) in B of the content at A's cell (i, j); NaN
    where that content has no counterpart in B. ``match_ba``: the same from B's grid
    into A. ``unknown_*``: cells whose truth the source cannot state (no loss).
    ``measured``: the correspondence is measured on real photos (depth and pose of a
    camera pair) rather than constructed, so no cell's residual is exactly 0; the
    target rule can treat its band differently (targets.py).
    """

    match_ab: np.ndarray  # (g, g, 2) float64
    match_ba: np.ndarray  # (g, g, 2) float64
    unknown_ab: np.ndarray | None = None  # (g, g) bool
    unknown_ba: np.ndarray | None = None
    measured: bool = False

    @classmethod
    def identity(cls, g: int = GRID) -> Truth:
        return cls(match_ab=cell_centers(g).copy(), match_ba=cell_centers(g).copy())

    def _unknown(self) -> tuple[np.ndarray, np.ndarray]:
        g = self.match_ab.shape[0]
        z = np.zeros((g, g), dtype=bool)
        u_ab = z if self.unknown_ab is None else self.unknown_ab.astype(bool)
        u_ba = z if self.unknown_ba is None else self.unknown_ba.astype(bool)
        return u_ab.copy(), u_ba.copy()

    def cover_b(self, mask_b: np.ndarray, ambiguous_b: np.ndarray | None = None) -> Truth:
        """Region ``mask_b`` (native, B's canvas) of B now holds content with no origin in A.

        Paste, inpaint and copy all do this: the covered cells of B lose their origin
        (B->A), and the cells of A whose counterpart lay inside the region lose their
        counterpart (A->B). ``ambiguous_b`` (native, B's canvas, outside ``mask_b``):
        resynthesised background around an erased object, a plausible but inexact
        copy of what was there, so its cells and the A cells that map into it carry
        no loss in either direction.
        """
        g = self.match_ba.shape[0]
        covered_b = sample_mask(mask_b, cell_centers(g))
        hidden_a = sample_mask(mask_b, self.match_ab)
        m_ab = self.match_ab.copy()
        m_ba = self.match_ba.copy()
        m_ab[hidden_a] = np.nan
        m_ba[covered_b] = np.nan
        if ambiguous_b is None:
            return Truth(m_ab, m_ba, self.unknown_ab, self.unknown_ba, self.measured)
        u_ab, u_ba = self._unknown()
        u_ba |= sample_mask(ambiguous_b, cell_centers(g)) & ~covered_b
        u_ab |= sample_mask(ambiguous_b, self.match_ab) & ~hidden_a
        return Truth(m_ab, m_ba, u_ab, u_ba, self.measured)

    def move_b(
        self,
        object_b: np.ndarray,
        dest_b: np.ndarray,
        offset: tuple[float, float],
        erased_b: np.ndarray,
    ) -> Truth:
        """B's content in ``object_b`` was moved by ``offset`` (normalized x, y) to
        ``dest_b``, after ``erased_b`` (which contains ``object_b``) was inpainted.

        * B->A: a cell of ``dest_b`` shows the content that sat at ``c - offset`` in
          B, so its correspondence is the old field there (bilinear, exact for any
          field that is affine across the source cells); a cell of ``object_b`` left
          uncovered has no origin (vacated); the rest of ``erased_b`` not covered
          by the moved object is ambiguous (no loss).
        * A->B: A content that lay on the object moves with it (+ offset); A content
          under the object's new place is covered (no counterpart); A content in
          the ambiguous ring carries no loss.
        All masks are native, on B's canvas.
        """
        g = self.match_ba.shape[0]
        c = cell_centers(g)
        off = np.asarray(offset, dtype=np.float64)
        dest_c = sample_mask(dest_b, c)
        erased_c = sample_mask(erased_b, c)
        vacated_c = sample_mask(object_b, c) & ~dest_c
        ring_c = erased_c & ~dest_c & ~vacated_c
        u_ab, u_ba = self._unknown()
        m_ba = self.match_ba.copy()
        origin = c[dest_c] - off
        m_ba[dest_c] = _sample_field(self.match_ba, origin)
        u_ba[dest_c] = _nearest(u_ba, origin)
        m_ba[vacated_c] = np.nan
        u_ba[vacated_c] = False
        u_ba |= ring_c

        q = self.match_ab
        on_obj = sample_mask(object_b, q)
        under = sample_mask(dest_b, q) & ~on_obj
        in_ring = sample_mask(erased_b, q) & ~on_obj & ~under
        m_ab = q.copy()
        m_ab[on_obj] = q[on_obj] + off
        m_ab[under] = np.nan
        u_ab |= in_ring
        return Truth(m_ab, m_ba, u_ab, u_ba, self.measured)


def _sample_field(field_: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Bilinear sample of a (g, g, 2) grid field at normalized points (N, 2).

    Linear extrapolation past the outermost cell centres (the stencil is clamped to
    the grid, the weights are not), so an affine field is reproduced exactly up to
    the frame's border. A NaN anywhere in the stencil gives NaN.
    """
    g = field_.shape[0]
    u = (np.asarray(xy, dtype=np.float64) + 1.0) * 0.5 * g - 0.5  # cell index units
    i0 = np.clip(np.floor(u).astype(np.int64), 0, g - 2)
    t = u - i0
    tx, ty = t[:, 0:1], t[:, 1:2]
    jx, jy = i0[:, 0], i0[:, 1]
    f00, f01 = field_[jy, jx], field_[jy, jx + 1]
    f10, f11 = field_[jy + 1, jx], field_[jy + 1, jx + 1]
    top = f00 * (1.0 - tx) + f01 * tx
    bot = f10 * (1.0 - tx) + f11 * tx
    return top * (1.0 - ty) + bot * ty


def _nearest(cells: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Nearest-cell sample of a (g, g) grid array at normalized points (N, 2)."""
    g = cells.shape[0]
    ix = np.clip(native_index(xy[:, 0], g), 0, g - 1)
    iy = np.clip(native_index(xy[:, 1], g), 0, g - 1)
    return cells[iy, ix]


@dataclass(frozen=True)
class Base:
    """What a source hands to a recipe."""

    dataset: str  # the key in configs/training_exclusions.json
    scene: str
    item: str  # stable id of the base within the source
    image_a: np.ndarray  # (H, W, 3) uint8
    image_b: np.ndarray  # (H', W', 3) uint8, the source's partner of A
    truth: Truth  # geometry between image_a and image_b
    # B re-rendered under other lighting from a given generator, same geometry; None if
    # the source cannot do it
    relight: Callable[[np.random.Generator], np.ndarray] | None = None
    # foreign content from the same split: (image, donor scene, donor item)
    donor: Callable[[np.random.Generator], tuple[np.ndarray, str, str]] | None = None
    # instance ids on B's canvas, (H', W') int, -1 = unlabelled; None if the source
    # has no object masks (the mask recipes then use a drawn ellipse)
    objects: Callable[[], np.ndarray] | None = None
    # what the source knows about the base itself (json-serialisable), and its arrays for
    # QC (e.g. a camera pair's depth-test strata); the camera recipe passes both on
    meta: dict[str, Any] = field(default_factory=dict)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)

    def relit_image(self, relight_seed: int) -> np.ndarray:
        """B under the lighting drawn from ``relight_seed``: twins built with the same
        seed share this exact image."""
        if self.relight is None:
            raise ValueError(f"source {self.dataset!r} cannot relight {self.item!r}")
        return self.relight(np.random.default_rng(relight_seed))

    def start_b(
        self, rng: np.random.Generator, relit: bool | None, relight_seed: int | None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """The B a violation recipe starts from: the source's B, or B relit (p = 0.5 when
        ``relit`` is left out and the source can relight), plus its meta. A twin built
        with the same ``relight_seed`` shares the relit image exactly."""
        seed = int(rng.integers(2**31)) if relight_seed is None else int(relight_seed)
        if relit is None:
            relit = self.relight is not None and bool(rng.random() < 0.5)
        img = self.relit_image(seed) if relit else self.image_b.copy()
        return img, {"relit": bool(relit), "relight_seed": seed if relit else None}


@dataclass(frozen=True)
class RecipeResult:
    image_b: np.ndarray
    truth: Truth
    meta: dict[str, Any] = field(default_factory=dict)  # json-serialisable parameters
    arrays: dict[str, np.ndarray] = field(default_factory=dict)  # native masks, for tests/QC


@dataclass(frozen=True)
class Example:
    """One training or evaluation pair with its per-direction targets on the grid."""

    key: str
    dataset: str
    scene: str
    item: str
    recipe: str
    violation: str | None  # ADR 0002 type of the recipe, None for content-only
    seed: int
    image_a: np.ndarray
    image_b: np.ndarray
    truth: Truth
    target_ab: DirectionTarget
    target_ba: DirectionTarget
    meta: dict[str, Any]
    meta_arrays: dict[str, np.ndarray]


class Source(Protocol):
    """A provider of bases. ``items()`` already leaves out excluded scenes; the builder
    refuses them again regardless, so a source cannot leak one by mistake."""

    dataset: str

    def items(self) -> list[str]: ...

    def scene_of(self, item: str) -> str: ...

    def load(self, item: str) -> Base: ...


Recipe = Callable[..., RecipeResult]  # recipe(base, rng, **params) -> RecipeResult
