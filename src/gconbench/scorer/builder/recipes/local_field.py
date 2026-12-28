"""Local displacement recipes (ADR 0002 "stretch" and "bend"): B's content moved by a smooth field.

B is the base's B (or B relit) with its content moved by a local field u, x -> x + u(x)
(builder/displace.py renders it and composes the truth). The target is the constructed
displacement minus the frame's best-fit homography, violated from 0.25 ref-px
(targets.py): the part of the field the whole-picture homography cannot
explain.

* ``stretch``  a core box (half-length a along the axis, half-width b across) is
               scaled by s along the axis about its centre; beyond the core along the
               axis the field returns linearly to 0 over another a (the neighbours are
               pushed and compressed), across the axis it fades out over another b
               (raised cosine). s > 1 stretches, s < 1 squeezes. Support: 4a x 4b.
* ``bend``     a thin-plate field. One to three handles within 0.35 R of the
               centre of a disc of radius R are pushed, 12 anchors on its circle stay
               put, the interpolating thin-plate spline (r^2 log r kernel, affine part)
               carries the rest, and a raised-cosine window (1 up to R/2, 0 from R on)
               confines it to the disc.

Both fields are exactly zero outside their support, and ``area`` is the support as a
fraction of the frame, so at least 75 % of the frame stays exactly in place and the
frame's best-fit homography is the identity: the target is the field itself. (A
thin-plate spline left unconfined moves most of the frame a little, and the best-fit
homography of such a field is no longer the unmoved majority.)

Parameters (drawn when left out): ``area`` the support as a fraction of the frame,
log-uniform in regions.AREA_RANGE; ``peak`` the push at the core
end or the main handle, in ref-px, log-uniform in PEAK_RANGE; ``relit`` and
``relight_seed`` as for the add recipes. The field is capped so that its Jacobian's
spectral norm stays at most displace.LIP_MAX (no fold); the meta records the factor
(``cap``) and the measured peak (``peak_refpx``, the largest |u| over the cell centres).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from gconbench.scorer.builder.core import Base, RecipeResult
from gconbench.scorer.builder.displace import (
    LocalField,
    apply_move,
    cap_field,
    field_move,
    peak_refpx,
)
from gconbench.scorer.builder.regions import AREA_RANGE, ASPECT_RANGE, MARGIN_FRAC, log_uniform
from gconbench.scorer.builder.registry import register_recipe
from gconbench.scorer.grid import REFPX

PEAK_RANGE = (1.0, 32.0)  # ref-px, training draw of the push
STRETCH_K_RANGE = (-0.35, 0.5)  # s - 1 before the cap: squeeze to 0.65, stretch to 1.5
N_ANCHOR_RING = 12


def _px_per_refpx(theta: float, w: int, h: int) -> float:
    """Native px of a 1 ref-px displacement in direction theta (ref-px is anisotropic:
    normalized x 256, one normalized unit = W/2 px along x, H/2 px along y)."""
    return 1.0 / (2.0 * REFPX * math.hypot(math.cos(theta) / w, math.sin(theta) / h))


def _centre(rng: np.random.Generator, w: int, h: int, hx: float, hy: float) -> np.ndarray:
    """Uniform centre keeping a half-extent (hx, hy) inside the frame minus the margin;
    the frame centre along an axis where it does not fit."""
    out = []
    for size, half, frac in ((w, hx, MARGIN_FRAC), (h, hy, MARGIN_FRAC)):
        lo, hi = frac * size + half, size - frac * size - half
        out.append(rng.uniform(lo, hi) if lo < hi else size / 2.0)
    return np.array(out)


@dataclass(frozen=True)
class StretchField:
    c: tuple[float, float]  # centre, px
    theta: float  # axis angle
    a: float  # core half-length along the axis, px
    b: float  # core half-width across, px
    k: float  # s - 1

    def _frame(self, p: np.ndarray):
        e = np.array([math.cos(self.theta), math.sin(self.theta)])
        en = np.array([-e[1], e[0]])
        d = np.asarray(p, dtype=np.float64) - np.asarray(self.c)
        return e, en, d @ e / self.a, d @ en / self.b

    @staticmethod
    def _psi(r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ar = np.abs(r)
        psi = np.where(ar <= 1.0, r, np.where(ar < 2.0, np.sign(r) * (2.0 - ar), 0.0))
        dpsi = np.where(ar <= 1.0, 1.0, np.where(ar < 2.0, -1.0, 0.0))
        return psi, dpsi

    @staticmethod
    def _win(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        aq = np.abs(q)
        t = np.clip(aq - 1.0, 0.0, 1.0)
        win = np.where(aq <= 1.0, 1.0, 0.5 * (1.0 + np.cos(math.pi * t)))
        dwin = np.where((aq > 1.0) & (aq < 2.0), -0.5 * math.pi * np.sin(math.pi * t), 0.0)
        return win, dwin * np.sign(q)

    def u(self, p: np.ndarray) -> np.ndarray:
        e, _, r, q = self._frame(p)
        psi, _ = self._psi(r)
        win, _ = self._win(q)
        return (self.k * self.a * psi * win)[..., None] * e

    def jac(self, p: np.ndarray) -> np.ndarray:
        e, en, r, q = self._frame(p)
        psi, dpsi = self._psi(r)
        win, dwin = self._win(q)
        g_along = self.k * dpsi * win  # d|u| / dt
        g_across = self.k * self.a * psi * dwin / self.b  # d|u| / dn
        grad = g_along[..., None] * e + g_across[..., None] * en
        return e[:, None] * grad[..., None, :]

    def scaled(self, f: float) -> StretchField:
        return replace(self, k=self.k * f)


def _phi(d2: np.ndarray) -> np.ndarray:
    """Thin-plate kernel r^2 log r written in r^2 (0 at r = 0)."""
    return 0.5 * d2 * np.log(np.where(d2 > 0, d2, 1.0))


@dataclass(frozen=True)
class TpsField:
    ctrl: np.ndarray  # (n, 2) control points in conditioned units q = (p - origin) / scale
    coef: np.ndarray  # (n, 2) kernel coefficients
    aff: np.ndarray  # (3, 2) affine part: 1, q_x, q_y
    origin: tuple[float, float]
    scale: float
    amp: float = 1.0

    @classmethod
    def fit(cls, pts: np.ndarray, vals: np.ndarray, origin, scale: float) -> TpsField:
        """The interpolating thin-plate spline through ``vals`` (px) at ``pts`` (px)."""
        q = (np.asarray(pts, dtype=np.float64) - np.asarray(origin)) / scale
        n = len(q)
        k = _phi(((q[:, None, :] - q[None, :, :]) ** 2).sum(-1))
        pm = np.hstack([np.ones((n, 1)), q])
        lhs = np.zeros((n + 3, n + 3))
        lhs[:n, :n], lhs[:n, n:], lhs[n:, :n] = k, pm, pm.T
        rhs = np.zeros((n + 3, 2))
        rhs[:n] = vals
        sol = np.linalg.solve(lhs, rhs)
        return cls(q, sol[:n], sol[n:], tuple(float(v) for v in origin), float(scale))

    def _q(self, p: np.ndarray) -> np.ndarray:
        return (np.asarray(p, dtype=np.float64) - np.asarray(self.origin)) / self.scale

    def u(self, p: np.ndarray) -> np.ndarray:
        q = self._q(p)
        d2 = ((q[..., None, :] - self.ctrl) ** 2).sum(-1)
        out = _phi(d2) @ self.coef + self.aff[0] + q @ self.aff[1:]
        return self.amp * out

    def jac(self, p: np.ndarray) -> np.ndarray:
        q = self._q(p)
        diff = q[..., None, :] - self.ctrl  # (..., n, 2)
        d2 = (diff**2).sum(-1)
        g = np.where(d2 > 0, np.log(np.where(d2 > 0, d2, 1.0)) + 1.0, 0.0)  # grad phi / diff
        # [..., i, j] = sum_n coef[n, i] * g[n] * diff[n, j] + aff[1 + j, i]
        jq = np.einsum("ni,...n,...nj->...ij", self.coef, g, diff) + self.aff[1:].T
        return self.amp * jq / self.scale

    def scaled(self, f: float) -> TpsField:
        return replace(self, amp=self.amp * f)


@dataclass(frozen=True)
class DiscWindow:
    """``field`` x a raised-cosine window: 1 up to radius/2 from c, 0 from radius on."""

    field: LocalField
    c: tuple[float, float]
    radius: float

    def _w(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d = np.asarray(p, dtype=np.float64) - np.asarray(self.c)
        rho = np.sqrt((d**2).sum(-1)) / self.radius
        t = np.clip(2.0 * rho - 1.0, 0.0, 1.0)
        w = 0.5 * (1.0 + np.cos(math.pi * t))
        dw = np.where((rho > 0.5) & (rho < 1.0), -math.pi * np.sin(math.pi * t), 0.0)  # dw/drho
        unit = d / np.where(rho > 0, rho * self.radius, 1.0)[..., None]
        return w, (dw / self.radius)[..., None] * unit

    def u(self, p: np.ndarray) -> np.ndarray:
        w, _ = self._w(p)
        return w[..., None] * self.field.u(p)

    def jac(self, p: np.ndarray) -> np.ndarray:
        w, gw = self._w(p)
        return (
            w[..., None, None] * self.field.jac(p)
            + self.field.u(p)[..., :, None] * gw[..., None, :]
        )

    def scaled(self, k: float) -> DiscWindow:
        return replace(self, field=self.field.scaled(k))


def _moved(base: Base, img: np.ndarray, field: LocalField, meta: dict) -> RecipeResult:
    """``img`` moved by the capped field; sources outside the frame are reflected."""
    h, w = img.shape[:2]
    field, cap = cap_field(field, w, h)
    move = field_move(field)
    meta.update(cap=cap, peak_refpx=peak_refpx(move, w, h))
    return apply_move(base, img, move, meta, border=cv2.BORDER_REFLECT_101)


@register_recipe("stretch", violation="stretch")
def stretch(
    base: Base,
    rng: np.random.Generator,
    area: float | None = None,
    peak: float | None = None,
    relit: bool | None = None,
    relight_seed: int | None = None,
) -> RecipeResult:
    img, meta = base.start_b(rng, relit, relight_seed)
    h, w = img.shape[:2]
    area = log_uniform(rng, *AREA_RANGE) if area is None else float(area)
    peak = log_uniform(rng, *PEAK_RANGE) if peak is None else float(peak)
    aspect = log_uniform(rng, *ASPECT_RANGE)  # a / b
    theta = float(rng.uniform(0.0, math.pi))
    sign = 1.0 if rng.random() < 0.5 else -1.0
    a = 0.25 * math.sqrt(area * w * h * aspect)  # support 4a x 4b = area x W x H
    b = 0.25 * math.sqrt(area * w * h / aspect)
    hx = 2.0 * (abs(a * math.cos(theta)) + abs(b * math.sin(theta)))
    hy = 2.0 * (abs(a * math.sin(theta)) + abs(b * math.cos(theta)))
    c = _centre(rng, w, h, hx, hy)
    k = float(np.clip(sign * peak * _px_per_refpx(theta, w, h) / a, *STRETCH_K_RANGE))
    field = StretchField(c=(float(c[0]), float(c[1])), theta=theta, a=a, b=b, k=k)
    meta.update(
        area=area,
        peak=peak,
        aspect=aspect,
        theta=theta,
        centre=[float(c[0]), float(c[1])],
        half_axes=[a, b],
        k_drawn=k,
    )
    res = _moved(base, img, field, meta)
    res.meta["scale_s"] = 1.0 + k * res.meta["cap"]
    return res


@register_recipe("bend", violation="bend")
def bend(
    base: Base,
    rng: np.random.Generator,
    area: float | None = None,
    peak: float | None = None,
    relit: bool | None = None,
    relight_seed: int | None = None,
) -> RecipeResult:
    img, meta = base.start_b(rng, relit, relight_seed)
    h, w = img.shape[:2]
    area = log_uniform(rng, *AREA_RANGE) if area is None else float(area)
    peak = log_uniform(rng, *PEAK_RANGE) if peak is None else float(peak)
    radius = math.sqrt(area * w * h / math.pi)
    c = _centre(rng, w, h, radius, radius)
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    n_handles = int(rng.integers(1, 4))
    pts, vals = [c], []
    for i in range(n_handles):
        if i:
            rr, ang = 0.35 * radius * math.sqrt(rng.random()), rng.uniform(0.0, 2.0 * math.pi)
            pts.append(c + rr * np.array([math.cos(ang), math.sin(ang)]))
        t = theta + (float(rng.uniform(-0.5, 0.5)) if i else 0.0)
        m = peak * _px_per_refpx(t, w, h) * (float(rng.uniform(0.5, 1.0)) if i else 1.0)
        vals.append(m * np.array([math.cos(t), math.sin(t)]))
    ring = np.linspace(0.0, 2.0 * math.pi, N_ANCHOR_RING, endpoint=False)
    anchors = [c + radius * np.array([math.cos(t), math.sin(t)]) for t in ring]
    pts = np.array(pts + anchors)
    vals = np.vstack([np.array(vals), np.zeros((len(anchors), 2))])
    tps = TpsField.fit(pts, vals, origin=(float(c[0]), float(c[1])), scale=radius)
    field = DiscWindow(tps, c=(float(c[0]), float(c[1])), radius=radius)
    meta.update(
        area=area,
        peak=peak,
        theta=theta,
        centre=[float(c[0]), float(c[1])],
        radius=radius,
        n_handles=n_handles,
        handles=[[float(v) for v in p] for p in pts[:n_handles]],
    )
    return _moved(base, img, field, meta)
