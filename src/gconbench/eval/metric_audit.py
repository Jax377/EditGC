"""Metric invariant battery (Audit A: "does each metric work correctly?").

The separation experiment answers *where* metrics fail (AUROC, contamination).
This module answers the prior question: is each metric's implementation *correct*,
or is a "failure" actually a bug (sign flip, resize mishandling, unseeded
stochastic backbone, degenerate constant)? Correctness gates validity: a
contamination finding is only a finding once the metric is known not to be broken.

Every consistency metric is ``compare(E(input), E(output))``. On a battery of
synthetic pairs with *known* answers we check a set of invariants that must hold
regardless of the backbone:

  - **identity floor**: ``compare(x, x)`` must be the most-consistent value
    (== 0 for a drift metric, == max for a similarity metric). A non-floor here
    is a normalization/sign bug.
  - **determinism**: two runs on the same pair must match. A gap flags an
    unseeded stochastic backbone (diffusion depth, a VLM judge); its run-to-run
    sigma *is* its noise floor and must be reported, not hidden.
  - **benign invariance**: a re-encode (JPEG) and a uniform resize of the output
    must stay near the floor. This is exactly the class the resolution/AR issue
    lived in.
  - **responds to its perturbation**: a geometry metric must move on a gross
    geometry break (90 deg rotation); an appearance metric must move on a recolour.
    A metric that does not respond at all is broken (or inverted).
  - **discrimination** (geometry only): the geometry break must score *less
    consistent* than an appearance-only recolour. This generalizes the existing
    ``test_metric_validity`` recolour < rotate ordering to every metric.
  - **monotonicity** (geometry only): the value must rise with true warp severity
    on the ``homography_tilt`` ladder (the family every metric tracks in
    separation-experiment arm 1), so the raw number is a graded measure, not just
    a detector.

All perturbations use :func:`gconbench.data.renderers.synthwarp.apply_warp`, the
thesis's own warp definitions, so this battery is consistent with the calibration
set. Direction (lower/higher = more consistent) comes from the authoritative
:data:`gconbench.viewer.metric_info.METRIC_INFO` table.

The battery is deliberately runnable **per metric in isolation** so the driver
(``scripts/audit_metrics.py``) can subprocess each one and survive a native
backbone crash, the same reason the eval runner is ``--incremental``. Each
metric is scored through :class:`gconbench.utils.torch_state.IsolatedMetric`,
like in both eval runners, so the battery measures the metric in the numerics
state it is run at in production.
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from gconbench.data.renderers.synthwarp import apply_warp
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.utils.hashing import sha256_file
from gconbench.viewer.metric_info import info_for

# --- tolerances (fractions of the metric's own gross-break response) ----------
# Each invariant is judged relative to how far a *gross* geometry break (90 deg
# rotation) moves the metric, so the thresholds are unit-free and comparable
# across deg / nRMSE / px / cosine metrics.
DETERMINISM_FRAC = 0.02  # two runs must agree to within 2% of a gross break
WATCH_FRAC = 0.30  # re-encode/resize above this is *noted* as sensitivity (not a fail)
FRAGILE_LEAK_FRAC = 0.60  # aggressive-hue leak above this => noted as OOD-fragile
MONO_MIN = 0.5  # Spearman(value, severity) >= this to pass monotonicity
LADDER_SEVERITIES = (0.25, 0.5, 0.75, 1.0)
LADDER_FAMILY = "homography_tilt"

# Backbones stochastic by construction (diffusion / sampling): determinism is
# characterized (run-to-run sigma reported), not gated.
STOCHASTIC_METRICS = frozenset({"mllm_geometry_judge"})


def _asymmetric_scene(size: int = 256) -> np.ndarray:
    """Up/down- and left/right-asymmetric structured scene.

    Asymmetry is required: a 90 deg rotation must actually change perspective,
    depth layout, line orientation and edge position, else the geometry break
    would look identical to the identity anchor. Mirrors the scene used in
    ``tests/unit/test_metric_validity.py``.
    """
    h = w = size
    yy, _xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = (yy / max(h - 1, 1) * 200.0).astype(np.uint8)
    arr = np.stack([base, (base * 0.6).astype(np.uint8), (255 - base).astype(np.uint8)], -1)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img)
    vx, vy = int(w * 0.7), int(h * 0.3)
    for x0 in range(0, w, 24):
        d.line([(x0, h - 1), (vx, vy)], fill=(255, 255, 255), width=2)
    d.rectangle([w // 8, h // 8, w // 3, h // 3], fill=(20, 20, 20))
    d.rectangle([w * 3 // 5, h * 2 // 3, w * 9 // 10, h * 9 // 10], fill=(210, 40, 40))
    return np.asarray(img, dtype=np.uint8)


def _write_ref(arr: np.ndarray, path: Path, data_root: Path, *, jpeg: bool = False) -> ImageRef:
    img = Image.fromarray(arr)
    if jpeg:
        img.save(path, format="JPEG", quality=92)
    else:
        img.save(path)
    rel = path.relative_to(data_root).as_posix()
    # Re-read to get the on-disk dimensions (a resize probe changes them).
    with Image.open(path) as reopened:
        w, h = reopened.size
    return ImageRef(
        path=rel, sha256=sha256_file(path), height=h, width=w, channels=3, colorspace="sRGB"
    )


def _pair(pair_id: str, in_ref: ImageRef, out_ref: ImageRef) -> CanonicalPair:
    return CanonicalPair(
        pair_id=pair_id,
        source_id="metric_audit",
        source_version="v1",
        pair_kind="model_edit",
        input=in_ref,
        output=out_ref,
        geometry=Geometry(),
        license="CC0",
        provenance={"adapter_version": "0.1.0"},
    )


@dataclass
class Fixtures:
    """The synthetic probe pairs, all sharing one input scene."""

    identity: CanonicalPair
    reencode: CanonicalPair
    resize: CanonicalPair
    photo_hue: CanonicalPair
    photo_brightness: CanonicalPair
    break_rot90: CanonicalPair
    ladder: list[tuple[float, CanonicalPair]]  # (severity, pair) rising warp


def build_fixtures(data_root: Path, size: int = 256, seed: int = 0) -> Fixtures:
    """Write every probe image under ``data_root`` and return the pairs.

    ``GCONBENCH_DATA_ROOT`` must be set to ``data_root`` by the caller so the
    metric's image loader resolves the relative paths.
    """
    scene = data_root / "scene"
    scene.mkdir(parents=True, exist_ok=True)
    base = _asymmetric_scene(size)
    in_ref = _write_ref(base, scene / "in.png", data_root)

    # Identity: bit-exact copy => the most-consistent anchor.
    identity_ref = _write_ref(base.copy(), scene / "identity.png", data_root)

    # Benign: JPEG re-encode (lossy but geometry-identical) and a uniform 0.75x
    # resize (different resolution, same content) => must stay near the floor.
    reencode_ref = _write_ref(base, scene / "reencode.jpg", data_root, jpeg=True)
    small = np.asarray(
        Image.fromarray(base).resize((int(size * 0.75), int(size * 0.75)), Image.BICUBIC),
        dtype=np.uint8,
    )
    resize_ref = _write_ref(small, scene / "resize.png", data_root)

    # Appearance-only (geometry preserved): a chroma swing and a luma swing.
    # Separating hue vs brightness leak localizes *which* channel a metric reads.
    hue = apply_warp(base, "hue", 0.5, seed=seed)
    bright = apply_warp(base, "brightness", 0.5, seed=seed)
    photo_hue_ref = _write_ref(hue, scene / "photo_hue.png", data_root)
    photo_bright_ref = _write_ref(bright, scene / "photo_brightness.png", data_root)

    # Gross geometry break: 90 deg rotation (the reference scale for every frac).
    rot = np.rot90(base, k=1).copy()
    break_ref = _write_ref(rot, scene / "break_rot90.png", data_root)

    # Monotonicity ladder: rising homography_tilt severity.
    ladder: list[tuple[float, CanonicalPair]] = []
    for sev in LADDER_SEVERITIES:
        warped = apply_warp(base, LADDER_FAMILY, sev, seed=seed)
        ref = _write_ref(warped, scene / f"ladder_{sev:.2f}.png", data_root)
        ladder.append((sev, _pair(f"ladder_{sev:.2f}", in_ref, ref)))

    return Fixtures(
        identity=_pair("identity", in_ref, identity_ref),
        reencode=_pair("reencode", in_ref, reencode_ref),
        resize=_pair("resize", in_ref, resize_ref),
        photo_hue=_pair("photo_hue", in_ref, photo_hue_ref),
        photo_brightness=_pair("photo_brightness", in_ref, photo_bright_ref),
        break_rot90=_pair("break_rot90", in_ref, break_ref),
        ladder=ladder,
    )


def _spearman(xs: list[float], ys: list[float]) -> float | None:
    """Spearman rank correlation, no scipy. ``None`` if undefined (constant input)."""
    n = len(xs)
    if n < 3:
        return None

    def rank(v: list[float]) -> np.ndarray:
        order = np.argsort(v, kind="stable")
        r = np.empty(n, dtype=np.float64)
        r[order] = np.arange(n, dtype=np.float64)
        # average ties
        vals = np.asarray(v, dtype=np.float64)
        for uv in np.unique(vals):
            mask = vals == uv
            if mask.sum() > 1:
                r[mask] = r[mask].mean()
        return r

    rx, ry = rank(xs), rank(ys)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def _ladder_degenerate(ladder: list[dict[str, Any]]) -> bool | None:
    """True if the warp ladder is a constant (metric resolves no geometry here)."""
    vs = [d["value"] for d in ladder if d.get("value") is not None]
    if len(vs) < 3:
        return None
    arr = np.asarray(vs, dtype=np.float64)
    return bool(arr.std() <= 1e-9 * (abs(float(arr.mean())) + 1.0))


def evaluate(
    values: dict[str, Any], *, group: str, lower_better: bool, stochastic: bool = False
) -> tuple[dict[str, Any], dict[str, Any], str, list[str]]:
    """Pure classifier: raw probe values -> (derived, checks, status, notes).

    Direction-aware via ``badness`` (distance from the identity floor in the
    less-consistent direction). Reused live (``run_battery``) and offline
    (``scripts/audit_metrics.py --reaggregate``), so a taxonomy change never
    re-runs a backbone. Correctness-only: the discrimination gate uses the
    *gentle* recolour (matching ``test_metric_validity``); the aggressive-hue
    leak is reported as an OOD-fragility *screen*, not a contamination verdict
    (contamination is the real-data illum-rho experiment's job, docs/metrics.md).
    """
    v_id = values.get("identity")
    v_id2 = values.get("identity_rerun")
    v_re = values.get("reencode")
    v_rs = values.get("resize")
    v_hue = values.get("photo_hue")  # aggressive chroma swing (leak screen)
    v_br = values.get("photo_brightness")  # gentle luma swing (discrimination gate)
    v_brk = values.get("break_rot90")
    ladder = values.get("ladder", [])

    def badness(v: float | None) -> float | None:
        if v is None or v_id is None or not math.isfinite(v):
            return None
        return (v - v_id) if lower_better else (v_id - v)

    b_brk, b_hue, b_br = badness(v_brk), badness(v_hue), badness(v_br)
    b_re, b_rs = badness(v_re), badness(v_rs)
    scale = b_brk if (b_brk is not None and b_brk > 1e-9) else None

    probe_vals = [v_id, v_id2, v_re, v_rs, v_hue, v_br, v_brk]
    finite = all(v is not None and math.isfinite(v) for v in probe_vals) and all(
        d.get("value") is not None and math.isfinite(d["value"]) for d in ladder
    )

    det_abs = abs(v_id - v_id2) if (v_id is not None and v_id2 is not None) else None
    det_frac = (det_abs / scale) if (det_abs is not None and scale) else None
    re_frac = (abs(b_re) / scale) if (b_re is not None and scale) else None
    rs_frac = (abs(b_rs) / scale) if (b_rs is not None and scale) else None
    leak_hue = (b_hue / scale) if (b_hue is not None and scale) else None
    leak_br = (b_br / scale) if (b_br is not None and scale) else None

    sevs = [d["severity"] for d in ladder if d.get("value") is not None]
    lvals = [d["value"] for d in ladder if d.get("value") is not None]
    mono = _spearman(sevs, lvals) if len(lvals) >= 3 else None
    if not lower_better and mono is not None:
        mono = -mono  # a similarity metric should DEcrease with warp severity

    responds = scale is not None
    discrimination = (
        (b_brk is not None and b_br is not None and b_brk > b_br) if group == "geometry" else None
    )
    other_b = [b for b in [b_re, b_rs, b_hue, b_br, b_brk] if b is not None]
    identity_is_floor = all(b >= -1e-6 for b in other_b) if other_b else None
    degenerate = _ladder_degenerate(ladder) if group == "geometry" else None
    det_ok = bool(stochastic or (det_frac is not None and det_frac <= DETERMINISM_FRAC))

    derived = {
        "break_badness": b_brk,
        "scale": scale,
        "determinism_abs": det_abs,
        "determinism_frac": det_frac,
        "reencode_frac": re_frac,
        "resize_frac": rs_frac,
        "leak_hue_frac": leak_hue,
        "leak_brightness_frac": leak_br,
        "max_leak_frac": max([x for x in [leak_hue, leak_br] if x is not None], default=None),
        "monotonicity_spearman": mono,
        "ladder_degenerate": degenerate,
    }
    checks = {
        "finite": finite,
        "identity_is_floor": identity_is_floor,
        "responds_to_perturbation": responds,
        "determinism": det_ok,
        "discrimination": discrimination,
        "monotonicity": (mono is not None and mono >= MONO_MIN) if group == "geometry" else None,
    }

    notes: list[str] = []
    if re_frac is not None and re_frac > WATCH_FRAC:
        notes.append(f"codec_sensitive(reencode={re_frac:.2f})")
    if rs_frac is not None and rs_frac > WATCH_FRAC:
        notes.append(f"resize_sensitive({rs_frac:.2f})")
    if group == "geometry" and leak_hue is not None and leak_hue > FRAGILE_LEAK_FRAC:
        notes.append(f"synthetic_hue_fragile(leak={leak_hue:.2f})")
    if stochastic and det_frac is not None and det_frac > DETERMINISM_FRAC:
        notes.append(f"stochastic(sigma_frac={det_frac:.3f})")

    broken = (
        not finite
        or identity_is_floor is False
        or responds is False
        or det_ok is False
        or (group == "geometry" and discrimination is False)
    )
    if broken:
        status = "broken"
    elif group == "geometry" and degenerate:
        status = "degenerate"  # deterministic but returns a constant => uninformative here
    else:
        status = "ok"
    return derived, checks, status, notes


@dataclass
class BatteryRecord:
    metric: str
    group: str
    lower_better: bool
    device: str
    status: str = "ok"
    skipped: bool = False
    skip_reason: str | None = None
    error: str | None = None
    values: dict[str, Any] = field(default_factory=dict)
    derived: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "group": self.group,
            "lower_better": self.lower_better,
            "device": self.device,
            "status": self.status,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "error": self.error,
            "values": self.values,
            "derived": self.derived,
            "checks": self.checks,
            "notes": self.notes,
        }


def _score(metric: Any, pair: CanonicalPair) -> tuple[float | None, str | None]:
    """Run one metric on one pair. Returns (value, skip_reason). value=None on skip."""
    res = metric(pair)
    if res.skipped:
        return None, res.skip_reason or "skipped (no reason given)"
    return float(res.value), None


def run_battery(
    metric: Any, fixtures: Fixtures, *, group: str, lower_better: bool, device: str, name: str
) -> BatteryRecord:
    """Run the invariant battery for one already-constructed metric instance.

    Direction-aware: ``badness(v)`` is how far a value sits from the identity
    floor in the less-consistent direction, so every comparison works for both
    drift (lower_better) and similarity (higher_better) metrics.
    """
    rec = BatteryRecord(metric=name, group=group, lower_better=lower_better, device=device)

    # Identity first: it is the reference floor and the first thing that can skip.
    v_id, skip = _score(metric, fixtures.identity)
    if skip is not None:
        rec.skipped = True
        rec.skip_reason = skip
        rec.status = "skipped"
        return rec
    v_id2, _ = _score(metric, fixtures.identity)  # determinism re-run
    v_re, _ = _score(metric, fixtures.reencode)
    v_rs, _ = _score(metric, fixtures.resize)
    v_hue, _ = _score(metric, fixtures.photo_hue)
    v_br, _ = _score(metric, fixtures.photo_brightness)
    v_brk, _ = _score(metric, fixtures.break_rot90)
    ladder_vals = [(sev, _score(metric, p)[0]) for sev, p in fixtures.ladder]

    rec.values = {
        "identity": v_id,
        "identity_rerun": v_id2,
        "reencode": v_re,
        "resize": v_rs,
        "photo_hue": v_hue,
        "photo_brightness": v_br,
        "break_rot90": v_brk,
        "ladder": [{"severity": s, "value": v} for s, v in ladder_vals],
    }

    derived, checks, status, notes = evaluate(
        rec.values, group=group, lower_better=lower_better, stochastic=name in STOCHASTIC_METRICS
    )
    rec.derived, rec.checks, rec.status, rec.notes = derived, checks, status, notes
    return rec


def audit_metric(name: str, device: str) -> BatteryRecord:
    """Construct ``name`` via the registry and run the battery in a temp data root.

    Catches construction/first-call errors (missing clone, OOM, import failure)
    and records them, so the driver gets a record rather than an exception. A
    hard native crash (segfault) still kills the process; that is why the driver
    subprocesses each metric.
    """
    import os

    from gconbench.metrics import load_all, registry
    from gconbench.utils.torch_state import IsolatedMetric  # imports torch: keep it lazy

    load_all()
    info = info_for(name)
    group = info.group if info else "geometry"
    lower_better = info.lower_better if info else True

    with tempfile.TemporaryDirectory(prefix="metric_audit_") as td:
        data_root = Path(td)
        prev = os.environ.get("GCONBENCH_DATA_ROOT")
        os.environ["GCONBENCH_DATA_ROOT"] = str(data_root)
        try:
            fixtures = build_fixtures(data_root)
            try:
                # Same contract as the eval runners: every probe runs under the flags
                # the metric declares (``torch_globals``, torch's defaults if absent),
                # so a battery value is the value a production run reports.
                metric = IsolatedMetric(registry.get(name)(device=device))
            except Exception as exc:  # construction failure (missing clone, etc.)
                return BatteryRecord(
                    metric=name,
                    group=group,
                    lower_better=lower_better,
                    device=device,
                    status="error",
                    error=f"construct: {type(exc).__name__}: {exc}",
                )
            try:
                return run_battery(
                    metric,
                    fixtures,
                    group=group,
                    lower_better=lower_better,
                    device=device,
                    name=name,
                )
            except Exception as exc:
                import traceback

                return BatteryRecord(
                    metric=name,
                    group=group,
                    lower_better=lower_better,
                    device=device,
                    status="error",
                    error=f"run: {type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                )
        finally:
            if prev is None:
                os.environ.pop("GCONBENCH_DATA_ROOT", None)
            else:
                os.environ["GCONBENCH_DATA_ROOT"] = prev


# Metrics the battery covers: per-pair consistency + appearance. Excludes the
# set-level clean_fid (one number per run, not per pair) and the *_vs_gt metrics
# (they require dataset ground truth, a separate GT-agreement audit).
def battery_metric_names() -> list[str]:
    from gconbench.metrics import load_all, registry

    load_all()
    names = []
    for n in registry.all_names():
        info = info_for(n)
        if info is None or info.group == "set":
            continue
        if n.endswith("_vs_gt"):
            continue
        names.append(n)
    return sorted(names)
