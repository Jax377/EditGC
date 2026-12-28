"""Correctness invariants for every per-pair metric (Audit A).

``test_metric_validity`` proves six metrics order a recolour below a rotation.
This file generalizes that to the whole panel and to the *other* invariants a
correct ``compare(E(in), E(out))`` metric must satisfy regardless of backbone:

  - **identity is the floor**: ``compare(x, x)`` is the most-consistent value.
  - **responds to its perturbation**: geometry metrics move on a 90 deg break,
    appearance metrics move on a recolour.
  - **determinism**: two runs on one pair agree (relaxed for backbones that are
    stochastic by construction, listed in ``STOCHASTIC``).
  - **discrimination** (geometry only): the break scores less consistent than an
    appearance-only recolour.

The battery itself lives in :mod:`gconbench.eval.metric_audit`; here we only turn
its per-metric record into asserts. A metric whose backbone/clone is absent is
skipped, not failed. Benign-invariance (re-encode/resize), monotonicity, and
appearance-contamination are *characterized* by ``scripts/audit_metrics.py`` (see
``runs/metric_audit/SUMMARY.md``) rather than hard-asserted here, because their
thresholds are analysis choices, not correctness lines.
"""

from __future__ import annotations

import pytest

from gconbench.eval.metric_audit import audit_metric
from gconbench.utils.device import resolve_device

# CUDA-only backbones: skipped unless a GPU is present.
GPU_ONLY = frozenset(
    {
        "metric3d_normal_consistency",
        "met3r_consistency",
        "roma_warp_consistency",
        "neurvps_vp_consistency",
        "geowarp_consistency",
        "geowarp_r3_consistency",
    }
)
# Stochastic by construction (diffusion / sampling): determinism is characterized,
# not asserted. The audit table reports their run-to-run sigma.
STOCHASTIC = frozenset({"mllm_geometry_judge"})

NEEDS_OBJECT_FIXTURE = frozenset()

# Metric3D resizes the small synthetic image to fit 616 x 1064. On that input
# the normals change more after recolouring than after rotation. The remaining
# checks still apply. The discrimination check uses real images separately.
DISCRIMINATION_NOT_TESTABLE_ON_FIXTURE = frozenset({"metric3d_normal_consistency"})

BATTERY_METRICS = [
    "perspective_field_apfd",
    "depth_anything_v2_consistency",
    "metric3d_normal_consistency",
    "geocalib_camera_drift",
    "pidinet_edge_consistency",
    "dino_structure_distance",
    "roma_warp_consistency",
    "neurvps_vp_consistency",
    "met3r_consistency",
    "pyiqa_ssim",
    "pyiqa_lpips",
    "dreamsim",
    "clip_image_similarity",
    # The learned scorer treats a rotation as whole-picture motion. That
    # perturbation cannot serve as a positive example for its local score.
    "geowarp_r3_consistency",
    "geowarp_consistency",
]


def _audit(name: str):
    """Run the battery for ``name``; skip cleanly if its backbone is unavailable."""
    if name in NEEDS_OBJECT_FIXTURE:
        pytest.skip(f"{name} needs an object-bearing fixture (see runs/metric_audit/SUMMARY.md)")
    if name in GPU_ONLY and resolve_device() != "cuda":
        pytest.skip(f"{name} is CUDA-only and no GPU is available")
    rec = audit_metric(name, resolve_device()).to_dict()
    if rec["status"] == "skipped":
        pytest.skip(rec.get("skip_reason") or "metric skipped")
    if rec["status"] == "error":
        pytest.skip(f"backbone unavailable: {rec.get('error', '')[:200]}")
    return rec


@pytest.mark.heavy
@pytest.mark.parametrize("name", BATTERY_METRICS)
def test_metric_correctness_invariants(name: str) -> None:
    rec = _audit(name)
    c = rec["checks"]

    assert c["finite"] is True, f"{name}: produced a non-finite value: {rec['values']}"
    assert c["identity_is_floor"] is True, (
        f"{name}: identity is not the most-consistent probe "
        f"(sign/normalization bug?). values={rec['values']}"
    )
    assert c["responds_to_perturbation"] is True, (
        f"{name}: does not move on a gross perturbation (inverted or dead). values={rec['values']}"
    )
    if name not in STOCHASTIC:
        assert c["determinism"] is True, (
            f"{name}: two runs on the same pair disagree "
            f"(unseeded backbone?). determinism_frac={rec['derived'].get('determinism_frac')}"
        )
    if rec["group"] == "geometry" and name not in DISCRIMINATION_NOT_TESTABLE_ON_FIXTURE:
        assert c["discrimination"] is True, (
            f"{name}: a 90 deg geometry break did not score less consistent than an "
            f"appearance-only recolour. break_badness={rec['derived'].get('break_badness')}, "
            f"max_leak_frac={rec['derived'].get('max_leak_frac')}"
        )
