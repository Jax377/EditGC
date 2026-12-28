"""Tests for the GT depth+pose forward-warp renderer.

Locks the properties the real-and-measurable negatives depend on: the identity
pose is the exact identity (the floor anchor), a known camera translation induces
the closed-form pixel flow, the warp is deterministic, and the measured flow grows
monotonically with the interpolation fraction (so the monotonicity report is
meaningful on real geometry).
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
import pytest

from gconbench.data.renderers.gtwarp import (
    forward_warp,
    interpolate_pose,
    median_flow_for_pose,
    relative_pose_delta,
    solve_alpha_for_flow,
    warp_severity,
)

# A pinhole at the image center; fx chosen so a 0.4 m baseline at Z=2 m shifts 2 px.
_K = np.array([[10.0, 0.0, 7.5], [0.0, 10.0, 7.5], [0.0, 0.0, 1.0]])
_RT_ID = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])


def _scene(size: int = 16, depth: float = 2.0):
    # A horizontal color ramp so a horizontal pixel shift is exactly checkable.
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    rgb[..., 0] = np.linspace(0, 255, size, dtype=np.uint8)[None, :]
    rgb[..., 1] = 128
    z = np.full((size, size), depth, dtype=np.float32)
    return rgb, z


def _rt_translate(dx: float) -> np.ndarray:
    # Camera center moved to (dx,0,0), same orientation: world->cam t = -R @ C.
    return np.array([[1.0, 0.0, 0.0, -dx], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])


def test_identity_pose_is_identity():
    rgb, z = _scene()
    warped, valid, flow = forward_warp(rgb, z, _K, _RT_ID, _RT_ID)
    assert np.array_equal(warped, rgb)
    assert valid.all()
    assert np.nanmax(flow) < 1e-6


def test_known_translation_shifts_pixels():
    rgb, z = _scene()
    rt_dst = _rt_translate(0.4)  # 0.4 m baseline -> fx*0.4/2 = 2 px leftward shift
    warped, _valid, flow = forward_warp(rgb, z, _K, _RT_ID, rt_dst)
    # Content moves left by 2 px: target column j receives source column j+2.
    inner = slice(0, rgb.shape[1] - 2)
    np.testing.assert_array_equal(warped[:, inner, 0], rgb[:, 2:, 0])
    assert np.isfinite(flow).all()
    np.testing.assert_allclose(np.nanmedian(flow), 2.0, atol=1e-6)


def test_pose_delta_reports_baseline_and_rotation():
    rot_deg, baseline_m = relative_pose_delta(_RT_ID, _rt_translate(0.4))
    assert rot_deg < 1e-6  # pure translation
    np.testing.assert_allclose(baseline_m, 0.4, atol=1e-9)


def test_alpha_zero_is_identity_anchor():
    rgb, z = _scene()
    rt_dst = _rt_translate(0.4)
    rt0 = interpolate_pose(_RT_ID, rt_dst, 0.0)
    np.testing.assert_allclose(rt0, _RT_ID, atol=1e-9)
    _, stats = warp_severity(rgb, z, _K, _RT_ID, rt0)
    assert stats["median_flow_px"] == 0.0


def test_severity_monotonic_in_alpha():
    rgb, z = _scene()
    rt_dst = _rt_translate(1.0)
    flows = []
    for a in (0.1, 0.3, 0.6, 1.0):
        rt_a = interpolate_pose(_RT_ID, rt_dst, a)
        flows.append(warp_severity(rgb, z, _K, _RT_ID, rt_a)[1]["median_flow_px"])
    assert all(b > a for a, b in pairwise(flows))


def test_deterministic():
    rgb, z = _scene()
    rt_dst = _rt_translate(0.6)
    a = forward_warp(rgb, z, _K, _RT_ID, rt_dst)[0]
    b = forward_warp(rgb, z, _K, _RT_ID, rt_dst)[0]
    assert np.array_equal(a, b)


def test_invalid_depth_makes_holes():
    rgb, z = _scene()
    z[0, 0] = np.nan  # sky/invalid -> not splatted
    _, _, flow = forward_warp(rgb, z, _K, _RT_ID, _RT_ID)
    assert np.isnan(flow[0, 0])


# flow-targeted sampling
#
# On the constant-depth plane the flow is closed-form: a camera translation dx at
# depth z shifts pixels by fx*dx/z, so with _K.fx=10 and z=2 a 20 m baseline gives
# 100 px at alpha=1, i.e. flow(alpha) == 100*alpha. That exact handle is what lets
# the solver's answers be checked against arithmetic rather than against itself.
_RT_FAR = np.array([[1.0, 0.0, 0.0, -20.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])


def _slanted(size: int = 64):
    # Depth ramps across the image, so subsampling is not a vacuous no-op. Sized so
    # a stride-4 subsample still leaves enough columns to estimate a median, which
    # is the regime the real frames (1024x768 -> ~49k samples at stride 4) live in.
    rgb = np.zeros((size, size, 3), dtype=np.uint8)
    z = np.linspace(2.0, 6.0, size, dtype=np.float32)[None, :].repeat(size, axis=0)
    return rgb, np.ascontiguousarray(z)


def test_median_flow_matches_the_rendered_severity():
    # The cheap estimator the solver bisects on must agree with the number the pair
    # actually REPORTS; if these ever diverge, the axis is targeting one quantity
    # and recording another.
    _rgb, z = _scene()
    rt_a = interpolate_pose(_RT_ID, _RT_FAR, 0.3)
    cheap = median_flow_for_pose(z, _K, _RT_ID, rt_a)
    rendered = warp_severity(_rgb, z, _K, _RT_ID, rt_a)[1]["median_flow_px"]
    np.testing.assert_allclose(cheap, rendered, rtol=1e-9)


def test_median_flow_monotone_in_alpha():
    # The property that makes bisection sound.
    _rgb, z = _slanted()
    flows = [
        median_flow_for_pose(z, _K, _RT_ID, interpolate_pose(_RT_ID, _RT_FAR, a))
        for a in (0.0, 0.05, 0.1, 0.25, 0.5, 1.0)
    ]
    assert flows[0] == 0.0
    assert all(b > a for a, b in pairwise(flows))


@pytest.mark.parametrize("target", [2.0, 5.0, 10.0, 20.0, 40.0, 80.0])
def test_solver_hits_the_target_flow(target):
    _rgb, z = _scene()
    alpha = solve_alpha_for_flow(z, _K, _RT_ID, _RT_FAR, target, stride=1)
    assert alpha is not None
    np.testing.assert_allclose(alpha, target / 100.0, rtol=0.02)  # flow == 100*alpha
    # And re-measuring the solved pose reproduces the requested flow.
    achieved = median_flow_for_pose(z, _K, _RT_ID, interpolate_pose(_RT_ID, _RT_FAR, alpha))
    np.testing.assert_allclose(achieved, target, rtol=0.02)


def test_unreachable_target_returns_none_rather_than_clamping():
    # Full motion is 100 px; asking for 500 px must decline, not silently return
    # alpha_max and pile duplicate viewpoints onto one bin.
    _rgb, z = _scene()
    assert solve_alpha_for_flow(z, _K, _RT_ID, _RT_FAR, 500.0) is None


def test_zero_target_is_the_identity_anchor():
    _rgb, z = _scene()
    assert solve_alpha_for_flow(z, _K, _RT_ID, _RT_FAR, 0.0) == 0.0


def _rt_orbit(dx: float, yaw_deg: float) -> np.ndarray:
    """Camera translated AND yawed: the motion Hypersim actually has."""
    a = np.radians(yaw_deg)
    r = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
    c = np.array([dx, 0.0, 0.0])
    return np.concatenate([r, (-r @ c)[:, None]], axis=1)


@pytest.mark.parametrize("stride", [1, 2, 4])
def test_subsampled_flow_agrees_with_the_full_grid_under_rotation(stride):
    # THE regression test for the targeting bug the pilot exposed. Subsampling the
    # depth grid without rescaling the intrinsics back-projects subsampled index i
    # through the full-res pinhole, biasing the flow -- but ONLY when the motion
    # rotates. A pure translation gives flow = fx*baseline/z, independent of pixel
    # coordinate, so the error cancels exactly and the bug is invisible. Hence the
    # yaw here: without it this test passes on the broken code.
    #
    # Stride is bounded by how many samples it leaves: 4 on this 64px fixture leaves
    # a 16x16 grid (~2.6% median error), which is already coarser than production
    # (stride 4 on 768x1024 leaves ~49k samples). Anything beyond that is measuring
    # the fixture, not the code.
    _rgb, z = _slanted()
    rt_dst = _rt_orbit(4.0, 12.0)
    ref = median_flow_for_pose(z, _K, _RT_ID, rt_dst, stride=1)
    got = median_flow_for_pose(z, _K, _RT_ID, rt_dst, stride=stride)
    assert ref > 5.0  # the fixture must actually move, or this proves nothing
    np.testing.assert_allclose(got, ref, rtol=0.05)


def test_stride_does_not_move_the_solution():
    # Subsampling is a speed knob for targeting only: it must not move where the
    # solver lands. Checked on a rotating motion, where a mis-scaled grid would.
    # Target sits under the fixture's full-motion flow (~14.5 px) so it is reachable.
    _rgb, z = _slanted()
    rt_dst = _rt_orbit(4.0, 12.0)
    full = solve_alpha_for_flow(z, _K, _RT_ID, rt_dst, 10.0, stride=1)
    sub = solve_alpha_for_flow(z, _K, _RT_ID, rt_dst, 10.0, stride=4)
    assert full is not None and sub is not None
    for alpha in (full, sub):
        achieved = median_flow_for_pose(z, _K, _RT_ID, interpolate_pose(_RT_ID, rt_dst, alpha))
        np.testing.assert_allclose(achieved, 10.0, rtol=0.05)
