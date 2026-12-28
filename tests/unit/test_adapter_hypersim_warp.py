"""Hypersim GT-warp adapter against a tiny 2-frame synthetic scene.

Builds the real Hypersim shape with two camera frames (a translated camera) and
asserts the adapter emits a per-anchor severity ladder of real negative controls:
identity at alpha 0, measured magnitude rising with alpha, geometry empty, paths
data-root-relative, and the rows classified ``broken`` by the separation report.

Covers both sampling modes. v1 (``alphas``) walks a fixed ladder of motion
fractions; v2 (``flow_targets``, the default) bisects alpha so each pair lands on a
requested measured flow in pixels. v1 is pinned explicitly here because
``runs/hypersim_calib`` reproduces from it.
"""

from __future__ import annotations

from itertools import pairwise

import h5py
import numpy as np
import pytest

from gconbench.data.adapters.hypersim_warp import _DEFAULT_ALPHAS, HypersimWarpAdapter
from gconbench.data.manifest import write_manifest
from gconbench.eval.calibration import load_calibration_pairs
from gconbench.utils.paths import resolve_in_data

SCENE = "ai_test_001"
CAM = "cam_00"


def _v1(root, **kw):
    """The legacy fixed-alpha ladder (now opt-in; v2 flow-targeting is the default)."""
    return HypersimWarpAdapter(root, alphas=_DEFAULT_ALPHAS, flow_targets=None, **kw)


def _h5w(path, arr):
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset", data=arr)


@pytest.fixture
def hypersim_root(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    scene = tmp_path / "hypersim" / SCENE
    detail = scene / "_detail"
    detail.mkdir(parents=True)
    (detail / "metadata_scene.csv").write_text(
        "parameter_name,parameter_value\nmeters_per_asset_unit,0.0254\n", encoding="utf-8"
    )
    # Two frames: same orientation, camera translated 60 asset units (~1.52 m) in x.
    orient = np.stack([np.eye(3), np.eye(3)])  # (2,3,3)
    pos = np.array([[0.0, 0.0, 0.0], [60.0, 0.0, 0.0]])  # (2,3)
    _h5w(detail / CAM / "camera_keyframe_orientations.hdf5", orient)
    _h5w(detail / CAM / "camera_keyframe_positions.hdf5", pos)

    img = scene / "images"
    # 64x64 (not 8x8): the flow-targeted ladder measures displacement in PIXELS, so
    # the frame has to be wide enough that a 20 px warp still leaves content inside
    # it. At fov60 this gives fx ~55, and a 1.52 m baseline at 3 m depth is ~28 px of
    # flow at alpha=1 -- enough to reach the low bins and to leave the high ones
    # genuinely unreachable, which is the case worth testing.
    size = 64
    # Structured color so the warp moves visible content; only frame 0 is read.
    color = np.zeros((size, size, 3), dtype=np.float16)
    color[..., 0] = np.linspace(0.1, 5.0, size, dtype=np.float16)[None, :]
    _h5w(img / f"scene_{CAM}_final_hdf5" / "frame.0000.color.hdf5", color)
    geom = img / f"scene_{CAM}_geometry_hdf5"
    # Near plane at 3 m so a ~1.5 m baseline gives several px of flow.
    for f in ("0000", "0001"):
        _h5w(geom / f"frame.{f}.depth_meters.hdf5", np.full((size, size), 3.0, dtype=np.float16))
    _h5w(geom / "frame.0000.semantic.hdf5", np.zeros((size, size), dtype=np.int16))
    return tmp_path / "hypersim"


def test_warp_adapter_emits_severity_ladder(hypersim_root):
    pairs = list(_v1(hypersim_root, anchor_stride=20).pairs())
    # One anchor (frame 0), one ladder of the 5 default alphas.
    assert len(pairs) == 5

    for p in pairs:
        assert p.source_id == "hypersim_warp"
        assert p.pair_kind == "synth_synth"
        assert p.license == "CC-BY-SA-3.0"
        assert p.provenance["role"] == "negative_control"
        assert p.provenance["control_polarity"] == "negative"
        assert p.provenance["family"] == "hypersim_viewpoint"
        # geometry empty (output viewpoint geometry is not represented here).
        assert p.geometry.depth_gt is None and p.geometry.camera is None
        # output written, data-root-relative, exists on disk.
        assert "\\" not in p.output.path and not p.output.path.startswith("/")
        assert resolve_in_data(p.output.path).is_file()

    sev = [float(p.provenance["warp_magnitude"]) for p in pairs]
    assert sev[0] == 0.0  # alpha 0 is the identity anchor
    assert all(b > a for a, b in pairwise(sev))  # measured magnitude rises with alpha
    assert pairs[0].provenance["expected_band"] == "consistent"
    assert pairs[-1].provenance["expected_band"] == "inconsistent"


def test_hole_guard_drops_degenerate_viewpoints(hypersim_root):
    # A strict hole cap drops the high-alpha (mostly-disoccluded) viewpoints but
    # always keeps the identity anchor and any low-hole step.
    pairs = list(_v1(hypersim_root, anchor_stride=20, max_hole_frac=0.1).pairs())
    assert 0 < len(pairs) < 5
    assert float(pairs[0].provenance["warp_magnitude"]) == 0.0  # alpha-0 anchor kept
    for p in pairs[1:]:
        assert float(p.provenance["hole_frac"]) <= 0.1


def test_warp_rows_classified_broken_in_report(hypersim_root, tmp_path):
    pairs = list(_v1(hypersim_root, anchor_stride=20).pairs())
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, pairs)
    meta = load_calibration_pairs(manifest)
    assert len(meta) == 5
    klasses = sorted(m["klass"] for m in meta.values())
    # alpha-0 identity is preserved; the four moved viewpoints are broken negatives.
    assert klasses == ["broken", "broken", "broken", "broken", "preserved"]
    for m in meta.values():
        assert m["family"] == "hypersim_viewpoint"
        if m["klass"] == "broken":
            assert m["polarity"] == "negative" and m["severity"] > 0.0


# --- v2: flow-targeted sampling -------------------------------------------
#
# The fixture's full frame-to-frame motion is ~28 px of flow, so the low bins are
# reachable and the high ones are not -- both halves of the contract.
_REACHABLE = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0)
_UNREACHABLE = (35.0, 60.0, 100.0, 160.0)


def test_v2_is_the_default_and_lands_on_its_flow_targets(hypersim_root):
    pairs = list(HypersimWarpAdapter(hypersim_root, anchor_stride=20).pairs())
    by_target = {float(p.provenance["flow_target"]): p for p in pairs}

    # Unreachable bins are DROPPED, not clamped onto a duplicate viewpoint.
    assert set(by_target) == set(_REACHABLE)

    for p in pairs:
        assert p.source_version == "v2"
        assert p.provenance["sampling"] == "flow_targeted"
        assert p.provenance["role"] == "negative_control"
        assert resolve_in_data(p.output.path).is_file()

    # The measured severity actually hits the bin it was aimed at. This is the whole
    # point of the mode: the flow histogram is uniform in pixels, not in alpha.
    for target, p in by_target.items():
        achieved = float(p.provenance["warp_magnitude"])
        if target == 0.0:
            assert achieved == 0.0  # the identity anchor
        else:
            assert abs(achieved - target) <= 0.05 * target


def test_v2_low_flow_bins_are_intrinsically_hole_free(hypersim_root):
    # The disocclusion confound is DESIGNED OUT of the low-flow regime rather than
    # filtered out after the fact: a small baseline cannot open a big hole. This is
    # the property that makes the 1-20 px band trustworthy.
    pairs = list(HypersimWarpAdapter(hypersim_root, anchor_stride=20).pairs())
    for p in pairs:
        target = float(p.provenance["flow_target"])
        hole = float(p.provenance["hole_frac"])
        if 0.0 < target <= 10.0:
            assert hole < 0.25, f"target {target}px opened hole_frac {hole}"
    # Holes TREND up with the requested flow. Not asserted pairwise-monotone: the
    # forward splat rounds to integer pixels, so at sub-pixel targets (0.5, 1 px) the
    # hole fraction is rounding noise rather than a function of the baseline.
    by_t = sorted(pairs, key=lambda q: float(q.provenance["flow_target"]))
    holes = [float(p.provenance["hole_frac"]) for p in by_t]
    half = len(holes) // 2
    assert np.mean(holes[half:]) > np.mean(holes[:half])


def test_v2_pair_ids_are_stable_across_reingest(hypersim_root):
    # pair_id keys off the requested TARGET, not the solved alpha, so a re-ingest on
    # a different numpy build cannot silently invalidate every --incremental cell.
    a = [p.pair_id for p in HypersimWarpAdapter(hypersim_root, anchor_stride=20).pairs()]
    b = [p.pair_id for p in HypersimWarpAdapter(hypersim_root, anchor_stride=20).pairs()]
    assert a == b and len(set(a)) == len(a)
    # ...and a different solver stride (a pure speed knob) must not move them either.
    c = [
        p.pair_id
        for p in HypersimWarpAdapter(hypersim_root, anchor_stride=20, solver_stride=1).pairs()
    ]
    assert c == a


def test_v1_and_v2_are_mutually_exclusive(hypersim_root):
    with pytest.raises(ValueError, match="not both"):
        HypersimWarpAdapter(hypersim_root, alphas=(0.0, 0.5), flow_targets=(0.0, 5.0))


def test_max_cams_per_scene_spreads_the_budget(hypersim_root):
    # With one cam in the fixture the cap is a no-op; what matters is that it does
    # not drop the scene entirely.
    pairs = list(HypersimWarpAdapter(hypersim_root, anchor_stride=20, max_cams_per_scene=1).pairs())
    assert pairs and {p.provenance["cam"] for p in pairs} == {CAM}
