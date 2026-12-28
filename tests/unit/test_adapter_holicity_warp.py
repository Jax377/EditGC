"""HoliCity GT-warp adapter against a tiny synthetic seed crop.

Builds one on-disk HoliCity-shaped seed (a textured 64x64 crop with a planar-Z depth
GT and an fov90 camera) plus a seeds manifest referencing it, then asserts the adapter
emits a flow-targeted ladder of real negative controls off a SYNTHESIZED lateral dolly:
identity at flow 0, measured magnitude tracking the requested flow, unreachable high bins
dropped (never duplicated), geometry empty, paths data-root-relative, license inherited.

With a 64px fixture the synthetic dolly's max flow is ~fx*baseline_frac ~= 26 px, so the
>=35 px bins are legitimately unreachable and must be dropped -- which pins the
None-drop path. The hole-excess skip is exercised on real data by the pilot, not here, so
it is disabled (max_hole_excess large) to isolate the ladder mechanics on a flat plane.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from gconbench.data.adapters._gt_io import imageref_for_existing, write_npy_arrayref
from gconbench.data.adapters.holicity_warp import HoliCityWarpAdapter
from gconbench.data.manifest import write_manifest
from gconbench.schema import CameraIntrinsicsExtrinsics, CanonicalPair, Geometry
from gconbench.utils.paths import data_root, resolve_in_data, runs_root

CROP_ID = "PANOxyz_LD_000_00"
HW = 64
LICENSE = "Non-commercial research"


@pytest.fixture
def seeded_root(tmp_path, monkeypatch):
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path / "data"))
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path / "runs"))
    data = data_root()

    # Textured crop jpg (non-trivial warp), under the real HoliCity image layout.
    jpg_rel = f"holicity/perspective/image-v1/image-v1/2019-04/{CROP_ID}_imag.jpg"
    (data / jpg_rel).parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, size=(HW, HW, 3), dtype=np.uint8)).save(data / jpg_rel)

    # Planar-Z depth: a plane at 5 m with the top 8 rows sky (NaN), like a real crop.
    depth = np.full((HW, HW), 5.0, dtype=np.float32)
    depth[:8] = np.nan
    depth_ref = write_npy_arrayref(
        depth, f"holicity/canonical/{CROP_ID}/depth_gt.npy", unit="meters"
    )

    # fov90 pinhole, identity world->cam (camera at origin looking +z), OpenCV.
    cam = CameraIntrinsicsExtrinsics(
        K=[[32.0, 0.0, 32.0], [0.0, 32.0, 32.0], [0.0, 0.0, 1.0]],
        Rt=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        image_height=HW,
        image_width=HW,
    )
    input_ref = imageref_for_existing(jpg_rel)
    seed = CanonicalPair(
        pair_id=f"seed_{CROP_ID}",
        source_id="holicity",
        source_version="v1",
        pair_kind="modality",
        input=input_ref,
        output=input_ref,
        geometry=Geometry(depth_gt=depth_ref, camera=cam),
        license=LICENSE,
        provenance={
            "role": "gt_validation",
            "crop_id": CROP_ID,
            "scene_key": f"holicity/{CROP_ID}",
        },
    )
    write_manifest(runs_root() / "seedrun" / "inputs.jsonl", [seed])
    return CROP_ID


def test_holicity_warp_ladder(seeded_root):
    ad = HoliCityWarpAdapter(
        data_root() / "holicity",
        seeds_rel="seedrun/inputs.jsonl",
        max_hole_excess=1.0,  # disable the hole skip; isolate ladder mechanics on a plane
    )
    pairs = list(ad.pairs())
    assert pairs, "adapter emitted no pairs"

    # Every pair: a synthetic-derived negative control, geometry empty, portable paths.
    for p in pairs:
        assert p.pair_kind == "synth_synth"
        assert p.geometry == Geometry()
        assert p.provenance["role"] == "negative_control"
        assert p.provenance["control_polarity"] == "negative"
        assert p.license == LICENSE
        assert "\\" not in p.output.path and not p.output.path.startswith("/")
        assert resolve_in_data(p.output.path).exists()
        assert float(p.provenance["hole_frac_excess"]) >= 0.0

    by_target = {
        float(p.provenance["flow_target"]): float(p.provenance["warp_magnitude"]) for p in pairs
    }

    # Identity anchor: the flow-0 bin exists, sits at exactly 0 px, alpha 0, band consistent.
    assert 0.0 in by_target and by_target[0.0] == 0.0
    anchor = next(p for p in pairs if float(p.provenance["flow_target"]) == 0.0)
    assert float(anchor.provenance["alpha"]) == 0.0
    assert anchor.provenance["expected_band"] == "consistent"

    # Reachable bins (<= ~26 px on this 64px fixture) land near their target and rise
    # monotonically; unreachable bins (>= 35 px) are dropped, not clamped/duplicated.
    for tgt in (0.5, 2.0, 8.0, 20.0):
        assert tgt in by_target, f"expected reachable bin {tgt} missing"
        assert abs(by_target[tgt] - tgt) <= 0.15 * tgt + 0.05
    for tgt in (35.0, 60.0, 160.0):
        assert tgt not in by_target, f"unreachable bin {tgt} should have been dropped"

    targets_sorted = sorted(by_target)
    mags = [by_target[t] for t in targets_sorted]
    assert mags == sorted(mags), "measured magnitude not monotone in flow target"
    # Non-anchor rows are the inconsistent (broken-geometry) band.
    assert all(
        p.provenance["expected_band"] == "inconsistent"
        for p in pairs
        if float(p.provenance["warp_magnitude"]) > 0.0
    )
