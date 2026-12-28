"""HoliCity GT-warp adapter: real, measurable geometric NEGATIVE controls (outdoor).

The counterpart to ``hypersim_warp`` on real *outdoor* data. Where ``hypersim_warp``
interpolates between two real Hypersim frames, a HoliCity crop is a single image with
one GT pose, so there is no frame-to-frame motion to interpolate. Instead this adapter
synthesizes a novel viewpoint: a lateral dolly of the camera center whose baseline is
scaled by the crop's median valid depth (``baseline = baseline_frac * median_depth``),
then forward-warps the crop's pixels into it with the crop's real planar-Z depth GT
(``renderers/gtwarp.py``). The parallax is therefore physically real and depth-grounded,
and the measured per-pixel reprojection displacement (median px) is the exact severity
that feeds the same separation / monotonicity report as ``synthwarp`` and
``hypersim_warp`` (read by ``eval/calibration.py`` via ``role == "negative_control"``).
This is the real-outdoor rho-flow negative axis.

Each crop yields a flow-targeted ladder: ``solve_alpha_for_flow`` bisects the dolly
fraction so each pair lands on a requested measured flow (0.5 .. 160 px); ``alpha == 0``
is the identity anchor (zero geometry change). Scaling the baseline by median depth makes
the alpha=1 flow ~``fx * baseline_frac`` px regardless of scene scale, so every bin is
reachable on every crop.

The adapter treats sky and depth values as follows.

  - **~50% sky.** HoliCity depth is planar Z with 0 = sky/invalid (NaN in the GT array),
    so raw ``hole_frac`` is dominated by sky at EVERY alpha, including 0. The confound is
    real DISOCCLUSION, which is the excess of holes over that sky baseline. This adapter
    skips a warp only when ``hole_frac_excess > max_hole_excess`` (disocclusion), not on
    raw holes, so a sky-heavy crop is not wrongly dropped.
  - **planar Z, no ray conversion.** HoliCity depth is already planar Z (OPPOSITE of
    Hypersim), so ``gtwarp`` (which expects planar Z) consumes ``depth_gt.npy`` directly.

Source crops are the run's own seeds (``runs/<seeds_rel>``, the ingested HoliCity crops
that carry depth+camera GT), so the warp axis and the model-edit axis share one scene
set. Pair kind: ``synth_synth`` (both halves synthetic-derived). License inherits
HoliCity's. The heavy warp math lives in the renderer; this adapter only reads GT and
records provenance.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from loguru import logger
from PIL import Image

from gconbench.data.adapters._gt_io import imageref_for_existing, write_png_imageref
from gconbench.data.adapters.holicity import LICENSE as HOLICITY_LICENSE
from gconbench.data.manifest import read_manifest
from gconbench.data.renderers.gtwarp import (
    interpolate_pose,
    solve_alpha_for_flow,
    warp_severity,
)
from gconbench.schema import CanonicalPair, Geometry
from gconbench.utils.hashing import stable_pair_id
from gconbench.utils.paths import data_root, resolve_in_data, runs_root

SOURCE_ID = "holicity_warp"
SOURCE_VERSION = "v1"
LICENSE = HOLICITY_LICENSE  # derived from HoliCity crops; same upstream license
FAMILY = "holicity_viewpoint"

# PIXELS of measured reprojection displacement, front-loaded on the subtle 1-20 px
# regime where the metrics actually fail. Same ladder as hypersim_warp v2 so the two
# real rho-flow axes are directly comparable.
_DEFAULT_FLOW_TARGETS: tuple[float, ...] = (
    0.0,  # identity anchor
    0.5,
    1.0,
    2.0,
    3.0,
    5.0,
    8.0,
    12.0,
    20.0,
    35.0,
    60.0,
    100.0,
    160.0,
)


class HoliCityWarpAdapter:
    """Emit synthetic-dolly, GT-depth forward-warp ``synth_synth`` negative controls."""

    source_id = SOURCE_ID
    source_version = SOURCE_VERSION
    license = LICENSE

    def __init__(
        self,
        root: Path,
        *,
        seeds_rel: str = "holicity_test/inputs.jsonl",
        flow_targets: tuple[float, ...] = _DEFAULT_FLOW_TARGETS,
        baseline_frac: float = 0.8,
        max_hole_excess: float = 0.35,
        max_scenes: int | None = None,
        min_valid_frac: float = 0.05,
        solver_stride: int = 4,
    ) -> None:
        self.root = Path(root)
        self._rel_prefix = self.root.resolve().relative_to(data_root()).as_posix()
        self._seeds_rel = seeds_rel
        self._flow_targets = tuple(flow_targets)
        self._baseline_frac = float(baseline_frac)
        self._max_hole_excess = float(max_hole_excess)
        self._max_scenes = max_scenes
        self._min_valid_frac = float(min_valid_frac)
        self._solver_stride = max(1, solver_stride)

    def _rel(self, *parts: str) -> str:
        return "/".join([self._rel_prefix, *parts])

    def pairs(self) -> Iterator[CanonicalPair]:
        seeds = list(read_manifest(runs_root() / self._seeds_rel))
        if self._max_scenes is not None:
            seeds = seeds[: self._max_scenes]
        for seed in seeds:
            try:
                yield from self._crop_pairs(seed)
            except (ValueError, OSError) as exc:
                cid = seed.provenance.get("crop_id", seed.pair_id)
                logger.warning(f"holicity_warp: skipping {cid}: {exc}")
                continue

    def _crop_pairs(self, seed: CanonicalPair) -> Iterator[CanonicalPair]:
        if seed.geometry.depth_gt is None or seed.geometry.camera is None:
            return
        crop_id = seed.provenance.get("crop_id", seed.pair_id)

        depth_z = np.load(resolve_in_data(seed.geometry.depth_gt.path))  # planar Z, sky=NaN
        base_valid = float(np.isfinite(depth_z).mean())
        if base_valid < self._min_valid_frac:
            return  # almost all sky; no geometry to warp
        med_depth = float(np.nanmedian(depth_z))
        if not np.isfinite(med_depth) or med_depth <= 0.0:
            return

        k = np.asarray(seed.geometry.camera.K, dtype=float)
        rt_src = np.asarray(seed.geometry.camera.Rt, dtype=float)  # 3x4 world->cam, OpenCV
        r = rt_src[:, :3]
        t = rt_src[:, 3]
        center = -r.T @ t
        right_world = r[0]  # world direction of the camera's +x (OpenCV right)

        # Synthetic target pose: pure lateral dolly, baseline scaled by median depth so
        # the alpha=1 flow is ~fx*baseline_frac px on any crop (every bin reachable).
        baseline = self._baseline_frac * med_depth
        c_dst = center + baseline * right_world
        rt_dst = np.concatenate([r, (-r @ c_dst)[:, None]], axis=1)

        rgb = np.asarray(Image.open(resolve_in_data(seed.input.path)).convert("RGB"))
        base_hole = 1.0 - base_valid  # sky fraction; the disocclusion baseline
        input_ref = imageref_for_existing(seed.input.path)  # the crop jpg, referenced in place

        for target in self._flow_targets:
            if target <= 0.0:
                alpha: float | None = 0.0
            else:
                alpha = solve_alpha_for_flow(
                    depth_z, k, rt_src, rt_dst, target, stride=self._solver_stride
                )
                if alpha is None:
                    continue  # unreachable even at full dolly; drop rather than duplicate
            rt_a = interpolate_pose(rt_src, rt_dst, alpha)
            warped, stats = warp_severity(rgb, depth_z, k, rt_src, rt_a)
            excess = max(0.0, stats["hole_frac"] - base_hole)
            if alpha > 0.0 and excess > self._max_hole_excess:
                continue  # genuine disocclusion too large; degenerate negative
            label = f"f{target:g}"
            out_ref = write_png_imageref(
                warped, self._rel("canonical", crop_id, "warp", f"{label}.png")
            )
            sev = stats["median_flow_px"]
            yield CanonicalPair(
                pair_id=stable_pair_id(SOURCE_ID, crop_id, label),
                source_id=SOURCE_ID,
                source_version=SOURCE_VERSION,
                pair_kind="synth_synth",
                input=input_ref,
                output=out_ref,
                geometry=Geometry(),
                license=LICENSE,
                provenance={
                    "role": "negative_control",
                    "control_polarity": "negative",
                    "expected_band": "consistent" if sev == 0.0 else "inconsistent",
                    "family": FAMILY,
                    "warp_magnitude": f"{sev:.4f}",  # measured severity knob (px)
                    "severity": f"{sev:.4f}",
                    "alpha": f"{alpha:.4f}",
                    "rotation_deg": f"{stats['rotation_deg']:.4f}",
                    "baseline_m": f"{stats['baseline_m']:.6f}",
                    "hole_frac": f"{stats['hole_frac']:.4f}",
                    "hole_frac_base": f"{base_hole:.4f}",  # sky (not a confound)
                    "hole_frac_excess": f"{excess:.4f}",  # disocclusion (the confound)
                    "valid_frac": f"{stats['valid_frac']:.4f}",
                    "sampling": "flow_targeted",
                    "flow_target": f"{target:.4f}",
                    "scene_key": f"{SOURCE_ID}/{crop_id}",
                    "crop_id": crop_id,
                    "intrinsics_source": "holicity_fov90",
                    "recipe": f"holicity_dolly_alpha{alpha:.2f}",
                },
            )
