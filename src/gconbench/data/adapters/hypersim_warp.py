"""Hypersim GT-warp adapter: real, measurable geometric NEGATIVE controls.

Where ``multilum`` / ``aligned_images`` give real geometry-PRESERVED positives and
``synthwarp`` gives synthetic negatives with a made-up severity knob, this adapter
gives the missing piece: real, photorealistic NEGATIVE controls whose geometry
change is *physically real and exactly measured*. It forward-warps a Hypersim
frame's pixels into an interpolated camera viewpoint using that frame's exact GT
planar-Z depth and the real frame-to-frame camera motion (see
``renderers/gtwarp.py``), and records the measured per-pixel reprojection
displacement as the severity. That magnitude feeds the same separation /
monotonicity report as ``synthwarp``'s ``warp_magnitude`` (it is read by
``eval/calibration.py`` via ``role == "negative_control"``), so the report gains a
real-and-measurable negative axis next to the synthetic one.

Each ``(scene, cam, anchor_frame)`` yields a severity ladder: the camera pose is
interpolated a fraction ``alpha`` of the way toward the next real frame, so
``alpha == 0`` is the identity (zero geometry change) and larger ``alpha`` is a
larger real viewpoint change. Pair kind: ``synth_synth`` (both halves are
synthetic-derived). License inherits Hypersim's. The heavy GT reads reuse the
verified helpers in ``adapters/hypersim.py``; the warp math lives in the renderer.

``content`` (the joint ladder): with ``content="albedo"`` or
``"relight"`` the second image is the SAME warp applied to that intrinsic
recombination of the frame (``hypersim_recomb.recombined``) instead of to the photo:
a known displacement together with a content change. The warp's targets, its z-buffer
and its empty pixels depend on depth and poses only, so every ground-truth field of a
joint row equals its plain twin's; only the second image, the ids and the content
labels differ. ``content=None`` (the default) is the plain ladder, unchanged.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
from loguru import logger

from gconbench.data.adapters._gt_io import ray_to_planar_z, tonemap_hdr, write_png_imageref
from gconbench.data.adapters.hypersim import (
    LICENSE as HYPERSIM_LICENSE,
)
from gconbench.data.adapters.hypersim import (
    _h5,
    _intrinsics,
    _meters_per_asset_unit,
    _world_to_cam_opencv,
)
from gconbench.data.adapters.hypersim_recomb import SOURCE_ID as RECOMB_SOURCE_ID
from gconbench.data.adapters.hypersim_recomb import recombined
from gconbench.data.renderers.gtwarp import interpolate_pose, solve_alpha_for_flow, warp_severity
from gconbench.schema import CanonicalPair, Geometry
from gconbench.utils.hashing import stable_pair_id
from gconbench.utils.paths import data_root

SOURCE_ID = "hypersim_warp"
SOURCE_VERSION = "v1"
LICENSE = HYPERSIM_LICENSE  # derived from Hypersim renders; same upstream license
FAMILY = "hypersim_viewpoint"
# Content kinds of the joint ladder (the ``content`` option). Named here and not taken
# from the recombination adapter's RECIPES, which lists what THAT adapter emits per
# frame: a kind added for the joint ladder must not add rows to a recomb ingest. Each
# kind must be known to ``hypersim_recomb.recombined``.
CONTENT_KINDS: tuple[str, ...] = ("albedo", "relight")
# Fraction of the real frame-to-frame motion. alpha 0 is the identity anchor;
# the rest are increasingly large but still physically-real viewpoint changes.
# Kept modest because consecutive Hypersim frames are ~39 deg / ~1 m apart.
_DEFAULT_ALPHAS: tuple[float, ...] = (0.0, 0.1, 0.2, 0.35, 0.5)
# Flow-targeted ladder (v2), in PIXELS of measured reprojection displacement.
# The alpha ladder above samples flow only incidentally: alpha 0.1 already lands at
# a median of ~37 px (min 16), so the 1-20 px regime -- the one where the metrics
# actually fail -- went essentially unsampled, and hole_frac rose with alpha until
# disocclusion became a live confound. Targeting the flow directly fixes both: the
# histogram is uniform in the unit the axis is expressed in, and the low bins sit at
# small baselines where hole_frac is intrinsically tiny.
#
# Deliberately front-loaded: 8 of the 13 levels sit at or below LOW_FLOW_PX (20 px).
# The gross end is already a solved case (arm 1 separates it at AUROC 0.88-0.997), so
# spending resolution there buys nothing, whereas MDGC can only resolve down to its
# finest bin -- on a coarser ladder most metrics bottom out at the lowest one and the
# statistic saturates instead of discriminating.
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


class HypersimWarpAdapter:
    """Emit GT depth+pose forward-warp ``synth_synth`` negative-control pairs.

    Two sampling modes. ``flow_targets`` (v2, the default) bisects the interpolation
    fraction per anchor so each pair lands on a requested *measured flow in pixels*;
    ``alphas`` (v1) walks a fixed ladder of motion fractions and takes whatever flow
    falls out. v1 is kept so ``runs/hypersim_calib`` still reproduces.

    In both modes the severity a pair REPORTS (``warp_magnitude``) is the flow
    re-measured on the full-resolution rendered warp, never the requested target, so
    the axis is exact even where the solver misses its bin.
    """

    source_id = SOURCE_ID
    license = LICENSE

    def __init__(
        self,
        root: Path,
        *,
        anchor_stride: int = 20,
        alphas: tuple[float, ...] | None = None,
        flow_targets: tuple[float, ...] | None = _DEFAULT_FLOW_TARGETS,
        max_cams_per_scene: int | None = None,
        max_hole_frac: float = 0.6,
        solver_stride: int = 4,
        content: str | None = None,
    ) -> None:
        if alphas is not None and flow_targets is not None:
            raise ValueError("pass either alphas (v1) or flow_targets (v2), not both")
        if content is not None and content not in CONTENT_KINDS:
            raise ValueError(f"content must be None or one of {CONTENT_KINDS}, got {content!r}")
        # None = the plain ladder. A kind = the joint ladder: the second image is the
        # same warp of that recombination of the frame (module docstring).
        self._content = content
        self.root = Path(root)
        self._rel_prefix = self.root.resolve().relative_to(data_root()).as_posix()
        self._stride = max(1, anchor_stride)
        self._alphas = tuple(alphas) if alphas is not None else None
        self._flow_targets = tuple(flow_targets) if flow_targets is not None else None
        if self._alphas is None and self._flow_targets is None:
            self._alphas = _DEFAULT_ALPHAS
        # Spread a fixed pair budget across SCENES rather than piling it onto the
        # few scenes that happen to ship four cameras: scene diversity is what the
        # geometry axis was thin on, not viewpoints within a room.
        self._max_cams = max_cams_per_scene
        # Skip degenerate viewpoints that disocclude most of the frame (mostly
        # holes): a near-black warp is no longer a photorealistic negative.
        self._max_hole_frac = float(max_hole_frac)
        self._solver_stride = max(1, solver_stride)
        self.source_version = "v2" if self._flow_targets is not None else SOURCE_VERSION

    def _rel(self, *parts: str) -> str:
        return "/".join([self._rel_prefix, *parts])

    def pairs(self) -> Iterator[CanonicalPair]:
        for scene_dir in sorted(p for p in self.root.glob("ai_*_*") if p.is_dir()):
            try:
                mpu = _meters_per_asset_unit(scene_dir)
            except (OSError, ValueError):
                continue
            scene = scene_dir.name
            used = 0
            for geom_dir in sorted(scene_dir.glob("images/scene_cam_*_geometry_hdf5")):
                if self._max_cams is not None and used >= self._max_cams:
                    break
                cam = geom_dir.name.replace("_geometry_hdf5", "").replace("scene_", "")
                final_dir = scene_dir / "images" / f"scene_{cam}_final_hdf5"
                detail = scene_dir / "_detail" / cam
                orient_path = detail / "camera_keyframe_orientations.hdf5"
                pos_path = detail / "camera_keyframe_positions.hdf5"
                if not (final_dir.is_dir() and orient_path.is_file() and pos_path.is_file()):
                    continue
                used += 1
                orientations = _h5(orient_path)
                positions = _h5(pos_path)
                depth_paths = sorted(geom_dir.glob("frame.*.depth_meters.hdf5"))
                yield from self._cam_pairs(
                    scene, cam, geom_dir, final_dir, depth_paths, orientations, positions, mpu
                )

    def _cam_pairs(
        self, scene, cam, geom_dir, final_dir, depth_paths, orientations, positions, mpu
    ) -> Iterator[CanonicalPair]:
        n = len(depth_paths)
        for a_i in range(0, n - 1, self._stride):
            b_i = a_i + 1  # next real frame = full (alpha=1) motion direction
            try:
                yield from self._anchor_pairs(
                    scene,
                    cam,
                    geom_dir,
                    final_dir,
                    depth_paths[a_i],
                    a_i,
                    b_i,
                    orientations,
                    positions,
                    mpu,
                )
            except (ValueError, OSError) as exc:
                logger.warning(f"hypersim_warp: skipping {scene}/{cam}/frame {a_i}: {exc}")
                continue

    def _ladder(
        self, depth_z, k, rt_src, rt_dst_full
    ) -> Iterator[tuple[str, str, float, float | None]]:
        """Yield ``(id_key, file_label, alpha, flow_target)`` steps for one anchor.

        Both labels derive from the *requested* step (the alpha in v1, the flow target
        in v2), never from the solved alpha, so a ``pair_id`` is stable across
        re-ingests even when the bisection lands a hair differently on a different
        numpy build. That stability is what keeps ``gconbench-eval --incremental``
        from re-scoring the entire run. The v1 ``id_key`` format is preserved
        byte-for-byte so ``runs/hypersim_calib`` still reproduces.
        """
        if self._flow_targets is not None:
            for target in self._flow_targets:
                alpha = solve_alpha_for_flow(
                    depth_z, k, rt_src, rt_dst_full, target, stride=self._solver_stride
                )
                if alpha is None:
                    # This anchor's full frame-to-frame motion is smaller than the
                    # target: drop the bin rather than clamp several targets onto
                    # one duplicated viewpoint.
                    continue
                label = f"f{target:g}"
                yield label, label, alpha, target
        else:
            for alpha in self._alphas or ():
                yield f"a{alpha}", f"a{round(alpha * 100):03d}", alpha, None

    def _content_rgb(self, final_dir: Path, frame: str) -> np.ndarray:
        """The frame's recombination as the recombination adapter stores it (same layers,
        same formula, same tonemapping), so a joint pair's second image is its
        content-only twin's second image moved through the warp. All three layer files
        must exist, as the recombination adapter requires them for either recipe."""
        paths = [
            final_dir / f"frame.{frame}.{name}.hdf5"
            for name in ("diffuse_reflectance", "diffuse_illumination", "residual")
        ]
        absent = [p.name for p in paths if not p.is_file()]
        if absent:
            raise ValueError(f"content {self._content!r} needs the layer files {absent}")
        refl, illum, resid = (_h5(p).astype(np.float32) for p in paths)
        return tonemap_hdr(recombined(self._content, refl, illum, resid))

    def _anchor_pairs(
        self, scene, cam, geom_dir, final_dir, depth_path, a_i, b_i, orientations, positions, mpu
    ) -> Iterator[CanonicalPair]:
        frame_a = depth_path.name.split(".")[1]
        color_path = final_dir / f"frame.{frame_a}.color.hdf5"
        if not color_path.is_file() or b_i >= len(orientations):
            return

        color = _h5(color_path).astype(np.float32)
        rgb = tonemap_hdr(color)  # (H, W, 3) uint8 sRGB
        height, width = rgb.shape[0], rgb.shape[1]
        # The pixels the warp carries. Read before anything is written, so a frame
        # without its layers drops the whole anchor and never leaves half a ladder.
        out_rgb = rgb
        if self._content is not None:
            out_rgb = self._content_rgb(final_dir, frame_a)
            if out_rgb.shape != rgb.shape:
                raise ValueError(f"content image {out_rgb.shape} does not match {rgb.shape}")
        fx, fy, cx, cy = _intrinsics(width, height)
        k = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])

        depth = _h5(depth_path).astype(np.float32)
        depth_z = ray_to_planar_z(depth, fx, fy, cx, cy)
        sem_path = geom_dir / f"frame.{frame_a}.semantic.hdf5"
        if sem_path.is_file():
            sem = _h5(sem_path).astype(np.int16)
            depth_z = np.where(sem == -1, np.float32(np.nan), depth_z).astype(np.float32)

        rt_src = np.asarray(_world_to_cam_opencv(orientations[a_i], positions[a_i], mpu))
        rt_dst_full = np.asarray(_world_to_cam_opencv(orientations[b_i], positions[b_i], mpu))

        # hole_frac conflates two unrelated things, and only one of them is a confound.
        # Pixels with invalid depth (sky, semantic == -1) are never splatted, so they
        # are holes at EVERY alpha including 0: on this data 24 of 105 anchors sit above
        # 0.10 hole_frac at zero geometry change, one at 0.886. That is a property of
        # the room, not of the warp. Real DISOCCLUSION is the excess over that baseline.
        # At alpha=0 every valid pixel maps to itself, so the baseline is exactly the
        # invalid-depth fraction and costs nothing to compute.
        base_hole = float(1.0 - np.isfinite(depth_z).mean())

        # Input is frame A's tonemapped render (shared canonical path -> dedup).
        input_ref = write_png_imageref(
            rgb, self._rel("canonical", scene, cam, f"frame.{frame_a}", "input.png")
        )

        for id_key, file_label, alpha, target in self._ladder(depth_z, k, rt_src, rt_dst_full):
            rt_dst = interpolate_pose(rt_src, rt_dst_full, alpha)
            # stats (flow, holes, pose) do not depend on the pixel values carried, so
            # they are the plain step's whatever ``out_rgb`` is.
            warped, stats = warp_severity(out_rgb, depth_z, k, rt_src, rt_dst)
            if alpha > 0.0 and stats["hole_frac"] > self._max_hole_frac:
                continue  # degenerate near-black viewpoint; not a usable negative
            kind = self._content
            suffix = "" if kind is None else f"_{kind}"
            out_ref = write_png_imageref(
                warped,
                self._rel(
                    "canonical",
                    scene,
                    cam,
                    "warp",
                    f"frame.{frame_a}_{file_label}{suffix}.png",
                ),
            )
            sev = stats["median_flow_px"]
            plain_id = stable_pair_id(SOURCE_ID, scene, cam, frame_a, id_key)
            recipe = f"gtwarp_alpha{alpha:.2f}"
            # Joint rows only: the content kind and the ids of the two twins, the plain
            # step and the content-only pair of this frame (the id the recombination
            # adapter gives it; whether a manifest holds that row is the builder's
            # business, scripts/hypersim_joint_ladder.py).
            joint = (
                {}
                if kind is None
                else {
                    "content": kind,
                    "plain_pair_id": plain_id,
                    "content_pair_id": stable_pair_id(RECOMB_SOURCE_ID, scene, cam, frame_a, kind),
                }
            )
            yield CanonicalPair(
                pair_id=(
                    plain_id
                    if kind is None
                    else stable_pair_id(SOURCE_ID, scene, cam, frame_a, id_key, kind)
                ),
                source_id=SOURCE_ID,
                source_version=self.source_version,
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
                    # Measured magnitude (px). The severity knob for the report.
                    "warp_magnitude": f"{sev:.4f}",
                    "severity": f"{sev:.4f}",
                    "alpha": f"{alpha:.4f}",
                    "rotation_deg": f"{stats['rotation_deg'] * alpha:.4f}",
                    "baseline_m": f"{stats['baseline_m']:.6f}",
                    "hole_frac": f"{stats['hole_frac']:.4f}",
                    # The anchor's invalid-depth (sky) fraction, and the DISOCCLUSION
                    # on top of it. hole_frac_excess is the one that is a confound;
                    # filtering on raw hole_frac drops pairs for having sky and keeps
                    # pairs that are genuinely disoccluded.
                    "hole_frac_base": f"{base_hole:.4f}",
                    "hole_frac_excess": f"{max(0.0, stats['hole_frac'] - base_hole):.4f}",
                    "valid_frac": f"{stats['valid_frac']:.4f}",
                    "sampling": "flow_targeted" if target is not None else "alpha_ladder",
                    # The bin this pair was AIMED at. warp_magnitude above is what it
                    # actually hit; the two differ where the solver ran out of motion.
                    "flow_target": "" if target is None else f"{target:.4f}",
                    "scene_key": f"{SOURCE_ID}/{scene}/{cam}/frame.{frame_a}",
                    "scene": scene,
                    "cam": cam,
                    "src_frame": str(a_i),
                    "dst_frame": str(b_i),
                    "intrinsics_source": "hypersim_default_fov60",
                    "recipe": recipe if kind is None else f"{recipe}+intrinsic_{kind}",
                    **joint,
                },
            )
