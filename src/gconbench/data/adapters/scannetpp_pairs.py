"""ScanNet++ real-photo geometry ladder: both halves are photographs.

Every geometry-sensitivity axis in this benchmark so far has a synthetic negative
side. ``hypersim_warp`` interpolates between rendered frames; ``holicity_warp``
resamples ONE photo through a synthesised dolly. Here both images are real DSLR
photographs of the same room, and the flow between them is still known, because
ScanNet++ ships a laser-scan mesh plus COLMAP poses registered to it at metric
scale. Nothing is rendered or resampled: this adapter only selects pairs and
computes their label.

Sampling is flow-targeted like the other two ladders, but the free parameter is
discrete. There is no alpha to bisect, only which frame to pair an anchor with,
so each anchor's depth is rendered once and every candidate partner inside
``search_window`` is reprojected against it; the partner whose measured median
flow lands closest to each target is kept (within ``tolerance``).

The reachable band is a property of the capture, not a choice. Measured on five
DEV scenes, CONSECUTIVE good frames are already 12 to 82 px apart, because the
DSLR capture is a deliberate sweep of viewpoints rather than a video. So this
adapter covers roughly 10-500 px and CANNOT populate the 1-20 px canary band; the
60 FPS iPhone track is the source for that, and the identity anchor (a frame
against itself, ``flow_target`` 0) provides the zero point.

Conventions and their validation live in ``gconbench.data.scannetpp``: intrinsics
from the undistorted nerfstudio file, extrinsics from COLMAP (already
world-to-camera in OpenCV axes), depth ray-cast off the mesh as planar Z.
Resampling B onto A through the resulting flow gives median ZNCC 0.964 against a
0.396 unwarped null, which is the evidence the labels are real.

Holes (windows, mirrors, unscanned surfaces) are NaN depth and are excluded, never
treated as background: conflating them is the Hypersim ``hole_frac`` trap.

ScanNet++ is eval-only and never redistributed (DATA_LICENSES.md).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
from loguru import logger

from gconbench.data.adapters._gt_io import imageref_for_existing
from gconbench.data.renderers.gtwarp import reproject
from gconbench.data.scannetpp import (
    MESH_REL,
    Frame,
    Scene,
    anon_valid_mask,
    load_scene,
    render_depth,
)
from gconbench.schema import CanonicalPair, Geometry
from gconbench.utils.hashing import stable_pair_id
from gconbench.utils.paths import data_root

SOURCE_ID = "scannetpp_pairs"
SOURCE_VERSION = "v1"
LICENSE = "ScanNet++"  # research licence, token-gated, eval only
FAMILY = "scannetpp_viewpoint"

# Measured median reprojection flow in px. Starts where the capture allows: the
# sub-20 px rungs are deliberately absent (see the module docstring).
_DEFAULT_FLOW_TARGETS: tuple[float, ...] = (0.0, 20.0, 40.0, 80.0, 160.0, 320.0)
_DOWNSCALE = 4  # labels are computed at 1/4 res and scaled back; medians are stable
# Rows built after the pixel-centre correction (2026-11-15) carry this in provenance["k_convention"]:
# K + 0.5 from load_scene and the exact label convention below. Rows without it are older.
K_CONVENTION = "issue34_k_plus_half"


def _rel(path: Path) -> str:
    """Data-root-relative POSIX path; manifests never carry absolute paths."""
    return Path(path).resolve().relative_to(data_root()).as_posix()


class ScanNetPPPairsAdapter:
    """Flow-targeted real-photo pairs from the pinned ScanNet++ eval slices."""

    source_id = SOURCE_ID
    source_version = SOURCE_VERSION
    license = LICENSE

    def __init__(
        self,
        root: Path,
        *,
        slice_name: str = "dev",
        scene_config: str | Path | None = None,
        anchor_stride: int = 24,
        max_anchors_per_scene: int = 8,
        search_window: int = 24,
        flow_targets: tuple[float, ...] = _DEFAULT_FLOW_TARGETS,
        tolerance: float = 0.35,
        max_hole_frac: float = 0.35,
        min_valid_frac: float = 0.30,
        max_scenes: int | None = None,
    ) -> None:
        self._root = Path(root)
        self._slice = slice_name
        cfg_path = Path(scene_config) if scene_config else self._default_config()
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        if slice_name not in cfg:
            raise ValueError(f"slice {slice_name!r} not in {cfg_path}; have {sorted(cfg)}")
        scenes = list(cfg[slice_name])
        self._scenes = scenes[:max_scenes] if max_scenes else scenes
        self._anchor_stride = int(anchor_stride)
        self._max_anchors = int(max_anchors_per_scene)
        self._window = int(search_window)
        self._targets = tuple(float(t) for t in flow_targets)
        self._tolerance = float(tolerance)
        self._max_hole_frac = float(max_hole_frac)
        self._min_valid_frac = float(min_valid_frac)

    @staticmethod
    def _default_config() -> Path:
        return Path(__file__).resolve().parents[4] / "configs" / "scannetpp_eval_scenes.json"

    def _label(self, scene: Scene, depth: np.ndarray, k: np.ndarray, a: Frame, b: Frame) -> dict:
        """Measured median flow plus the hole / validity bookkeeping for one pair."""
        h, w = depth.shape
        # render_depth cast pixel i's ray through i + 0.5 (K in the repo's convention);
        # gtwarp.reproject puts pixel i at i, so it gets K with (cx, cy) - 0.5 and the label is
        # the flow of the ray the render cast (previously offset by half a pixel)
        k_int = np.asarray(k, dtype=np.float64).copy()
        k_int[0, 2] -= 0.5
        k_int[1, 2] -= 0.5
        u, v, _ = reproject(depth, k_int, a.t_wc[:3], b.t_wc[:3])
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        flow = np.hypot(u - xx, v - yy)
        inside = np.isfinite(u) & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
        valid = inside & np.isfinite(depth) & anon_valid_mask(a.mask, h, w)
        finite = flow[valid]
        if finite.size < 200:
            return {}
        return {
            "flow_px": float(np.median(finite)) * _DOWNSCALE,
            "hole_frac": float(np.mean(~np.isfinite(depth))),
            "valid_frac": float(valid.mean()),
        }

    def _anchor_pairs(self, scene: Scene, mesh: Path, k: np.ndarray, w: int, h: int) -> Iterator:
        good = scene.good_frames
        anchors = list(range(0, len(good), self._anchor_stride))[: self._max_anchors]
        for ai in anchors:
            a = good[ai]
            depth = render_depth(mesh, k, a.t_wc, w, h)
            base_hole = float(np.mean(~np.isfinite(depth)))
            if base_hole > self._max_hole_frac:
                continue
            # measure every candidate once, then assign candidates to targets
            measured: list[tuple[int, dict]] = []
            for bi in range(ai + 1, min(ai + 1 + self._window, len(good))):
                stats = self._label(scene, depth, k, a, good[bi])
                if stats and stats["valid_frac"] >= self._min_valid_frac:
                    measured.append((bi, stats))
            used: set[int] = set()
            for target in self._targets:
                if target == 0.0:
                    yield a, a, {"flow_px": 0.0, "hole_frac": base_hole, "valid_frac": 1.0}, target
                    continue
                best = min(
                    (m for m in measured if m[0] not in used),
                    key=lambda m: abs(m[1]["flow_px"] - target),
                    default=None,
                )
                if best is None:
                    continue
                bi, stats = best
                if abs(stats["flow_px"] - target) > self._tolerance * target:
                    continue
                used.add(bi)
                yield a, good[bi], stats, target

    def pairs(self) -> Iterator[CanonicalPair]:
        n_pairs = 0
        for scene_id in self._scenes:
            scene_dir = self._root / "data" / scene_id
            if not (scene_dir / MESH_REL).is_file():
                logger.warning(f"{scene_id}: no mesh on disk, skipping")
                continue
            scene = load_scene(scene_dir)
            k = scene.k.copy()
            k[:2] /= _DOWNSCALE
            w, h = scene.width // _DOWNSCALE, scene.height // _DOWNSCALE
            mesh = scene_dir / MESH_REL
            before = n_pairs
            for a, b, stats, target in self._anchor_pairs(scene, mesh, k, w, h):
                sev = stats["flow_px"]
                label = f"{a.name}__{b.name}__t{target:.0f}"
                yield CanonicalPair(
                    pair_id=stable_pair_id(SOURCE_ID, scene_id, label),
                    source_id=SOURCE_ID,
                    source_version=SOURCE_VERSION,
                    pair_kind="real_real",
                    input=imageref_for_existing(_rel(a.image)),
                    output=imageref_for_existing(_rel(b.image)),
                    geometry=Geometry(),
                    license=LICENSE,
                    provenance={
                        "role": "negative_control",
                        "control_polarity": "negative",
                        "expected_band": "consistent" if sev == 0.0 else "inconsistent",
                        "family": FAMILY,
                        "warp_magnitude": f"{sev:.4f}",
                        "severity": f"{sev:.4f}",
                        "flow_target": f"{target:.4f}",
                        "hole_frac": f"{stats['hole_frac']:.4f}",
                        "hole_frac_base": f"{stats['hole_frac']:.4f}",
                        "valid_frac": f"{stats['valid_frac']:.4f}",
                        "sampling": "flow_targeted_discrete",
                        "scene_key": f"{SOURCE_ID}/{scene_id}",
                        "scene": scene_id,
                        "slice": self._slice,
                        "frame_a": a.name,
                        "frame_b": b.name,
                        "intrinsics_source": "transforms_undistorted",
                        "k_convention": K_CONVENTION,
                        "pose_source": "colmap_images_txt",
                        "depth_source": "mesh_aligned_0.05_raycast",
                        "recipe": f"scannetpp_pair_t{target:.0f}",
                    },
                )
                n_pairs += 1
            logger.info(f"{scene_id}: {n_pairs - before} pairs")
        logger.info(f"{SOURCE_ID} [{self._slice}]: {n_pairs} pairs from {len(self._scenes)} scenes")
