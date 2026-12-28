"""Static metric metadata for the viewer (label, direction, units, blurb).

The viewer is deliberately torch-free, so it cannot import the metric classes to
read their docstrings or ``lower_better`` flags at runtime (that would pull in
the whole backbone stack). This module hardcodes the score *semantics* every
metric reports:

  - ``label``        human-readable name shown in the scoreboard
  - ``short``        2-3 char code for the scene-heatmap column header (unique)
  - ``group``        geometry | appearance | set  (drives panel sectioning)
  - ``lower_better`` score direction (drives bar/heatmap colouring)
  - ``unit``         short unit label shown next to the value
  - ``blurb``        one-line "what does this measure", shown on hover

The blurbs are distilled from each metric module's own docstring; keep them in
sync if a metric's definition changes. ``tests/unit/test_metric_info.py``
asserts this table covers every registered metric (and that ``short`` codes are
unique), so a new metric added without an entry fails the suite rather than
silently rendering as "unknown".

Layer *availability* (which metrics have a precomputed visual diagnostic) is NOT
recorded here: it is discovered at serve time by scanning the diagnostics cache
(see ``manifest_builder``), so the table never drifts from what was actually
rendered.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class MetricInfo:
    label: str
    short: str
    group: str  # "geometry" | "appearance" | "set"
    lower_better: bool
    unit: str
    blurb: str


# Keyed by the exact registry name (see gconbench/metrics/*.py @register(...)).
METRIC_INFO: dict[str, MetricInfo] = {
    # ---- geometry consistency ---------------------------------------------
    "perspective_field_apfd": MetricInfo(
        label="Perspective field",
        short="PF",
        group="geometry",
        lower_better=True,
        unit="deg",
        blurb=(
            "Per-pixel camera-geometry field (up-vector + latitude) from Perspective "
            "Fields. Reports mean up-vector angular error and latitude error between "
            "input and output. Lower = more consistent perspective."
        ),
    ),
    "depth_anything_v2_consistency": MetricInfo(
        label="Depth (Depth Anything V2)",
        short="DA",
        group="geometry",
        lower_better=True,
        unit="nRMSE",
        blurb=(
            "Monocular depth structure agreement. Predicts depth on both images, "
            "affine-aligns output depth to input by least squares, reports normalized "
            "RMSE of the residual. Lower = same depth structure."
        ),
    ),
    "depth_anything_v2_vs_gt": MetricInfo(
        label="Depth vs GT (Depth Anything V2)",
        short="DAg",
        group="geometry",
        lower_better=True,
        unit="AbsRel",
        blurb=(
            "Estimator-vs-ground-truth depth error: Depth Anything V2 prediction aligned "
            "to dataset depth GT (scale+shift in disparity space), reported as AbsRel. The "
            "backbone's own error on true geometry is the metric noise floor. Lower = the "
            "estimator tracks GT, so smaller geometry changes are resolvable."
        ),
    ),
    "metric3d_normal_consistency": MetricInfo(
        label="Surface normals (Metric3D v2)",
        short="M3n",
        group="geometry",
        lower_better=True,
        unit="deg",
        blurb=(
            "Mean per-pixel surface-normal angular error between input and output "
            "(Metric3D v2). Sensitive to changes in surface orientation. CUDA-only. "
            "Lower = better."
        ),
    ),
    "metric3d_depth_vs_gt": MetricInfo(
        label="Depth vs GT (Metric3D v2)",
        short="M3dg",
        group="geometry",
        lower_better=True,
        unit="AbsRel",
        blurb=(
            "Estimator-vs-ground-truth depth error: Metric3D v2 prediction aligned to "
            "dataset depth GT (scale+shift in depth space), AbsRel. A second depth noise "
            "floor next to Depth Anything. CUDA-only. Lower = tracks GT."
        ),
    ),
    "metric3d_normal_vs_gt": MetricInfo(
        label="Normals vs GT (Metric3D v2)",
        short="M3ng",
        group="geometry",
        lower_better=True,
        unit="deg",
        blurb=(
            "Estimator-vs-ground-truth surface-normal error: median sign-invariant angular "
            "error between Metric3D v2 normals and dataset GT normals. The normal noise "
            "floor. CUDA-only. Lower = tracks GT."
        ),
    ),
    "geocalib_camera_drift": MetricInfo(
        label="Camera drift (GeoCalib)",
        short="GC",
        group="geometry",
        lower_better=True,
        unit="deg",
        blurb=(
            "Single-image camera calibration drift: change in vertical FoV, roll, and "
            "pitch between input and output (GeoCalib), averaged in degrees. Lower = "
            "the implied camera stayed put."
        ),
    ),
    "geocalib_fov_vs_gt": MetricInfo(
        label="Camera FoV vs GT (GeoCalib)",
        short="GCg",
        group="geometry",
        lower_better=True,
        unit="deg",
        blurb=(
            "Estimator-vs-ground-truth calibration: absolute vertical-FoV error between "
            "GeoCalib's estimate on the input and the GT camera intrinsics. The backbone's "
            "FoV error on a known camera is the calibration noise floor. Lower = better."
        ),
    ),
    "geocalib_gravity_vs_gt": MetricInfo(
        label="Camera gravity vs GT (GeoCalib)",
        short="GCgr",
        group="geometry",
        lower_better=True,
        unit="deg",
        blurb=(
            "Estimator-vs-ground-truth gravity: mean of roll and pitch error between "
            "GeoCalib's estimate on the input and GT derived from the camera extrinsics "
            "plus the dataset world-up axis. The gravity noise floor next to FoV-vs-GT. "
            "Lower = better."
        ),
    ),
    "pidinet_edge_consistency": MetricInfo(
        label="Edges (PiDiNet)",
        short="Ed",
        group="geometry",
        lower_better=True,
        unit="MAE",
        blurb=(
            "Boundary-map agreement. Runs PiDiNet edge detection on both images and "
            "reports mean absolute difference of the edge-probability maps. Lower = "
            "object/scene boundaries stayed in place."
        ),
    ),
    "dino_structure_distance": MetricInfo(
        label="DINO Structure Distance",
        short="DSD",
        group="geometry",
        lower_better=True,
        unit="rms",
        blurb=(
            "Splice / PIE-Bench structure distance: RMS difference of DINOv2 patch-token "
            "self-similarity matrices between input and output. Appearance-invariant "
            "layout/structure preservation (a recolor leaves it ~unchanged; a real "
            "structure edit moves it). Lower = structure preserved."
        ),
    ),
    # segmentation_layout_consistency, object_layout_drift, and
    "mllm_geometry_judge": MetricInfo(
        label="MLLM judge (oracle)",
        short="MJ",
        group="geometry",
        lower_better=True,
        unit="1-score",
        blurb=(
            "VLM-as-judge geometry-preservation score (default: local Qwen3-VL-8B, "
            "describe-then-score prompt): rate geometry preservation ignoring appearance. The "
            "metric closest to both high-signal and appearance-clean (AUROC ~0.70, contam ~0.01 "
            "on 120 pairs), an upper bound outside the default panel."
        ),
    ),
    "roma_median_displacement": MetricInfo(
        label="RoMa median displacement",
        short="RM",
        group="geometry",
        lower_better=True,
        unit="disp",
        blurb=(
            "Published indoor RoMa at 560. Median displacement over forward matches "
            "with certainty above 0.5. Undefined if there are no confident matches."
        ),
    ),
    "roma_warp_consistency": MetricInfo(
        label="RoMa warp",
        short="RW",
        group="geometry",
        lower_better=True,
        unit="disp",
        blurb=(
            "Dense input->output correspondence displacement (RoMa / DINOv2, "
            "appearance-robust). Certainty-weighted mean warp magnitude over co-visible "
            "pixels; near-identity if geometry is preserved. Lower = pixels stayed put. "
            "CUDA-only."
        ),
    ),
    "geometry_scorer": MetricInfo(
        label="Geometry scorer",
        short="GS",
        group="geometry",
        lower_better=True,
        unit="%",
        blurb=(
            "The learned scorer: its final head (pinned by path and sha256, "
            "GCONBENCH_SCORER_HEAD / _SHA256) on the maps of the checkpoint GeoWarp reads, "
            "RoMa v2 at 640 pooled to 560. Local violated area in percent of the frame; "
            "lower = geometry preserved. Its file also holds the whole-picture move "
            "(whole_picture_move_refpx, ref-px) and the median readout of the same 560 maps "
            "(scorer_median_refpx, not GeoWarp's D). CUDA-only."
        ),
    ),
    "geometry_scorer_v1raw": MetricInfo(
        label="Geometry scorer (v1 raw, development)",
        short="GS1",
        group="geometry",
        lower_better=True,
        unit="%",
        blurb=(
            "Development only: learned scorer on frozen raw RoMa v1 maps, local violated "
            "area in percent of the frame. The whole-picture move (ref-px of the best-fit "
            "homography) and the median readout are in the diagnostic. A missing head is an "
            "error row. CUDA-only."
        ),
    ),
    "geowarp_consistency": MetricInfo(
        label="GeoWarp",
        short="GW",
        group="geometry",
        lower_better=True,
        unit="disp",
        blurb=(
            "The thesis metric: RoMa v2 at 640 on a fine-tune checkpoint pinned by its "
            "weights hash (GCONBENCH_GEOWARP_V2_CKPT / _SHA256). Median displacement over "
            "confident pixels of the input->output warp; NaN with saturated=True when no "
            "pixel is confident. The B->A hole (1 - certainty_coverage_ba) is reported "
            "beside it. Lower = geometry preserved. CUDA-only. Files written before "
            "2026-11-14 hold r2/r3 rows under this name; the file name says which."
        ),
    ),
    "geowarp_r3_consistency": MetricInfo(
        label="GeoWarp r3 (RoMa v1)",
        short="GW3",
        group="geometry",
        lower_better=True,
        unit="disp",
        blurb=(
            "The RoMa v1 record of the thesis metric: RoMa v1 indoor fine-tuned on "
            "ground-truth-constructed pairs (geowarp_r3/step 2000). Same readout as "
            "GeoWarp. CUDA-only."
        ),
    ),
    "neurvps_vp_consistency": MetricInfo(
        label="Vanishing points (NeurVPS)",
        short="VP",
        group="geometry",
        lower_better=True,
        unit="deg",
        blurb=(
            "Vanishing-point angular drift between input and output (NeurVPS, "
            "sign-invariant nearest-neighbour). Lower = consistent global perspective. "
            "CUDA-only."
        ),
    ),
    "met3r_consistency": MetricInfo(
        label="Multi-view (MEt3R)",
        short="Me",
        group="geometry",
        lower_better=True,
        unit="",
        blurb=(
            "MEt3R: DUSt3R/MASt3R 3D points + DINO features, renders one view into the "
            "other and compares feature maps (cosine dissimilarity). The comparison "
            "metric for the thesis. CUDA-only. Lower = better."
        ),
    ),
    # ---- appearance baselines ---------------------------------------------
    "pyiqa_ssim": MetricInfo(
        label="SSIM",
        short="SS",
        group="appearance",
        lower_better=False,
        unit="",
        blurb=(
            "Structural similarity index (full-reference). Appearance baseline, not a "
            "geometry metric. Higher = more similar."
        ),
    ),
    "pyiqa_lpips": MetricInfo(
        label="LPIPS (pyiqa)",
        short="LP",
        group="appearance",
        lower_better=True,
        unit="",
        blurb=(
            "Learned perceptual distance via pyiqa. Appearance baseline. Lower = more "
            "perceptually similar."
        ),
    ),
    "dreamsim": MetricInfo(
        label="DreamSim",
        short="DS",
        group="appearance",
        lower_better=True,
        unit="",
        blurb=(
            "Mid-level perceptual distance (layout, pose, semantics) rather than "
            "low-level pixels. Appearance/structure baseline. Lower = more similar."
        ),
    ),
    "clip_image_similarity": MetricInfo(
        label="CLIP-I",
        short="CL",
        group="appearance",
        lower_better=False,
        unit="cos",
        blurb=(
            "CLIP-I: cosine similarity of OpenCLIP image embeddings (semantic identity), the "
            "field-standard image-editing similarity metric. Appearance baseline, not a "
            "geometry metric. Higher = more semantically similar."
        ),
    ),
    # ---- set-level ---------------------------------------------------------
    "clean_fid": MetricInfo(
        label="Clean-FID",
        short="FID",
        group="set",
        lower_better=True,
        unit="FID",
        blurb=(
            "Distribution distance between the input set and the output set "
            "(Inception features). Set-level: one number per run, not per pair."
        ),
    ),
}


def info_for(name: str) -> MetricInfo | None:
    return METRIC_INFO.get(name)


def as_json_dict() -> dict[str, dict[str, object]]:
    """Serialize the table for embedding in the viewer manifest (``/api/manifest``)."""
    return {name: asdict(info) for name, info in METRIC_INFO.items()}


__all__ = ["METRIC_INFO", "MetricInfo", "as_json_dict", "info_for"]
