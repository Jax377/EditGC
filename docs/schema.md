# Canonical pair schema

Defined in `src/gconbench/schema.py` as pydantic models. Every dataset adapter must emit `CanonicalPair`. Every metric reads `CanonicalPair`. The schema is the contract.

## Concept

A **pair** is `(input_image, output_image)` from the same underlying scene where geometry is intended to be preserved and only appearance, material, weather, or modality differs. A negative control (`provenance["role"] == "negative_control"`, from `hypersim_warp`, `holicity_warp` and `scannetpp_pairs`) is the exception: its output views the scene from a camera moved by an amount known from ground truth. Examples:

- `real_real`: ACDC clear-weather vs adverse-weather of the same vantage point.
- `synth_synth`: Hypersim photo vs depth render of the same camera pose.
- `real_cad`: Pix3D photo vs aligned CAD model projection.
- `photo_render`: real photograph vs photorealistic render of the same scene.
- `modality`: photo vs derived modality (depth, normals, sketch) of the same image.
- `model_edit`: input image vs cloud or local image-edit model output of the same scene, produced by the gconbench generation pipeline. See `docs/generation.md`.

## Top-level fields (required unless a default is given)

| Field | Type | Notes |
|---|---|---|
| `pair_id` | `str`, non-empty | Deterministic hash of `(source_id, scene_id, view_id, variant)`. Stable across re-runs. |
| `source_id` | `str`, non-empty | Snake-case dataset key: `"hypersim"`, `"acdc"`, `"pix3d"`. |
| `source_version` | `str` | Release tag, commit hash, or release date for the dataset. Detects silent upstream changes. |
| `pair_kind` | `Literal[...]` | One of `real_real`, `synth_synth`, `real_cad`, `photo_render`, `modality`, `model_edit`. |
| `input` | `ImageRef` | Path (resolved through `GCONBENCH_DATA_ROOT`), sha256, h, w, channels, colorspace; optional `crop` on aligned rows. |
| `output` | `ImageRef` | Same shape as `input`, never cropped; optional `resample_box` on exactly aligned rows. |
| `license` | `str` | Label from `DATA_LICENSES.md`. Check the source terms before redistribution. |
| `provenance` | `dict[str, str]`, default `{}` | String values only. Source-specific keys, among them `scene_key` (see Scenes) and `role` (`positive_control`, `negative_control` or `gt_validation`, read by `gconbench.eval.calibration`, `gconbench.data.scene` and the viewer); generated edits carry the keys of `gconbench.generation.pair_builder` (`generation_run_id`, `provider_id`, `preset_name` and more). |
| `notes` | `str \| None`, default `None` | Free text. No adapter or metric uses it. |

## Optional geometry block

```python
geometry: Geometry = Geometry()      # never null; every field defaults to None
  ├── depth_gt:              ArrayRef | None
  ├── normals_gt:            ArrayRef | None
  ├── perspective_field_gt:  ArrayRef | None     # Jin et al. style
  ├── camera:                CameraIntrinsicsExtrinsics | None
  └── mask_fg:               ArrayRef | None
```

Adapters must supply all five fields. Use `None` for missing ground truth.
The validator supplies defaults for omitted fields and rejects a null geometry
block. Metrics declare the fields they require. The runner skips a pair with
missing ground truth and records the reason.

## ImageRef, ArrayRef and CameraIntrinsicsExtrinsics

```python
class ImageRef(BaseModel):
    path: str           # relative to GCONBENCH_DATA_ROOT
    sha256: str         # 64 lowercase hex chars
    height: int         # > 0
    width: int          # > 0
    channels: int       # > 0
    colorspace: Literal["sRGB", "linear", "gray", "depth_metric"]
    crop: tuple[int, int, int, int] | None = None   # 2026-10-20, see below
    resample_box: tuple[float, float, float, float] | None = None   # 2026-11-16, see below

class ArrayRef(BaseModel):
    path: str           # relative to GCONBENCH_DATA_ROOT; a .npy file (data/adapters/_gt_io.write_npy_arrayref)
    sha256: str         # 64 lowercase hex chars
    shape: tuple[int, ...]
    dtype: str          # e.g. "float32", "uint16"
    unit: str | None = None   # e.g. "meters" (depth_gt), "unit_vector" (normals_gt)

class CameraIntrinsicsExtrinsics(BaseModel):   # pinhole, OpenCV convention
    K: list[list[float]]    # 3x3 intrinsics, row-major
    Rt: list[list[float]]   # 3x4 world-to-camera [R | t], row-major
    image_height: int       # > 0
    image_width: int        # > 0
```

All five models (these three, `Geometry` and `CanonicalPair`) refuse unknown keys (`extra="forbid"`).

`ImageRef.crop` (added 2026-10-20, ADR 0002 amendment, docs/editor_alignment.md) is
the whole-pixel box `(x0, y0, x1, y1)` of the file that the pair compares; `None`
means the whole file, and `width`/`height` keep describing the file. It is set
only on the input of an aligned row, by `scripts/align_service_crops.py`, when the
editor's service cut the input before its model ran (nb-pro's size-bucket
cover-crop); the exact box, the rule and the run's fit gate are in
`provenance["alignment_json"]`. `metrics/_image.load_rgb_uint8` applies it, so every
per-pair metric reads the cropped A; the viewer's diff and input display apply it per
cell. Validation: the box must be non-empty and inside the file; a `CanonicalPair`
refuses a crop on the output, and refuses an input crop while any `geometry` field is
set (the GT lives in the uncropped frame). See the [alignment rule](editor_alignment.md).

`ImageRef.resample_box` (added 2026-11-16, ADR 0002 amendment of that date,
docs/editor_alignment.md "Exact alignment") is a sub-pixel box `(x0, y0, x1, y1)` in
pixel-edge coordinates of the file: the part of the file the pair compares, which
`metrics/_image.load_rgb_uint8` resamples back to `(width, height)` in one Lanczos
step (`gconbench.data.alignment.resample_box`, the single definition). `None` means
the whole file. It is set only on the output of an exactly aligned row, by
`scripts/align_service_crops.py --exact`, together with the whole-pixel `crop` on the
input: the box is the part of B that shows exactly the cropped A
(`alignment.exact_alignment`), so no sub-pixel zoom is left between the two.
Validation: the box must be non-empty and inside the file; one ref never carries
both `crop` and `resample_box`; a `CanonicalPair` refuses `resample_box` on the
input, refuses it on the output unless the input carries a `crop`, and still refuses
a whole-pixel `crop` on the output. The schema does not check that box and crop fit
each other: the aligner writes both from `exact_alignment`. A missing box is omitted from serialized rows.

## Manifest format

A manifest is a JSONL file: one `CanonicalPair.model_dump_json()` per line. Loaded and written via `gconbench.data.manifest`. Validated by `scripts/validate_manifest.py` (also exposed as `gconbench-validate`).

Evaluation writes a CSV with the columns `pair_id`, `metric`, `value`, `skipped`,
`reason`, `certainty_coverage` and `certainty_coverage_ba`. The coverage columns
record the fraction of confident matches for metrics that expose them. A saturated
matcher can return an undefined value without a skip. See the [score definitions](metrics.md).

A run including `geometry_scorer` adds `whole_picture_move_refpx` and `scorer_median_refpx`.
When resuming an incremental evaluation, choose metrics compatible with the columns
of the existing file.

## Scenes (a `provenance` convention, not a schema field)

A **scene** is one fixed geometry (a camera pose / scene layout as projected) and
everything that shares it: real appearance variants, GT captures, and generated
edits. Scenes are *derived* from pairs, not stored: `CanonicalPair` stays the
on-disk row and the manifest stays a JSONL of pairs. The grouping key is

```
provenance["scene_key"]   # source-namespaced fixed-geometry id, e.g.
                          #   "holicity/<crop_id>"
                          #   "hypersim/<scene>/<cam>/frame.NNNN"
                          #   "multilum/<split>/<scene>"
                          #   "aligned_images/<folder>"
```

Every adapter sets it; the generation pipeline copies the source capture's
`scene_key` into each generated edit (via the manifest input loader →
`InputItem.source_metadata` → `pair_builder`) so edits group with the capture they
were seeded from. When absent (flat-seed runs), grouping falls back to the input
image path. `gconbench.data.scene.group_into_scenes` is the single definition of
the grouping, used by the viewer, eval, and ingest. Note `scene_key` is distinct
from the looser per-source `provenance["scene"]` label (e.g. Hypersim's `"scene"`
is the building folder, which spans many camera poses).

## Rules

- An adapter must not invent fields. If you need a new field, change `schema.py` first, add a migration note, and write a schema-aware test.
- License is required on every row. Adapters set it from `DATA_LICENSES.md`.
- `pair_id` collisions are fatal. The hash recipe must give different ids for different scenes/views/variants.
- Never put absolute paths in the manifest. Only relative to `GCONBENCH_DATA_ROOT`.
