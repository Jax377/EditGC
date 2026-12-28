"""The content option of the Hypersim GT-warp adapter.

``HypersimWarpAdapter(content="albedo" | "relight")`` emits the joint ladder: the
second image is the SAME forward warp as the plain ladder step (same depth, same
poses, same holes, same measured displacement), applied to the frame's intrinsic
recombination instead of to the photo. Three things are pinned on a tiny synthetic
scene with a depth step (disocclusion) and an unlabelled patch (holes at alpha 0):

  1. option off: the rows are the rows of the adapter before the option existed
     (golden digest taken from commit dfe877f, before the option was written);
  2. option on: against the plain twin only the second image, the ids and the
     content labels differ; ground truth, holes and camera fields are equal, and the
     second image is the content-only twin's image moved through the plain twin's
     pixel map (read back from the images, not from the adapter's internals);
  3. the twin ids written into the rows are the ids the plain ladder and the
     recombination adapter emit for the same frame.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image

from gconbench.data.adapters.hypersim_recomb import HypersimRecombAdapter
from gconbench.data.adapters.hypersim_warp import _DEFAULT_ALPHAS, HypersimWarpAdapter
from gconbench.utils.paths import resolve_in_data

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import hypersim_joint_ladder as jl  # noqa: E402

# The fixture deliberately supplies a NaN in the illumination layer. Check the
# cast warning once below instead of repeating it for every warp of that input.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:invalid value encountered in cast:RuntimeWarning:gconbench\.data\.adapters\._gt_io"
)

SCENE = "ai_test_001"
CAM = "cam_00"
SIZE = 64
KINDS = ("albedo", "relight")
# Keys a joint row carries on top of the plain row's provenance.
CONTENT_KEYS = {"content", "plain_pair_id", "content_pair_id"}
# sha256 over the option-off rows of this fixture (see _digest), from the adapter at
# commit dfe877f, the last one without the option. v2 = flow-targeted default,
# v1 = the fixed-alpha ladder.
GOLDEN_OFF = {
    "v2": "45ec9be39416af9801d2d9ecb259fe5ee77f089f374e87d4cfb4425d0a11731f",
    "v1": "9f9420e5b83fde0d1deb7fad9d6350dde22ab08a6a32893081c1be1e3b6d1ef0",
}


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
    # Two keyframes: same orientation, camera translated 60 asset units (1.524 m) in x.
    _h5w(detail / CAM / "camera_keyframe_orientations.hdf5", np.stack([np.eye(3), np.eye(3)]))
    _h5w(
        detail / CAM / "camera_keyframe_positions.hdf5",
        np.array([[0.0, 0.0, 0.0], [60.0, 0.0, 0.0]]),
    )
    img = scene / "images"
    final = img / f"scene_{CAM}_final_hdf5"
    geom = img / f"scene_{CAM}_geometry_hdf5"

    # Photo: every pixel gets its own colour after tonemapping (red codes the column,
    # green the row, blue saturates), so the pixel map of a warp can be read back from
    # the plain twin's image. No pixel is black, so black marks the holes.
    ramp = np.linspace(0.02, 0.30, SIZE, dtype=np.float32)
    color = np.empty((SIZE, SIZE, 3), dtype=np.float32)
    color[..., 0] = ramp[None, :]
    color[..., 1] = ramp[:, None]
    color[..., 2] = 0.6
    _h5w(final / "frame.0000.color.hdf5", color.astype(np.float16))

    # Layers: unrelated to the photo on purpose (the adapter must read the layers, not
    # the photo), deterministic.
    rng = np.random.default_rng(0)
    layers = {
        name: rng.uniform(lo, hi, (SIZE, SIZE, 3)).astype(np.float16)
        for name, lo, hi in (
            ("diffuse_reflectance", 0.05, 0.9),
            ("diffuse_illumination", 0.2, 1.5),
            ("residual", 0.0, 0.05),
        )
    }
    # A black patch of content on labelled wall pixels that the warp moves: an
    # implementation that finds the holes by colour in the content image fails on it.
    layers["diffuse_reflectance"][50:56, 10:20] = 0.0
    # One NaN in the illumination: the recombination adapter does not clean the layers
    # (the tonemapper then falls back to scale 1), and the option must do the same.
    layers["diffuse_illumination"][30, 5, 1] = np.nan
    for name, arr in layers.items():
        _h5w(final / f"frame.0000.{name}.hdf5", arr)

    # Depth: a wall at 4 m with a block at 2 m in front of it, so the warp opens a
    # disocclusion hole behind the block. An unlabelled patch (semantic -1) gives holes
    # at alpha 0 as well.
    depth = np.full((SIZE, SIZE), 4.0, dtype=np.float16)
    depth[20:44, 24:40] = 2.0
    for f in ("0000", "0001"):
        _h5w(geom / f"frame.{f}.depth_meters.hdf5", depth)
    sem = np.zeros((SIZE, SIZE), dtype=np.int16)
    sem[0:6, 0:10] = -1
    _h5w(geom / "frame.0000.semantic.hdf5", sem)
    return tmp_path / "hypersim"


def _pixels(ref) -> np.ndarray:
    return np.asarray(Image.open(resolve_in_data(ref.path)).convert("RGB"))


def _digest(pairs) -> str:
    """Rows as JSON with each image's file hash replaced by the hash of its decoded
    pixels (the PNG bytes depend on the zlib build, the pixels do not)."""
    rows = []
    for p in pairs:
        d = p.model_dump(mode="json")
        # Compare with the original fixture after checking the corrected dataset label.
        assert d["license"] == "CC-BY-SA-3.0"
        d["license"] = "CC-BY-4.0"
        for side, ref in (("input", p.input), ("output", p.output)):
            d[side]["sha256"] = hashlib.sha256(_pixels(ref).tobytes()).hexdigest()
        rows.append(d)
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()


def _plain(root, **kw):
    return list(HypersimWarpAdapter(root, anchor_stride=20, **kw).pairs())


def _joint(root, kind, **kw):
    return list(HypersimWarpAdapter(root, anchor_stride=20, content=kind, **kw).pairs())


def test_fixture_photo_has_one_colour_per_pixel(hypersim_root):
    photo = _pixels(_plain(hypersim_root)[0].input).reshape(-1, 3)
    assert len(np.unique(photo, axis=0)) == SIZE * SIZE
    assert not (photo == 0).all(axis=1).any()


def test_option_off_reproduces_the_rows_from_before_the_option(hypersim_root):
    assert _digest(_plain(hypersim_root)) == GOLDEN_OFF["v2"]
    v1 = _plain(hypersim_root, alphas=_DEFAULT_ALPHAS, flow_targets=None)
    assert _digest(v1) == GOLDEN_OFF["v1"]


def test_option_off_rows_carry_no_content_key(hypersim_root):
    explicit = list(HypersimWarpAdapter(hypersim_root, anchor_stride=20, content=None).pairs())
    assert [p.model_dump_json() for p in explicit] == [
        p.model_dump_json() for p in _plain(hypersim_root)
    ]
    for p in explicit:
        assert not CONTENT_KEYS & set(p.provenance)


@pytest.mark.parametrize("kind", KINDS)
def test_option_on_keeps_every_ground_truth_field_of_the_plain_twin(hypersim_root, kind):
    plain = _plain(hypersim_root)
    joint = _joint(hypersim_root, kind)
    # The fixture must exercise what the test is about: holes at alpha 0 (unlabelled
    # patch) and holes the warp opens (the block).
    assert float(plain[0].provenance["hole_frac_base"]) > 0.0
    assert max(float(p.provenance["hole_frac_excess"]) for p in plain) > 0.0
    assert len(plain) >= 9

    assert len(joint) == len(plain)
    for p, j in zip(plain, joint, strict=True):
        # same step, same measured displacement, same holes, same camera fields
        same = set(p.provenance) - {"recipe"}
        assert {k: j.provenance[k] for k in same} == {k: p.provenance[k] for k in same}
        assert set(j.provenance) == set(p.provenance) | CONTENT_KEYS
        assert j.provenance["content"] == kind
        assert j.provenance["recipe"] == f"{p.provenance['recipe']}+intrinsic_{kind}"
        # the first image is the plain twin's first image, the same file
        assert j.input == p.input
        # every geometry field present and None, as in the plain rows (rule 14)
        assert j.geometry == p.geometry
        assert set(j.geometry.model_dump()) >= {"depth_gt", "normals_gt", "camera", "mask_fg"}
        assert all(v is None for v in j.geometry.model_dump().values())
        assert (j.source_id, j.source_version, j.pair_kind) == (
            p.source_id,
            p.source_version,
            p.pair_kind,
        )
        assert j.license == p.license == "CC-BY-SA-3.0"
        # its own id and its own file, data-root-relative
        assert j.pair_id != p.pair_id
        assert j.output.path != p.output.path
        assert "\\" not in j.output.path and not j.output.path.startswith("/")
        assert resolve_in_data(j.output.path).is_file()
        assert (j.output.height, j.output.width) == (p.output.height, p.output.width)


@pytest.mark.parametrize("kind", KINDS)
def test_second_image_is_the_content_twin_moved_through_the_plain_warp(hypersim_root, kind):
    plain = _plain(hypersim_root)
    joint = _joint(hypersim_root, kind)
    recomb = {p.provenance["recipe"]: p for p in HypersimRecombAdapter(hypersim_root).pairs()}
    content = _pixels(recomb[f"intrinsic_{kind}"].output).reshape(-1, 3)
    photo = _pixels(plain[0].input).reshape(-1, 3)
    index_of = {tuple(c): i for i, c in enumerate(photo.tolist())}

    moved = 0
    for p, j in zip(plain, joint, strict=True):
        out_plain = _pixels(p.output).reshape(-1, 3)
        out_joint = _pixels(j.output).reshape(-1, 3)
        hole = (out_plain == 0).all(axis=1)
        # the pixel map of the plain twin, read from its image
        src = np.array([index_of[tuple(c)] for c in out_plain[~hole].tolist()])
        expected = np.zeros_like(out_joint)
        expected[~hole] = content[src]
        assert np.array_equal(out_joint, expected)
        # holes: the same pixels are empty in both second images
        assert np.isclose(hole.mean(), float(p.provenance["hole_frac"]), atol=5e-5)
        moved += int((src != np.flatnonzero(~hole)).any())
        # and the content did change where something landed
        assert not np.array_equal(out_joint, out_plain)
    assert moved >= len(plain) - 1  # every step but the identity anchor moves pixels


def test_fixture_content_has_black_pixels_and_a_nan_layer(hypersim_root):
    with pytest.warns(RuntimeWarning, match="invalid value encountered in cast"):
        recomb = {p.provenance["recipe"]: p for p in HypersimRecombAdapter(hypersim_root).pairs()}
    albedo = _pixels(recomb["intrinsic_albedo"].output)
    assert (albedo[50:56, 10:20] == 0).all() and (albedo[0:6, 10:20] != 0).any()
    photo_holes = (_pixels(_plain(hypersim_root)[-1].output) == 0).all(axis=-1)
    assert not photo_holes[50:56, 10:20].all()  # the black patch is not simply a hole


def test_both_kinds_share_one_root_without_touching_each_other(hypersim_root):
    plain = _plain(hypersim_root)
    plain_before = [_pixels(p.output).copy() for p in plain]
    albedo = _joint(hypersim_root, "albedo")
    albedo_before = [_pixels(p.output).copy() for p in albedo]
    relight = _joint(hypersim_root, "relight")
    paths = [p.output.path for p in plain + albedo + relight]
    assert len(set(paths)) == len(paths)
    for p, before in zip(plain + albedo, plain_before + albedo_before, strict=True):
        assert np.array_equal(_pixels(p.output), before)
    # the plain ladder built after both kinds is still the plain ladder
    assert _digest(_plain(hypersim_root)) == GOLDEN_OFF["v2"]


def test_twin_ids_point_at_the_plain_row_and_the_content_only_row(hypersim_root):
    plain = _plain(hypersim_root)
    recomb = {
        p.provenance["recipe"]: p.pair_id for p in HypersimRecombAdapter(hypersim_root).pairs()
    }
    ids = {p.pair_id for p in plain}
    for kind in KINDS:
        joint = _joint(hypersim_root, kind)
        for p, j in zip(plain, joint, strict=True):
            assert j.provenance["plain_pair_id"] == p.pair_id
            assert j.provenance["content_pair_id"] == recomb[f"intrinsic_{kind}"]
        # ids unique across the plain ladder and both kinds
        assert not ids & {j.pair_id for j in joint}
        ids |= {j.pair_id for j in joint}
    assert len(ids) == 3 * len(plain)


def test_joint_ids_are_stable_across_reingest(hypersim_root):
    a = [p.pair_id for p in _joint(hypersim_root, "albedo")]
    b = [p.pair_id for p in _joint(hypersim_root, "albedo", solver_stride=1)]
    assert a == b


def test_option_on_works_on_the_fixed_alpha_ladder(hypersim_root):
    plain = _plain(hypersim_root, alphas=_DEFAULT_ALPHAS, flow_targets=None)
    joint = _joint(hypersim_root, "relight", alphas=_DEFAULT_ALPHAS, flow_targets=None)
    assert len(joint) == len(plain) > 0
    for p, j in zip(plain, joint, strict=True):
        assert j.provenance["warp_magnitude"] == p.provenance["warp_magnitude"]
        assert j.provenance["hole_frac"] == p.provenance["hole_frac"]
        assert j.provenance["plain_pair_id"] == p.pair_id


def test_unknown_content_kind_is_refused(hypersim_root):
    with pytest.raises(ValueError, match="content"):
        HypersimWarpAdapter(hypersim_root, content="swap")


def test_missing_layer_drops_the_whole_anchor_not_single_steps(hypersim_root):
    layer = (
        hypersim_root
        / SCENE
        / "images"
        / f"scene_{CAM}_final_hdf5"
        / "frame.0000.diffuse_illumination.hdf5"
    )
    layer.unlink()
    assert _joint(hypersim_root, "relight") == []
    assert _joint(hypersim_root, "albedo") == []  # same rule as the recombination adapter
    assert len(_plain(hypersim_root)) >= 9  # the plain ladder does not need the layers


# --- the builder of the joint ladder (scripts/hypersim_joint_ladder.py) -------------
#
# Same fixture: the plain ladder and the floor are built with the options of the real
# ladder, then the builder makes the joint rows against them with all its checks.


def _lines(pairs) -> list[bytes]:
    return [(p.model_dump_json() + "\n").encode("utf-8") for p in pairs]


@pytest.fixture
def ladder(hypersim_root):
    plain = _lines(HypersimWarpAdapter(hypersim_root, **jl.lr.WARP_OPTS).pairs())
    floor = _lines(HypersimRecombAdapter(hypersim_root, **jl.lr.RECOMB_OPTS).pairs())
    assert len(plain) >= 9 and len(floor) == 2
    return plain, floor


def test_builder_makes_two_checked_rows_per_plain_row(ladder):
    plain, floor = ladder
    files, report = jl.build(plain, floor, write=True)
    rows = [json.loads(x) for x in files["manifest.jsonl"]]
    assert len(rows) == 2 * len(plain) == report["checks"]["rows"]
    assert files["manifest.jsonl"] == files["albedo.jsonl"] + files["relight.jsonl"]
    assert [r["provenance"]["plain_pair_id"] for r in rows] == 2 * [
        json.loads(x)["pair_id"] for x in plain
    ]
    floor_ids = {json.loads(x)["provenance"]["recipe"]: json.loads(x)["pair_id"] for x in floor}
    for r in rows:
        assert (
            r["provenance"]["content_pair_id"]
            == floor_ids[f"intrinsic_{r['provenance']['content']}"]
        )
        assert resolve_in_data(r["output"]["path"]).is_file()
    assert report["content_twin_missing"] == []
    assert report["checks"]["content_from_floor"] == len(rows)
    assert report["png_written"] == len(rows)  # the joint second images, nothing else
    # one identity anchor per kind (the fixture's unlabelled patch is below the filter)
    assert len(files["identity.jsonl"]) == 2
    assert files["floor_albedo.jsonl"] + files["floor_relight.jsonl"] == floor

    # a second pass that writes nothing reproduces the files and finds every PNG
    again, report2 = jl.build(plain, floor, write=False)
    assert again == files
    assert report2["png_missing_in_a_run_that_writes_nothing"] == []
    assert report2["png_written"] == 0


def test_builder_keeps_and_lists_rows_without_a_floor_twin(ladder):
    plain, floor = ladder
    albedo_only = [x for x in floor if json.loads(x)["provenance"]["recipe"] == "intrinsic_albedo"]
    files, report = jl.build(plain, albedo_only, write=True)
    by_kind = {
        k: [json.loads(x)["provenance"]["content_pair_id"] for x in files[f"{k}.jsonl"]]
        for k in jl.KINDS
    }
    assert len(by_kind["relight"]) == len(plain)  # kept, not dropped
    assert set(by_kind["relight"]) == {""}
    assert "" not in by_kind["albedo"]
    assert report["content_twin_missing_rows"] == len(plain)
    assert {m["content"] for m in report["content_twin_missing"]} == {"relight"}
    assert report["checks"]["content_from_layers"] == len(plain)


def test_builder_refuses_a_second_image_that_is_not_the_moved_content(ladder, monkeypatch):
    plain, floor = ladder
    real = jl.hw.recombined
    monkeypatch.setattr(
        jl.hw, "recombined", lambda kind, *layers: np.roll(real(kind, *layers), 1, axis=1)
    )
    with pytest.raises(jl.BuildError, match="not the content moved"):
        jl.build(plain, floor, write=False)


def test_builder_refuses_extra_black_pixels_in_the_second_image(ladder, monkeypatch):
    # An adapter that blacked out more pixels than the plain warp leaves empty.
    plain, floor = ladder
    real = jl.hw.warp_severity

    def extra_hole(rgb, *a, **kw):
        warped, stats = real(rgb, *a, **kw)
        warped = warped.copy()
        warped[40:44, 40:44] = 0
        return warped, stats

    monkeypatch.setattr(jl.hw, "warp_severity", extra_hole)
    with pytest.raises(jl.BuildError, match="not the content moved"):
        jl.build(plain, floor, write=False)


def test_builder_refuses_a_changed_plain_image(ladder):
    plain, floor = ladder
    victim = resolve_in_data(json.loads(plain[3])["output"]["path"])
    px = np.asarray(Image.open(victim).convert("RGB")).copy()
    px[10, 10] = (1, 2, 3)
    Image.fromarray(px).save(victim, "PNG")
    with pytest.raises(jl.BuildError, match="differ from their manifests"):
        jl.build(plain, floor, write=False)


def test_builder_leaves_no_image_behind_when_a_check_fails(ladder, monkeypatch):
    plain, floor = ladder
    real = jl.hw.recombined
    monkeypatch.setattr(
        jl.hw, "recombined", lambda kind, *layers: np.roll(real(kind, *layers), 1, axis=1)
    )
    with pytest.raises(jl.BuildError):
        jl.build(plain, floor, write=True)
    warp_dir = resolve_in_data(json.loads(plain[0])["output"]["path"]).parent
    assert not [f.name for f in warp_dir.iterdir() if "albedo" in f.name or "relight" in f.name]


def test_builder_never_rewrites_a_stored_image(ladder):
    plain, floor = ladder
    stored = {
        ref["path"]
        for x in plain + floor
        for ref in (json.loads(x)["input"], json.loads(x)["output"])
    }
    before = {p: resolve_in_data(p).stat().st_mtime_ns for p in stored}
    jl.build(plain, floor, write=True)
    assert {p: resolve_in_data(p).stat().st_mtime_ns for p in stored} == before
