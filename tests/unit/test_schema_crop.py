"""ImageRef.crop: the aligned-input contract."""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from gconbench.metrics._image import load_rgb_tensor_aligned, load_rgb_uint8
from gconbench.schema import ArrayRef, CanonicalPair, Geometry, ImageRef

_HEX64 = "a" * 64


def _ref(**kw) -> ImageRef:
    base = dict(path="x.png", sha256=_HEX64, height=1000, width=1500, channels=3, colorspace="sRGB")
    return ImageRef(**{**base, **kw})


def test_rows_without_crop_parse_and_serialise_byte_identically() -> None:
    row = (
        '{"path":"x.png","sha256":"'
        + _HEX64
        + '","height":1000,"width":1500,"channels":3,"colorspace":"sRGB"}'
    )
    ref = ImageRef.model_validate_json(row)
    assert ref.crop is None
    assert ref.model_dump_json() == row
    assert "crop" not in ref.model_dump()


def test_crop_round_trips() -> None:
    ref = _ref(crop=(5, 0, 1495, 1000))
    parsed = ImageRef.model_validate_json(ref.model_dump_json())
    assert parsed.crop == (5, 0, 1495, 1000)
    assert json.loads(ref.model_dump_json())["crop"] == [5, 0, 1495, 1000]


@pytest.mark.parametrize(
    "box", [(-1, 0, 1495, 1000), (5, 0, 1501, 1000), (5, 0, 5, 1000), (5, 10, 1495, 9)]
)
def test_crop_must_be_a_non_empty_box_inside_the_file(box) -> None:
    with pytest.raises(ValidationError):
        _ref(crop=box)


def _pair(inp: ImageRef, out: ImageRef, geometry: Geometry | None = None) -> CanonicalPair:
    return CanonicalPair(
        pair_id="p",
        source_id="s",
        source_version="v1",
        pair_kind="model_edit",
        input=inp,
        output=out,
        geometry=geometry or Geometry(),
        license="CC0",
    )


def test_only_the_input_may_carry_a_crop() -> None:
    _pair(_ref(crop=(5, 0, 1495, 1000)), _ref(width=1264, height=848))
    with pytest.raises(ValidationError, match="output"):
        _pair(_ref(), _ref(width=1264, height=848, crop=(0, 0, 1000, 848)))


def test_a_cropped_input_refuses_geometry_ground_truth() -> None:
    depth = ArrayRef(path="d.npy", sha256=_HEX64, shape=(1000, 1500), dtype="float32")
    with pytest.raises(ValidationError, match="geometry"):
        _pair(_ref(crop=(5, 0, 1495, 1000)), _ref(), Geometry(depth_gt=depth))


def test_loader_returns_the_crop_and_stretches_b_into_it(synthetic_pair: CanonicalPair) -> None:
    full = load_rgb_uint8(synthetic_pair.input)
    cropped_ref = synthetic_pair.input.model_copy(update={"crop": (3, 0, 253, 256)})
    cropped = load_rgb_uint8(cropped_ref)
    assert cropped.shape == (256, 250, 3)
    assert np.array_equal(cropped, full[:, 3:253])
    a, b = load_rgb_tensor_aligned(cropped_ref, synthetic_pair.output)
    assert a.shape[-2:] == b.shape[-2:] == (256, 250)


def test_loader_accepts_duck_typed_refs_without_a_crop(synthetic_pair: CanonicalPair) -> None:
    """scripts/human_study_rescore.py passes SimpleNamespace(path=...): no crop attribute."""
    from types import SimpleNamespace

    ref = SimpleNamespace(path=synthetic_pair.input.path)
    assert np.array_equal(load_rgb_uint8(ref), load_rgb_uint8(synthetic_pair.input))


def test_clean_fid_stages_an_aligned_input_as_its_crop(
    synthetic_pair: CanonicalPair, monkeypatch
) -> None:
    from PIL import Image

    from gconbench.metrics.fid import CleanFidSet

    seen = {}

    def _capture(self, in_dir, out_dir):
        seen["inputs"] = sorted(Image.open(p).size for p in in_dir.iterdir())
        return 0.0

    monkeypatch.setattr(CleanFidSet, "compute_dirs", _capture)
    aligned = synthetic_pair.model_copy(
        update={"input": synthetic_pair.input.model_copy(update={"crop": (3, 0, 253, 256)})}
    )
    CleanFidSet(device="cpu").compute_over_pairs([synthetic_pair, aligned])
    assert seen["inputs"] == [(250, 256), (256, 256)]


# ImageRef.resample_box: the exact fix

HYPERSIM_CROP = (0, 2, 1024, 766)
HYPERSIM_BOX = (0.0, 0.34375, 1200.0, 895.65625)


def _hypersim_refs() -> tuple[ImageRef, ImageRef]:
    return (
        _ref(width=1024, height=768, crop=HYPERSIM_CROP),
        _ref(path="b.png", width=1200, height=896, resample_box=HYPERSIM_BOX),
    )


def test_old_format_rows_parse_and_serialise_byte_identically() -> None:
    """A manifest row written before the field existed, with and without an input crop."""
    ref = (
        '{"path":"%s","sha256":"' + _HEX64 + '","height":1000,"width":1500,"channels":3,'
        '"colorspace":"sRGB"%s}'
    )
    for crop in ("", ',"crop":[5,0,1495,1000]'):
        row = (
            '{"pair_id":"p","source_id":"s","source_version":"v1","pair_kind":"model_edit",'
            '"input":' + ref % ("a.png", crop) + ',"output":' + ref % ("b.png", "") + ","
            '"geometry":{"depth_gt":null,"normals_gt":null,"perspective_field_gt":null,'
            '"camera":null,"mask_fg":null},"license":"CC0","provenance":{"k":"v"},"notes":null}'
        )
        pair = CanonicalPair.model_validate_json(row)
        assert pair.output.resample_box is None and pair.input.resample_box is None
        assert pair.model_dump_json() == row
        assert "resample_box" not in pair.model_dump()["output"]
        assert "resample_box" not in pair.model_dump()["input"]


def test_resample_box_round_trips_as_floats_beside_an_int_crop() -> None:
    a, b = _hypersim_refs()
    pair = CanonicalPair.model_validate_json(_pair(a, b).model_dump_json())
    assert pair.input.crop == HYPERSIM_CROP
    assert pair.output.resample_box == HYPERSIM_BOX
    raw = json.loads(pair.model_dump_json())
    assert raw["input"]["crop"] == [0, 2, 1024, 766]
    assert all(isinstance(v, int) for v in raw["input"]["crop"])
    assert raw["output"]["resample_box"] == [0.0, 0.34375, 1200.0, 895.65625]
    assert "crop" not in raw["output"] and "resample_box" not in raw["input"]


@pytest.mark.parametrize(
    "box",
    [
        (-0.01, 0.0, 1200.0, 896.0),
        (0.0, 0.0, 1200.01, 896.0),
        (0.0, 0.5, 1200.0, 896.5),
        (5.0, 0.0, 5.0, 896.0),
        (0.0, 10.0, 1200.0, 9.5),
    ],
)
def test_resample_box_must_be_a_non_empty_box_inside_the_file(box) -> None:
    with pytest.raises(ValidationError):
        _ref(width=1200, height=896, resample_box=box)


def test_a_ref_carries_a_crop_or_a_resample_box_never_both() -> None:
    with pytest.raises(ValidationError, match="both"):
        _ref(width=1200, height=896, crop=(0, 1, 1200, 895), resample_box=HYPERSIM_BOX)


def test_only_the_output_of_a_cropped_input_may_carry_a_resample_box() -> None:
    a, b = _hypersim_refs()
    _pair(a, b)
    with pytest.raises(ValidationError, match="resample_box"):  # no input crop
        _pair(_ref(width=1024, height=768), b)
    with pytest.raises(ValidationError, match="resample_box"):  # on the input
        _pair(_ref(width=1200, height=896, resample_box=HYPERSIM_BOX), _ref())
    with pytest.raises(ValidationError, match="output"):  # a whole-pixel output crop stays refused
        _pair(a, _ref(width=1200, height=896, crop=(0, 1, 1200, 895)))


def test_loader_resamples_the_box_back_to_the_file_size(synthetic_pair: CanonicalPair) -> None:
    """Resample the aligned box in one Lanczos step at the original file size."""
    from PIL import Image

    from gconbench.utils.paths import resolve_in_data

    box = (0.0, 0.34375, 256.0, 255.65625)
    ref = synthetic_pair.output.model_copy(update={"resample_box": box})
    got = load_rgb_uint8(ref)
    with Image.open(resolve_in_data(ref.path)) as im:
        want = np.asarray(im.convert("RGB").resize((256, 256), Image.Resampling.LANCZOS, box=box))
    assert got.shape == (256, 256, 3)
    assert np.array_equal(got, want)
    assert not np.array_equal(got, load_rgb_uint8(synthetic_pair.output))
    a_ref = synthetic_pair.input.model_copy(update={"crop": (0, 1, 256, 255)})
    a, b = load_rgb_tensor_aligned(a_ref, ref)
    assert a.shape[-2:] == b.shape[-2:] == (254, 256)


def test_loader_reads_a_ref_without_a_box_as_the_stored_pixels(
    synthetic_pair: CanonicalPair,
) -> None:
    """Every row written before 2026-11-16: the loader returns the decoded file, untouched."""
    from PIL import Image

    from gconbench.utils.paths import resolve_in_data

    for ref in (synthetic_pair.input, synthetic_pair.output):
        assert ref.crop is None and ref.resample_box is None
        with Image.open(resolve_in_data(ref.path)) as im:
            stored = np.asarray(im.convert("RGB"))
        assert np.array_equal(load_rgb_uint8(ref), stored)


def test_clean_fid_stages_a_boxed_output_as_the_loader_reads_it(
    synthetic_pair: CanonicalPair, monkeypatch
) -> None:
    from PIL import Image

    from gconbench.metrics.fid import CleanFidSet

    seen = {}

    def _capture(self, in_dir, out_dir):
        seen["outputs"] = [
            np.asarray(Image.open(p).convert("RGB")) for p in sorted(out_dir.iterdir())
        ]
        return 0.0

    monkeypatch.setattr(CleanFidSet, "compute_dirs", _capture)
    boxed = synthetic_pair.model_copy(
        update={
            "input": synthetic_pair.input.model_copy(update={"crop": (0, 1, 256, 255)}),
            "output": synthetic_pair.output.model_copy(
                update={"resample_box": (0.0, 0.34375, 256.0, 255.65625)}
            ),
        }
    )
    CleanFidSet(device="cpu").compute_over_pairs([synthetic_pair, boxed])
    assert np.array_equal(seen["outputs"][0], load_rgb_uint8(synthetic_pair.output))
    assert np.array_equal(seen["outputs"][1], load_rgb_uint8(boxed.output))
    assert not np.array_equal(seen["outputs"][0], seen["outputs"][1])
