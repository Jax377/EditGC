"""Scene grouping over CanonicalPair rows (gconbench.data.scene)."""

from __future__ import annotations

from gconbench.data.scene import classify_scene_type, group_into_scenes, scene_key_of
from gconbench.schema import (
    CameraIntrinsicsExtrinsics,
    CanonicalPair,
    Geometry,
    ImageRef,
)

_SHA = "a" * 64


def _img(path: str) -> ImageRef:
    return ImageRef(path=path, sha256=_SHA, height=4, width=4, channels=3, colorspace="sRGB")


def _camera() -> CameraIntrinsicsExtrinsics:
    return CameraIntrinsicsExtrinsics(
        K=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        Rt=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        image_height=4,
        image_width=4,
    )


def _pair(
    pair_id: str,
    *,
    input_path: str = "in.png",
    output_path: str = "out.png",
    kind: str = "model_edit",
    source_id: str = "src",
    scene_key: str | None = None,
    role: str | None = None,
    geometry: Geometry | None = None,
) -> CanonicalPair:
    prov: dict[str, str] = {}
    if scene_key is not None:
        prov["scene_key"] = scene_key
    if role is not None:
        prov["role"] = role
    return CanonicalPair(
        pair_id=pair_id,
        source_id=source_id,
        source_version="v1",
        pair_kind=kind,  # type: ignore[arg-type]
        input=_img(input_path),
        output=_img(output_path),
        geometry=geometry or Geometry(),
        license="X",
        provenance=prov,
    )


def test_scene_key_of_prefers_provenance_then_input_path() -> None:
    assert scene_key_of(_pair("p", scene_key="holicity/c1")) == "holicity/c1"
    assert scene_key_of(_pair("p", input_path="seeds/a.png")) == "seeds/a.png"


def test_groups_by_scene_key() -> None:
    pairs = [
        _pair("a", scene_key="s/1"),
        _pair("b", scene_key="s/1"),
        _pair("c", scene_key="s/2"),
    ]
    scenes = group_into_scenes(pairs)
    assert [s.scene_key for s in scenes] == ["s/1", "s/2"]  # sorted, stable
    assert [len(s.members) for s in scenes] == [2, 1]
    assert all(s.source_id == "src" for s in scenes)


def test_falls_back_to_input_path_without_scene_key() -> None:
    pairs = [
        _pair("a", input_path="seeds/x.png"),
        _pair("b", input_path="seeds/x.png"),
        _pair("c", input_path="seeds/y.png"),
    ]
    scenes = group_into_scenes(pairs)
    assert {s.scene_key for s in scenes} == {"seeds/x.png", "seeds/y.png"}
    by_key = {s.scene_key: s for s in scenes}
    assert len(by_key["seeds/x.png"].members) == 2


def test_partitions_gt_real_variants_and_edits() -> None:
    pairs = [
        _pair("gt", kind="modality", scene_key="s/1", geometry=Geometry(camera=_camera())),
        _pair("var", kind="real_real", scene_key="s/1", role="positive_control"),
        _pair("e1", kind="model_edit", scene_key="s/1"),
        _pair("e2", kind="model_edit", scene_key="s/1"),
    ]
    (scene,) = group_into_scenes(pairs)
    assert {p.pair_id for p in scene.gt_captures} == {"gt"}
    assert {p.pair_id for p in scene.real_variants} == {"var"}
    assert {p.pair_id for p in scene.edits} == {"e1", "e2"}
    assert scene.has_gt is True
    # The "gt" pair carries geometry (so has_gt / gt_captures fire) but its role is
    # not "gt_validation", so it is NOT a gt_validation capture. has_gt and
    # gt_validation are deliberately distinct: the former is "any geometry GT", the
    # latter is "an estimator-vs-GT self-comparison".
    assert scene.gt_validation_captures == []
    # n_edits > 0, so the scene browses as an edit scene.
    assert scene.scene_type == "edit"
    assert scene.summary() == {
        "scene_key": "s/1",
        "source_id": "src",
        "n_members": 4,
        "n_real_variants": 1,
        "n_gt_validation": 0,
        "n_edits": 2,
        "has_gt": True,
        "scene_type": "edit",
    }


def test_scene_without_gt_reports_has_gt_false() -> None:
    (scene,) = group_into_scenes([_pair("e1", kind="model_edit", scene_key="s/1")])
    assert scene.has_gt is False
    assert scene.gt_captures == []


def test_scene_type_pure_and_precedence() -> None:
    gt = _pair(
        "gt",
        kind="modality",
        scene_key="g",
        role="gt_validation",
        geometry=Geometry(camera=_camera()),
    )
    var = _pair("v", kind="real_real", scene_key="v", role="positive_control")
    edit = _pair("e", kind="model_edit", scene_key="e")
    by_key = {s.scene_key: s for s in group_into_scenes([gt, var, edit])}
    assert by_key["g"].scene_type == "gt_validation"
    assert by_key["g"].gt_validation_captures[0].pair_id == "gt"
    assert by_key["v"].scene_type == "variant"
    assert by_key["e"].scene_type == "edit"


def test_classify_scene_type_precedence_and_fallback() -> None:
    # edit wins over a co-located GT capture (mixed scene browses as edit)
    assert classify_scene_type(n_gt_validation=1, n_real_variants=0, n_edits=2) == "edit"
    # variant wins over a GT capture when there are no edits
    assert classify_scene_type(n_gt_validation=1, n_real_variants=3, n_edits=0) == "variant"
    assert classify_scene_type(n_gt_validation=2, n_real_variants=0, n_edits=0) == "gt_validation"
    # nothing recognized -> mixed (e.g. a lone synth_synth / plain modality scene)
    assert classify_scene_type(n_gt_validation=0, n_real_variants=0, n_edits=0) == "mixed"
