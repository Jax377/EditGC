"""Tests for viewer manifest builder.

Validates scene grouping, failure merging, and the easy-to-miss bug where
preset fields live in ``CanonicalPair.provenance`` (a dict) rather than as
top-level attributes (per ``schema.py`` ``extra="forbid"``).
"""

from __future__ import annotations

import json
from pathlib import Path

from gconbench.schema import (
    CameraIntrinsicsExtrinsics,
    CanonicalPair,
    Geometry,
    ImageRef,
)
from gconbench.viewer.manifest_builder import (
    FailureRecord,
    annotate_availability,
    build,
    read_failures,
)

_HEX_A = "a" * 64
_HEX_B = "b" * 64
_HEX_C = "c" * 64


def _input_ref(path: str = "raw/scene_001.png", sha: str = _HEX_A) -> ImageRef:
    return ImageRef(
        path=path,
        sha256=sha,
        height=480,
        width=854,
        channels=3,
        colorspace="sRGB",
    )


def _output_ref(path: str, sha: str) -> ImageRef:
    return ImageRef(
        path=path,
        sha256=sha,
        height=1536,
        width=2732,
        channels=3,
        colorspace="sRGB",
    )


def _pair(
    *,
    pair_id: str,
    input_path: str,
    input_sha: str,
    out_path: str,
    out_sha: str,
    preset: str,
    category: str,
    intensity: str = "low",
    expected_band: str = "none",
    provider: str = "prov_a",
    prompt: str = "do the thing",
) -> CanonicalPair:
    return CanonicalPair(
        pair_id=pair_id,
        source_id="user_seed_inputs",
        source_version="v1",
        pair_kind="model_edit",
        input=_input_ref(input_path, input_sha),
        output=_output_ref(out_path, out_sha),
        geometry=Geometry(),
        license="model-output|input:user-supplied",
        provenance={
            "preset_name": preset,
            "preset_category": category,
            "preset_intensity": intensity,
            "preset_expected_band": expected_band,
            "prompt_text": prompt,
            "provider_id": provider,
            "provider_version": f"{provider}/v0",
            "sample_idx": "0",
        },
    )


def test_groups_pairs_by_scene() -> None:
    pairs = [
        _pair(
            pair_id="p1",
            input_path="raw/A.png",
            input_sha=_HEX_A,
            out_path="gen/A_p1.png",
            out_sha=_HEX_B,
            preset="identity_passthrough",
            category="calibration",
        ),
        _pair(
            pair_id="p2",
            input_path="raw/A.png",
            input_sha=_HEX_A,
            out_path="gen/A_p2.png",
            out_sha=_HEX_C,
            preset="repaint_ceramic",
            category="preserving",
            intensity="medium",
            expected_band="none",
        ),
    ]
    m = build(pairs, [], run_id="test_run")
    assert m["run_id"] == "test_run"
    assert len(m["scenes"]) == 1
    scene = m["scenes"][0]
    assert scene["item_id"] == "raw/A.png"
    assert scene["scene_label"] == "A"
    assert len(scene["cells"]) == 2
    # Calibration sorts before preserving.
    assert scene["cells"][0]["preset_name"] == "identity_passthrough"
    assert scene["cells"][1]["preset_name"] == "repaint_ceramic"
    assert scene["counts"] == {"total": 2, "ok": 2, "failed": 0}


def test_reads_preset_fields_from_provenance_not_top_level() -> None:
    """``preset_name`` lives in ``provenance``, not as a top-level attribute.

    If you tried ``pair.preset_name`` the model would reject; if you assumed
    a top-level field existed, scenes would silently have empty preset names.
    """
    pair = _pair(
        pair_id="p1",
        input_path="raw/A.png",
        input_sha=_HEX_A,
        out_path="gen/A.png",
        out_sha=_HEX_B,
        preset="my_preset",
        category="preserving",
    )
    # The model does not expose preset_name as an attribute.
    assert not hasattr(pair, "preset_name")
    assert pair.provenance["preset_name"] == "my_preset"

    m = build([pair], [], run_id="r")
    assert m["scenes"][0]["cells"][0]["preset_name"] == "my_preset"
    assert m["preset_meta"]["my_preset"]["category"] == "preserving"


def test_merges_failures_into_scenes() -> None:
    pairs = [
        _pair(
            pair_id="p1",
            input_path="raw/A.png",
            input_sha=_HEX_A,
            out_path="gen/A_p1.png",
            out_sha=_HEX_B,
            preset="identity_passthrough",
            category="calibration",
        ),
    ]
    failures = [
        FailureRecord(
            item_id="raw/A.png",
            source_id="user_seed_inputs",
            preset_name="repaint_ceramic",
            provider_id="prov_a",
            sample_idx=0,
            error="no image in response",
            status_code=None,
        ),
    ]
    m = build(pairs, failures, run_id="r")
    cells = m["scenes"][0]["cells"]
    statuses = {c["preset_name"]: c["status"] for c in cells}
    assert statuses == {"identity_passthrough": "ok", "repaint_ceramic": "failed"}
    failed = next(c for c in cells if c["status"] == "failed")
    assert failed["error"] == "no image in response"
    assert failed["output"] is None
    assert failed["pair_id"] is None
    assert m["scenes"][0]["counts"] == {"total": 2, "ok": 1, "failed": 1}


def test_failure_suppressed_when_cell_succeeded_on_retry() -> None:
    """A failure whose cell ALSO has a successful pair is a stale append-only

    record (it failed in an early pass, then a later --resume succeeded it). It
    must not show as an error; only the successful 'ok' cell remains.
    """
    pairs = [
        _pair(
            pair_id="p1",
            input_path="raw/A.png",
            input_sha=_HEX_A,
            out_path="gen/A_p1.png",
            out_sha=_HEX_B,
            preset="repaint_ceramic",
            category="preserving",
            provider="prov_a",
        ),
    ]
    failures = [
        # Same cell (input, preset, provider, sample) as the succeeded pair.
        FailureRecord(
            item_id="raw/A.png",
            source_id="user_seed_inputs",
            preset_name="repaint_ceramic",
            provider_id="prov_a",
            sample_idx=0,
            error="429 transient (later succeeded)",
            status_code=429,
        ),
    ]
    m = build(pairs, failures, run_id="r")
    cells = m["scenes"][0]["cells"]
    assert len(cells) == 1
    assert cells[0]["status"] == "ok"
    assert m["scenes"][0]["counts"] == {"total": 1, "ok": 1, "failed": 0}


def test_failure_kept_when_no_successful_pair_for_that_cell() -> None:
    """A failure for a DIFFERENT cell than the one that succeeded still shows."""
    pairs = [
        _pair(
            pair_id="p1",
            input_path="raw/A.png",
            input_sha=_HEX_A,
            out_path="gen/A_p1.png",
            out_sha=_HEX_B,
            preset="repaint_ceramic",
            category="preserving",
            provider="prov_a",
        ),
    ]
    failures = [
        FailureRecord(
            item_id="raw/A.png",
            source_id="user_seed_inputs",
            preset_name="repaint_ceramic",
            provider_id="prov_b",  # different provider -> genuinely failed cell
            sample_idx=0,
            error="no image in response",
            status_code=None,
        ),
    ]
    m = build(pairs, failures, run_id="r")
    statuses = sorted(c["status"] for c in m["scenes"][0]["cells"])
    assert statuses == ["failed", "ok"]
    assert m["scenes"][0]["counts"] == {"total": 2, "ok": 1, "failed": 1}


def test_failures_create_scene_when_no_successful_pairs() -> None:
    """A scene with all-failed cells must still appear (greyed-out, not dropped)."""
    failures = [
        FailureRecord(
            item_id="raw/dead.png",
            source_id="user_seed_inputs",
            preset_name="identity_passthrough",
            provider_id="prov_a",
            sample_idx=0,
            error="oops",
            status_code=500,
        ),
    ]
    m = build([], failures, run_id="r")
    assert len(m["scenes"]) == 1
    scene = m["scenes"][0]
    assert scene["item_id"] == "raw/dead.png"
    assert scene["counts"] == {"total": 1, "ok": 0, "failed": 1}


def test_preset_meta_deduplicates_across_pairs() -> None:
    pairs = [
        _pair(
            pair_id="p1",
            input_path="raw/A.png",
            input_sha=_HEX_A,
            out_path="gen/A_p1.png",
            out_sha=_HEX_B,
            preset="identity_passthrough",
            category="calibration",
        ),
        _pair(
            pair_id="p2",
            input_path="raw/B.png",
            input_sha=_HEX_B,
            out_path="gen/B_p1.png",
            out_sha=_HEX_C,
            preset="identity_passthrough",
            category="calibration",
        ),
    ]
    m = build(pairs, [], run_id="r")
    assert list(m["preset_meta"].keys()) == ["identity_passthrough"]


def test_read_failures_returns_empty_when_file_missing(tmp_path: Path) -> None:
    assert read_failures(tmp_path / "nope.jsonl") == []


def test_read_failures_parses_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "failures.jsonl"
    row = {
        "cell": {
            "item_id": "raw/A.png",
            "source_id": "user_seed_inputs",
            "preset_name": "identity_passthrough",
            "provider_id": "prov_a",
            "sample_idx": 0,
        },
        "error": "no image in response",
        "status_code": None,
    }
    path.write_text(json.dumps(row) + "\n\n", encoding="utf-8")  # trailing blank line
    out = read_failures(path)
    assert len(out) == 1
    assert out[0].preset_name == "identity_passthrough"
    assert out[0].error == "no image in response"


def test_read_failures_skips_torn_line(tmp_path: Path) -> None:
    """failures.jsonl is append-only; a killed run can tear its last line.
    The bad row is skipped instead of refusing to launch (audit V24)."""
    path = tmp_path / "failures.jsonl"
    row = {
        "cell": {
            "item_id": "raw/A.png",
            "source_id": "user_seed_inputs",
            "preset_name": "identity_passthrough",
            "provider_id": "prov_a",
            "sample_idx": 0,
        },
        "error": "boom",
        "status_code": None,
    }
    path.write_text(json.dumps(row) + '\n{"cell": {"item_id": "raw/B', encoding="utf-8")
    out = read_failures(path)
    assert len(out) == 1
    assert out[0].error == "boom"


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")


def _two_cell_manifest() -> dict:
    """One scene (raw/A.png), two ok cells p1 + p2."""
    pairs = [
        _pair(
            pair_id="p1",
            input_path="raw/A.png",
            input_sha=_HEX_A,
            out_path="gen/A_p1.png",
            out_sha=_HEX_B,
            preset="identity_passthrough",
            category="calibration",
        ),
        _pair(
            pair_id="p2",
            input_path="raw/A.png",
            input_sha=_HEX_A,
            out_path="gen/A_p2.png",
            out_sha=_HEX_C,
            preset="repaint_ceramic",
            category="preserving",
        ),
    ]
    return build(pairs, [], run_id="r")


def _cells_by_pair(manifest: dict) -> dict:
    return {c["pair_id"]: c for c in manifest["scenes"][0]["cells"]}


def test_annotate_availability_layers_from_disk(tmp_path: Path) -> None:
    """available_layers reflects which artifacts exist for each pair on disk."""
    diag = tmp_path / "diag"
    # p1 has a heatmap (input png) + an overlay (json); p2 has nothing.
    _touch(diag / "depth_anything_v2_consistency" / "depth" / "p1__input.png")
    _touch(diag / "depth_anything_v2_consistency" / "depth" / "p1__output.png")
    _touch(diag / "perspective_field_apfd" / "up_field" / "p1.json")

    m = _two_cell_manifest()
    annotate_availability(m, diag_cache=diag, data_root=tmp_path / "nodata")
    cells = _cells_by_pair(m)
    assert cells["p1"]["available_layers"] == [
        "depth_anything_v2_consistency/depth",
        "perspective_field_apfd/up_field",
    ]
    assert cells["p2"]["available_layers"] == []


def test_annotate_availability_diff_requires_both_source_files(tmp_path: Path) -> None:
    """diff_available only when BOTH scene input and cell output exist on disk."""
    data = tmp_path / "data"
    _touch(data / "raw" / "A.png")  # shared scene input
    _touch(data / "gen" / "A_p1.png")  # p1 output present
    # p2 output (gen/A_p2.png) deliberately absent -> diff unavailable for p2.

    m = _two_cell_manifest()
    annotate_availability(m, diag_cache=tmp_path / "nodiag", data_root=data)
    cells = _cells_by_pair(m)
    assert cells["p1"]["diff_available"] is True
    assert cells["p2"]["diff_available"] is False


def test_annotate_availability_diff_false_when_input_missing(tmp_path: Path) -> None:
    """No source input on disk -> no diff for any cell in that scene."""
    data = tmp_path / "data"
    _touch(data / "gen" / "A_p1.png")  # output exists but input does not
    m = _two_cell_manifest()
    annotate_availability(m, diag_cache=tmp_path / "nodiag", data_root=data)
    assert _cells_by_pair(m)["p1"]["diff_available"] is False


def test_annotate_availability_failed_cell_is_empty() -> None:
    """Failed cells carry empty availability, never probed by the frontend."""
    failures = [
        FailureRecord(
            item_id="raw/A.png",
            source_id="s",
            preset_name="repaint_ceramic",
            provider_id="prov_a",
            sample_idx=0,
            error="boom",
            status_code=None,
        ),
    ]
    pairs = [
        _pair(
            pair_id="p1",
            input_path="raw/A.png",
            input_sha=_HEX_A,
            out_path="gen/A_p1.png",
            out_sha=_HEX_B,
            preset="identity_passthrough",
            category="calibration",
        ),
    ]
    m = build(pairs, failures, run_id="r")
    annotate_availability(m, diag_cache=Path("nope"), data_root=Path("nope"))
    failed = next(c for c in m["scenes"][0]["cells"] if c["status"] == "failed")
    assert failed["available_layers"] == []
    assert failed["diff_available"] is False


def test_annotate_availability_missing_diag_cache_is_safe(tmp_path: Path) -> None:
    """A run with no diagnostics precomputed annotates empty, does not raise."""
    m = _two_cell_manifest()
    annotate_availability(m, diag_cache=tmp_path / "absent", data_root=tmp_path / "absent")
    for cell in m["scenes"][0]["cells"]:
        assert cell["available_layers"] == []
        assert cell["diff_available"] is False


def test_build_handles_adapter_rows_without_preset_fields() -> None:
    """Adapter-sourced GT pairs lack preset_name/provider_id in provenance.

    The build must fall back to the provenance role / source_id instead of
    KeyError-ing the whole manifest (manifest_builder.py:194-195 guard).
    """
    pair = CanonicalPair(
        pair_id="h1",
        source_id="holicity",
        source_version="v1",
        pair_kind="modality",
        input=_input_ref("holicity/a_imag.jpg", _HEX_A),
        output=_input_ref("holicity/a_imag.jpg", _HEX_A),
        geometry=Geometry(),
        license="Non-commercial research",
        provenance={"role": "gt_validation", "gt_field": "depth_gt", "crop_id": "a"},
    )
    m = build([pair], [], run_id="r")
    cell = m["scenes"][0]["cells"][0]
    assert cell["preset_name"] == "gt_validation"  # from provenance role
    assert cell["provider_id"] == "holicity"  # from source_id
    assert m["provider_ids"] == ["holicity"]


def _camera() -> CameraIntrinsicsExtrinsics:
    return CameraIntrinsicsExtrinsics(
        K=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        Rt=[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
        image_height=4,
        image_width=4,
    )


def test_groups_by_scene_key_and_tags_cell_roles() -> None:
    """Pairs sharing provenance['scene_key'] group into one scene (even across
    different inputs), and each cell is tagged GT / real-variant / edit."""
    gt = CanonicalPair(
        pair_id="gt1",
        source_id="holicity",
        source_version="v1",
        pair_kind="modality",
        input=_input_ref("holicity/crop_imag.jpg", _HEX_A),
        output=_input_ref("holicity/crop_imag.jpg", _HEX_A),
        geometry=Geometry(camera=_camera()),
        license="Non-commercial research",
        provenance={"role": "gt_validation", "scene_key": "holicity/crop"},
    )
    variant = CanonicalPair(
        pair_id="v1",
        source_id="holicity",
        source_version="v1",
        pair_kind="real_real",
        input=_input_ref("holicity/crop_imag.jpg", _HEX_A),
        output=_output_ref("holicity/crop_variant.jpg", _HEX_B),
        geometry=Geometry(),
        license="Non-commercial research",
        provenance={"role": "positive_control", "scene_key": "holicity/crop"},
    )
    edit = _pair(
        pair_id="e1",
        input_path="holicity/crop_imag.jpg",
        input_sha=_HEX_A,
        out_path="gen/e1.png",
        out_sha=_HEX_C,
        preset="persp_exaggerate_low",
        category="changing",
    )
    edit.provenance["scene_key"] = "holicity/crop"

    m = build([gt, variant, edit], [], run_id="r")
    assert len(m["scenes"]) == 1
    scene = m["scenes"][0]
    assert scene["scene_key"] == "holicity/crop"
    assert scene["scene_label"] == "crop"
    assert scene["has_gt"] is True
    assert scene["n_real_variants"] == 1
    assert scene["n_gt_validation"] == 1
    assert scene["n_edits"] == 1
    # A mixed scene that carries generated edits browses as an edit scene (the edit
    # precedence in classify_scene_type), even though it also has a GT capture.
    assert scene["scene_type"] == "edit"

    cells = {c["pair_id"]: c for c in scene["cells"]}
    assert cells["gt1"]["has_gt"] is True and cells["gt1"]["pair_kind"] == "modality"
    assert cells["v1"]["pair_kind"] == "real_real" and cells["v1"]["role"] == "positive_control"
    assert cells["e1"]["pair_kind"] == "model_edit" and cells["e1"]["has_gt"] is False


def test_scene_type_per_pure_scene() -> None:
    """Pure scenes classify as gt_validation / variant / edit. This is the field the
    viewer keys its default lens off (data.scene.classify_scene_type)."""
    gt = CanonicalPair(
        pair_id="gt1",
        source_id="holicity",
        source_version="v1",
        pair_kind="modality",
        input=_input_ref("holicity/g_imag.jpg", _HEX_A),
        output=_input_ref("holicity/g_imag.jpg", _HEX_A),
        geometry=Geometry(camera=_camera()),
        license="Non-commercial research",
        provenance={"role": "gt_validation", "scene_key": "holicity/g"},
    )
    variant = CanonicalPair(
        pair_id="v1",
        source_id="multilum",
        source_version="v1",
        pair_kind="real_real",
        input=_input_ref("multilum/s_dir0.jpg", _HEX_A),
        output=_output_ref("multilum/s_dir1.jpg", _HEX_B),
        geometry=Geometry(),
        license="CC-BY-4.0",
        provenance={"role": "positive_control", "scene_key": "multilum/s"},
    )
    edit = _pair(
        pair_id="e1",
        input_path="raw/E.png",
        input_sha=_HEX_C,
        out_path="gen/e1.png",
        out_sha=_HEX_B,
        preset="repaint",
        category="preserving",
    )

    m = build([gt, variant, edit], [], run_id="r")
    by_key = {s["scene_key"]: s for s in m["scenes"]}
    assert by_key["holicity/g"]["scene_type"] == "gt_validation"
    assert by_key["holicity/g"]["n_gt_validation"] == 1
    assert by_key["multilum/s"]["scene_type"] == "variant"
    assert by_key["multilum/s"]["n_gt_validation"] == 0
    assert by_key["raw/E.png"]["scene_type"] == "edit"


def test_provider_ids_collected_across_pairs_and_failures() -> None:
    pairs = [
        _pair(
            pair_id="p1",
            input_path="raw/A.png",
            input_sha=_HEX_A,
            out_path="gen/A.png",
            out_sha=_HEX_B,
            preset="x",
            category="preserving",
            provider="prov_a",
        ),
    ]
    failures = [
        FailureRecord(
            item_id="raw/A.png",
            source_id="s",
            preset_name="y",
            provider_id="prov_b",
            sample_idx=0,
            error="e",
            status_code=None,
        ),
    ]
    m = build(pairs, failures, run_id="r")
    assert m["provider_ids"] == ["prov_a", "prov_b"]


def test_cell_carries_the_input_crop_of_an_aligned_row() -> None:
    plain = _pair(
        pair_id="p1",
        input_path="raw/s.png",
        input_sha=_HEX_A,
        out_path="o1.png",
        out_sha=_HEX_B,
        preset="noop",
        category="preserving",
    )
    aligned = plain.model_copy(
        update={"pair_id": "p2", "input": plain.input.model_copy(update={"crop": (5, 0, 849, 480)})}
    )
    m = build([plain, aligned], [], run_id="r")
    cells = {c["pair_id"]: c for c in m["scenes"][0]["cells"]}
    assert cells["p1"]["input_crop"] is None
    assert cells["p2"]["input_crop"] == [5, 0, 849, 480]
    assert cells["p1"]["output_box"] is None and cells["p2"]["output_box"] is None


def test_cell_carries_the_output_box_of_an_exactly_aligned_row() -> None:
    plain = _pair(
        pair_id="p1",
        input_path="raw/s.png",
        input_sha=_HEX_A,
        out_path="o1.png",
        out_sha=_HEX_B,
        preset="noop",
        category="preserving",
    )
    w, h = plain.output.width, plain.output.height
    box = (0.0, 0.34375, float(w), h - 0.34375)
    exact = plain.model_copy(
        update={
            "pair_id": "p2",
            "input": plain.input.model_copy(
                update={"crop": (0, 1, plain.input.width, plain.input.height - 1)}
            ),
            "output": plain.output.model_copy(update={"resample_box": box}),
        }
    )
    m = build([plain, exact], [], run_id="r")
    cells = {c["pair_id"]: c for c in m["scenes"][0]["cells"]}
    assert cells["p1"]["output_box"] is None
    assert cells["p2"]["output_box"] == list(box)
