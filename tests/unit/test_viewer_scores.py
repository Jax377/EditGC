"""Eval-CSV loading and its join onto the viewer manifest."""

from __future__ import annotations

from pathlib import Path

from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.viewer.manifest_builder import build
from gconbench.viewer.scores import find_scores_csv, load_scores

_HEX = "a" * 64

_CSV = """pair_id,metric,value,per_region,skipped,reason
p1,pidinet_edge_consistency,0.81,,False,
p1,depth_anything_v2_consistency,0.095,,False,
p1,met3r_consistency,,,True,MEt3R backbone unavailable
p2,pidinet_edge_consistency,0.12,,False,
p2,depth_anything_v2_consistency,,,True,device cpu unsupported
<set:6>,clean_fid,80.76,,False,
"""


def _pair(pair_id: str, preset: str) -> CanonicalPair:
    return CanonicalPair(
        pair_id=pair_id,
        source_id="user_seed_inputs",
        source_version="v1",
        pair_kind="model_edit",
        input=ImageRef(
            path="raw/a.png", sha256=_HEX, height=40, width=60, channels=3, colorspace="sRGB"
        ),
        output=ImageRef(
            path=f"generated/{preset}.png",
            sha256="b" * 64,
            height=80,
            width=120,
            channels=3,
            colorspace="sRGB",
        ),
        geometry=Geometry(),
        license="model-output|input:user-supplied",
        provenance={
            "preset_name": preset,
            "preset_category": "calibration",
            "provider_id": "mock",
            "sample_idx": "0",
        },
    )


def test_load_scores_indexes_by_pair_and_set(tmp_path: Path) -> None:
    csv_path = tmp_path / "eval.csv"
    csv_path.write_text(_CSV, encoding="utf-8")

    scores = load_scores(csv_path)

    # Per-pair scores.
    assert scores.by_pair["p1"]["pidinet_edge_consistency"]["value"] == 0.81
    assert scores.by_pair["p1"]["depth_anything_v2_consistency"]["value"] == 0.095
    # Skipped with empty value -> value None, skipped True, reason kept.
    met3r = scores.by_pair["p1"]["met3r_consistency"]
    assert met3r["value"] is None
    assert met3r["skipped"] is True
    assert "unavailable" in met3r["reason"]
    # Device-skip on p2: empty value parsed as None.
    assert scores.by_pair["p2"]["depth_anything_v2_consistency"]["value"] is None
    # Set-level routed separately.
    assert scores.set_level["clean_fid"]["value"] == 80.76
    assert scores.set_level["clean_fid"]["pair_id"] == "<set:6>"
    assert not scores.is_empty


def test_load_scores_missing_file_is_empty() -> None:
    scores = load_scores(None)
    assert scores.is_empty
    scores2 = load_scores(Path("does_not_exist.csv"))
    assert scores2.is_empty


def test_load_scores_filters_non_finite_values(tmp_path: Path) -> None:
    """inf/-inf must parse to None: a surviving inf would serialize to the
    JSON-invalid Infinity token and kill the whole frontend (audit V6)."""
    csv_path = tmp_path / "eval.csv"
    csv_path.write_text(
        "pair_id,metric,value,per_region,skipped,reason\n"
        "p1,m,inf,,False,\n"
        "p1,n,-inf,,False,\n"
        "p1,o,1e1000,,False,\n"
        "p1,p,nan,,False,\n"
        "p1,q,0.5,,False,\n",
        encoding="utf-8",
    )
    scores = load_scores(csv_path)
    assert scores.by_pair["p1"]["m"]["value"] is None
    assert scores.by_pair["p1"]["n"]["value"] is None
    assert scores.by_pair["p1"]["o"]["value"] is None
    assert scores.by_pair["p1"]["p"]["value"] is None
    assert scores.by_pair["p1"]["q"]["value"] == 0.5


def test_load_scores_directory_and_empty_path_are_empty(tmp_path: Path) -> None:
    """Path('') normalizes to '.', a directory; open() on it raised
    PermissionError pre-fix (audit V3)."""
    assert load_scores(Path("")).is_empty
    assert load_scores(tmp_path).is_empty


def test_load_scores_corrupt_file_does_not_raise(tmp_path: Path) -> None:
    bad = tmp_path / "eval.csv"
    bad.write_bytes(b"\xff\xfe\x00garbage\x00binary")
    scores = load_scores(bad)
    assert scores.is_empty


def test_find_scores_csv_prefers_exact_then_newest(tmp_path: Path) -> None:
    assert find_scores_csv(tmp_path) is None
    demo = tmp_path / "eval_demo.csv"
    demo.write_text("pair_id,metric,value\n", encoding="utf-8")
    assert find_scores_csv(tmp_path) == demo
    exact = tmp_path / "eval.csv"
    exact.write_text("pair_id,metric,value\n", encoding="utf-8")
    assert find_scores_csv(tmp_path) == exact


def test_build_attaches_metrics_to_cells(tmp_path: Path) -> None:
    csv_path = tmp_path / "eval.csv"
    csv_path.write_text(_CSV, encoding="utf-8")
    scores = load_scores(csv_path)

    pairs = [_pair("p1", "identity"), _pair("p2", "restyle")]
    manifest = build(pairs, run_id="r", scores=scores)

    assert "metric_info" in manifest
    assert "pidinet_edge_consistency" in manifest["metric_info"]
    assert manifest["set_metrics"]["clean_fid"]["value"] == 80.76
    assert manifest["layers_available"] == {}

    cells_by_pid = {c["pair_id"]: c for s in manifest["scenes"] for c in s["cells"]}
    assert cells_by_pid["p1"]["metrics"]["pidinet_edge_consistency"]["value"] == 0.81
    assert cells_by_pid["p2"]["metrics"]["depth_anything_v2_consistency"]["skipped"] is True


def test_build_without_scores_yields_empty_metrics(tmp_path: Path) -> None:
    manifest = build([_pair("p1", "identity")], run_id="r")
    cell = manifest["scenes"][0]["cells"][0]
    assert cell["metrics"] == {}
    assert manifest["set_metrics"] == {}
