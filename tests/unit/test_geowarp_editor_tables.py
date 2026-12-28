"""Check editor aggregation and population constraints on synthetic manifests and scores."""

from __future__ import annotations

import ast
import csv
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import geowarp_editor_tables as et  # noqa: E402
import geowarp_manifest_record as mr  # noqa: E402

M = "geowarp_consistency"
COLS = (
    "pair_id",
    "metric",
    "value",
    "skipped",
    "reason",
    "certainty_coverage",
    "certainty_coverage_ba",
)
WORDS = {
    "pre_noop_reemit": "Reproduce this image exactly as it is.",
    "pre_material_plastic": "Re-render every surface as smooth molded plastic.",
    "chg_stretch_object": "Stretch the most prominent foreground object.",
}
SHA = "a" * 64
NAN = float("nan")


# fixtures
def hs(scene: str, frame: int = 0) -> str:
    return f"hypersim/canonical/{scene}/cam_00/frame.{frame:04d}/input.png"


def hc(pano: str, yaw: int = 133) -> str:
    return f"holicity/perspective/image-v1/image-v1/2019-04/{pano}_LD_{yaw:03d}_05_imag.jpg"


def ml(scene: str, direction: int = 0) -> str:
    return f"multilum/train/{scene}/dir_{direction}_mip2.jpg"


def edit(pid, editor, preset, path, *, category=None, crop=None, box=None, text=None,
         scene_key="some/key", kind="model_edit"):  # fmt: skip
    cat = category if category is not None else et.class_of_prefix(preset)
    prov = {
        "provider_id": editor,
        "preset_name": preset,
        "preset_category": cat,
        "prompt_text": WORDS.get(preset, "") if text is None else text,
    }
    if scene_key:
        prov["scene_key"] = scene_key
    row = {
        "pair_id": pid,
        "pair_kind": kind,
        "input": {"path": path},
        "output": {"path": f"out/{pid}.png"},
        "provenance": prov,
    }
    if crop is not None:
        row["input"]["crop"] = crop
    if box is not None:
        row["output"]["resample_box"] = box
    return row


def relight(pid, path):
    return {
        "pair_id": pid,
        "pair_kind": "real_real",
        "input": {"path": path},
        "output": {"path": f"out/{pid}.jpg"},
        "provenance": {"provider_id": "multilum_relight", "preset_name": "illumination",
                       "role": "positive_control", "scene": "x"},
    }  # fmt: skip


def write_manifest(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def write_eval(path: Path, rows: list[tuple]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        w.writerows(rows)
    return path


def value(pid, v=0.01, cov=0.9, cov_ba=0.95, metric=M):
    return (pid, metric, v, False, "", cov, cov_ba)


def no_value(pid, cov_ba=0.02):
    """No confident pixel: value NaN, skipped False, confident share 0."""
    return (pid, M, NAN, False, "", 0.0, cov_ba)


def error(pid):
    return (pid, M, NAN, True, "error: RuntimeError: CUDA out of memory", NAN, NAN)


def skip(pid):
    return (pid, M, NAN, True, "device cpu unsupported", NAN, NAN)


def sidecar(eval_csv: Path, *, tag="s3", sha=SHA, ckpt="geowarp/run/ckpt_step006000.pt",
            metric=M, bom=False) -> Path:  # fmt: skip
    body = json.dumps({"metric": metric, "checkpoint": ckpt, "weights_sha256": sha, "tag": tag,
                       "matcher": f"romav2_ft_{tag}"})  # fmt: skip
    p = Path(str(eval_csv) + ".ckpt.json")
    # PowerShell 5.1 writes a BOM when saving UTF-8 files.
    p.write_text(body, encoding="utf-8-sig" if bom else "utf-8")
    return p


def scored_on(eval_csv: Path, manifest: Path) -> None:
    """The sidecar of ``eval_csv`` records ``manifest`` as the rows it was scored on, as the
    rescore script does at the start of a fresh file (an earlier record is dropped: the
    fixture stands for a file that was scored on this manifest)."""
    side = Path(str(eval_csv) + ".ckpt.json")
    d = json.loads(side.read_text(encoding="utf-8-sig"))
    d.pop(mr.KEY, None)
    side.write_text(json.dumps(d), encoding="utf-8")
    mr.record(side, manifest)


def spec(scene_kind="hypersim_scene", **kw):
    base = dict(run="toy", label="Toy", scene_kind=scene_kind, subsets=("all",),
                selection={"all": "toy"})  # fmt: skip
    base.update(kw)
    return et.RunSpec(**base)


HS_SPEC = dict(subsets=("all", "tuning_scenes", "other_scenes"),
               selection={"all": "a", "tuning_scenes": "t", "other_scenes": "o"})  # fmt: skip


def toy_rows():
    """Two editors x two inputs of one tuning scene and one other scene x two prompts."""
    rows = []
    for e in ("ed_a", "ed_b"):
        for path, tag in ((hs("ai_001_002", 0), "t0"), (hs("ai_001_002", 33), "t1"),
                          (hs("ai_036_001", 0), "o0")):  # fmt: skip
            for preset in ("pre_noop_reemit", "chg_stretch_object"):
                rows.append(edit(f"{e}-{tag}-{preset[:3]}", e, preset, path))
    return rows


# the rule's numbers are the writer's constants
def test_editor_populations_and_bootstrap_settings():
    hsr = et.RUNS["hypersim_test"]
    assert hsr.expected_inputs == {"all": 154, "tuning_scenes": 73, "other_scenes": 81}
    assert hsr.manifest_sha256 == "ddf36b74585cd6be24f862002d3acd8ce95222484c64409c51b00068dc96bc74"
    assert hsr.boxed_rows == 329
    assert et.RUNS["multilum_test"].selection["all"] == "tuning_data"
    assert et.RUNS["multilum_test"].reference is True
    assert [r for r, s in et.RUNS.items() if s.reference] == ["multilum_test"]
    assert {r: s.scene_kind for r, s in et.RUNS.items()} == {
        "hypersim_test": "hypersim_scene",
        "holicity_test": "holicity_panorama",
        "multilum_test": "multilum_scene",
        "holicity_fresh_test": "holicity_panorama",
    }
    assert len(et.BENCHMARK_EDITORS) == 7 and len(set(et.BENCHMARK_EDITORS)) == 7
    # Bootstrap parameters shared across editor tables
    assert (et.B, et.BOOT_SEED, et.LEVEL, et.PERCENTILES) == (3000, 0, 0.95, (2.5, 97.5))
    assert (et.MIN_PAIRS, et.MIN_CLUSTERS) == (5, 2)
    assert et.LPIPS_METRIC == "pyiqa_lpips"
    # section 1: scenes, prompts and the reference group
    assert hsr.expected_scenes == {"all": 30, "tuning_scenes": 15, "other_scenes": 15}
    assert et.RUNS["holicity_test"].expected_scenes == {"all": 51}
    assert et.RUNS["holicity_test"].expected_inputs == {"all": 150}
    ml_spec = et.RUNS["multilum_test"]
    assert (ml_spec.expected_inputs, ml_spec.expected_scenes) == ({"all": 8}, {"all": 8})
    assert ml_spec.expected_reference == 192
    for run in et.DEFAULT_RUNS:
        assert et.RUNS[run].expected_prompts == {"preserving": 6, "changing": 6}
    # section 6: only the Hypersim panel file needs its hash named
    assert [r for r, s in et.RUNS.items() if s.panel_sha256_required] == ["hypersim_test"]


def test_the_tuning_volumes_are_those_of_the_checkpoint_probe():
    """scripts/geowarp_probe.py imports torch, so its constant is parsed, not imported."""
    tree = ast.parse((REPO / "scripts" / "geowarp_probe.py").read_text(encoding="utf-8"))
    probe = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "DEV_VOLUMES"
    )
    assert probe == et.DEV_VOLUMES


def test_benchmark_editors_match_the_thesis_table():
    names = {
        "vertex_gemini_nano_banana_pro": "Nano Banana Pro",
        "openai_gpt_image_2": "GPT Image 2",
        "flux2_klein_4b": "FLUX.2 klein 4B",
        "flux2_dev_nf4": "FLUX.2 dev",
        "qwen_image_edit_2509": "Qwen-Image-Edit",
        "instructpix2pix_sd15": "InstructPix2Pix",
        "omnigen2": "OmniGen2",
    }
    table = REPO / "thesis" / "tables" / "materials_methods_editors.tex"
    rows = table.read_text(encoding="utf-8").split(r"\midrule")[1].strip().splitlines()
    assert [names[key] for key in et.BENCHMARK_EDITORS] == [
        row.split("&")[0].strip() for row in rows
    ]


def test_scene_of_an_input_path():
    assert et.scene_of("hypersim_scene", hs("ai_001_002", 33)) == "ai_001_002"
    assert (
        et.scene_of("holicity_panorama", hc("-53OI-EiQ3lMTA2tjciVkw")) == "-53OI-EiQ3lMTA2tjciVkw"
    )
    # three crops of one panorama are one cluster
    assert et.scene_of("holicity_panorama", hc("pano", 133)) == et.scene_of(
        "holicity_panorama", hc("pano", 327)
    )
    # a panorama id may itself hold "_LD_": the crop suffix is the last one
    assert et.scene_of("holicity_panorama", hc("ab_LD_cd")) == "ab_LD_cd"
    assert et.scene_of("multilum_scene", ml("14n_copyroom1")) == "14n_copyroom1"
    assert et.scene_of("multilum_scene", ml("14n_copyroom1", 7)) == "14n_copyroom1"


@pytest.mark.parametrize(
    ("kind", "path"),
    [
        ("hypersim_scene", "hypersim/canonical/scene7/cam_00/frame.0000/input.png"),
        ("hypersim_scene", ml("14n_copyroom1")),
        ("holicity_panorama", "holicity/perspective/x/pano_imag.jpg"),
        ("multilum_scene", "multilum/dir_0_mip2.jpg"),
        ("no_such_kind", hs("ai_001_002")),
    ],
)
def test_a_path_without_a_scene_is_refused(kind, path):
    with pytest.raises(et.RuleError, match="scene"):
        et.scene_of(kind, path)


# the population
def test_population_columns_and_subsets(tmp_path):
    man = write_manifest(tmp_path / "manifest.jsonl", toy_rows())
    pop = et.read_population(man, spec(**HS_SPEC), wordings=WORDS)
    assert len(pop) == 12 and list(pop["pair_id"]) == sorted(pop["pair_id"])
    assert set(pop["kind"]) == {"edit"}
    assert set(pop["prompt_class"]) == {"preserving", "changing"}
    assert set(pop["cluster"]) == {"ai_001_002", "ai_036_001"}
    by = pop.set_index("pair_id")
    assert bool(by.loc["ed_a-t0-pre", "tuning"]) and not bool(by.loc["ed_a-o0-pre", "tuning"])
    assert et.subset_mask(pop, "all").sum() == 12
    assert et.subset_mask(pop, "tuning_scenes").sum() == 8
    assert et.subset_mask(pop, "other_scenes").sum() == 4
    with pytest.raises(et.RuleError, match="subset"):
        et.subset_mask(pop, "usable")


def test_the_population_does_not_depend_on_the_row_order(tmp_path):
    rows = toy_rows()
    a = et.read_population(write_manifest(tmp_path / "a.jsonl", rows), spec(), wordings=WORDS)
    random.Random(3).shuffle(rows)
    b = et.read_population(write_manifest(tmp_path / "b.jsonl", rows), spec(), wordings=WORDS)
    pd.testing.assert_frame_equal(a, b)


def test_a_duplicate_pair_id_is_refused(tmp_path):
    rows = toy_rows()
    man = write_manifest(tmp_path / "m.jsonl", [*rows, rows[0]])
    with pytest.raises(et.RuleError, match="more than once"):
        et.read_population(man, spec(), wordings=WORDS)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (dict(category="changing"), "prompt class"),  # pre_ prompt labelled changing
        (dict(category=""), "prompt class"),
        (dict(category="illumination"), "prompt class"),
        (dict(kind="modality"), "kind"),
    ],
)
def test_a_row_the_rule_cannot_place_is_refused(tmp_path, change, match):
    rows = [*toy_rows(), edit("bad", "ed_a", "pre_noop_reemit", hs("ai_001_002"), **change)]
    with pytest.raises(et.RuleError, match=match):
        et.read_population(write_manifest(tmp_path / "m.jsonl", rows), spec(), wordings=WORDS)


def test_a_prompt_name_without_a_class_prefix_is_refused(tmp_path):
    rows = [edit("p", "ed_a", "noop", hs("ai_001_002"), category="preserving")]
    with pytest.raises(et.RuleError, match="prompt class"):
        et.read_population(write_manifest(tmp_path / "m.jsonl", rows), spec(), wordings=WORDS)


def test_the_cluster_comes_from_the_input_path_not_from_scene_key(tmp_path):
    """The regenerated FLUX.2 rows of multilum_test carry no scene_key; the other editors'
    rows of the same input do. Both are one cluster."""
    rows = [
        edit("a", "ed_a", "pre_noop_reemit", ml("14n_office1"), scene_key="multilum/train/x"),
        edit("b", "ed_b", "pre_noop_reemit", ml("14n_office1"), scene_key=None),
    ]
    pop = et.read_population(
        write_manifest(tmp_path / "m.jsonl", rows), spec("multilum_scene"), wordings=WORDS
    )
    assert list(pop["cluster"]) == ["14n_office1", "14n_office1"]


def test_the_relights_are_a_reference_group_only_where_the_run_has_one(tmp_path):
    rows = [
        edit("e1", "ed_a", "pre_noop_reemit", ml("14n_office1")),
        relight("r1", ml("14n_office1", 3)),
        relight("r2", ml("14n_office10", 5)),
    ]
    man = write_manifest(tmp_path / "m.jsonl", rows)
    pop = et.read_population(man, spec("multilum_scene", reference=True), wordings=WORDS)
    ref = pop[pop["kind"] == "reference"]
    assert list(ref["pair_id"]) == ["r1", "r2"]
    assert set(ref["editor"]) == {et.REFERENCE_PROVIDER}
    assert set(ref["prompt_class"]) == {et.REFERENCE_CLASS}
    assert list(ref["cluster"]) == ["14n_office1", "14n_office10"]
    assert not ref["old_wording"].any()
    # a run without a reference group must not hold such rows
    with pytest.raises(et.RuleError, match="kind"):
        et.read_population(man, spec("multilum_scene"), wordings=WORDS)


def test_the_split_of_the_inputs_is_checked(tmp_path):
    man = write_manifest(tmp_path / "m.jsonl", toy_rows())
    good = spec(**HS_SPEC, expected_inputs={"all": 3, "tuning_scenes": 2, "other_scenes": 1})
    et.check_inputs(et.read_population(man, good, wordings=WORDS), good)
    bad = spec(**HS_SPEC, expected_inputs={"all": 3, "tuning_scenes": 1, "other_scenes": 2})
    with pytest.raises(et.RuleError, match="tuning_scenes"):
        et.check_inputs(et.read_population(man, bad, wordings=WORDS), bad)
    # toy_rows: two scenes (one of them a tuning scene), one prompt per class, no relight
    fits = dict(expected_scenes={"all": 2, "tuning_scenes": 1, "other_scenes": 1},
                expected_prompts={"preserving": 1, "changing": 1})  # fmt: skip
    good = spec(**HS_SPEC, **fits)
    et.check_inputs(et.read_population(man, good, wordings=WORDS), good)
    for change, match in (
        (dict(expected_scenes={"all": 3}), "scenes all: 2 instead of 3"),
        (
            dict(expected_prompts={"preserving": 6, "changing": 1}),
            "prompts preserving: 1 instead of 6",
        ),
        (dict(expected_reference=192), "reference pairs: 0 instead of 192"),
    ):
        bad = spec(**HS_SPEC, **{**fits, **change})
        with pytest.raises(et.RuleError, match=match):
            et.check_inputs(et.read_population(man, bad, wordings=WORDS), bad)


def test_an_editor_restriction_is_explicit_and_recorded(tmp_path):
    man = write_manifest(tmp_path / "m.jsonl", [*toy_rows(), relight("r1", hs("ai_001_002"))])
    sp = spec(reference=True)
    pop = et.read_population(man, sp, wordings=WORDS, editors=["ed_b"])
    assert set(pop.loc[pop["kind"] == "edit", "editor"]) == {"ed_b"}
    assert (pop["kind"] == "reference").sum() == 1  # the reference group stays
    # the inputs of the run are counted before the restriction
    assert pop.attrs["n_inputs_run"] == 3
    assert pop.attrs["editors"] == ("ed_b",)
    assert et.read_population(man, sp, wordings=WORDS).attrs["editors"] is None
    with pytest.raises(et.RuleError, match="ed_x"):
        et.read_population(man, sp, wordings=WORDS, editors=["ed_b", "ed_x"])


def test_old_wording_is_counted_per_pair(tmp_path):
    rows = [
        edit("same", "ed_a", "pre_noop_reemit", hs("ai_001_002")),
        # line breaks and double spaces are not another wording
        edit("spaces", "ed_a", "pre_noop_reemit", hs("ai_001_002", 1),
             text="Reproduce this image\n  exactly as it is.\n"),
        edit("old", "ed_a", "pre_noop_reemit", hs("ai_001_002", 2), text="Copy the image."),
    ]  # fmt: skip
    pop = et.read_population(write_manifest(tmp_path / "m.jsonl", rows), spec(), wordings=WORDS)
    assert dict(zip(pop["pair_id"], pop["old_wording"], strict=True)) == {
        "old": True, "same": False, "spaces": False}  # fmt: skip
    rows.append(edit("unknown", "ed_a", "pre_new_prompt", hs("ai_001_002", 3)))
    with pytest.raises(et.RuleError, match="pre_new_prompt"):
        et.read_population(write_manifest(tmp_path / "m2.jsonl", rows), spec(), wordings=WORDS)


def test_the_current_wordings_are_read_from_the_prompt_configs():
    words = et.current_wordings()
    assert len(words) >= 12 and "pre_noop_reemit" in words and "chg_fog_depth_heavy" in words
    assert all(w == " ".join(w.split()) and w for w in words.values())


# alignment state of a manifest
def aligned_rows():
    crop, box = [0, 2, 1024, 766], [0.0, 0.34375, 1200.0, 895.65625]
    rows = toy_rows()
    rows[0] = edit(
        "ed_a-t0-pre", "ed_a", "pre_noop_reemit", hs("ai_001_002", 0), crop=crop, box=box
    )
    rows[1] = edit("ed_a-t0-chg", "ed_a", "chg_stretch_object", hs("ai_001_002", 0), crop=crop)
    return rows


def test_the_manifest_hash_guard(tmp_path):
    man = write_manifest(tmp_path / "m.jsonl", aligned_rows())
    sha = et.file_sha256(man)
    pinned = spec(manifest_sha256=sha, boxed_rows=1)
    pop = et.read_population(man, pinned, wordings=WORDS)
    assert et.check_alignment(man, pop, pinned) == sha
    assert int(pop["aligned"].sum()) == 2 and int(pop["boxed"].sum()) == 1

    other = spec(manifest_sha256="b" * 64, boxed_rows=1)
    with pytest.raises(et.RuleError, match="sha256"):
        et.check_alignment(man, pop, other)
    # "unless told otherwise" = the caller names the hash it expects, and it must be right
    assert et.check_alignment(man, pop, other, expect_sha256=sha) == sha
    with pytest.raises(et.RuleError, match="sha256"):
        et.check_alignment(man, pop, other, expect_sha256="c" * 64)
    # a run without a pinned hash is only hashed
    assert et.check_alignment(man, pop, spec()) == sha


def test_the_number_of_aligned_outputs_is_checked(tmp_path):
    man = write_manifest(tmp_path / "m.jsonl", aligned_rows())
    sp = spec(manifest_sha256=et.file_sha256(man), boxed_rows=2)
    with pytest.raises(et.RuleError, match="resample_box"):
        et.check_alignment(man, et.read_population(man, sp, wordings=WORDS), sp)


def test_an_output_box_without_an_input_crop_is_refused(tmp_path):
    rows = toy_rows()
    rows[0] = edit("ed_a-t0-pre", "ed_a", "pre_noop_reemit", hs("ai_001_002"), box=[0, 0.3, 9, 9.7])
    man = write_manifest(tmp_path / "m.jsonl", rows)
    with pytest.raises(et.RuleError, match=r"input\.crop"):
        et.check_alignment(man, et.read_population(man, spec(), wordings=WORDS), spec())


# which checkpoint wrote a file
def test_the_sidecar_names_the_checkpoint_and_the_metric(tmp_path):
    f = write_eval(tmp_path / "eval_geowarp_s3.csv", [value("p1")])
    sidecar(f, bom=True)
    ck = et.resolve_checkpoint(f, expect_tag="s3", expect_sha256=SHA)
    assert (ck.tag, ck.weights_sha256, ck.metric, ck.legacy) == ("s3", SHA, M, False)
    assert ck.checkpoint == "geowarp/run/ckpt_step006000.pt" and ck.matcher == "romav2_ft_s3"
    with pytest.raises(et.RuleError, match="weights"):
        et.resolve_checkpoint(f, expect_tag="s3", expect_sha256="b" * 64)
    with pytest.raises(et.RuleError, match="tag"):
        et.resolve_checkpoint(f, expect_tag="s4", expect_sha256=SHA)
    # a legacy name for a file that has a sidecar is a contradiction
    with pytest.raises(et.RuleError, match="sidecar"):
        et.resolve_checkpoint(f, expect_tag="s3", expect_sha256=SHA,
                              legacy_checkpoint="r3_s2000", legacy_metric=M)  # fmt: skip


def test_the_untrained_weights_have_no_hash(tmp_path):
    f = write_eval(tmp_path / "eval_geowarp_base.csv", [value("p1")])
    sidecar(f, tag="base", sha="", ckpt=et.UNTRAINED)
    ck = et.resolve_checkpoint(f, expect_tag="base", expect_sha256=et.UNTRAINED)
    assert (ck.checkpoint, ck.weights_sha256) == (et.UNTRAINED, "")
    with pytest.raises(et.RuleError, match="weights"):
        et.resolve_checkpoint(f, expect_tag="base", expect_sha256=SHA)


@pytest.mark.parametrize("name", ["eval_geowarp.csv", "eval_geowarp_r3.csv", "eval_geowarp_x.csv"])
def test_a_file_without_a_sidecar_is_refused_unless_its_checkpoint_is_named(tmp_path, name):
    f = write_eval(tmp_path / name, [value("p1")])
    with pytest.raises(et.RuleError, match="sidecar"):
        et.resolve_checkpoint(f, expect_tag="s3", expect_sha256=SHA)
    with pytest.raises(et.RuleError, match="metric"):  # checkpoint named, metric not
        et.resolve_checkpoint(f, legacy_checkpoint="r3_s2000")
    ck = et.resolve_checkpoint(f, legacy_checkpoint="r3_s2000", legacy_metric=M)
    assert (ck.tag, ck.checkpoint, ck.metric, ck.legacy) == ("r3_s2000", "r3_s2000", M, True)


def test_two_runs_must_come_from_one_checkpoint(tmp_path):
    a = write_eval(tmp_path / "a" / "eval_geowarp_s3.csv", [value("p1")])
    b = write_eval(tmp_path / "b" / "eval_geowarp_s3.csv", [value("p1")])
    sidecar(a)
    sidecar(b, sha="b" * 64)
    cka = et.resolve_checkpoint(a, expect_tag="s3", expect_sha256=SHA)
    ckb = et.resolve_checkpoint(b, expect_tag="s3", expect_sha256="b" * 64)
    et.require_one_checkpoint({"a": cka})
    with pytest.raises(et.RuleError, match="one checkpoint"):
        et.require_one_checkpoint({"a": cka, "b": ckb})


# the eval file
def test_the_last_row_per_pair_counts(tmp_path):
    f = write_eval(
        tmp_path / "e.csv",
        [
            value("p1", v=0.5),
            error("p2"),
            value("p1", v=0.01, cov=0.8, cov_ba=0.75),  # the later row of p1
            value("p2", v=0.02),  # retried after the exception
            no_value("p3", cov_ba=0.1),
            value("p9"),  # not in the population
        ],
    )
    sc = et.read_scores(f, M, ["p1", "p2", "p3"])
    assert list(sc.index) == ["p1", "p2", "p3"]
    assert sc.loc["p1", "d_refpx"] == pytest.approx(0.01 * 256)
    assert sc.loc["p1", "confident_share"] == pytest.approx(0.8)
    assert sc.loc["p1", "u_out"] == pytest.approx(0.25)
    assert sc.loc["p2", "d_refpx"] == pytest.approx(0.02 * 256)
    # a pair without a value: no D, but both shares
    assert not bool(sc.loc["p3", "has_value"]) and pd.isna(sc.loc["p3", "d_refpx"])
    assert sc.loc["p3", "u_out"] == pytest.approx(0.9) and sc.loc["p3", "confident_share"] == 0.0
    assert sc.attrs["outside_population"] == 1


def test_the_scores_follow_the_population_order(tmp_path):
    f = write_eval(tmp_path / "e.csv", [value("b", v=0.2), value("a", v=0.1)])
    assert list(et.read_scores(f, M, ["a", "b"]).index) == ["a", "b"]
    assert list(et.read_scores(f, M, ["b", "a"]).index) == ["b", "a"]


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ([value("p1"), error("p2")], "not scored"),  # an exception row is a cell still open
        ([value("p1"), skip("p2")], "not scored"),  # a skip is no value
        ([value("p1")], "not scored"),  # no row at all
        ([value("p1"), value("p2"), error("p2")], "not scored"),  # the LAST row decides
    ],
)
def test_an_unscored_pair_stops_the_run(tmp_path, rows, match):
    f = write_eval(tmp_path / "e.csv", rows)
    with pytest.raises(et.RuleError, match=match):
        et.read_scores(f, M, ["p1", "p2"])


def test_a_row_under_another_metric_name_is_refused(tmp_path):
    f = write_eval(tmp_path / "e.csv", [value("p1"), value("p2", metric="geowarp_r3_consistency")])
    with pytest.raises(et.RuleError, match="geowarp_r3_consistency"):
        et.read_scores(f, M, ["p1", "p2"])


def test_a_file_without_the_two_shares_is_refused(tmp_path):
    f = tmp_path / "e.csv"
    with f.open("w", newline="", encoding="utf-8") as fh:  # the five columns of r2
        w = csv.writer(fh)
        w.writerow(COLS[:5])
        w.writerow(("p1", M, 0.01, False, ""))
    with pytest.raises(et.RuleError, match="certainty_coverage"):
        et.read_scores(f, M, ["p1"])


@pytest.mark.parametrize(
    "row",
    [
        value("p1", cov=1.2),  # a share above 1
        value("p1", cov_ba=-0.1),
        value("p1", cov_ba=NAN),  # no u_out
        value("p1", cov=NAN),
        value("p1", v=-0.01),  # a negative displacement
        value("p1", v=float("inf")),
        value("p1", v=NAN, cov=0.4),  # no value although pixels are confident
        value("p1", v=0.01, cov=0.0),  # a value although no pixel is confident
    ],
)
def test_a_value_row_that_breaks_the_readout_relations_is_refused(tmp_path, row):
    f = write_eval(tmp_path / "e.csv", [row])
    with pytest.raises(et.RuleError, match="p1"):
        et.read_scores(f, M, ["p1"])


# a manifest changed after the scoring
def test_a_manifest_newer_than_the_eval_file_is_refused_unless_overridden(tmp_path):
    man = write_manifest(tmp_path / "m.jsonl", toy_rows())
    f = write_eval(tmp_path / "e.csv", [value("p1")])
    os.utime(man, (1_000_000, 1_000_000))
    os.utime(f, (2_000_000, 2_000_000))
    assert et.check_not_stale(man, f) is False  # scored after the manifest was written
    os.utime(man, (3_000_000, 3_000_000))
    with pytest.raises(et.RuleError, match="newer"):
        et.check_not_stale(man, f)
    assert et.check_not_stale(man, f, allow=True) is True  # the override is reported


# =================================================================================================
# The aggregation (rule sections 2 to 8): known answers on invented scores
# =================================================================================================
C1, C2, C3 = "ai_001_002", "ai_036_001", "ai_041_002"  # C1 is a tuning scene
CK = et.Checkpoint(tag="s3", checkpoint="geowarp/run/ckpt.pt", weights_sha256=SHA,
                   matcher="romav2_ft_s3", metric=M, legacy=False)  # fmt: skip
PRE = "pre_noop_reemit"
CHG = "chg_stretch_object"
INF = float("inf")


def entry(editor, path, d, u=0.0, conf=0.9, lp=0.1, preset=PRE):
    """One edit with its invented readings: D in ref-px (None = no confident pixel), u_out,
    confident share, LPIPS."""
    return dict(editor=editor, preset=preset, path=path, d=d, u=u, conf=conf, lp=lp)


def write_run(root: Path, entries: list[dict], *, relights=(), run="toy", tag="s3") -> dict:
    """A run folder with a manifest, a GeoWarp eval file with its sidecar and a panel file."""
    man, ev, pan = [], [], []
    for i, e in enumerate(entries):
        pid = f"p{i:04d}"
        man.append(edit(pid, e["editor"], e["preset"], e["path"], text=e.get("text")))
        if e["d"] is None:
            ev.append((pid, M, NAN, False, "", 0.0, 1.0 - e["u"]))
        else:
            ev.append((pid, M, e["d"] / 256.0, False, "", e["conf"], 1.0 - e["u"]))
        pan.append((pid, "pyiqa_ssim", 0.5, False, ""))  # another metric of the panel
        pan.append((pid, et.LPIPS_METRIC, e["lp"], False, ""))
    for j, (path, d, u) in enumerate(relights):
        pid = f"r{j:04d}"
        man.append(relight(pid, path))
        ev.append((pid, M, d / 256.0, False, "", 0.95, 1.0 - u))
    manifest = write_manifest(root / run / "manifest.jsonl", man)
    eval_csv = write_eval(root / run / "_eval" / f"eval_geowarp_{tag}.csv", ev)
    sidecar(eval_csv, tag=tag)
    scored_on(eval_csv, manifest)
    panel_csv = panel(root / run / "_eval" / "eval.csv", pan)
    return dict(manifest=manifest, eval_csv=eval_csv, panel_csv=panel_csv)


def panel(path: Path, rows: list[tuple]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLS[:5])  # a panel file has the five columns
        w.writerows(rows)
    return path


# the cut of section 13 for the library tests: an edit with D at or above 4 ref-px is changed
CUT = et.Cut(refpx=4.0, fa=0.05, n_relights=20, n_no_value=0, relight_share=0.05,
             file="multilum_relight_test/_eval/eval_geowarp_s3.csv", sha256="c" * 64,
             manifest_sha256="d" * 64)  # fmt: skip


def tables(root, entries, sp=None, *, b=300, relights=(), **kw):
    files = write_run(root, entries, relights=relights)
    sp = sp or spec(**HS_SPEC)
    kw.setdefault("cut", CUT)
    return et.run_tables(sp, **files, checkpoint=CK, wordings=WORDS, b=b, **kw)


def write_relights(root: Path, ds: list, *, tag="s3", scenes=4, sha=SHA) -> dict:
    """The run of the held-out relights: ``ds`` holds D in ref-px per pair (None = no
    confident pixel). A manifest of real_real pairs, an eval file and its sidecar."""
    man, ev = [], []
    for j, d in enumerate(ds):
        pid = f"h{j:04d}"
        row = relight(pid, f"multilum/test/everett_room{j % scenes}/dir_{j}_mip2.jpg")
        del row["provenance"]["provider_id"]  # the real rows name no provider
        man.append(row)
        if d is None:
            ev.append((pid, M, NAN, False, "", 0.0, 0.5))
        else:
            ev.append((pid, M, d / 256.0, False, "", 0.95, 0.99))
    run = root / et.RELIGHT_RUN
    manifest = write_manifest(run / "manifest.jsonl", man)
    eval_csv = write_eval(run / "_eval" / f"eval_geowarp_{tag}.csv", ev)
    sidecar(eval_csv, tag=tag, sha=sha)
    scored_on(eval_csv, manifest)
    return dict(manifest=manifest, eval_csv=eval_csv)


TWENTY = [0.2 * k for k in range(1, 21)]  # 0.2 ... 4.0 ref-px: one of twenty is 5 %, the cut is 4.0


def one(rows: list[dict], **want) -> dict:
    hit = [r for r in rows if all(r[k] == v for k, v in want.items())]
    assert len(hit) == 1, (want, len(hit))
    return hit[0]


def base_entries(editor="ed_a", shift=0.0):
    """Two scenes: C1 with four inputs, C2 with two."""
    c1 = [entry(editor, hs(C1, i), d + shift, u, lp=lp)
          for i, (d, u, lp) in enumerate([(1, 0.0, 0.1), (2, 0.1, 0.2), (3, 0.2, 0.3), (4, 0.3, 0.4)])]  # fmt: skip
    c2 = [entry(editor, hs(C2, i), d + shift, u, lp=lp)
          for i, (d, u, lp) in enumerate([(10, 0.8, 0.5), (12, 1.0, 0.7)])]  # fmt: skip
    return c1 + c2


# the statistic and the interval
def test_known_answer_cell(tmp_path):
    """Six pairs in two scenes. A draw holds (C1, C1), (C1, C2) or (C2, C2), with shares of
    a quarter, a half and a quarter, so both ends of every interval are known."""
    cells, _ = tables(tmp_path, base_entries(), b=3000)
    key = dict(subset="all", editor="ed_a", prompt_class="preserving", prompt="all")
    d = one(cells, quantity="D", statistic="median", **key)
    assert (d["value"], d["ci_lo"], d["ci_hi"]) == (3.5, 2.5, 11.0)
    assert (d["unit"], d["n_pairs"], d["n_no_value"], d["n_inputs"], d["n_clusters"]) == (
        "ref-px", 6, 0, 6, 2)  # fmt: skip
    assert (d["b"], d["seed"], d["level"]) == (3000, 0, 0.95)
    u = one(cells, quantity="u_out", statistic="median", **key)
    assert (u["value"], u["ci_lo"], u["ci_hi"]) == pytest.approx((0.25, 0.15, 0.9))
    um = one(cells, quantity="u_out", statistic="mean", **key)
    assert (um["value"], um["ci_lo"], um["ci_hi"]) == pytest.approx((0.4, 0.15, 0.9))
    c = one(cells, quantity="confident_share", statistic="median", **key)
    assert (c["value"], c["ci_lo"], c["ci_hi"]) == pytest.approx((0.9, 0.9, 0.9))
    lp = one(cells, quantity="lpips", statistic="median", **key)
    assert (lp["value"], lp["ci_lo"], lp["ci_hi"]) == pytest.approx((0.35, 0.25, 0.6))
    assert lp["source_file"].endswith("eval.csv") and d["source_file"].endswith(
        "eval_geowarp_s3.csv"
    )
    assert lp["source_sha256"] != d["source_sha256"]
    # the quantities of a cell and nothing else
    got = sorted(
        (r["quantity"], r["statistic"]) for r in cells if all(r[k] == v for k, v in key.items())
    )
    assert got == [("D", "median"), ("confident_share", "median"), ("lpips", "median"),
                   ("share_changed", "share"), ("u_out", "mean"), ("u_out", "median")]  # fmt: skip
    # section 13: D of 4, 10 and 12 is at or above the cut of 4 ref-px, so three of six
    # edits count as changed; a draw of scene C1 twice has 2 of 8, of C2 twice 4 of 4
    sc = one(cells, quantity="share_changed", **key)
    assert (sc["value"], sc["ci_lo"], sc["ci_hi"]) == (0.5, 0.25, 1.0)
    assert (sc["statistic"], sc["unit"], sc["n_pairs"], sc["n_no_value"]) == (
        "share",
        "share",
        6,
        0,
    )
    assert (sc["cut_refpx"], sc["cut_fa"], sc["cut_n_relights"], sc["cut_n_no_value"]) == (
        4.0,
        0.05,
        20,
        0,
    )
    assert sc["cut_relight_share"] == 0.05
    assert (sc["cut_file"], sc["cut_sha256"], sc["cut_manifest_sha256"]) == (
        CUT.file,
        "c" * 64,
        "d" * 64,
    )
    assert {r["cut_refpx"] for r in cells} == {4.0}  # the same cut in every row
    # the single-prompt row of the only preserving prompt equals the class row
    p = one(cells, quantity="D", statistic="median", **dict(key, prompt=PRE))
    assert (p["value"], p["ci_lo"], p["ci_hi"]) == (3.5, 2.5, 11.0)


def test_subsets_and_the_minimum_for_an_interval(tmp_path):
    cells, _ = tables(tmp_path, base_entries())
    key = dict(editor="ed_a", prompt_class="preserving", prompt="all", quantity="D")
    tun = one(cells, subset="tuning_scenes", **key)  # C1: four pairs, one scene
    assert tun["value"] == 2.5 and tun["n_pairs"] == 4 and tun["n_clusters"] == 1
    assert pd.isna(tun["ci_lo"]) and pd.isna(tun["ci_hi"])
    oth = one(cells, subset="other_scenes", **key)
    assert oth["value"] == 11.0 and oth["n_pairs"] == 2 and pd.isna(oth["ci_lo"])
    assert {r["selection"] for r in cells if r["subset"] == "tuning_scenes"} == {"t"}
    # five pairs in two scenes: an interval; four pairs in two scenes: none
    five = [e for e in base_entries() if e["path"] != hs(C1, 3)]
    cells5, _ = tables(tmp_path / "five", five)
    assert not pd.isna(one(cells5, subset="all", **key)["ci_lo"])
    cells4, _ = tables(tmp_path / "four", five[:-1])
    four = one(cells4, subset="all", **key)
    assert four["n_pairs"] == 4 and four["n_clusters"] == 2 and pd.isna(four["ci_lo"])


def test_a_cluster_is_never_split():
    groups = et.cluster_groups(["b", "a", "b", "c", "a", "b"])
    assert [g.tolist() for g in groups] == [[1, 4], [0, 2, 5], [3]]  # sorted cluster ids
    draws = list(et.bootstrap_indices(groups, 200, 0))
    assert len(draws) == 200
    seen = set()
    for idx in draws:
        counts = [Counter(idx.tolist())[i] for i in range(6)]
        for g in groups:  # every pair of a scene appears as often as its scene was drawn
            assert len({counts[i] for i in g}) == 1
        assert sum(counts[g[0]] for g in groups) == len(groups)  # as many scenes as there are
        seen.add(tuple(counts))
    assert len(seen) > 3  # the draws differ
    # a fresh generator with the same seed gives the same draws
    again = list(et.bootstrap_indices(groups, 200, 0))
    assert all((a == b).all() for a, b in zip(draws, again, strict=True))


def test_percentiles_with_ends_beyond_every_value():
    rng = random.Random(1)
    finite = np.array([rng.random() for _ in range(301)])
    lo, hi = et.interval_of(finite)
    assert (lo, hi) == tuple(np.percentile(finite, [2.5, 97.5]))  # numpy itself on values
    # the extended path agrees with numpy on values
    assert et.percentile_ext(finite, 2.5) == pytest.approx(lo, abs=1e-12)
    assert et.percentile_ext(finite, 97.5) == pytest.approx(hi, abs=1e-12)
    # 10 % of the draws without a value: the upper end has none, the lower end has one
    assert et.interval_of(np.array([1.0] * 90 + [INF] * 10)) == (1.0, INF)
    # 1 % without a value: both ends have one
    assert et.interval_of(np.array([1.0] * 99 + [INF])) == (1.0, 1.0)
    assert et.interval_of(np.array([-INF] * 10 + [2.0] * 90)) == (-INF, 2.0)
    assert et.percentile_ext(np.array([1.0, INF]), 50) == INF  # between a value and none
    assert et.percentile_ext(np.array([1.0, 3.0, INF]), 50) == 3.0  # exactly on a value
    assert et.percentile_ext(np.array([-INF, INF]), 50) != et.percentile_ext(
        np.array([-INF, INF]), 50
    )
    # an undefined draw (both medians without a value) leaves no interval
    lo, hi = et.interval_of(np.array([1.0, NAN, 2.0]))
    assert pd.isna(lo) and pd.isna(hi)


# pairs without a value
def test_a_pair_without_a_value_counts_as_larger_than_every_value(tmp_path):
    assert et.NO_VALUE_COUNTS_AS_WORST is True  # decision 1: a constant, not an argument
    es = [entry("ed_a", hs(C1, 0), 1, u=0.1), entry("ed_a", hs(C1, 1), 2, u=0.2),
          entry("ed_a", hs(C2, 0), None, u=0.9)]  # fmt: skip
    cells, _ = tables(tmp_path, es)
    key = dict(subset="all", editor="ed_a", prompt_class="preserving", prompt="all")
    d = one(cells, quantity="D", **key)
    assert d["value"] == 2.0  # the middle of 1, 2 and "larger than every value"
    assert d["value_other_convention"] == 1.5  # the median over the pairs with a value
    assert (d["n_pairs"], d["n_no_value"]) == (3, 1)
    # the pair stays in the other quantities with its own values
    u = one(cells, quantity="u_out", statistic="median", **key)
    assert u["value"] == pytest.approx(0.2) and (u["n_pairs"], u["n_no_value"]) == (3, 0)
    # its confident share is 0: the middle of 0.9, 0.9 and 0
    assert one(cells, quantity="confident_share", **key)["value"] == pytest.approx(0.9)
    assert u["value_other_convention"] == ""  # a diagnostic of D only
    # section 13: D of 1 and 2 is below the cut, the pair without D counts as changed
    sc = one(cells, quantity="share_changed", **key)
    assert sc["value"] == pytest.approx(1 / 3) and (sc["n_pairs"], sc["n_no_value"]) == (3, 0)


def test_a_cell_whose_median_falls_on_pairs_without_a_value_has_none(tmp_path):
    es = [entry("ed_a", hs(C1, 0), 1), entry("ed_a", hs(C1, 1), None), entry("ed_a", hs(C2, 0), None),
          entry("ed_a", hs(C2, 1), None), entry("ed_a", hs(C3, 0), None)]  # fmt: skip
    cells, _ = tables(tmp_path, es)
    key = dict(subset="all", editor="ed_a", prompt_class="preserving", prompt="all")
    d = one(cells, quantity="D", **key)
    assert d["value"] == INF and d["value_other_convention"] == 1.0
    assert (d["n_pairs"], d["n_no_value"]) == (5, 4)
    assert d["ci_hi"] == INF  # most draws have no value either
    assert one(cells, quantity="confident_share", **key)["value"] == 0.0
    # exactly half without a value: the two middle pairs are a value and none
    half = [entry("ed_a", hs(C1, 0), 1), entry("ed_a", hs(C1, 1), None)]
    cells, _ = tables(tmp_path / "half", half)
    assert one(cells, quantity="D", **key)["value"] == INF


# what a cell counts
def test_counts_of_a_cell(tmp_path):
    es = [*base_entries(), entry("ed_a", hs(C1, 0), 5, preset=CHG)]
    es[1]["text"] = "an older wording"
    files = write_run(tmp_path, es)
    # align one pair in the manifest
    rows = [json.loads(ln) for ln in files["manifest"].read_text(encoding="utf-8").splitlines()]
    rows[0]["input"]["crop"] = [0, 2, 1024, 766]
    write_manifest(files["manifest"], rows)
    scored_on(files["eval_csv"], files["manifest"])
    for f in (files["eval_csv"], files["panel_csv"]):  # scored after the manifest was written
        os.utime(f, None)
    qc = tmp_path / "qc.json"
    qc.write_text(json.dumps({"run_id": "toy", "cells": {"p0002": {}, "p0003": {}}}),
                  encoding="utf-8")  # fmt: skip
    cells, _ = et.run_tables(spec(**HS_SPEC), **files, checkpoint=CK, wordings=WORDS, b=50, cut=CUT,
                             qc_list=qc)  # fmt: skip
    key = dict(subset="all", editor="ed_a", prompt_class="preserving", prompt="all", quantity="D")
    d = one(cells, **key)
    assert (d["n_old_wording"], d["n_aligned"], d["n_qc_invalid"]) == (1, 1, 2)
    assert d["qc_list_sha256"] == et.file_sha256(qc)
    assert (d["n_expected"], d["complete"]) == (6, True)
    chg = one(cells, **dict(key, prompt_class="changing"))
    # one changing edit where six inputs x one prompt are expected: marked, nothing filled in
    assert (chg["n_pairs"], chg["n_expected"], chg["complete"], chg["value"]) == (1, 6, False, 5.0)
    assert (chg["n_old_wording"], chg["n_aligned"], chg["n_qc_invalid"]) == (0, 0, 0)
    assert {r["manifest_sha256"] for r in cells} == {et.file_sha256(files["manifest"])}
    assert {(r["tag"], r["weights_sha256"], r["metric"], r["legacy"]) for r in cells} == {
        ("s3", SHA, M, False)}  # fmt: skip
    # without a list the count column is empty, not zero
    cells, _ = et.run_tables(spec(**HS_SPEC), **files, checkpoint=CK, wordings=WORDS, b=50, cut=CUT)
    assert one(cells, **key)["n_qc_invalid"] == "" and one(cells, **key)["qc_list_sha256"] == ""


def test_a_list_of_unusable_edits_for_another_run_is_refused(tmp_path):
    files = write_run(tmp_path, base_entries())
    qc = tmp_path / "qc.json"
    qc.write_text(json.dumps({"run_id": "other_run", "cells": {}}), encoding="utf-8")
    with pytest.raises(et.RuleError, match="other_run"):
        et.run_tables(spec(), **files, checkpoint=CK, wordings=WORDS, b=50, qc_list=qc, cut=CUT)
    # an entry that is no edit of the manifest: the list belongs to another state of the run
    qc.write_text(json.dumps({"run_id": "toy", "cells": {"p0001": {}, "zz": {}}}), encoding="utf-8")
    with pytest.raises(et.RuleError, match="zz"):
        et.run_tables(spec(), **files, checkpoint=CK, wordings=WORDS, b=50, qc_list=qc, cut=CUT)


def test_two_edits_of_one_editor_for_one_input_and_prompt_are_refused(tmp_path):
    es = [*base_entries(), entry("ed_a", hs(C1, 0), 7)]
    with pytest.raises(et.RuleError, match="more than one edit"):
        tables(tmp_path, es)


def test_the_reference_group_goes_through_the_same_rule_without_lpips(tmp_path):
    es = [entry("ed_a", ml("14n_office1"), 1), entry("ed_a", ml("14n_office10"), 3)]
    rel = [
        (ml(s, k), 0.2 * k, 0.01 * k) for s in ("14n_office1", "14n_office10") for k in (1, 2, 3)
    ]
    sp = spec("multilum_scene", reference=True, selection={"all": "tuning_data"})
    cells, pairs = tables(tmp_path, es, sp, relights=rel)
    ref = [r for r in cells if r["kind"] == "reference"]
    assert {(r["editor"], r["prompt_class"], r["prompt"], r["subset"]) for r in ref} == {
        (et.REFERENCE_PROVIDER, et.REFERENCE_CLASS, "all", "all")}  # fmt: skip
    assert sorted((r["quantity"], r["statistic"]) for r in ref) == [
        ("D", "median"), ("confident_share", "median"), ("share_changed", "share"),
        ("u_out", "mean"), ("u_out", "median")]  # fmt: skip
    # the tuning relights against the held-out cut: none of 0.2, 0.4, 0.6 reaches 4 ref-px
    assert one(ref, quantity="share_changed")["value"] == 0.0
    d = one(ref, quantity="D")
    assert d["value"] == pytest.approx(0.4) and (d["n_pairs"], d["n_clusters"]) == (6, 2)
    assert d["selection"] == "tuning_data" and d["n_expected"] == "" and d["complete"] == ""
    assert not pd.isna(d["ci_lo"])
    # the reference group is no editor: it is in no comparison, and the edits keep their rows
    assert pairs == []
    assert one(cells, kind="edit", prompt="all", quantity="lpips")["n_pairs"] == 2


# the panel file (LPIPS)
def test_the_panel_reader_takes_one_metric_and_the_last_row(tmp_path):
    lp = et.LPIPS_METRIC
    f = panel(tmp_path / "eval.csv", [
        ("p1", lp, 0.9, False, ""), ("p1", "pyiqa_ssim", 0.1, False, ""),
        ("p2", lp, NAN, True, "error: RuntimeError: x"), ("p2", lp, 0.3, False, ""),
        ("p1", lp, 0.2, False, ""), ("p9", lp, 0.5, False, ""),
    ])  # fmt: skip
    s = et.read_metric_values(f, lp, ["p2", "p1"])
    assert list(s.index) == ["p2", "p1"] and list(s) == [0.3, 0.2]


@pytest.mark.parametrize(
    ("rows", "match"),
    [
        ([("p1", "pyiqa_lpips", 0.2, False, "")], "not scored"),  # p2 has no row
        (
            [("p1", "pyiqa_lpips", 0.2, False, ""), ("p2", "pyiqa_lpips", NAN, True, "skip")],
            "not scored",
        ),
        ([("p1", "pyiqa_lpips", 0.2, False, ""), ("p2", "pyiqa_lpips", NAN, False, "")], "p2"),
        ([("p1", "pyiqa_lpips", 0.2, False, ""), ("p2", "pyiqa_lpips", -0.1, False, "")], "p2"),
        (
            [("p1", "pyiqa_ssim", 0.2, False, ""), ("p2", "pyiqa_ssim", 0.1, False, "")],
            "pyiqa_lpips",
        ),
    ],
)
def test_a_panel_file_that_does_not_cover_the_edits_is_refused(tmp_path, rows, match):
    f = panel(tmp_path / "eval.csv", rows)
    with pytest.raises(et.RuleError, match=match):
        et.read_metric_values(f, "pyiqa_lpips", ["p1", "p2"])


# the comparison of two editors (section 8)
def test_editor_order_is_table_3_2_then_the_others_by_name():
    got = et.editor_order(
        ["omnigen2", "zzz", "flux2_klein_4b", "aaa", "vertex_gemini_nano_banana_pro"]
    )
    assert got == ["vertex_gemini_nano_banana_pro", "flux2_klein_4b", "omnigen2", "aaa", "zzz"]


def test_known_answer_comparison(tmp_path):
    """ed_b reads one ref-px above ed_a on every input, so the difference is one in every
    draw: the two editors see the same scenes in a draw, or the ends would spread."""
    es = base_entries("ed_a") + base_entries("ed_b", shift=1.0)
    _, pairs = tables(tmp_path, es, b=3000)
    key = dict(subset="all", prompt_class="preserving", editor_a="ed_a", editor_b="ed_b")
    d = one(pairs, quantity="D", **key)
    assert (d["value_a"], d["value_b"], d["delta"]) == (3.5, 4.5, 1.0)
    assert (d["ci_lo"], d["ci_hi"], d["verdict"]) == (1.0, 1.0, "different")
    assert (d["n_common"], d["n_only_a"], d["n_only_b"], d["n_inputs"], d["n_clusters"]) == (
        6,
        0,
        0,
        6,
        2,
    )
    assert (d["statistic"], d["unit"], d["b"], d["seed"], d["level"]) == (
        "difference of medians", "ref-px", 3000, 0, 0.95)  # fmt: skip
    u = one(pairs, quantity="u_out", **key)  # the same u_out for both editors
    assert (u["delta"], u["ci_lo"], u["ci_hi"], u["verdict"]) == (0.0, 0.0, 0.0, "not different")
    # section 13: ed_a has 4, 10, 12 at or above the cut (three of six), ed_b 4, 5, 11, 13
    # (four of six). A draw of C1 twice gives 0.5 - 0.25, of C2 twice 1 - 1.
    sc = one(pairs, quantity="share_changed", **key)
    assert (sc["value_a"], sc["value_b"]) == (0.5, pytest.approx(4 / 6))
    assert sc["delta"] == pytest.approx(1 / 6)
    assert (sc["ci_lo"], sc["ci_hi"], sc["verdict"]) == (0.0, 0.25, "not different")
    assert (sc["statistic"], sc["unit"], sc["n_no_value_a"]) == (
        "difference of shares",
        "share",
        "",
    )
    assert sc["cut_refpx"] == 4.0 and sc["cut_n_relights"] == 20
    # D, u_out and the share, only the class as a whole, no row for the pair the other way round
    assert {p["quantity"] for p in pairs} == {"D", "u_out", "share_changed"}
    assert not [p for p in pairs if p["editor_a"] == "ed_b"]
    # too few pairs for an interval in the two subsets: a difference, no verdict
    t = one(pairs, quantity="D", **dict(key, subset="tuning_scenes"))
    assert t["delta"] == 1.0 and pd.isna(t["ci_lo"]) and t["verdict"] == "no value"


def test_a_comparison_whose_interval_holds_zero(tmp_path):
    """ed_b is above ed_a in scene C2 only. The median of the whole cell lies in C1, so the
    difference is zero there and in every draw but the one that holds C2 alone."""
    es = base_entries("ed_a") + [
        entry("ed_b", e["path"], e["d"] + (1.0 if C2 in e["path"] else 0.0), e["u"])
        for e in base_entries("ed_a")]  # fmt: skip
    _, pairs = tables(tmp_path, es, b=3000)
    d = one(pairs, quantity="D", subset="all", prompt_class="preserving")
    assert (d["value_a"], d["value_b"], d["delta"]) == (3.5, 3.5, 0.0)
    assert (d["ci_lo"], d["ci_hi"], d["verdict"]) == (0.0, 1.0, "not different")


def _two_scenes(editor, ds):
    """Two scenes with the same four readings each, so that every draw gives the same numbers."""
    return [entry(editor, hs(c, i), d) for c in (C1, C2) for i, d in enumerate(ds)]


@pytest.mark.parametrize(
    ("a", "b", "ordering"),
    [
        # ed_b is above ed_a in the median of D and in the share of changed edits
        ([1.0] * 4, [5.0] * 4, "first better"),
        ([5.0] * 4, [1.0] * 4, "second better"),
        # the two disagree: ed_b has the lower median and the higher share (cut 4 ref-px)
        ([3.9] * 4, [0.1, 0.1, 0.1, 9.0], "no ordering"),
        # only the median differs: both shares are 0
        ([1.0] * 4, [2.0] * 4, "no ordering"),
        # only the share differs: the medians are equal
        ([1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 9.0], "no ordering"),
        # nothing differs
        ([1.0] * 4, [1.0] * 4, "no ordering"),
    ],
)
def test_an_ordering_needs_both_differences_to_agree(tmp_path, a, b, ordering):
    """An ordering claim between two editors needs the paired difference of the shares AND
    of the medians of D to have the same sign, each with an interval that excludes zero."""
    _, pairs = tables(tmp_path, _two_scenes("ed_a", a) + _two_scenes("ed_b", b), spec())
    rows = [p for p in pairs if p["prompt_class"] == "preserving"]
    assert {p["quantity"] for p in rows} == {"D", "u_out", "share_changed"}
    assert {p["ordering"] for p in rows} == {ordering}  # the same on the three rows of the pair


def test_no_ordering_without_a_value_or_without_an_interval(tmp_path):
    # ed_a without a value in most pairs: the difference of the medians has no value
    a = _two_scenes("ed_a", [None, None, None, 1.0])
    _, pairs = tables(tmp_path, a + _two_scenes("ed_b", [1.0] * 4), spec())
    assert {p["ordering"] for p in pairs} == {"no ordering"}
    # four pairs in one scene: no interval at all
    one_scene = [
        entry(e, hs(C1, i), d) for e, d in (("ed_a", 1.0), ("ed_b", 5.0)) for i in range(4)
    ]
    _, pairs = tables(tmp_path / "one", one_scene, spec())
    assert {p["ordering"] for p in pairs} == {"no ordering"}


def test_a_comparison_counts_the_pairs_with_another_wording(tmp_path):
    """Two editors are paired on the name of a prompt. On the Multi-Illumination set five
    editors hold an older wording of two prompts, so the paired edits did not get the same
    instruction there: the comparison file counts it."""
    a = base_entries("ed_a")
    b = base_entries("ed_b")
    a[0]["text"] = a[1]["text"] = "an older wording"  # ed_a: two of its six edits
    b[1]["text"] = "an older wording"  # ed_b: one, on an input where ed_a has it too
    _, pairs = tables(tmp_path, a + b)
    for quantity in ("D", "u_out", "share_changed"):
        row = one(pairs, quantity=quantity, subset="all", prompt_class="preserving")
        assert (row["n_old_wording_a"], row["n_old_wording_b"], row["n_wording_differs"]) == (
            2,
            1,
            1,
        )
    _, pairs = tables(tmp_path / "same", base_entries("ed_a") + base_entries("ed_b"))
    row = one(pairs, quantity="D", subset="all", prompt_class="preserving")
    assert (row["n_old_wording_a"], row["n_old_wording_b"], row["n_wording_differs"]) == (0, 0, 0)


def test_a_comparison_runs_on_the_inputs_both_editors_have(tmp_path):
    es = base_entries("ed_a") + [
        e for e in base_entries("ed_b", shift=1.0) if e["path"] != hs(C1, 3)
    ]
    _, pairs = tables(tmp_path, es)
    d = one(pairs, quantity="D", subset="all", prompt_class="preserving")
    assert (d["n_common"], d["n_only_a"], d["n_only_b"]) == (5, 1, 0)
    assert (d["value_a"], d["value_b"], d["delta"]) == (3.0, 4.0, 1.0)  # medians of the five


def test_a_comparison_without_a_value(tmp_path):
    a = [entry("ed_a", hs(C1, i), None if i < 3 else 1.0) for i in range(4)]
    a.append(entry("ed_a", hs(C2, 0), 2.0))
    b = [entry("ed_b", e["path"], 1.0) for e in a]
    _, pairs = tables(tmp_path, a + b)
    d = one(pairs, quantity="D", subset="all", prompt_class="preserving")
    assert d["value_a"] == INF and d["value_b"] == 1.0
    assert pd.isna(d["delta"]) and pd.isna(d["ci_lo"]) and d["verdict"] == "no value"
    assert (d["n_no_value_a"], d["n_no_value_b"]) == (3, 0)
    u = one(pairs, quantity="u_out", subset="all", prompt_class="preserving")
    assert u["verdict"] in ("different", "not different") and u["n_no_value_a"] == ""
    # a share always has a value: three of five pairs of ed_a have no D and count as changed
    sc = one(pairs, quantity="share_changed", subset="all", prompt_class="preserving")
    assert (sc["value_a"], sc["value_b"], sc["delta"]) == (0.6, 0.0, pytest.approx(-0.6))
    assert sc["verdict"] in ("different", "not different")


def test_a_draw_without_a_value_on_one_side_pushes_that_end_out(tmp_path):
    """ed_a has two of three pairs without a value in scene C1. Its median over all nine
    pairs is a value; a draw of C1 three times has none (1 in 27 draws, more than 2.5 %)."""
    a = [
        entry("ed_a", hs(C1, 0), None),
        entry("ed_a", hs(C1, 1), None),
        entry("ed_a", hs(C1, 2), 1.0),
    ]
    a += [entry("ed_a", hs(c, i), 1.0) for c in (C2, C3) for i in range(3)]
    b = [entry("ed_b", e["path"], 2.0) for e in a]
    _, pairs = tables(tmp_path, a + b, b=3000)
    d = one(pairs, quantity="D", subset="all", prompt_class="preserving")
    assert (d["value_a"], d["value_b"], d["delta"]) == (1.0, 2.0, 1.0)
    assert d["ci_lo"] == -INF and d["ci_hi"] == 1.0  # a value minus "larger than every value"
    assert d["verdict"] == "not different"


# the command line
@pytest.fixture
def toy_root(tmp_path, monkeypatch):
    """A runs root whose hypersim_test is a toy run under the real name (so that the labels
    and marks are the real ones), with the pins of the real run set to those of the toy."""
    import dataclasses

    root = tmp_path / "runs"
    es = base_entries("ed_a") + base_entries("ed_b", shift=1.0)
    es += [entry(e, hs(c, i), 6.0, preset=CHG) for e in ("ed_a", "ed_b") for c, n in ((C1, 4), (C2, 2))
           for i in range(n)]  # fmt: skip
    files = write_run(root, es, run="hypersim_test")
    files["relights"] = write_relights(root, TWENTY)
    monkeypatch.setattr(et, "RELIGHT_PAIRS", 20)
    monkeypatch.setattr(et, "RELIGHT_SCENES", 4)
    monkeypatch.setattr(
        et, "RELIGHT_MANIFEST_SHA256", et.file_sha256(files["relights"]["manifest"])
    )
    toy = dataclasses.replace(
        et.RUNS["hypersim_test"],
        expected_inputs={"all": 6, "tuning_scenes": 4, "other_scenes": 2},
        expected_scenes={"all": 2, "tuning_scenes": 1, "other_scenes": 1},
        expected_prompts={"preserving": 1, "changing": 1},
        manifest_sha256=et.file_sha256(files["manifest"]),
        boxed_rows=0,
        panel_sha256_required=False,  # its own test below
    )
    monkeypatch.setitem(et.RUNS, "hypersim_test", toy)
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(root))
    monkeypatch.setattr(et, "current_wordings", lambda: WORDS)
    monkeypatch.setattr(et, "B", 200)  # the 3000 of the rule is pinned above; this keeps it fast
    return dict(root=root, files=files, entries=es, spec=toy)


def argv(out: Path, *extra: str) -> list[str]:
    return ["--tag", "s3", "--weights-sha256", SHA, "--runs", "hypersim_test",
            "--panel", "hypersim_test=hypersim_test/_eval/eval.csv", "--out-dir", str(out), *extra]  # fmt: skip


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_the_command_writes_the_two_files(toy_root, tmp_path):
    out = tmp_path / "out"
    assert et.main(argv(out)) == 0
    cells = read_rows(out / "editor_cells_s3.csv")
    pairs = read_rows(out / "editor_pairs_s3.csv")
    assert list(cells[0]) == list(et.CELL_COLUMNS) and list(pairs[0]) == list(et.PAIR_COLUMNS)
    # 3 subsets x 2 editors x 2 classes x (all + 1 prompt) x 6 rows
    assert len(cells) == 3 * 2 * 2 * 2 * 6
    assert len(pairs) == 3 * 2 * 3  # 3 subsets x 2 classes x (D, u_out, share), one pair of editors
    # the cut of the toy relights (0.2 ... 4.0 ref-px, one of twenty at or above 4.0)
    sc = one(cells, subset="all", editor="ed_a", prompt_class="preserving", prompt="all",
             quantity="share_changed")  # fmt: skip
    assert (sc["value"], sc["cut_refpx"], sc["cut_fa"]) == ("0.5", "4.0", "0.05")
    assert (sc["cut_n_relights"], sc["cut_n_no_value"]) == ("20", "0")
    assert sc["cut_file"] == "multilum_relight_test/_eval/eval_geowarp_s3.csv"
    assert sc["cut_sha256"] == et.file_sha256(toy_root["files"]["relights"]["eval_csv"])
    assert sc["cut_manifest_sha256"] == et.file_sha256(toy_root["files"]["relights"]["manifest"])
    d = one(
        cells, subset="all", editor="ed_a", prompt_class="preserving", prompt="all", quantity="D"
    )
    assert (d["run"], d["set_label"], d["value"], d["n_pairs"]) == (
        "hypersim_test",
        "Hypersim",
        "3.5",
        "6",
    )
    assert d["selection"] == "edits_not_read_73_of_154_inputs_in_tuning_scenes"
    assert (
        d["source_file"] == "hypersim_test/_eval/eval_geowarp_s3.csv"
    )  # relative to the runs root
    assert (d["editors_restriction"], d["overrides"], d["legacy"]) == ("", "", "False")
    assert d["panel_record_sha256"] == "not needed"  # no aligned output in this manifest
    assert d["rule"] == et.RULE and d["cluster_kind"] == "hypersim_scene"
    assert (d["b"], d["seed"], d["level"]) == ("200", "0", "0.95")
    # an existing result is never overwritten
    with pytest.raises(et.RuleError, match="exists"):
        et.main(argv(out))


def test_the_output_does_not_depend_on_the_row_order_of_the_manifest(toy_root, tmp_path):
    """Byte for byte, except the sha256 of the manifest itself, which is another file."""
    a = tmp_path / "a"
    et.main(argv(a))
    man = toy_root["files"]["manifest"]
    sha_a = et.file_sha256(man)
    lines = man.read_text(encoding="utf-8").splitlines(keepends=True)
    random.Random(7).shuffle(lines)
    man.write_text("".join(lines), encoding="utf-8")
    scored_on(toy_root["files"]["eval_csv"], man)  # scored on the manifest in its new order
    os.utime(man, (1_000_000, 1_000_000))  # not newer than the score files
    sha_b = et.file_sha256(man)
    assert sha_a != sha_b
    b = tmp_path / "b"
    et.main(argv(b, "--hypersim-manifest-sha256", sha_b))
    for name in ("editor_cells_s3.csv", "editor_pairs_s3.csv"):
        bytes_a = (a / name).read_bytes().replace(sha_a.encode(), b"<manifest>")
        bytes_b = (b / name).read_bytes().replace(sha_b.encode(), b"<manifest>")
        bytes_b = bytes_b.replace(b"manifest_sha256_named:hypersim_test", b"")
        assert bytes_a == bytes_b and len(bytes_a) > 1000


def test_the_command_refuses_another_checkpoint_and_a_changed_manifest(toy_root, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(et.RuleError, match="weights"):
        et.main(["--tag", "s3", "--weights-sha256", "b" * 64, *argv(out)[4:]])
    # the manifest is not the pinned one
    man = toy_root["files"]["manifest"]
    man.write_text(man.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    os.utime(man, (1_000_000, 1_000_000))
    with pytest.raises(et.RuleError, match="sha256"):
        et.main(argv(out))
    assert not out.exists() or not list(out.iterdir())  # a refusal writes nothing
    # told otherwise: the caller names the hash, and the csv says so
    assert et.main(argv(out, "--hypersim-manifest-sha256", et.file_sha256(man))) == 0
    rows = read_rows(out / "editor_cells_s3.csv")
    assert {r["overrides"] for r in rows} == {"manifest_sha256_named:hypersim_test"}


def test_a_manifest_newer_than_a_score_file_needs_the_override_and_is_recorded(toy_root, tmp_path):
    out = tmp_path / "out"
    os.utime(toy_root["files"]["panel_csv"], (1_000_000, 1_000_000))  # the panel is older
    with pytest.raises(et.RuleError, match="newer"):
        et.main(argv(out))
    assert et.main(argv(out, "--allow-manifest-newer", "hypersim_test")) == 0
    rows = read_rows(out / "editor_cells_s3.csv")
    assert {r["overrides"] for r in rows} == {"manifest_newer_than:hypersim_test/_eval/eval.csv"}


def test_legacy_files_need_their_checkpoint_named_and_are_marked(toy_root, tmp_path):
    out = tmp_path / "out"
    ev = toy_root["files"]["eval_csv"]
    legacy = ev.with_name("eval_geowarp_r3.csv")
    legacy.write_bytes(ev.read_bytes())  # no sidecar beside it
    rel = toy_root["files"]["relights"]["eval_csv"]
    rel.with_name("eval_geowarp_r3.csv").write_bytes(rel.read_bytes())  # the relights as well
    base = ["--runs", "hypersim_test", "--panel", "hypersim_test=hypersim_test/_eval/eval.csv",
            "--out-dir", str(out), "--file", "eval_geowarp_r3.csv"]  # fmt: skip
    with pytest.raises(et.RuleError, match="sidecar"):
        et.main(["--tag", "r3", "--weights-sha256", SHA, *base])
    assert et.main(["--legacy-checkpoint", "r3_s2000", "--legacy-metric", M, *base]) == 0
    rows = read_rows(out / "editor_cells_r3_s2000.csv")
    assert {(r["tag"], r["legacy"]) for r in rows} == {("r3_s2000", "True")}


def test_an_editor_restriction_is_written_into_every_row(toy_root, tmp_path):
    out = tmp_path / "out"
    assert et.main(argv(out, "--editors", "ed_b")) == 0
    cells = read_rows(out / "editor_cells_s3.csv")
    assert {r["editor"] for r in cells} == {"ed_b"}
    assert {r["editors_restriction"] for r in cells} == {"ed_b"}
    assert read_rows(out / "editor_pairs_s3.csv") == []  # one editor: nothing to compare


def splice_record(path: Path, panel_csv: Path, ids: list[str], **change) -> Path:
    """A record as runs/vt/vt-editors-3/write_splice_record.py writes it (record_version 1)."""
    n = len(ids)
    d = {
        "record_version": 1,
        "written": "2026-11-17 10:00:00",
        "run": "hypersim_test",
        "file": "_eval/eval.csv",
        "sha256_after": et.file_sha256(panel_csv),
        "sha256_before_first_splice": "0" * 64,
        "backups": [],
        "tags": ["align_exact_nbpro"],
        "n_ids": n,
        "ids_sha256": et.ids_sha256(ids),
        "n_metrics": 2,
        "metrics": {
            "pyiqa_lpips": {
                "ids_spliced": n,
                "n_ids": n,
                "tag": "align_exact_nbpro",
                "verdict": "PASS",
            },
            "pyiqa_ssim": {"ids_spliced": 0, "n_ids": n, "tag": "", "verdict": "not spliced"},
        },
        "all_metrics_spliced_for_all_ids": False,
    }
    d.update(change)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d), encoding="utf-8")
    return path


@pytest.fixture
def aligned_toy(toy_root, monkeypatch):
    """The toy run with two aligned outputs and the gate of the real run on its panel file."""
    import dataclasses

    man = toy_root["files"]["manifest"]
    rows = [json.loads(ln) for ln in man.read_text(encoding="utf-8").splitlines()]
    for r in rows[:2]:
        r["input"]["crop"] = [0, 2, 1024, 766]
        r["output"]["resample_box"] = [0.0, 0.34375, 1200.0, 895.65625]
    write_manifest(man, rows)
    scored_on(toy_root["files"]["eval_csv"], man)
    os.utime(man, (1_000_000, 1_000_000))  # not newer than the score files
    toy = dataclasses.replace(toy_root["spec"], manifest_sha256=et.file_sha256(man), boxed_rows=2,
                              panel_sha256_required=True)  # fmt: skip
    monkeypatch.setitem(et.RUNS, "hypersim_test", toy)
    return dict(toy_root, ids=[rows[0]["pair_id"], rows[1]["pair_id"]])


def test_the_hypersim_panel_file_needs_the_record_of_its_splice(aligned_toy, tmp_path, capsys):
    """Other scoring appends to the panel file, so its date cannot show that the re-scored
    cells of the alignment are in it. The record of the splice says what the file held
    afterwards and for which pairs."""
    out = tmp_path / "out"
    panel_csv = aligned_toy["files"]["panel_csv"]
    with pytest.raises(et.RuleError, match="--panel-record hypersim_test="):
        et.main(argv(out))
    rec = splice_record(
        aligned_toy["root"] / "vt" / "splice_record_329.json", panel_csv, aligned_toy["ids"]
    )
    assert et.main(argv(out, "--panel-record", "hypersim_test=vt/splice_record_329.json")) == 0
    rows = read_rows(out / "editor_cells_s3.csv")
    assert {r["panel_record_sha256"] for r in rows} == {et.file_sha256(rec)}
    assert {r["overrides"] for r in rows} == {""}
    assert "WARNING" not in capsys.readouterr().out


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (dict(sha256_after="e" * 64), "not the file as it stands"),  # the file changed afterwards
        (dict(record_version=2), "record_version"),
        (dict(run="holicity_test"), "for the run"),
        (dict(file="eval.csv"), "for the file"),
        (dict(n_ids=329), "329 ids"),
        (dict(ids_sha256="f" * 64), "ids_sha256"),
        (dict(metrics={"pyiqa_lpips": {"ids_spliced": 1, "n_ids": 2}}), "spliced for 1 of 2"),
        (dict(metrics={"pyiqa_ssim": {"ids_spliced": 2, "n_ids": 2}}), "pyiqa_lpips"),
    ],
)
def test_a_record_that_does_not_cover_the_panel_file_is_refused(
    aligned_toy, tmp_path, change, match
):
    panel_csv = aligned_toy["files"]["panel_csv"]
    splice_record(aligned_toy["root"] / "rec.json", panel_csv, aligned_toy["ids"], **change)
    with pytest.raises(et.RuleError, match=match):
        et.main(argv(tmp_path / "out", "--panel-record", "hypersim_test=rec.json"))
    assert not (tmp_path / "out").exists()


def test_an_append_to_the_panel_file_after_the_record_is_refused(aligned_toy, tmp_path):
    panel_csv = aligned_toy["files"]["panel_csv"]
    splice_record(aligned_toy["root"] / "rec.json", panel_csv, aligned_toy["ids"])
    with panel_csv.open("a", newline="", encoding="utf-8") as fh:  # another scoring appends
        csv.writer(fh).writerow(("p0000", "pyiqa_ssim", 0.4, False, ""))
    with pytest.raises(et.RuleError, match="changed after the record"):
        et.main(argv(tmp_path / "out", "--panel-record", "hypersim_test=rec.json"))


def test_aligned_outputs_need_the_record_in_every_run(aligned_toy, tmp_path, monkeypatch):
    """Not only where the run is flagged: a manifest with aligned outputs has panel cells
    that were scored again and spliced (Multi-Illumination, once its 87 cells move to the
    exact alignment)."""
    import dataclasses

    monkeypatch.setitem(et.RUNS, "hypersim_test",
                        dataclasses.replace(et.RUNS["hypersim_test"], panel_sha256_required=False))  # fmt: skip
    with pytest.raises(et.RuleError, match="--panel-record hypersim_test="):
        et.main(argv(tmp_path / "out"))


def test_a_record_for_a_panel_file_outside_the_run_folder_is_refused(aligned_toy, tmp_path):
    panel_csv = aligned_toy["files"]["panel_csv"]
    elsewhere = tmp_path / "elsewhere.csv"
    elsewhere.write_bytes(panel_csv.read_bytes())
    rec = splice_record(tmp_path / "rec.json", elsewhere, aligned_toy["ids"])
    with pytest.raises(et.RuleError, match="for the file"):
        et.check_panel_record(rec, et.RUNS["hypersim_test"], manifest=aligned_toy["files"]["manifest"],
                              panel_csv=elsewhere, panel_sha256=et.file_sha256(elsewhere),
                              aligned_ids=aligned_toy["ids"])  # fmt: skip


def test_the_manifest_check_takes_the_named_hash_and_count(toy_root, monkeypatch, capsys):
    """The refusal names two options; the manifest check has to accept both."""
    import dataclasses

    monkeypatch.setitem(et.RUNS, "hypersim_test", dataclasses.replace(
        toy_root["spec"], manifest_sha256="b" * 64, boxed_rows=2))  # fmt: skip
    sha = et.file_sha256(toy_root["files"]["manifest"])
    assert et.main(["--check-manifests", "--runs", "hypersim_test"]) == 1
    out = capsys.readouterr().out
    assert "REFUSED" in out and f"--hypersim-manifest-sha256 {sha} --hypersim-aligned-rows 0" in out
    assert et.main(["--check-manifests", "--runs", "hypersim_test", "--hypersim-manifest-sha256", sha,
                    "--hypersim-aligned-rows", "0"]) == 0  # fmt: skip
    assert "REFUSED" not in capsys.readouterr().out


def test_an_override_on_the_relight_file_is_written_into_every_row(toy_root, tmp_path):
    out = tmp_path / "out"
    os.utime(toy_root["files"]["relights"]["eval_csv"], (1_000_000, 1_000_000))
    with pytest.raises(et.RuleError, match="newer"):
        et.main(argv(out))
    assert et.main(argv(out, "--allow-manifest-newer", "multilum_relight_test")) == 0
    mark = "manifest_newer_than:multilum_relight_test/_eval/eval_geowarp_s3.csv"
    for name in ("editor_cells_s3.csv", "editor_pairs_s3.csv"):
        assert {r["overrides"] for r in read_rows(out / name)} == {mark}


def test_the_relight_scenes_hold_the_same_number_of_pairs(tmp_path):
    files = write_relights(tmp_path, TWENTY)
    rows = [json.loads(ln) for ln in files["manifest"].read_text(encoding="utf-8").splitlines()]
    rows[0]["input"]["path"] = rows[1]["input"]["path"].replace("dir_1_", "dir_99_")  # 4, 6, 5, 5
    write_manifest(files["manifest"], rows)
    os.utime(files["eval_csv"], None)
    with pytest.raises(et.RuleError, match="5 pairs each"):
        et.relight_cut(
            files["manifest"], files["eval_csv"], M, expected_pairs=20, expected_scenes=4
        )


def test_a_panel_file_scored_fresh_on_the_manifest_needs_no_splice(aligned_toy, tmp_path, capsys):
    """The other way to a panel file that holds no stale row: score the metric again for the
    whole run after the manifest is final, into a fresh file with its manifest record."""
    panel_csv, man = aligned_toy["files"]["panel_csv"], aligned_toy["files"]["manifest"]
    rec = mr.record_path_for(panel_csv)
    rec.write_text(json.dumps({"file": panel_csv.name}), encoding="utf-8")
    mr.record(rec, man)
    out = tmp_path / "out"
    assert et.main(argv(out)) == 0  # no --panel-record, no typed hash
    rows = read_rows(out / "editor_cells_s3.csv")
    assert {r["panel_record_sha256"] for r in rows} == {"manifest_record:" + et.file_sha256(rec)}
    assert {r["overrides"] for r in rows} == {""}
    assert "WARNING" not in capsys.readouterr().out
    # the manifest changes afterwards (a regenerated edit under its pair id): refused
    lines = [json.loads(ln) for ln in man.read_text(encoding="utf-8").splitlines()]
    lines[5]["output"]["path"] = "out/regenerated.png"
    write_manifest(man, lines)
    scored_on(aligned_toy["files"]["eval_csv"], man)  # the GeoWarp file was scored again
    os.utime(man, (1_000_000, 1_000_000))
    with pytest.raises(et.RuleError, match="score the run again"):
        et.main(argv(tmp_path / "o2", "--hypersim-manifest-sha256", et.file_sha256(man)))


def test_a_stale_manifest_record_beside_a_panel_file_is_refused_in_every_run(toy_root, tmp_path):
    """Also where no record is needed: a record that exists says which manifest the file
    was scored on, and it is not this one."""
    panel_csv, man = toy_root["files"]["panel_csv"], toy_root["files"]["manifest"]
    rec = mr.record_path_for(panel_csv)
    rec.write_text(json.dumps({"file": panel_csv.name}), encoding="utf-8")
    mr.record(rec, man)
    assert et.main(argv(tmp_path / "ok")) == 0
    with man.open("a", encoding="utf-8") as fh:  # a row appended after the panel was scored
        fh.write(json.dumps(edit("p9000", "ed_a", CHG, hs(C3, 0))) + "\n")
    with pytest.raises(et.RuleError, match="manifest"):
        et.main(argv(tmp_path / "o2"))
    # a record that belongs to another file
    rec.write_text(json.dumps({"file": "another.csv"}), encoding="utf-8")
    with pytest.raises(et.RuleError, match=r"another\.csv"):
        et.check_panel_manifest_record(panel_csv, man)


def test_the_relight_manifest_is_a_pinned_population(toy_root, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    rel = toy_root["files"]["relights"]
    sha = et.file_sha256(rel["manifest"])
    monkeypatch.setattr(et, "RELIGHT_MANIFEST_SHA256", "e" * 64)  # the pin is another manifest
    with pytest.raises(et.RuleError) as refusal:
        et.main(argv(out))
    assert f"--relight-manifest-sha256 {sha}" in str(refusal.value) and "evaluation record" in str(
        refusal.value
    )
    with pytest.raises(et.RuleError, match="sha256"):
        et.main(argv(out, "--relight-manifest-sha256", "f" * 64))
    assert et.main(argv(out, "--relight-manifest-sha256", sha)) == 0
    for name in ("editor_cells_s3.csv", "editor_pairs_s3.csv"):
        assert {r["overrides"] for r in read_rows(out / name)} == {
            "relight_manifest_sha256_named:multilum_relight_test"}  # fmt: skip
    # the manifest check reads the relights too, without a score file
    capsys.readouterr()
    assert et.main(["--check-manifests", "--runs", "hypersim_test"]) == 1
    text = capsys.readouterr().out
    assert "multilum_relight_test: REFUSED" in text and f"--relight-manifest-sha256 {sha}" in text
    assert (
        et.main(["--check-manifests", "--runs", "hypersim_test", "--relight-manifest-sha256", sha])
        == 0
    )
    assert "multilum_relight_test: 20 pairs in 4 scenes" in capsys.readouterr().out


@pytest.mark.integration
def test_the_digest_of_the_aligned_hypersim_pairs_is_the_one_of_the_splice_record():
    """A known answer on the real manifest (the manifest only, no score file): the digest of
    the 329 aligned pair IDs sorted and joined by one line feed, with no trailing newline.
    Skipped where the manifest is absent or is no longer the pinned one."""
    man = et.runs_root() / "hypersim_test" / "manifest.jsonl"
    if not man.is_file() or et.file_sha256(man) != et.HYPERSIM_ALIGNED_SHA256:
        pytest.skip("runs/hypersim_test/manifest.jsonl is absent or not the pinned manifest")
    pop = et.read_population(man, et.RUNS["hypersim_test"], wordings=et.current_wordings())
    assert len(pop.attrs["boxed_ids"]) == 329
    digest = "d24a9fd913ba7f6381585338c4cb301bbd506fe5a4a42fe221f7e80706379d51"
    assert et.ids_sha256(pop.attrs["boxed_ids"]) == digest


def test_a_typed_hash_is_a_fallback_that_is_marked(aligned_toy, tmp_path, capsys):
    out = tmp_path / "out"
    with pytest.raises(et.RuleError, match="sha256"):
        et.main(argv(out, "--panel-sha256", "hypersim_test=" + "c" * 64))
    sha = et.file_sha256(aligned_toy["files"]["panel_csv"])
    assert et.main(argv(out, "--panel-sha256", f"hypersim_test={sha}")) == 0
    rows = read_rows(out / "editor_cells_s3.csv")
    assert {r["overrides"] for r in rows} == {"panel_sha256_typed:hypersim_test"}
    assert {r["panel_record_sha256"] for r in rows} == {""}
    lp = one(rows, subset="all", editor="ed_a", prompt="all", prompt_class="preserving",
             quantity="lpips")  # fmt: skip
    assert lp["source_sha256"] == sha
    assert "WARNING: the hash of the panel file was typed" in capsys.readouterr().out
    # a record that is named but missing
    with pytest.raises(et.RuleError, match="not found"):
        et.main(argv(tmp_path / "o2", "--panel-record", "hypersim_test=nowhere.json"))


def test_both_files_or_none(toy_root, tmp_path, monkeypatch):
    out = tmp_path / "out"
    real = et.write_csv

    def fail_on_the_second(path, rows, columns):
        if "pairs" in path.name:
            raise OSError("disk full")
        real(path, rows, columns)

    monkeypatch.setattr(et, "write_csv", fail_on_the_second)
    with pytest.raises(OSError, match="disk full"):
        et.main(argv(out))
    assert not list(out.iterdir())  # no cells file without its comparison file
    monkeypatch.setattr(et, "write_csv", real)
    assert et.main(argv(out)) == 0
    assert sorted(f.name for f in out.iterdir()) == ["editor_cells_s3.csv", "editor_pairs_s3.csv"]


def test_the_command_prints_counts_and_names_only(toy_root, tmp_path, capsys):
    """Blindness: no value of a score file reaches the terminal. Pairs of a score file that
    are not in the manifest are counted there."""
    ev = toy_root["files"]["eval_csv"]
    with ev.open("a", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerow(value("p9999", v=0.123456))
    out = tmp_path / "out"
    assert et.main(argv(out)) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "multilum_relight_test: 20 held-out relights read for the cut"
    assert lines[1] == "hypersim_test: 144 cell rows, 18 comparison rows"
    assert (
        lines[2]
        == "  hypersim_test/_eval/eval_geowarp_s3.csv: 1 pairs are not in the population (ignored)"
    )
    assert [ln.split(" ")[0] for ln in lines[3:]] == ["wrote", "wrote"]
    assert all(ln.endswith(" rows)") for ln in lines[3:])
    assert not any("4.0" in ln for ln in lines[:3])  # the cut is a score: it is in the csv only
    assert "0.123456" not in "\n".join(lines) and "31.6" not in "\n".join(lines)


def test_a_sidecar_with_an_empty_field_attributes_nothing(tmp_path):
    f = write_eval(tmp_path / "eval_geowarp_s3.csv", [value("p1")])
    sidecar(f, ckpt="")
    with pytest.raises(et.RuleError, match="empty"):
        et.resolve_checkpoint(f, expect_tag="s3", expect_sha256=SHA)
    sidecar(f, metric=" ")
    with pytest.raises(et.RuleError, match="empty"):
        et.resolve_checkpoint(f, expect_tag="s3", expect_sha256=SHA)


def test_two_runs_with_another_matcher_are_not_one_checkpoint():
    import dataclasses

    with pytest.raises(et.RuleError, match="one checkpoint"):
        et.require_one_checkpoint({"a": CK, "b": dataclasses.replace(CK, matcher="another")})


def test_a_named_manifest_hash_does_not_switch_off_the_count_of_aligned_outputs(tmp_path):
    man = write_manifest(tmp_path / "m.jsonl", aligned_rows())  # one aligned output
    sp = spec(manifest_sha256="b" * 64, boxed_rows=2)
    pop = et.read_population(man, sp, wordings=WORDS)
    with pytest.raises(et.RuleError, match="resample_box"):
        et.check_alignment(man, pop, sp, expect_sha256=et.file_sha256(man))


def test_the_interval_follows_the_draws_of_a_generator_seeded_zero(tmp_path):
    """Seven scenes of uneven size, written in an order that is not the sorted one. Every
    end is recomputed here, draw by draw, with a fresh default_rng(0) for every quantity,
    the scenes in sorted order and the percentiles 2.5 and 97.5. Another seed, an unseeded
    generator, one generator shared in another way, unsorted scenes or another number of
    draws all give other ends on this fixture."""
    rng = random.Random(11)
    scenes = ["ai_041_002", "ai_001_002", "ai_036_001", "ai_006_003", "ai_046_001", "ai_011_001",
              "ai_026_002"]  # fmt: skip
    sizes = [5, 1, 3, 2, 6, 4, 2]
    es = []
    for scene, size in zip(scenes, sizes, strict=True):
        for i in range(size):
            d = None if rng.random() < 0.15 else round(rng.uniform(0.1, 9.0), 3)
            es.append(entry("ed_a", hs(scene, i), d, u=round(rng.random(), 3),
                            conf=round(rng.uniform(0.2, 1.0), 3), lp=round(rng.random(), 3)))  # fmt: skip
    b = 500
    cells, _ = tables(tmp_path, es, spec(), b=b)
    key = dict(subset="all", editor="ed_a", prompt_class="preserving", prompt="all")

    order = sorted(range(len(es)), key=lambda i: es[i]["path"].split("/")[2])  # by scene
    cluster = [es[i]["path"].split("/")[2] for i in order]
    ids = sorted(set(cluster))
    members = [[j for j, c in enumerate(cluster) if c == s] for s in ids]

    def ends(numbers, statistic):
        gen = np.random.default_rng(0)
        draws = []
        for _ in range(b):
            picked = [j for k in gen.integers(0, len(ids), size=len(ids)) for j in members[k]]
            draws.append(statistic([numbers[j] for j in picked]))
        return np.percentile(draws, [2.5, 97.5])

    for quantity, statistic, numbers, fn in (
        ("u_out", "median", [es[i]["u"] for i in order], np.median),
        ("u_out", "mean", [es[i]["u"] for i in order], np.mean),
        ("lpips", "median", [es[i]["lp"] for i in order], np.median),
        ("D", "median", [INF if es[i]["d"] is None else es[i]["d"] for i in order], np.median),
        ("share_changed", "share",
         [float(es[i]["d"] is None or es[i]["d"] >= CUT.refpx) for i in order], np.mean),
    ):  # fmt: skip
        row = one(cells, quantity=quantity, statistic=statistic, **key)
        lo, hi = ends(numbers, fn)
        assert (row["ci_lo"], row["ci_hi"]) == pytest.approx((lo, hi), rel=1e-12), quantity
        assert row["ci_lo"] < row["value"] < row["ci_hi"]
        assert row["n_clusters"] == 7 and row["b"] == b
    # the ends are not those of another seed
    other = np.random.default_rng(1)
    u = [es[i]["u"] for i in order]
    draws = [np.median([u[j] for k in other.integers(0, 7, size=7) for j in members[k]])
             for _ in range(b)]  # fmt: skip
    row = one(cells, quantity="u_out", statistic="median", **key)
    assert tuple(np.percentile(draws, [2.5, 97.5])) != pytest.approx((row["ci_lo"], row["ci_hi"]))


# section 13: the cut of the held-out relights
def test_the_cut_is_matched_cut_of_the_scorer_evaluation(tmp_path):
    from gconbench.scorer import evaluation

    assert et.matched_cut is evaluation.matched_cut  # imported, not rewritten
    # the held-out relights are a fixed population
    assert (
        et.RELIGHT_MANIFEST_SHA256
        == "ab3a8dd18696a83dcd830f1d0dea91a9ebf90eaa16d55ba6c3879b42373bd635"
    )
    assert (et.RELIGHT_RUN, et.RELIGHT_PAIRS, et.RELIGHT_SCENES, et.CUT_FA) == (
        "multilum_relight_test", 720, 30, 0.05)  # fmt: skip
    files = write_relights(tmp_path, TWENTY)
    cut, overrides = et.relight_cut(files["manifest"], files["eval_csv"], M, expected_pairs=20,
                                    expected_scenes=4, root=tmp_path)  # fmt: skip
    # one of twenty relights lies at or above 4.0 ref-px: 5 %, the budget
    assert cut.refpx == evaluation.matched_cut(np.array(TWENTY), 0.05) == 4.0
    assert (cut.fa, cut.n_relights, cut.n_no_value, overrides) == (0.05, 20, 0, [])
    # the rule for edits applied to the relights themselves: one of twenty counts as changed
    assert cut.relight_share == 0.05
    assert cut.file == "multilum_relight_test/_eval/eval_geowarp_s3.csv"
    assert cut.sha256 == et.file_sha256(files["eval_csv"])
    assert cut.manifest_sha256 == et.file_sha256(files["manifest"])


def test_a_relight_without_a_value_counts_as_at_or_above_every_cut(tmp_path):
    # One rule for a pair without a value: it counts as larger than every value, so a relight without D is a false
    # alarm at every cut and uses up budget. One of forty-one relights without D: the budget
    # of 5 % is two relights, the one without D and the largest value.
    forty = [float(k) for k in range(1, 41)]
    files = write_relights(tmp_path, [*forty, None])
    cut, _ = et.relight_cut(files["manifest"], files["eval_csv"], M, expected_pairs=41,
                            expected_scenes=4)  # fmt: skip
    assert (cut.refpx, cut.n_relights, cut.n_no_value) == (40.0, 40, 1)
    assert cut.relight_share == pytest.approx(2 / 41)  # never above the budget
    # One of twenty-one: the relight without D alone is the budget (4.8 %), so no relight
    # with a value may be flagged and the cut lies just above the largest value.
    files = write_relights(tmp_path / "a", [*TWENTY, None])
    cut, _ = et.relight_cut(files["manifest"], files["eval_csv"], M, expected_pairs=21,
                            expected_scenes=4)  # fmt: skip
    assert cut.refpx == float(np.nextafter(max(TWENTY), np.inf))
    assert (cut.n_relights, cut.n_no_value) == (20, 1)
    assert cut.relight_share == pytest.approx(1 / 21)
    # Two of twenty-two: the relights without D alone exceed the budget (9.1 %). No cut
    # keeps the budget, so the writer refuses instead of writing a share against no cut.
    files = write_relights(tmp_path / "c", [*TWENTY, None, None])
    with pytest.raises(et.RuleError, match="no cut"):
        et.relight_cut(files["manifest"], files["eval_csv"], M, expected_pairs=22,
                       expected_scenes=4)  # fmt: skip
    # with twenty-one values the largest alone is 4.8 %: the cut moves to it
    files = write_relights(tmp_path / "b", [*TWENTY, 9.0])
    cut, _ = et.relight_cut(files["manifest"], files["eval_csv"], M, expected_pairs=21,
                            expected_scenes=4)  # fmt: skip
    assert cut.refpx == 9.0


def test_the_relight_run_is_checked_like_the_edit_runs(tmp_path):
    files = write_relights(tmp_path, TWENTY)
    kw = dict(expected_pairs=20, expected_scenes=4)
    with pytest.raises(et.RuleError, match="720"):  # the real counts are the default
        et.relight_cut(files["manifest"], files["eval_csv"], M)
    with pytest.raises(et.RuleError, match="scenes"):
        et.relight_cut(
            files["manifest"], files["eval_csv"], M, expected_pairs=20, expected_scenes=30
        )
    # an unscored relight
    rows = [value(f"h{j:04d}", v=d / 256.0) for j, d in enumerate(TWENTY)][:-1]
    short = write_eval(tmp_path / "short.csv", rows)
    sidecar(short)
    scored_on(short, files["manifest"])
    with pytest.raises(et.RuleError, match="not scored"):
        et.relight_cut(files["manifest"], short, M, **kw)
    # no relight with a value: no cut
    none = write_relights(tmp_path / "none", [None] * 20)
    with pytest.raises(et.RuleError, match="no cut"):
        et.relight_cut(none["manifest"], none["eval_csv"], M, **kw)
    # a manifest that holds something else than relights
    mixed = [json.loads(ln) for ln in files["manifest"].read_text(encoding="utf-8").splitlines()]
    mixed[0] = edit(
        "h0000", "ed_a", "pre_noop_reemit", "multilum/test/everett_room0/dir_0_mip2.jpg"
    )
    write_manifest(tmp_path / "mixed" / "manifest.jsonl", mixed)
    with pytest.raises(et.RuleError, match="real_real"):
        et.relight_cut(tmp_path / "mixed" / "manifest.jsonl", files["eval_csv"], M, **kw)
    # a manifest written after the scoring
    os.utime(files["eval_csv"], (1_000_000, 1_000_000))
    with pytest.raises(et.RuleError, match="newer"):
        et.relight_cut(files["manifest"], files["eval_csv"], M, **kw)
    _, overrides = et.relight_cut(files["manifest"], files["eval_csv"], M, **kw,
                                  allow_manifest_newer=True, root=tmp_path)  # fmt: skip
    assert overrides == ["manifest_newer_than:multilum_relight_test/_eval/eval_geowarp_s3.csv"]


def test_at_the_cut_counts_as_changed(tmp_path):
    """The comparison of matched_cut itself: at or above."""
    es = [entry("ed_a", hs(C1, i), d) for i, d in enumerate([3.999, 4.0, 4.001])]
    cells, _ = tables(tmp_path, es)
    sc = one(cells, subset="all", editor="ed_a", prompt_class="preserving", prompt="all",
             quantity="share_changed")  # fmt: skip
    assert sc["value"] == pytest.approx(2 / 3)


def test_the_relights_of_the_command_line_come_from_the_same_checkpoint(toy_root, tmp_path):
    out = tmp_path / "out"
    rel = toy_root["files"]["relights"]["eval_csv"]
    sidecar(rel, sha="b" * 64)  # the relights were scored with another checkpoint
    with pytest.raises(et.RuleError, match="weights"):
        et.main(argv(out))
    sidecar(rel)
    rel.rename(rel.with_name("elsewhere.csv"))
    with pytest.raises(et.RuleError, match="not found"):
        et.main(argv(out))
    assert not out.exists()


# the provisional pin of the Hypersim manifest (section 13, point 9)
def test_a_changed_manifest_tells_the_caller_what_to_pass(tmp_path):
    man = write_manifest(tmp_path / "m.jsonl", aligned_rows())  # one aligned output
    sha = et.file_sha256(man)
    sp = spec(run="hypersim_test", manifest_sha256="b" * 64, boxed_rows=2)
    pop = et.read_population(man, sp, wordings=WORDS)
    with pytest.raises(et.RuleError) as hash_refusal:
        et.check_alignment(man, pop, sp)
    assert f"--hypersim-manifest-sha256 {sha} --hypersim-aligned-rows 1" in str(hash_refusal.value)
    assert "evaluation record" in str(hash_refusal.value)
    with pytest.raises(et.RuleError) as count_refusal:  # the hash named, the count not
        et.check_alignment(man, pop, sp, expect_sha256=sha)
    assert f"--hypersim-manifest-sha256 {sha} --hypersim-aligned-rows 1" in str(count_refusal.value)
    # both named: accepted
    assert et.check_alignment(man, pop, sp, expect_sha256=sha, expect_boxed_rows=1) == sha
    # a count without a hash, or a wrong count, is refused
    with pytest.raises(et.RuleError, match="together"):
        et.check_alignment(man, pop, sp, expect_boxed_rows=1)
    with pytest.raises(et.RuleError, match="resample_box"):
        et.check_alignment(man, pop, sp, expect_sha256=sha, expect_boxed_rows=3)


def test_a_named_count_of_aligned_outputs_is_written_into_every_row(
    toy_root, tmp_path, monkeypatch
):
    import dataclasses

    # the pin says two aligned outputs and another hash; the toy manifest has none
    monkeypatch.setitem(et.RUNS, "hypersim_test", dataclasses.replace(
        toy_root["spec"], manifest_sha256="b" * 64, boxed_rows=2))  # fmt: skip
    out = tmp_path / "out"
    sha = et.file_sha256(toy_root["files"]["manifest"])
    with pytest.raises(et.RuleError, match="--hypersim-aligned-rows 0"):
        et.main(argv(out, "--hypersim-manifest-sha256", sha))
    assert (
        et.main(argv(out, "--hypersim-manifest-sha256", sha, "--hypersim-aligned-rows", "0")) == 0
    )
    rows = read_rows(out / "editor_cells_s3.csv")
    assert {r["overrides"] for r in rows} == {
        "manifest_sha256_named:hypersim_test;aligned_rows_named:hypersim_test=0"}  # fmt: skip


# the manifest rows an eval file was scored on (section 6)
def test_a_row_that_changed_after_the_scoring_is_refused_whatever_the_dates(tmp_path):
    """The case of an edit generated again under its pair id: the eval file still holds a
    value for the pair, the file can be newer than the manifest (a resume), and only the
    record of the rows it was scored on shows that the value belongs to another image."""
    files = write_run(tmp_path, base_entries())
    rows = [json.loads(ln) for ln in files["manifest"].read_text(encoding="utf-8").splitlines()]
    rows[2]["output"]["path"] = "out/regenerated.png"  # the same pair id, another image
    write_manifest(files["manifest"], rows)
    for f in (files["eval_csv"], files["panel_csv"]):
        os.utime(f, None)  # the score files are newer than the manifest: the date check passes
    assert et.check_not_stale(files["manifest"], files["eval_csv"]) is False
    with pytest.raises(et.RuleError, match="score the run again"):
        et.run_tables(spec(), **files, checkpoint=CK, wordings=WORDS, b=50, cut=CUT)
    # scored again on the manifest as it stands: read
    scored_on(files["eval_csv"], files["manifest"])
    et.run_tables(spec(), **files, checkpoint=CK, wordings=WORDS, b=50, cut=CUT)


def test_rows_appended_after_the_scoring_need_a_resume_through_the_rescore_script(tmp_path):
    files = write_run(tmp_path, base_entries())
    with files["manifest"].open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(edit("p9000", "ed_z", PRE, hs(C1, 0))) + "\n")
    for f in (files["eval_csv"], files["panel_csv"]):
        os.utime(f, None)  # the date check passes: only the record shows the unscored rows
    with pytest.raises(et.RuleError, match="resume the rescore"):
        et.run_tables(spec(), **files, checkpoint=CK, wordings=WORDS, b=50, cut=CUT)


def test_an_eval_file_without_a_record_of_its_manifest_is_refused(tmp_path):
    files = write_run(tmp_path, base_entries())
    sidecar(files["eval_csv"])  # a sidecar as it was written before the record existed
    with pytest.raises(et.RuleError, match="no record"):
        et.run_tables(spec(), **files, checkpoint=CK, wordings=WORDS, b=50, cut=CUT)
    # a legacy file has no sidecar at all: it is read as legacy, marked, never final
    legacy = et.Checkpoint(
        tag="r3", checkpoint="r3", weights_sha256="", matcher="", metric=M, legacy=True
    )
    cells, _ = et.run_tables(spec(), **files, checkpoint=legacy, wordings=WORDS, b=50, cut=CUT)
    assert {r["legacy"] for r in cells} == {True}


def test_the_relights_are_read_only_as_scored_on_their_manifest(tmp_path):
    files = write_relights(tmp_path, TWENTY)
    kw = dict(expected_pairs=20, expected_scenes=4)
    et.relight_cut(files["manifest"], files["eval_csv"], M, **kw)
    rows = [json.loads(ln) for ln in files["manifest"].read_text(encoding="utf-8").splitlines()]
    rows[0]["output"]["path"] = "out/another.jpg"
    write_manifest(files["manifest"], rows)
    os.utime(files["eval_csv"], None)
    with pytest.raises(et.RuleError, match="score the run again"):
        et.relight_cut(files["manifest"], files["eval_csv"], M, **kw)


def test_the_csv_holds_plain_numbers(tmp_path):
    """A numpy float must not be written as its repr, and a row must hold the columns."""
    cols = ("a", "b", "c", "d")
    f = tmp_path / "x.csv"
    et.write_csv(f, [{"a": np.float64(3.5), "b": INF, "c": NAN, "d": True}], cols)
    assert f.read_text(encoding="utf-8").splitlines() == ["a,b,c,d", "3.5,inf,nan,True"]
    assert b"\r" not in f.read_bytes()  # LF line ends on every platform
    with pytest.raises(et.RuleError, match="columns"):
        et.write_csv(tmp_path / "y.csv", [{"a": 1}], cols)


def test_holicity_ii_is_not_a_default_run():
    assert et.DEFAULT_RUNS == ("hypersim_test", "holicity_test", "multilum_test")
    assert et.RUNS["multilum_test"].qc_list == "configs/qc/multilum_test_invalid.json"
    assert (REPO / et.RUNS["multilum_test"].qc_list).is_file()
    assert all(et.RUNS[r].qc_list is None for r in et.RUNS if r != "multilum_test")


def test_the_eval_columns_are_those_of_the_eval_runner():
    """gconbench.eval.runner imports the metric stack, so its constant is parsed."""
    tree = ast.parse(
        (REPO / "src" / "gconbench" / "eval" / "runner.py").read_text(encoding="utf-8")
    )
    cols = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "EVAL_CSV_COLUMNS"
    )
    assert cols == et.EVAL_COLUMNS
