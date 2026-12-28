"""The blind test label set and the with-minus-without constructed pairs.

Spec test point 2 (each recipe gives the exact answer) and the label mode's rule (the
public queue leaks nothing), on a tiny synthetic test run: textured crops under the real
crop-id format, five editors x four prompts.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gconbench.schema import CanonicalPair
from gconbench.scorer import audit_set as au
from gconbench.scorer import constructed as co
from gconbench.scorer import evaluation as ev
from gconbench.scorer.builder import ExcludedSceneError, build_example
from gconbench.scorer.evaluation import EQUIVALENT_TYPES
from gconbench.viewer import label_server as ls
from gconbench.viewer.label_suggest import MAX_BOXES

SHA = "0" * 64
EDITORS = {"ed_small": 128, "ed_big": 192}
PRESETS = {
    "pre_noop_reemit": "preserving",
    "pre_material_plastic": "preserving",
    "chg_layout_move_object_across": "changing",
    "chg_stretch_object": "changing",
}
N_CROPS = 60
CROP_SIDE = 128


def _texture(seed: int, side: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, size=(side // 8, side // 8, 3), dtype=np.uint8)
    return np.array(Image.fromarray(coarse).resize((side, side), Image.NEAREST))


def _png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> tuple[Path, list[dict]]:
    root = tmp_path_factory.mktemp("data")
    rows = []
    for k in range(N_CROPS):
        crop = f"pano{k:03d}_LD_{k:03d}_29"
        in_rel = f"holicity/{crop}_imag.jpg"
        _png(root / in_rel, _texture(k, CROP_SIDE))  # png bytes, the suffix is what is parsed
        for e, side in EDITORS.items():
            for p, cat in PRESETS.items():
                out_rel = f"generated/{e}/{p}/{crop}.png"
                _png(root / out_rel, _texture(1000 + k, side))
                rows.append(
                    {
                        "pair_id": f"{e}-{p}-{k:03d}",
                        "source_id": "holicity",
                        "source_version": "v1",
                        "pair_kind": "model_edit",
                        "input": {
                            "path": in_rel,
                            "sha256": SHA,
                            "height": CROP_SIDE,
                            "width": CROP_SIDE,
                            "channels": 3,
                            "colorspace": "sRGB",
                        },
                        "output": {
                            "path": out_rel,
                            "sha256": SHA,
                            "height": side,
                            "width": side,
                            "channels": 3,
                            "colorspace": "sRGB",
                        },
                        "geometry": {
                            "depth_gt": None,
                            "normals_gt": None,
                            "perspective_field_gt": None,
                            "camera": None,
                            "mask_fg": None,
                        },
                        "license": "model-output-openai|input:Non-commercial research",
                        "provenance": {
                            "provider_id": e,
                            "preset_name": p,
                            "preset_category": cat,
                        },
                    }
                )
    return root, rows


@pytest.fixture(scope="module")
def source(run) -> co.TestEdits:
    root, rows = run
    return co.TestEdits(rows, data_root=root)


def _fake_suggest(a: Image.Image, b: Image.Image) -> dict:
    return {
        "whole": "unchanged",
        "boxes": [{"x0": 0.05, "y0": 0.05, "x1": 0.1, "y1": 0.1, "type": "added"}],
    }


# the edits of the set


def test_edits_are_stratified_per_editor_and_prompt_and_seeded(run):
    _, rows = run
    picked = au.sample_edits(rows, random.Random("a"))
    cells: dict[tuple, int] = {}
    for r in picked:
        p = r["provenance"]
        key = (p["provider_id"], p["preset_name"])
        cells[key] = cells.get(key, 0) + 1
    assert set(cells.values()) == {au.EDITS_PER_CELL}
    assert len(cells) == len(EDITORS) * len(PRESETS)
    assert len({r["pair_id"] for r in picked}) == len(picked)
    again = [r["pair_id"] for r in au.sample_edits(rows, random.Random("a"))]
    assert again == [r["pair_id"] for r in picked]


# the known-answer items


@pytest.fixture(scope="module")
def known(run, source) -> list[dict]:
    _, rows = run
    sampled = {r["pair_id"] for r in au.sample_edits(rows, random.Random("a"))}
    return au.compose_known(source, sampled, seed=0, side=256)


def _hidden(items: list[dict]) -> list[dict]:
    return [it["hidden"] for it in items]


def test_composition_of_the_known_answer_items(known):
    h = _hidden(known)
    assert len(h) == 48
    controls = [x for x in h if x["kind"] == "control"]
    local = [x for x in h if x["kind"] == "constructed" and x["answer"]["boxes"]]
    whole = [x for x in h if x["answer"].get("move")]
    assert (len(controls), len(local), len(whole)) == (16, 16, 16)
    assert all(x["answer"] == {"whole": "unchanged", "boxes": []} for x in controls)
    assert {x["content"] for x in controls} == set(au.CONTENT_OPS)
    assert sorted({x["construct"] for x in local}) == [
        "added",
        "duplicated",
        "moved",
        "removed",
        "reshaped",
    ]
    sizes = {(x["answer"]["move"]["kind"], x["answer"]["move"]["size"]) for x in whole}
    assert sizes == {("shift", s) for s in (0.5, 1.0, 2.0, 4.0)} | {
        ("zoom", z) for z in (0.25, 0.5, 1.0, 2.0)
    }
    assert len({x["crop"] for x in h}) == 48  # no crop answers two known-answer items


def test_about_a_third_of_the_known_items_carry_a_planted_error_in_every_group(known):
    h = _hidden(known)
    assert sum(1 for x in h if x["planted"]) == 16
    for sel in (
        [x for x in h if x["kind"] == "control"],
        [x for x in h if x["answer"]["boxes"]],
        [x for x in h if x["answer"].get("move")],
    ):
        assert 5 <= sum(1 for x in sel if x["planted"]) <= 6
    # a move's size keeps an unplanted item, so the detection limit reads without a plant
    by_size: dict[tuple, list] = {}
    for x in h:
        m = x["answer"].get("move")
        if m:
            by_size.setdefault((m["kind"], m["size"]), []).append(x["planted"])
    assert all(None in v for v in by_size.values())


def test_local_items_sit_on_content_only_bases_or_edits_outside_the_set(run, known):
    _, rows = run
    sampled = {r["pair_id"] for r in au.sample_edits(rows, random.Random("a"))}
    on_edits = [x for x in _hidden(known) if "base_pair_id" in x]
    assert len(on_edits) == au.N_LOCAL_ON_EDITS
    by_id = {r["pair_id"]: r for r in rows}
    for x in on_edits:
        assert x["base_pair_id"] not in sampled
        assert by_id[x["base_pair_id"]]["provenance"]["preset_name"] in au.PRESERVING_PRESETS
        assert x["answer"]["whole"] == "unknown"  # the editor's own move is not known


def test_present_moves_by_whole_pixels_of_its_canvas_without_padding():
    img = _texture(3, 128)
    shift = np.array([[1.0, 0, 2 * 0.5 / 128], [0, 1.0, 0], [0, 0, 1.0]])  # 0.5 px right
    still, moved = au.present(img, 256), au.present(img, 256, shift)
    # 0.5 px of the crop is 1 px of the 2x canvas: the same pixels, one place on
    assert np.array_equal(moved[:, 1:], still[:, :-1])
    # no padding: the new column reflects the picture rather than showing black
    assert np.abs(moved[:, 0].astype(int) - still[:, 0].astype(int)).mean() < 40
    assert moved[:, 0].mean() > 5


def test_present_applies_the_known_homography_on_a_ramp():
    ramp = np.tile(np.linspace(10, 240, 128)[None, :, None], (128, 1, 3)).astype(np.uint8)
    s = 1.02
    zoom = np.diag([s, s, 1.0])  # about the frame centre in normalized coordinates
    out = au.present(ramp, 256, zoom)[128, :, 0].astype(float)
    x = np.arange(256)
    nx = (x + 0.5) / 128 - 1.0
    want = np.interp((nx / s + 1.0) * 64 - 0.5, np.arange(128), ramp[0, :, 0].astype(float))
    inner = (x > 12) & (x < 243)
    assert np.abs(out[inner] - want[inner]).max() <= 1.5


def test_whole_move_items_have_their_exact_size_in_ref_px(known):
    for x in _hidden(known):
        m = x["answer"].get("move")
        if m and m["kind"] == "shift":
            assert m["refpx"] == pytest.approx(m["size"], abs=1e-6)
        if m and m["kind"] == "zoom":
            # mean |p| over a square of half-side 256 is 195.4: the move grows with the zoom
            assert m["refpx"] == pytest.approx(m["size"] / 100.0 * 195.4, rel=0.01)


def test_answer_boxes_cover_what_changed_and_only_that(source, known):
    for it in known:
        h = it["hidden"]
        if not h["answer"]["boxes"] or "base_pair_id" not in h:
            continue
        base = source.load(h["base_pair_id"]).image_b
        changed = (base != it["_b_img"]).any(-1)
        assert changed.any()
        fh, fw = changed.shape
        cover = np.zeros_like(changed)
        for b in h["answer"]["boxes"]:
            cover[
                round(b["y0"] * fh) - 2 : round(b["y1"] * fh) + 2,
                round(b["x0"] * fw) - 2 : round(b["x1"] * fw) + 2,
            ] = True
        if h["construct"] != "reshaped":  # a reshape's small tail lies outside its 2 ref-px box
            assert (changed & ~cover).mean() < 0.002


# planted errors


def _two_boxes() -> dict:
    return {
        "whole": "unchanged",
        "boxes": [
            {"x0": 0.1, "y0": 0.1, "x1": 0.4, "y1": 0.4, "type": "added"},
            {"x0": 0.1, "y0": 0.5, "x1": 0.2, "y1": 0.6, "type": "moved"},
        ],
    }


def test_a_phantom_looks_like_a_suggestion_and_sits_where_nothing_was_suggested():
    img = _texture(5, 128)
    seen = set()
    for seed in range(12):
        sug = au.plant(_two_boxes(), {"planted": "phantom"}, img, np.random.default_rng(seed))
        assert len(sug["boxes"]) == 3
        new = [b for b in sug["boxes"] if b not in _two_boxes()["boxes"]]
        assert len(new) == 1
        p = new[0]
        assert set(p) == au.PUBLIC_BOX_KEYS
        for other in _two_boxes()["boxes"]:
            assert ev.iou(p, other) == 0.0
        for k in ("x0", "y0", "x1", "y1"):
            assert abs(p[k] * 560 - round(p[k] * 560)) < 0.03  # the suggester's grid
        areas = [(b["x1"] - b["x0"]) * (b["y1"] - b["y0"]) for b in sug["boxes"]]
        assert areas == sorted(areas, reverse=True)
        seen.add((p["x0"], p["y0"]))
    assert len(seen) > 6  # not one fixed place a rater could learn


def test_a_phantom_keeps_the_suggesters_maximum_of_boxes():
    full = {
        "whole": "unchanged",
        "boxes": [
            {"x0": 0.02 + 0.1 * i, "y0": 0.02, "x1": 0.1 + 0.1 * i, "y1": 0.1, "type": "added"}
            for i in range(MAX_BOXES)
        ],
    }
    sug = au.plant(full, {"planted": "phantom"}, _texture(5, 128), np.random.default_rng(0))
    assert len(sug["boxes"]) == MAX_BOXES


def test_wrong_types_are_outside_the_equivalent_readings():
    for right, wrong in au.WRONG_TYPE.items():
        assert wrong not in EQUIVALENT_TYPES.get(right, {right})


def test_other_planted_errors():
    right = {"x0": 0.1, "y0": 0.2, "x1": 0.3, "y1": 0.4, "type": "moved"}
    hidden = {"answer": {"boxes": [right]}}
    rng = np.random.default_rng(0)
    img = _texture(1, 128)
    miss = au.plant(_two_boxes(), {**hidden, "planted": "missing"}, img, rng)
    assert miss["boxes"] == []
    wrong = au.plant(_two_boxes(), {**hidden, "planted": "wrong_type"}, img, rng)
    assert len(wrong["boxes"]) == 1 and wrong["boxes"][0]["type"] == "reshaped"
    assert set(wrong["boxes"][0]) == au.PUBLIC_BOX_KEYS
    whole = au.plant(_two_boxes(), {**hidden, "planted": "whole_moved"}, img, rng)
    assert whole["whole"] == "moved" and whole["boxes"] == _two_boxes()["boxes"]


# the assembled, blind set


@pytest.fixture(scope="module")
def built(run, known, tmp_path_factory) -> tuple[Path, list[dict]]:
    root, rows = run
    d = tmp_path_factory.mktemp("labels") / "test_audit"
    edits = au.sample_edits(rows, random.Random("a"))
    items = [au.edit_item(r) for r in edits] + [dict(k) for k in known]
    out = au.assemble(items, _fake_suggest, d, seed=0, data_root=root)
    (d / "queue.json").write_text(json.dumps({"set": "test_audit", "items": out}), encoding="utf-8")
    return d, out


def test_the_public_queue_of_the_built_set_leaks_nothing(built):
    d, out = built
    pub = ls.public_queue(ls.load_queue(d), "test_audit")
    au.check_public(pub)
    assert [i["item"] for i in pub["items"]] == [f"i{n:04d}" for n in range(1, len(out) + 1)]


def test_check_public_catches_a_leak():
    good = {"set": "s", "items": [{"item": "i0001", "suggestion": {"whole": "moved", "boxes": []}}]}
    au.check_public(good)
    bad = json.loads(json.dumps(good))
    bad["items"][0]["kind"] = "control"
    with pytest.raises(ValueError):
        au.check_public(bad)
    bad = json.loads(json.dumps(good))
    bad["items"][0]["suggestion"]["planted"] = "phantom"
    with pytest.raises(ValueError):
        au.check_public(bad)


def test_items_are_shuffled_and_the_known_images_carry_only_the_item_id(built):
    d, out = built
    kinds = [it["hidden"]["kind"] for it in out]
    assert kinds.count("edit") == 160
    # the known-answer items are not bunched at either end of the queue
    positions = [i for i, k in enumerate(kinds) if k != "edit"]
    assert positions[0] < len(out) // 4 and positions[-1] > 3 * len(out) // 4
    for it in out:
        if it["hidden"]["kind"] != "edit":
            assert it["b"] == f"labelset:img/{it['item']}_b.png"
            assert (d / "img" / f"{it['item']}_b.png").is_file()


def test_every_item_resolves_through_the_label_server(built, run, monkeypatch):
    d, out = built
    monkeypatch.setattr(ls, "data_root", lambda: run[0])
    q = ls.load_queue(d)
    for it in out[:60]:
        for which in ("a", "b"):
            assert ls.image_path(d, q[it["item"]], which).is_file()


def test_planted_items_keep_their_true_suggestion(built):
    _, out = built
    planted = [it for it in out if it["hidden"].get("planted")]
    assert len(planted) == 16
    for it in planted:
        assert it["hidden"]["true_suggestion"] != it["suggestion"]


def test_the_evaluation_reads_the_set_and_its_new_rows(built, tmp_path):
    d, out = built
    labels = tmp_path / "set" / "labels.jsonl"
    labels.parent.mkdir()
    (labels.parent / "queue.json").write_text(
        (d / "queue.json").read_text(encoding="utf-8"), encoding="utf-8"
    )
    # A rater who calls every move moved, nothing else, and rejects every suggestion.
    for it in out:
        moved = bool(it["hidden"].get("answer", {}).get("move"))
        ls.append_label(
            labels,
            it["item"],
            {
                "whole": "moved" if moved else "unchanged",
                "content_changed": False,
                "broken": False,
                "boxes": [],
            },
            secs=1.0,
        )
    audit = ev.read_audit(labels.parent)
    rows = ev._rater(audit) + ev._rater_whole(audit) + ev._anchoring(audit)

    def get(subset, stat):
        return next(r for r in rows if r.subset == subset and r.stat == stat)

    assert get("move all", "whole_hit_rate").value == 1.0
    assert get("move all", "whole_hit_rate").n == 16
    assert get("move shift 0.5px", "whole_hit_rate").n == 2
    assert get("move zoom 2%", "whole_hit_rate").n == 2
    assert get("controls", "whole_fa_rate").value == 0.0
    assert get("whole_moved", "accepted_rate").value == 0.0  # kept by nobody
    assert get("whole_moved", "accepted_rate").n == 2
    assert get("phantom", "accepted_rate").n == 8
    # no_moves leaves the moves out: 16 local violations (all missed), 16 controls clean
    assert get("no_moves", "hit_rate").n == 16 and get("no_moves", "hit_rate").value == 0.0
    assert get("no_moves", "fa_rate").n == 16 and get("no_moves", "fa_rate").value == 0.0


# with minus without


def test_every_edit_gets_every_recipe_and_sizes_are_split_evenly(run):
    _, rows = run
    plan = co.constructed_plan(rows)
    assert len(plan) == len(rows) * len(co.ALL_RECIPES)
    assert len({e["pair_id"] for e in plan}) == len(plan)
    by: dict[tuple, dict[str, int]] = {}
    for e in plan:
        ed, pr, _ = e["base_pair_id"].split("-")
        by.setdefault((ed, pr, e["recipe"]), {}).setdefault(e["size_bin"], 0)
        by[(ed, pr, e["recipe"])][e["size_bin"]] += 1
    for (_, _, recipe), bins in by.items():
        assert len(bins) == len(co.size_grid(recipe))
        assert max(bins.values()) - min(bins.values()) <= 1


def test_a_crop_gets_the_same_violation_under_every_editor_and_prompt(run):
    _, rows = run
    plan = co.constructed_plan(rows)
    seen: dict[tuple, set] = {}
    for e in plan:
        seen.setdefault((e["crop"], e["recipe"]), set()).add(
            json.dumps(e["params"], sort_keys=True)
        )
    assert all(len(v) == 1 for v in seen.values())


def _entry(rows, pair_id: str, recipe: str) -> dict:
    return next(
        e
        for e in co.constructed_plan(rows)
        if e["base_pair_id"] == pair_id and e["recipe"] == recipe
    )


BASE = "ed_big-pre_noop_reemit-007"


@pytest.mark.parametrize("recipe", co.LOCAL_RECIPES)
def test_a_local_violation_leaves_the_rest_of_the_base_untouched(run, source, recipe):
    _, rows = run
    e = _entry(rows, BASE, recipe)
    built = co.build_pair(source, e)
    base = source.load(BASE).image_b
    assert built.image_b.shape == base.shape
    changed = (built.image_b != base).any(-1)
    assert changed.any()
    assert changed.mean() < 0.6  # never the whole frame, which a relit B would change
    assert built.answer["violated"] == 1 and built.answer["local"] == 1
    assert built.answer["changed_frac"] == pytest.approx(float(changed.mean()))
    assert built.target_ab.violated.any() or built.target_ba.violated.any()
    assert built.answer["base_pair_id"] == BASE


@pytest.mark.parametrize("recipe", co.WHOLE_RECIPES)
def test_a_whole_picture_move_has_no_local_target_and_a_known_size(run, source, recipe):
    _, rows = run
    built = co.build_pair(source, _entry(rows, BASE, recipe))
    assert not built.target_ab.violated.any()
    assert not built.target_ba.violated.any()
    assert built.answer["violated"] == 1 and built.answer["local"] == 0
    assert built.answer["move_refpx"] > 0


@pytest.mark.parametrize("recipe", co.CONTENT_RECIPES)
def test_a_content_change_has_no_target_and_is_not_a_violation(run, source, recipe):
    _, rows = run
    built = co.build_pair(source, _entry(rows, BASE, recipe))
    assert not built.target_ab.violated.any() and not built.target_ab.ignore.any()
    assert not built.target_ba.violated.any() and not built.target_ba.ignore.any()
    assert built.answer["violated"] == 0
    assert built.answer["changed_frac"] > 0.0


def test_add_answer_matches_its_target_area(run, source):
    _, rows = run
    e = _entry(rows, BASE, "add_rect")
    built = co.build_pair(source, e)
    a = built.answer
    assert a["target_area_ba_pct"] == pytest.approx(100.0 * a["area_frac"], abs=0.4)
    assert a["target_area_ab_pct"] == pytest.approx(100.0 * a["area_frac"], abs=0.4)


def test_the_same_entry_builds_the_same_image(run, source):
    _, rows = run
    e = _entry(rows, BASE, "move")
    assert np.array_equal(co.build_pair(source, e).image_b, co.build_pair(source, e).image_b)


def test_donors_are_test_crops_of_other_panoramas(run, source):
    _, rows = run
    e = _entry(rows, BASE, "add_seamless")
    built = co.build_pair(source, e)
    assert built.meta["donor_item"] in source.crops
    assert built.meta["donor_scene"] != source.scene_of(BASE)


def test_recolor_and_retexture_stay_out_of_the_registered_recipes():
    from gconbench.scorer.builder import recipe_names

    assert "recolor" not in recipe_names() and "retexture" not in recipe_names()


def test_test_edits_cannot_reach_the_training_builder(tmp_path, source):
    excl = tmp_path / "exclusions.json"
    scene = source.scene_of(BASE)
    excl.write_text(
        json.dumps({"holicity": [{"scene": scene, "reason": "test", "date": "2026-11-04"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ExcludedSceneError):
        build_example(source, BASE, "relight", exclusions=excl)


def test_the_manifest_row_is_a_canonical_pair_with_the_base_licence(run, source):
    _, rows = run
    e = _entry(rows, BASE, "stretch")
    base_row = source.rows[BASE]
    row = co.manifest_row(base_row, e, "constructed/x/stretch/abc.png", "a" * 64, 192, 192)
    pair = CanonicalPair.model_validate(row)
    assert pair.pair_id == e["pair_id"]
    assert pair.license == base_row["license"]
    assert pair.input.path == base_row["input"]["path"]
    assert pair.provenance["base_pair_id"] == BASE
    assert pair.provenance["constructed_recipe"] == "stretch"
    assert pair.geometry.depth_gt is None


def test_answers_csv_reads_as_the_evaluations_with_minus_without_input(tmp_path, run, source):
    import csv

    _, rows = run
    p = tmp_path / "answers.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=co.ANSWER_FIELDS)
        w.writeheader()
        for recipe in ("add_rect", "relight", "wp_shift"):
            w.writerow(co.build_pair(source, _entry(rows, BASE, recipe)).answer)
    ans = ev.read_answers(p)
    assert [a.type for a in ans.rows] == ["add_rect", "relight", "wp_shift"]
    assert [a.violated for a in ans.rows] == [True, False, True]
    assert all(a.base_pair_id == BASE for a in ans.rows)
    assert ans.rows[0].size_bin.endswith("%")


def test_a_resumed_build_does_not_merge_into_a_killed_writers_last_line(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import scorer_build_constructed as sb

    p = tmp_path / "index.jsonl"
    p.write_bytes(b'{"pair_id": "a"}\n{"pair_id": "b"}\n{"pair_id": "c", "tru')
    sb.repair_index(p)
    with p.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write('{"pair_id": "d"}\n')
    assert set(sb._read_index(p)) == {"a", "b", "d"}
    sb.repair_index(p)  # a clean file stays as it is
    assert set(sb._read_index(p)) == {"a", "b", "d"}
