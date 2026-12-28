"""Check seeded scene splits and training exclusions against the shared configuration."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "training"))

import shared_split as ss  # noqa: E402
import training_exclusions as te  # noqa: E402

SPLIT = ss.load_split()
SLICES = {s["name"]: s for s in SPLIT["slices"]}
EXCLUSIONS = json.loads(te.EXCLUSIONS_JSON.read_text(encoding="utf-8"))
PINNED_DRAW = ["b", "e", "r"]
PINNED_DRAW_CROP = "e"


# the draw


def test_draw_is_reproducible_sorted_and_seed_sensitive():
    pool = [f"s{i:03d}" for i in range(200)]
    a = ss.draw_scenes(pool, 10, seed=7, stream="x")
    assert a == ss.draw_scenes(list(reversed(pool)), 10, seed=7, stream="x")
    assert a == sorted(a) and len(set(a)) == 10 and set(a) <= set(pool)
    assert a != ss.draw_scenes(pool, 10, seed=8, stream="x")
    assert a != ss.draw_scenes(pool, 10, seed=7, stream="y")


def test_draw_is_pinned_across_python_versions():
    # sha256 ranking: these values hold on any interpreter; a change here moves every slice
    pool = [chr(c) for c in range(ord("a"), ord("z") + 1)]
    assert ss.draw_scenes(pool, 3, seed=1, stream="x") == PINNED_DRAW
    assert ss.draw_crops({"p": pool}, seed=1, stream="x") == {"p": PINNED_DRAW_CROP}


def test_draw_refuses_more_than_the_pool():
    with pytest.raises(ValueError):
        ss.draw_scenes(["a", "b"], 3, seed=0, stream="x")


@pytest.mark.parametrize(("n_dataset", "want"), [(932, 46), (962, 48), (200, 10), (1000, 50)])
def test_draw_size_is_at_most_five_percent(n_dataset, want):
    assert ss.draw_size(n_dataset) == want


@pytest.mark.parametrize("n_dataset", [9, 199])
def test_draw_size_refuses_a_dataset_where_ten_exceeds_five_percent(n_dataset):
    with pytest.raises(ValueError):
        ss.draw_size(n_dataset)


def test_draw_crops_takes_one_candidate_per_panorama():
    cands = {"p1": ["p1_LD_000_01", "p1_LD_090_02"], "p2": ["p2_LD_045_00"]}
    got = ss.draw_crops(cands, seed=3, stream="c")
    assert set(got) == {"p1", "p2"} and got["p2"] == "p2_LD_045_00"
    assert got["p1"] in cands["p1"]
    assert got == ss.draw_crops({k: v[::-1] for k, v in cands.items()}, seed=3, stream="c")


@pytest.mark.parametrize(
    ("crop", "pano"),
    [
        ("-53OI-EiQ3lMTA2tjciVkw_LD_133_05", "-53OI-EiQ3lMTA2tjciVkw"),
        ("ab_cd-Ef_HD_003_13", "ab_cd-Ef"),
    ],
)
def test_holicity_panorama_strips_the_crop_suffix(crop, pano):
    assert ss.holicity_panorama(crop) == pano


def test_holicity_panorama_rejects_a_non_crop():
    with pytest.raises(ValueError):
        ss.holicity_panorama("-53OI-EiQ3lMTA2tjciVkw")


# what every training source reads (matcher loaders and the scorer's builder)


@pytest.mark.parametrize("name", sorted(SLICES))
def test_every_shipped_test_slice_scene_is_excluded(name):
    s = SLICES[name]
    excluded = te.load_exclusions(s["dataset"])
    assert set(s["scenes"]) <= set(excluded)
    assert "Test slice" in excluded[s["scenes"][0]]


def _undrawn(name: str) -> str:
    s = SLICES[name]
    return sorted(set(s["pool"]) - set(s["scenes"]))[0]


def _first(config: str, key: str) -> str:
    return json.loads((REPO / "configs" / config).read_text(encoding="utf-8"))[key][0]


@pytest.mark.parametrize(
    ("dataset", "scene"),
    [
        ("hypersim", _first("hypersim_train_tranche1.json", "scenes")),
        ("scannetpp", _first("scannetpp_eval_scenes.json", "train")),
        ("multilum", _undrawn("multilum_train_draw")),
        ("megadepth", "0000"),  # first scene of the pinned replay pool
        ("holicity", _undrawn("holicity_fresh_test")),
    ],
)
def test_a_training_scene_stays_trainable(dataset, scene):
    assert scene not in te.load_exclusions(dataset)


# the shipped record


def test_record_has_seed_date_and_every_required_slice():
    assert isinstance(SPLIT["seed"], int) and SPLIT["date"] == "2026-10-14"
    assert set(SLICES) == {
        "hypersim_final_ladder",
        "multilum_everett",
        "multilum_train_draw",
        "scannetpp_test",
        "megadepth_romatch_test",
        "holicity_test",
        "holicity_fresh_test",
    }
    for s in SLICES.values():
        assert s["dataset"] in te.KNOWN_DATASETS
        assert s["derivation"].strip()
        assert s["scenes"] == sorted(set(s["scenes"])) and s["scenes"]


@pytest.mark.parametrize("name", ["multilum_train_draw", "holicity_fresh_test"])
def test_shipped_draw_redoes_exactly_from_its_seed(name):
    s = SLICES[name]
    assert s["kind"] == "draw"
    assert ss.draw_scenes(s["pool"], s["n"], SPLIT["seed"], s["stream"]) == s["scenes"]
    for label, ids in s["outside_pool"].items():
        assert not set(ids) & set(s["pool"]), label


def test_shipped_multilum_draw_follows_the_size_rule():
    s = SLICES["multilum_train_draw"]
    assert s["n"] == ss.draw_size(s["n_dataset"]) == len(s["scenes"])


def test_multilum_draw_avoids_val_dev_and_everett():
    s = SLICES["multilum_train_draw"]
    assert len(s["outside_pool"]["val_last_30"]) == 30
    assert not any(x.startswith("14n_") or x.startswith("everett_") for x in s["pool"])
    assert not set(s["scenes"]) & set(SLICES["multilum_everett"]["scenes"])


def test_megadepth_slice_is_romatchs_held_out_tier():
    s = SLICES["megadepth_romatch_test"]
    assert s["kind"] == "tier" and len(s["scenes"]) == 10
    assert {"0015", "0022"} <= set(s["scenes"])  # MegaDepth-1500


def test_holicity_fresh_crops_are_200_from_unused_panoramas():
    s = SLICES["holicity_fresh_test"]
    crops = s["crops"]
    assert s["n"] == 200 and len(crops) == 200 and sorted(crops) == s["scenes"]
    assert all(ss.holicity_panorama(c) == p for p, c in crops.items())
    used = set(s["outside_pool"]["used_panoramas"])
    assert set(SLICES["holicity_test"]["scenes"]) <= used
    assert not set(crops) & used
    assert ss.draw_crops(s["crop_candidates"], SPLIT["seed"], s["crop_stream"]) == crops


# the record is what the exclusion list says


def _split_entries(dataset: str) -> list[dict]:
    return [e for e in EXCLUSIONS.get(dataset, []) if ss.SOURCE_TAG in e.get("source", "")]


def test_exclusion_list_names_every_test_slice_scene():
    for s in SLICES.values():
        listed = {e["scene"] for e in _split_entries(s["dataset"])}
        missing = set(s["scenes"]) - listed
        assert not missing, (s["name"], sorted(missing)[:5])


def test_exclusion_list_has_no_stale_split_entry():
    for dataset in te.KNOWN_DATASETS:
        want = {x for s in SLICES.values() if s["dataset"] == dataset for x in s["scenes"]}
        entries = _split_entries(dataset)
        assert {e["scene"] for e in entries} == want, dataset
        assert len(entries) == len(want), f"{dataset}: duplicate entries"
        for e in entries:
            assert e["date"] == SPLIT["date"] and e["reason"].strip()
