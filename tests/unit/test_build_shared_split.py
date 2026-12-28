"""scripts/build_shared_split.py mirrors four constants of the code that defines the
tiers it splits around (the trainers' multilum val split and DEV building, the
probe's DEV ladder volumes, the scenes romatch's MegaDepth builder never trains).
Read from source, without importing the trainers: a drift here would move a test
slice into training or val."""

from __future__ import annotations

import ast
import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "training"))

import build_shared_split as b  # noqa: E402


def _module_const(path: Path, name: str):
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not assigned at module level in {path}")


def test_multilum_val_split_and_dev_prefix_match_the_trainers():
    training = REPO / "scripts" / "training"
    assert _module_const(training / "train_geowarp.py", "MM_VAL") == b.MM_VAL
    assert _module_const(training / "extra_cells.py", "DEV_SCENE_PREFIX") == b.MM_DEV_PREFIX


def test_ladder_dev_volumes_match_the_probe():
    assert (
        _module_const(REPO / "scripts" / "geowarp_probe.py", "DEV_VOLUMES") == b.LADDER_DEV_VOLUMES
    )


def test_megadepth_tier_is_romatchs_imc21_and_megadepth1500():
    spec = importlib.util.find_spec("romatch")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("romatch not installed")
    src = (Path(spec.submodule_search_locations[0]) / "datasets" / "megadepth.py").read_text(
        encoding="utf-8"
    )
    held = set()
    for attr in ("imc21_scenes", "test_scenes_loftr"):
        m = re.search(rf"self\.{attr}\s*=\s*(?:set\()?(\[[^\]]*\])", src)
        assert m, attr
        held |= {s.removesuffix(".npy") for s in ast.literal_eval(m.group(1))}
    assert set(b.ROMATCH_MD_TEST) == held


# rewriting the exclusion list

_AUDIT = {"scene": "ai_bad", "reason": "audit", "date": "2026-10-12", "source": "audit A1"}
_RECORD = {
    "date": "2026-10-14",
    "slices": [{"name": "t", "dataset": "multilum", "scenes": ["m_new"]}],
}


def _file(tmp_path, data: dict) -> Path:
    p = tmp_path / "excl.json"
    p.write_text(__import__("json").dumps(data), encoding="utf-8")
    return p


def test_merge_keeps_audit_entries_and_comments_and_replaces_split_entries(tmp_path):
    stale = {"scene": "m_old", "reason": "x", "date": "2026-10-01", "source": b.SOURCE}
    p = _file(tmp_path, {"_doc": "d", "_note": "n", "hypersim": [_AUDIT], "multilum": [stale]})
    out = b.merged_exclusions(_RECORD, p)
    assert out["_doc"] == "d" and out["_note"] == "n"
    assert out["hypersim"] == [_AUDIT]
    assert [e["scene"] for e in out["multilum"]] == ["m_new"]
    assert out["multilum"][0]["source"] == b.SOURCE and out["multilum"][0]["date"] == "2026-10-14"


def test_merge_refuses_an_unknown_dataset_key(tmp_path):
    # a typo key would otherwise vanish on rewrite
    p = _file(tmp_path, {"blendedMVS": [_AUDIT]})
    with pytest.raises(ValueError, match="blendedMVS"):
        b.merged_exclusions(_RECORD, p)


def test_merge_refuses_a_slice_scene_already_listed(tmp_path):
    p = _file(tmp_path, {"multilum": [dict(_AUDIT, scene="m_new")]})
    with pytest.raises(SystemExit, match="m_new"):
        b.merged_exclusions(_RECORD, p)


# recorded draws are frozen


def _draw(pool: list[str], n: int, seed: int = 5) -> dict:
    return {
        "name": "d",
        "dataset": "multilum",
        "kind": "draw",
        "stream": "d",
        "n": n,
        "pool": pool,
        "scenes": b.ss.draw_scenes(pool, n, seed, "d"),
    }


def _tier(scenes: list[str]) -> dict:
    return {"name": "t", "dataset": "hypersim", "kind": "tier", "scenes": scenes}


def test_a_recorded_draw_survives_a_changed_pool(tmp_path, capsys):
    pool = [f"s{i:02d}" for i in range(40)]
    frozen = {"seed": 5, "slices": [_draw(pool, 10), _tier(["a"])]}
    fresh = [_draw(pool[:30], 10), _tier(["a", "b"])]  # e.g. test scenes fetched since
    out = b.freeze_draws(fresh, frozen)
    assert out[0] == frozen["slices"][0]  # the draw stays
    assert out[1] == fresh[1]  # tiers are re-derived
    assert "recorded draw kept" in capsys.readouterr().out


def test_redraw_and_a_first_build_take_the_fresh_draw():
    pool = [f"s{i:02d}" for i in range(40)]
    frozen = {"seed": 5, "slices": [_draw(pool, 10)]}
    fresh = [_draw(pool[:30], 10)]
    assert b.freeze_draws(fresh, frozen, redraw=True) == fresh
    assert b.freeze_draws(fresh, None) == fresh


def test_a_tampered_recorded_draw_is_refused():
    pool = [f"s{i:02d}" for i in range(40)]
    bad = dict(_draw(pool, 10), scenes=pool[:10])
    with pytest.raises(SystemExit, match="does not redo"):
        b.freeze_draws([_draw(pool, 10)], {"seed": 5, "slices": [bad]})
