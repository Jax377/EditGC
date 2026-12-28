"""Check cell coverage, effective batch size and the resolution used in checkpoint selection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas  # noqa: F401  (before torch: the pyarrow import faults after it)
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "training"))
sys.path.insert(0, str(REPO / "scripts"))


import geowarp_v2_lib as lib  # noqa: E402

RECIPES = REPO / "configs" / "recipes"


def test_built_cells_equal_recipe_cells_passes():
    shares = {"a": 0.5, "b": 0.5, "off": 0.0}
    lib.check_built_cells(shares, {"a": 0.5, "b": 0.5})


def test_missing_cell_is_refused_and_named():
    shares = {"replay_megadepth": 0.2, "replay_bmvs": 0.15, "hs_native": 0.65, "off": 0.0}
    built = {"hs_native": 0.65 / 0.8}  # v1 renormalised after dropping two cells
    with pytest.raises(SystemExit) as exc:
        lib.check_built_cells(shares, built)
    msg = str(exc.value)
    assert "replay_megadepth" in msg and "replay_bmvs" in msg and "off" not in msg


def test_extra_built_cell_is_refused_too():
    with pytest.raises(SystemExit, match="zzz"):
        lib.check_built_cells({"a": 1.0}, {"a": 0.5, "zzz": 0.5})


def test_effective_batch_rule():
    ok = {"batch_size": 4, "accum_steps": 16, "ht": 640, "wt": 640}
    lib.check_effective_batch(ok)
    with pytest.raises(SystemExit, match="64"):
        lib.check_effective_batch({**ok, "batch_size": 8})  # 8 x 16 = 128
    with pytest.raises(SystemExit, match="64"):
        lib.check_effective_batch({**ok, "accum_steps": 32})  # 4 x 32 = 128
    # a resolution override does not switch the rule off
    with pytest.raises(SystemExit, match="64"):
        lib.check_effective_batch({**ok, "batch_size": 8, "ht": 224, "wt": 224})
    # measurement jobs opt out loudly; non-round-1 recipes are not checked
    lib.check_effective_batch({**ok, "batch_size": 8}, allow=True)
    lib.check_effective_batch({**ok, "batch_size": 2, "accum_steps": 4}, enforce=False)


def test_only_known_scouts_are_exempt_from_the_batch_rule():
    assert lib.is_batch_rule_exempt("configs/recipes/b201_scout.json")
    assert not lib.is_batch_rule_exempt("configs/recipes/v2_round1_native.json")
    assert not lib.is_batch_rule_exempt("C:/x/renamed_copy.json")  # a renamed copy is enforced


def test_bypass_prints_a_loud_line(capsys):
    ok = {"batch_size": 8, "accum_steps": 16, "ht": 640, "wt": 640}
    lib.check_effective_batch(ok, allow=True)
    assert "EFFECTIVE-BATCH RULE BYPASSED" in capsys.readouterr().out


def test_round1_recipes_differ_only_in_objective_keys():
    a = json.loads((RECIPES / "v2_round1_native.json").read_text(encoding="utf-8"))
    b = json.loads((RECIPES / "v2_round1_current.json").read_text(encoding="utf-8"))
    assert a.keys() == b.keys()
    differing = {k for k in a if a[k] != b[k]}
    assert differing == {"objective", "attn_weight"}
    for r in (a, b):
        lib.check_effective_batch(r)


def test_probe_resolution_defaults_to_the_checkpoint():
    import geowarp_probe_guards as g

    assert g.resolve_probe_res(None, [640, 640]) == 640
    assert g.resolve_probe_res(None, None) == 640  # base model: no training resolution
    assert g.resolve_probe_res(640, [640, 640]) == 640
    with pytest.raises(SystemExit, match="allow-res-mismatch"):
        g.resolve_probe_res(560, [640, 640])
    assert g.resolve_probe_res(560, [640, 640], allow_mismatch=True) == 560
    with pytest.raises(SystemExit, match="square"):
        g.resolve_probe_res(None, [480, 640])


def _write_scores(d: Path, tag: str, res: int | None) -> None:
    import test_geowarp_select_ref_tag as t

    t._scores(0.0).to_csv(d / f"probe_scores_{tag}.csv", index=False)
    if res is not None:
        (d / f"probe_scores_{tag}.meta.json").write_text(
            json.dumps({"setting": {"H_lr": res, "W_lr": res}}), encoding="utf-8"
        )


@pytest.mark.parametrize("sub", ["geowarp_v2", "geowarp_v2/", "geowarp_v2_cluster"])
def test_selector_refuses_a_missing_sidecar_for_v2_scores(tmp_path, monkeypatch, sub):
    sys.path.insert(0, str(REPO / "tests" / "unit"))
    import geowarp_select as gs

    monkeypatch.setattr(gs, "B", 20)
    d = tmp_path / sub.strip("/")
    d.mkdir()
    _write_scores(d, "ref640", 640)
    _write_scores(d, "r_s000640", None)
    base = ["--runs-root", str(tmp_path), "--scores-subdir", sub, "--run", "r"]
    with pytest.raises(SystemExit, match="sidecar"):
        gs.compare(gs.parse_args([*base, "--ref-tag", "ref640"]))


def test_selector_refuses_mixed_resolutions(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO / "tests" / "unit"))
    import geowarp_select as gs

    monkeypatch.setattr(gs, "B", 20)
    d = tmp_path / "geowarp_v2"
    d.mkdir()
    _write_scores(d, "ref640", 640)
    _write_scores(d, "r_s000560", 560)  # a step of run r probed at 560
    base = ["--runs-root", str(tmp_path), "--scores-subdir", "geowarp_v2", "--run", "r"]
    with pytest.raises(SystemExit, match="resolution"):
        gs.compare(gs.parse_args([*base, "--ref-tag", "ref640"]))
    (d / "probe_scores_r_s000560.csv").unlink()
    _write_scores(d, "r_s000640", 640)
    gs.compare(gs.parse_args([*base, "--ref-tag", "ref640"]))  # same resolution: runs
