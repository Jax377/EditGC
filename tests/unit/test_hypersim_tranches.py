"""The last three available scenes in each Hypersim tranche form its validation split."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
sys.path.insert(0, str(ROOT / "external" / "clones" / "roma_v1"))

pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("romatch", reason="romatch not installed")
pytest.importorskip("h5py", reason="h5py not installed")

from tests.unit import test_sampling_by_design as ts  # noqa: E402
from tests.unit.test_sampling_by_design import run_root  # noqa: E402, F401  (fixture)

v1, hp = ts.v1, ts.hp

TRANCHE3_VAL = ["ai_055_007", "ai_055_008", "ai_055_010"]

pytestmark = pytest.mark.filterwarnings("ignore:.*no entry in the camera table")


def _cfg(tmp: Path, t1: list[str], t2: list[str]) -> Path:
    cfg = tmp / "cfg"
    cfg.mkdir()
    for name, scenes in (
        ("hypersim_train_tranche1.json", t1),
        ("hypersim_train_tranche2.json", t2),
    ):
        (cfg / name).write_text(json.dumps({"scenes": scenes}), encoding="utf-8")
    return cfg


# the tranche files
def test_tranche_n_is_its_numbered_config_file():
    assert v1.HS_TRANCHES_DEFAULT == (1, 2)
    for n, name in v1.HS_TRANCHE_FILES.items():
        assert name == f"hypersim_train_tranche{n}.json"
        assert (ROOT / "configs" / name).is_file(), name
    assert v1.hypersim_tranche_paths("cfg", (3, 1)) == [
        Path("cfg") / "hypersim_train_tranche3.json",
        Path("cfg") / "hypersim_train_tranche1.json",
    ]
    with pytest.raises(SystemExit, match=r"tranches \[4\] unknown"):
        v1.hypersim_tranche_paths("cfg", (1, 4))


def test_the_flag_defaults_to_tranches_1_and_2_and_refuses_another_spelling():
    assert v1.parse_args([]).hypersim_tranches == (1, 2)
    assert v1.parse_args(["--hypersim-tranches", "1,2,3"]).hypersim_tranches == (1, 2, 3)
    assert v1.parse_args(["--hypersim-tranches", "3"]).hypersim_tranches == (3,)
    for bad in ("2,1", "1,1,2", "1,4", "x", ""):
        with pytest.raises(SystemExit):
            v1.parse_args(["--hypersim-tranches", bad])
    ns = v1.parse_args([])
    del ns.hypersim_tranches  # a namespace without the flag
    assert v1.hypersim_tranches(ns) == (1, 2)


def test_split_skips_unavailable_scenes(tmp_path):
    t1 = [f"ai_90{i}_001" for i in range(6)]
    t2 = [f"ai_91{i}_001" for i in range(5)]
    cfg = _cfg(tmp_path, t1, t2)
    data = tmp_path / "data"
    for s in t1 + t2:
        if s not in ("ai_903_001", "ai_914_001"):  # one gap in each, the val cut moves past it
            (data / "hypersim" / s).mkdir(parents=True)
            (data / "hypersim" / s / ".downloaded").write_text("ok\n")
    expected = (
        ["ai_900_001", "ai_901_001", "ai_910_001"],
        ["ai_902_001", "ai_904_001", "ai_905_001", "ai_911_001", "ai_912_001", "ai_913_001"],
    )

    assert v1.hypersim_scene_split(data, cfg) == expected
    assert v1.hypersim_scene_split(data, cfg, (1, 2)) == expected


def test_default_and_explicit_tranches_give_the_same_items(run_root, capsys):  # noqa: F811
    droot, cfg = run_root
    expected_train = ["ai_900_001"]
    expected_val = ["ai_901_001", "ai_902_001", "ai_903_001"]
    base = ["--data-root", str(droot), "--cfg-dir", str(cfg), "--seed", "7", "--ht", "16"]
    base += ["--wt", "16", "--md-scenes", "0001,0002,0003"]
    for extra in ([], ["--hypersim-tranches", "1,2"]):
        args = v1.parse_args(base + extra)
        ds, _, _, ctx = v1.build_cells(args, v1.apply_shares(args))
        assert ctx["hs_val_scenes"] == expected_val
        for cell, kind in (("hs_native", "native"), ("hs_zero", "zero_appearance")):
            want = hp.HypersimPairs(
                droot / "hypersim", expected_train, cells={kind: 1.0}, ht=16, wt=16, stream=cell
            )
            assert ds[cell].index == want.index, cell
        out = capsys.readouterr().out
        assert f"hypersim: tranches [1, 2]  scenes train {len(expected_train)} val 3" in out


def test_run_code_files_lists_every_tranche_read():
    cfg = ROOT / "configs"
    old = {Path(p).resolve() for p in v1.run_code_files(cfg)}
    assert {Path(p).resolve() for p in v1.run_code_files(cfg, (1, 2))} == old
    with3 = {Path(p).resolve() for p in v1.run_code_files(cfg, (1, 2, 3))}
    assert with3 - old == {(cfg / "hypersim_train_tranche3.json").resolve()}


# tranche 3
def test_tranche_3_val_scenes_are_its_last_three(tmp_path):
    scenes = json.loads((ROOT / "configs" / "hypersim_train_tranche3.json").read_text())["scenes"]
    for s in scenes:
        (tmp_path / "hypersim" / s).mkdir(parents=True)
        (tmp_path / "hypersim" / s / ".downloaded").write_text("ok\n")
    train, val = v1.hypersim_scene_split(tmp_path, ROOT / "configs", (3,))
    assert val == TRANCHE3_VAL
    assert train == scenes[:-3] and len(scenes) == 196
    # tranches 1 and 2 have no scene on this root, so they add nothing
    assert v1.hypersim_scene_split(tmp_path, ROOT / "configs", (1, 2, 3)) == (train, val)


def test_missing_scenes_are_the_unexcluded_ones_without_a_sentinel(tmp_path):
    cfg = _cfg(tmp_path, ["ai_900_001", "ai_901_001"], ["ai_910_001", "ai_911_001"])
    excl = tmp_path / "excl.json"
    entry = {"scene": "ai_911_001", "reason": "test", "date": "2026-10-17"}
    excl.write_text(json.dumps({"hypersim": [entry]}), encoding="utf-8")
    data = tmp_path / "data"
    (data / "hypersim" / "ai_900_001").mkdir(parents=True)
    (data / "hypersim" / "ai_900_001" / ".downloaded").write_text("ok\n")
    assert v1.hypersim_missing_scenes(data, cfg, (1, 2), excl) == ["ai_901_001", "ai_910_001"]
    assert v1.hypersim_missing_scenes(data, cfg, (2,), excl) == ["ai_910_001"]
