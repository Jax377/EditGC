"""Pair-level Hypersim exclusions:
configs/hypersim_pair_exclusions.json lists the index pairs (scene, camera, frame_a ->
frame_b) that fail audit C7 (semantic -1 depth that disagrees across frames, the
ai_039_010 signature), and HypersimPairs drops them at index build, as the keyframe-0
guard drops pairs, when the run asks for it: recipe key hypersim_pair_exclusions (true
in both round-1 recipes, false in b201_scout) or v1 flag --hypersim-pair-exclusions
(default off). Off must leave the loader bit-identical.

CPU only; synthetic scenes from test_sampling_by_design plus the committed config.
"""

from __future__ import annotations

import json
import re
import sys
from fractions import Fraction
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
sys.path.insert(0, str(ROOT / "external" / "clones" / "roma_v1"))

pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("romatch", reason="romatch not installed")
pytest.importorskip("h5py", reason="h5py not installed")

import torch  # noqa: E402

from tests.unit import test_sampling_by_design as ts  # noqa: E402
from tests.unit.test_sampling_by_design import run_root  # noqa: E402, F401  (fixture)

v1, hp = ts.v1, ts.hp
CONFIG = ROOT / "configs" / "hypersim_pair_exclusions.json"
SCENES = ["ai_900_001", "ai_900_002"]

pytestmark = pytest.mark.filterwarnings("ignore:.*no entry in the camera table")


def _pairs_file(path: Path, entries: list[tuple]) -> Path:
    pairs = [{"scene": s, "camera": c, "frame_a": a, "frame_b": b} for s, c, a, b in entries]
    path.write_text(json.dumps({"_doc": "synthetic", "pairs": pairs}), encoding="utf-8")
    return path


@pytest.fixture
def hs_root(tmp_path) -> Path:
    for name in SCENES:  # 4 frames, strides 1 and 2: 5 index pairs per scene
        ts._write_hypersim(tmp_path / "hypersim", n_frames=4, name=name)
    return tmp_path / "hypersim"


def _ds(root: Path, **kw):
    return hp.HypersimPairs(
        root, SCENES, ht=16, wt=16, cells={"native": 1.0}, paste_p=0.0, stream="hs_native", **kw
    )


def test_listed_pairs_are_absent_and_the_others_keep_their_order(hs_root, tmp_path, capsys):
    full = _ds(hs_root)
    dropped = [("ai_900_001", "cam_00", 0, 1), ("ai_900_002", "cam_00", 1, 3)]
    ds = _ds(hs_root, pair_exclusions=_pairs_file(tmp_path / "p.json", dropped))
    assert not set(dropped) & set(ds.index)
    assert ds.index == [e for e in full.index if e not in dropped]
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("[pair exclusions]"))
    assert "hypersim: dropped 2 of 10 index pairs" in line
    assert "ai_900_001 1" in line and "ai_900_002 1" in line


def test_a_listed_pair_matches_only_its_own_direction_and_strays_are_reported(
    hs_root, tmp_path, capsys
):
    # the index holds (a, a + stride) only; a reversed or foreign entry drops nothing
    listed = [
        ("ai_900_001", "cam_00", 1, 0),
        ("ai_900_001", "cam_01", 0, 1),
        ("ai_999_999", "cam_00", 0, 1),  # a scene this loader does not read: ignored
    ]
    ds = _ds(hs_root, pair_exclusions=_pairs_file(tmp_path / "p.json", listed))
    assert ds.index == _ds(hs_root).index
    out = capsys.readouterr().out
    assert "dropped 0 of 10 index pairs" in out
    assert "2 listed pairs of these scenes are not in the index" in out


def test_flag_off_is_bit_identical(hs_root, capsys):
    base = _ds(hs_root)
    off = _ds(hs_root, pair_exclusions=None)
    assert off.index == base.index
    for i in range(len(base)):
        a, b = base[i], off[i]
        assert a.keys() == b.keys()
        for k, v in a.items():
            assert torch.equal(v, b[k]) if torch.is_tensor(v) else v == b[k], k
    assert "[pair exclusions]" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "entry",
    [
        {"scene": "ai_900_001", "camera": "cam_00", "frame_a": 0},
        {"scene": "ai_900_001", "camera": "cam_00", "frame_a": "0", "frame_b": 1},
        {"scene": "ai_900_001", "camera": "cam_00", "frame_a": True, "frame_b": 1},
        {"scene": "", "camera": "cam_00", "frame_a": 0, "frame_b": 1},
    ],
)
def test_a_malformed_entry_is_an_error(hs_root, tmp_path, entry):
    p = tmp_path / "bad.json"
    p.write_text(json.dumps({"pairs": [entry]}), encoding="utf-8")
    with pytest.raises(ValueError):
        _ds(hs_root, pair_exclusions=p)


def test_a_duplicate_entry_is_an_error(hs_root, tmp_path):
    e = ("ai_900_001", "cam_00", 0, 1)
    with pytest.raises(ValueError, match="twice"):
        _ds(hs_root, pair_exclusions=_pairs_file(tmp_path / "p.json", [e, e]))


# v1 trainer wiring
def _v1_argv(droot: Path, cfg: Path, *extra: str) -> list[str]:
    base = ["--data-root", str(droot), "--cfg-dir", str(cfg), "--seed", "7", "--ht", "16"]
    return [*base, "--wt", "16", "--md-scenes", "0001,0002,0003", *extra]


def test_v1_flag_defaults_off_and_reaches_every_hypersim_train_cell(run_root, monkeypatch):  # noqa: F811
    droot, cfg = run_root
    seen: dict[str, object] = {}
    real = v1.HypersimPairs

    def spy(*a, **kw):
        seen[kw.get("stream")] = kw.get("pair_exclusions", "absent")
        return real(*a, **kw)

    monkeypatch.setattr(v1, "HypersimPairs", spy)
    off = v1.parse_args(_v1_argv(droot, cfg))
    assert off.hypersim_pair_exclusions is False
    assert v1.hypersim_pair_exclusions_path(off) is None
    v1.build_cells(off, v1.apply_shares(off))
    assert {seen[c] for c in ("hs_native", "hs_zero", "hs_crossed")} == {None}
    on = v1.parse_args(_v1_argv(droot, cfg, "--hypersim-pair-exclusions"))
    assert v1.hypersim_pair_exclusions_path(on) == v1.HS_PAIR_EXCLUSIONS == CONFIG
    seen.clear()
    v1.build_cells(on, v1.apply_shares(on))
    assert {seen[c] for c in ("hs_native", "hs_zero", "hs_crossed")} == {CONFIG}


def test_run_code_files_hash_the_pair_list_exactly_when_a_run_reads_it():
    cfg = ROOT / "configs"
    off = {Path(p).resolve() for p in v1.run_code_files(cfg, (1, 2, 3))}
    on = {Path(p).resolve() for p in v1.run_code_files(cfg, (1, 2, 3), pair_exclusions=True)}
    assert on - off == {CONFIG.resolve()}
    assert CONFIG.resolve() not in off


# the shipped list
def _tranche_roles() -> dict[str, str]:
    roles = {}
    for n in (1, 2, 3):
        scenes = json.loads((ROOT / "configs" / f"hypersim_train_tranche{n}.json").read_text())
        scenes = scenes["scenes"]
        roles.update({s: "train" for s in scenes[:-3]})
        roles.update({s: "val" for s in scenes[-3:]})
    return roles


def test_the_shipped_list_names_failing_training_pairs_only():
    data = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert data["date"] == "2026-10-17" and data["_doc"].strip() and data["rule"].strip()
    assert data["source"].startswith("runs/gt_audit/")
    assert not re.search(r"[A-Za-z]:[\\/]", CONFIG.read_text(encoding="utf-8"))
    pairs = data["pairs"]
    keys = [(e["scene"], e["camera"], e["frame_a"], e["frame_b"]) for e in pairs]
    assert len(set(keys)) == len(keys) and keys == sorted(keys)
    # the 18:07 sanity bound: at most 5 % of the tested index pairs
    assert Fraction(len(pairs), data["index_pairs_tested"]) <= Fraction(5, 100)
    roles = _tranche_roles()
    excluded = set(v1.load_exclusions("hypersim"))
    for e in pairs:
        assert roles.get(e["scene"]) == "train" and e["scene"] not in excluded, e
        assert re.fullmatch(r"cam_\d\d", e["camera"]) and e["frame_b"] - e["frame_a"] in (1, 2)
        assert e["m1_share_in_b"] > 0.05
        assert e["m1_pass_rate"] < 0.5 * e["labelled_pass_rate"]
