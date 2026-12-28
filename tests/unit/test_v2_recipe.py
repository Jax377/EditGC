"""Validate the RoMa v2 recipes and the resume checks on synthetic training runs.

The trainer tests require the patched RoMa clone. They use a small CPU model
and a stand-in objective. The recipe tests need only torch.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "training"))

import geowarp_v2_lib as lib  # noqa: E402

from tests.unit.test_v2_ema import TinyRoMa  # noqa: E402

RECIPES = REPO / "configs" / "recipes"
B201 = RECIPES / "b201_scout.json"
ROUND1 = RECIPES / "v2_round1_current.json"
ROUND1_NATIVE = RECIPES / "v2_round1_native.json"


# lib: canonical form and hash
def test_canonical_hash_is_stable_under_key_order():
    a = {"steps": 3000, "clip": 0.01, "shares": {"b": 0.5, "a": 0.5}}
    b = {"shares": {"a": 0.5, "b": 0.5}, "clip": 0.01, "steps": 3000}
    assert lib.canonical_json(a) == lib.canonical_json(b)
    assert lib.recipe_sha256(a) == lib.recipe_sha256(b)
    assert lib.recipe_sha256({**a, "clip": 0.02}) != lib.recipe_sha256(a)


def test_canonical_json_sorts_keys_and_has_no_whitespace():
    s = lib.canonical_json({"b": [1, 2], "a": {"y": True, "x": 1.0}})
    assert s == '{"a":{"x":1.0,"y":true},"b":[1,2]}'


# lib: schema validation
SCHEMA = {
    "n": lib.r_int(lambda v: v >= 1, "an int >= 1"),
    "lr": lib.r_float(lambda v: v > 0, "a float > 0"),
    "on": lib.r_bool(),
    "mode": lib.r_choice(("a", "b")),
    "names": lib.r_str_list(),
    "shares": lib.r_shares(("x", "y")),
}
GOOD = {"n": 2, "lr": 0.5, "on": True, "mode": "a", "names": ["p", "q"], "shares": {"x": 1, "y": 0}}


def test_validate_normalises_a_good_recipe():
    out = lib.validate_recipe(GOOD, SCHEMA)
    assert out["shares"] == {"x": 1.0, "y": 0.0}
    assert isinstance(out["shares"]["x"], float)
    # an int where a float is expected is the same recipe as the float
    assert lib.recipe_sha256(lib.validate_recipe({**GOOD, "lr": 1}, SCHEMA)) == lib.recipe_sha256(
        lib.validate_recipe({**GOOD, "lr": 1.0}, SCHEMA)
    )


def test_validate_refuses_an_unknown_key():
    with pytest.raises(SystemExit, match=r"unknown key.*'extra'"):
        lib.validate_recipe({**GOOD, "extra": 1}, SCHEMA)


def test_validate_refuses_a_missing_key():
    bad = {k: v for k, v in GOOD.items() if k != "mode"}
    with pytest.raises(SystemExit, match=r"missing key.*'mode'"):
        lib.validate_recipe(bad, SCHEMA)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("n", 1.5),
        ("n", True),  # a bool is not an int here
        ("n", 0),
        ("lr", "0.5"),
        ("lr", False),
        ("lr", float("nan")),
        ("on", 1),
        ("mode", "c"),
        ("names", "p,q"),
        ("names", ["p", 3]),
        ("shares", {"x": 1.0}),
        ("shares", {"x": 1.0, "y": -0.1}),
        ("shares", {"x": 0.0, "y": 0.0}),
        ("shares", {"x": 1.0, "y": 0.0, "z": 0.0}),
    ],
)
def test_validate_refuses_a_wrong_type_or_value(key, value):
    with pytest.raises(SystemExit, match=f"'{key}'"):
        lib.validate_recipe({**GOOD, key: value}, SCHEMA)


# lib: --override
@pytest.mark.parametrize(
    ("text", "parsed"),
    [
        ("ht=224", ("ht", 224)),
        ("clip=0.02", ("clip", 0.02)),
        ("lr_drop=true", ("lr_drop", True)),
        ("item_key=epoch", ("item_key", "epoch")),
        ('md_scenes=["0000","0012"]', ("md_scenes", ["0000", "0012"])),
    ],
)
def test_override_values_parse_as_json_else_as_a_string(text, parsed):
    assert lib.parse_override(text) == parsed


def test_overrides_refuse_a_bad_form_an_unknown_key_and_a_repeat():
    with pytest.raises(SystemExit, match="key=value"):
        lib.parse_override("ht")
    with pytest.raises(SystemExit, match=r"unknown key.*'nope'"):
        lib.apply_overrides(GOOD, ["nope=1"], SCHEMA)
    with pytest.raises(SystemExit, match="twice"):
        lib.apply_overrides(GOOD, ["n=3", "n=4"], SCHEMA)
    assert lib.apply_overrides(GOOD, ["n=3"], SCHEMA)["n"] == 3
    assert GOOD["n"] == 2  # the file's dict is not mutated


# lib: resume guard
def test_resume_guard_passes_the_same_recipe_and_refuses_any_change():
    r = lib.validate_recipe(GOOD, SCHEMA)
    ck = {"recipe": r, "recipe_sha256": lib.recipe_sha256(r)}
    assert lib.check_recipe_hash_resume(ck, dict(r)) is None
    with pytest.raises(SystemExit, match=r"refusing to resume.*n 2 -> 3"):
        lib.check_recipe_hash_resume(ck, {**r, "n": 3})


def test_resume_guard_refuses_a_checkpoint_without_a_recipe_hash():
    with pytest.raises(SystemExit, match="before recipe files"):
        lib.check_recipe_hash_resume({"recipe": '{"seed": 0}'}, dict(GOOD))


def test_resume_guard_refuses_a_stored_recipe_that_does_not_match_its_hash():
    r = lib.validate_recipe(GOOD, SCHEMA)
    ck = {"recipe": {**r, "n": 9}, "recipe_sha256": lib.recipe_sha256(r)}
    with pytest.raises(SystemExit, match="does not hash"):
        lib.check_recipe_hash_resume(ck, r)


# trainer: command line and recipe files
ALLOWED = {
    "--allow-effective-batch",  # measurement jobs only (F2)
    "--recipe",
    "--run-id",
    "--seed",
    "--resume",
    "--data-root",
    "--git-rev",
    "--git-dirty",
    "--override",
}


@pytest.fixture(scope="module")
def trainer():
    sys.path.insert(0, str(REPO / "external" / "clones" / "roma_v1"))
    pytest.importorskip("romatch", reason="romatch not installed")
    return pytest.importorskip("train_geowarp_v2", reason="trainer needs the patched RoMa clone")


def _parse(trainer, recipe: Path, *extra: str) -> argparse.Namespace:
    return trainer.parse_args(["--recipe", str(recipe), "--run-id", "t", "--seed", "0", *extra])


def _write(tmp_path: Path, recipe: dict, name: str = "r.json") -> Path:
    p = tmp_path / name
    p.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    return p


def test_help_lists_only_the_allowed_non_recipe_flags(trainer, capsys):
    opts = {s for a in trainer.build_parser()._actions for s in a.option_strings}
    assert opts == ALLOWED | {"-h", "--help"}
    with pytest.raises(SystemExit) as exc:
        trainer.parse_args(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", out)) == ALLOWED | {"--help"}


def test_a_recipe_key_is_not_a_flag(trainer):
    with pytest.raises(SystemExit):
        trainer.parse_args(["--recipe", str(ROUND1), "--run-id", "t", "--seed", "0", "--ht", "224"])


def test_every_recipe_file_validates_and_reaches_the_namespace(trainer):
    for path in (B201, ROUND1, ROUND1_NATIVE):
        args = _parse(trainer, path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert set(args.recipe) == set(raw) == set(trainer.RECIPE_SCHEMA), path.name
        assert args.recipe_sha256 == lib.recipe_sha256(args.recipe)
        assert args.recipe_file_sha256 == args.recipe_sha256  # no overrides
        assert args.recipe_path == path.relative_to(REPO).as_posix()
        assert args.md_scenes == ",".join(raw["md_scenes"])  # what the v1 builders read
        assert args.cfg_dir == (REPO / "configs").as_posix()
        for k in ("ht", "wt", "depth_resize", "mask_resize", "item_key", "multilum_pairs"):
            assert getattr(args, k) == raw[k], (path.name, k)
        assert args.hypersim_tranches == raw["hypersim_tranches"]
        assert trainer.v1.hypersim_tranches(args) == tuple(raw["hypersim_tranches"])
        assert (args.drop_cells, args.replay_scale) == ("", 1.0)


def test_the_hypersim_tranches_of_each_recipe():
    # b201 ran the code that read tranches 1 and 2 only; round 1 adds tranche 3
    want = {B201: [1, 2], ROUND1: [1, 2, 3], ROUND1_NATIVE: [1, 2, 3]}
    for path, tranches in want.items():
        assert json.loads(path.read_text(encoding="utf-8"))["hypersim_tranches"] == tranches


def test_the_hypersim_pair_exclusions_of_each_recipe_reach_the_loader_and_the_hash(trainer):
    # audit C7 per pair (2026-10-17 18:07): on in round 1; the scouts ran without it
    want = {B201: False, ROUND1: True, ROUND1_NATIVE: True}
    cfg = trainer.v1.HS_PAIR_EXCLUSIONS
    for path, on in want.items():
        args = _parse(trainer, path)
        assert args.recipe["hypersim_pair_exclusions"] is on
        assert trainer.v1.hypersim_pair_exclusions_path(args) == (cfg if on else None)
        assert (cfg in trainer.run_code_files(args)) is on


def test_the_two_round1_recipes_differ_in_exactly_objective_and_attn_weight(trainer):
    cur = json.loads(ROUND1.read_text(encoding="utf-8"))
    nat = json.loads(ROUND1_NATIVE.read_text(encoding="utf-8"))
    assert set(cur) == set(nat)
    assert {k for k in cur if cur[k] != nat[k]} == {"objective", "attn_weight"}
    assert (cur["objective"], cur["attn_weight"]) == ("v1robust", 0.0)
    assert (nat["objective"], nat["attn_weight"]) == ("v2", 1.0)
    a, b = _parse(trainer, ROUND1).recipe, _parse(trainer, ROUND1_NATIVE).recipe
    assert {k for k in a if a[k] != b[k]} == {"objective", "attn_weight"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"surprise": 1}, r"unknown key.*'surprise'"),
        ({"ht": "640"}, "'ht'"),
        ({"batch_size": True}, "'batch_size'"),
        ({"ema_decay": 1.0}, "'ema_decay'"),
        ({"objective": "v3"}, "'objective'"),
        ({"item_key": "hash"}, "'item_key'"),
        ({"ht": 600}, "multiples of 16"),
        ({"attn_weight": 0.5}, "attn_weight"),
        ({"hypersim_tranches": []}, "'hypersim_tranches'"),
        ({"hypersim_tranches": [2, 1]}, "'hypersim_tranches'"),
        ({"hypersim_tranches": [1, 1, 2]}, "'hypersim_tranches'"),
        ({"hypersim_tranches": [1, 4]}, "'hypersim_tranches'"),
        ({"hypersim_tranches": ["1", "2"]}, "'hypersim_tranches'"),
        ({"hypersim_tranches": [True, 2]}, "'hypersim_tranches'"),
        ({"hypersim_tranches": "1,2"}, "'hypersim_tranches'"),
        ({"hypersim_pair_exclusions": 1}, "'hypersim_pair_exclusions'"),
        ({"hypersim_pair_exclusions": "true"}, "'hypersim_pair_exclusions'"),
    ],
)
def test_parse_refuses_a_bad_recipe(trainer, tmp_path, change, message):
    recipe = {**json.loads(ROUND1.read_text(encoding="utf-8")), **change}
    with pytest.raises(SystemExit, match=message):
        _parse(trainer, _write(tmp_path, recipe))


def test_parse_refuses_a_recipe_missing_a_key(trainer, tmp_path):
    recipe = json.loads(ROUND1.read_text(encoding="utf-8"))
    del recipe["weight_decay"]
    with pytest.raises(SystemExit, match=r"missing key.*'weight_decay'"):
        _parse(trainer, _write(tmp_path, recipe))


def test_recipe_hash_ignores_the_files_key_order_and_layout(trainer, tmp_path):
    raw = json.loads(ROUND1.read_text(encoding="utf-8"))
    flipped = dict(reversed(list(raw.items())))
    p = tmp_path / "flipped.json"
    p.write_text(json.dumps(flipped, separators=(",", ":")), encoding="utf-8")
    assert _parse(trainer, p).recipe_sha256 == _parse(trainer, ROUND1).recipe_sha256


def test_override_applies_and_is_recorded(trainer):
    plain = _parse(trainer, ROUND1)
    args = _parse(trainer, ROUND1, "--override", "ht=224", "--override", "wt=224")
    assert (args.ht, args.wt) == (224, 224)
    assert args.recipe["ht"] == args.recipe["wt"] == 224
    assert args.recipe_overrides == ["ht=224", "wt=224"]
    assert args.recipe_file_sha256 == plain.recipe_sha256
    assert args.recipe_sha256 == lib.recipe_sha256(args.recipe) != plain.recipe_sha256
    with pytest.raises(SystemExit, match="'ht'"):
        _parse(trainer, ROUND1, "--override", "ht=big")


def test_objective_v2_is_wired(trainer, monkeypatch):
    monkeypatch.setattr(trainer.v1, "SUPPORTS_ITEM_KEY", True, raising=False)
    for args in (
        _parse(trainer, ROUND1_NATIVE),
        _parse(trainer, ROUND1_NATIVE, "--override", "attn_weight=0"),  # the ablation
        _parse(trainer, ROUND1),
    ):
        assert trainer.check_wired(args) is None


# objective dispatch
@pytest.fixture
def objective_fixtures(monkeypatch):
    """test_geowarp_v2_objective's synthetic predictions and depth batches, and
    robust_loss's wandb logging silenced (the trainer calls wandb.init(mode="disabled"))."""
    to = pytest.importorskip("tests.unit.test_geowarp_v2_objective")
    rl = pytest.importorskip("romatch.losses.robust_loss")
    monkeypatch.setattr(rl.wandb, "log", lambda *a, **k: None)
    nm = torch.zeros(2, to.IMG, to.IMG)
    nm[:, 5:20, 7:15] = 1.0
    return to, to.depth_batch(t=(3.0, -2.0, 1.0), nomatch=nm)


def _leaves(preds: dict) -> list[torch.Tensor]:
    out = [preds["matcher"][k] for k in ("warp_AB", "confidence_AB", "attn_AB_logits")]
    return out + [preds[f"refiner_{s}_AB"][k] for s in (4, 2, 1) for k in ("warp", "confidence")]


def _loss_and_grads(to, fn, accum: int = 4):
    """fn(preds) on fresh synthetic predictions, divided by accum as the loop does; the
    loss and its gradient on every prediction tensor."""
    preds = to.make_preds(offset=(0.004, -0.002), logit=0.7, prec=(2.0, 0.1, 1.5), grad=True)
    preds["matcher"]["attn_AB_logits"] = (
        torch.linspace(-2.0, 2.0, 2 * 2**4).reshape(2, 2, 2, 2, 2).requires_grad_(True)
    )
    loss = fn(preds) / accum
    return loss, torch.autograd.grad(loss, _leaves(preds), allow_unused=True)


def _recorder(trainer, core):
    state = {"cell": "hs_native", "step": 0}
    sinks = {"loss": io.StringIO(), "terms": io.StringIO()}
    rec = trainer.recording_objective(
        core, state, csv.writer(sinks["loss"]), csv.writer(sinks["terms"]), lambda: None
    )
    return rec, state, sinks


def test_build_train_objective_follows_the_recipe(trainer):
    gobj = trainer.gobj
    cur = trainer.build_train_objective(_parse(trainer, ROUND1))
    assert isinstance(cur, gobj.CurrentObjective)
    assert cur.losses.depth_interpolation_mode == "nearest"  # the recipe's loss_depth_read
    old = trainer.build_train_objective(_parse(trainer, B201))
    assert old.losses.depth_interpolation_mode == "bilinear"
    nat = trainer.build_train_objective(_parse(trainer, ROUND1_NATIVE))
    assert isinstance(nat, gobj.V2Objective)
    assert nat.cfg == gobj.ObjectiveCfg(loss_depth_read="nearest", attn_weight=1.0)
    abl = trainer.build_train_objective(
        _parse(trainer, ROUND1_NATIVE, "--override", "attn_weight=0")
    )
    assert abl.cfg.attn_weight == 0.0


@pytest.mark.parametrize("recipe", [B201, ROUND1], ids=["b201", "round1"])
def test_v1robust_loss_and_gradients_are_bit_identical_to_the_trainer_before_dispatch(
    trainer, objective_fixtures, recipe
):
    """The v1robust arm as the loop calls it now (build_train_objective, then
    recording_objective) against the trainer at 4798a99, whose loop ran
    `objective(lib.v2_corresps(preds), batch) / accum` with objective =
    train_geowarp.build_objective(args) (its recording wrapper only read the value)."""
    to, batch = objective_fixtures
    args = _parse(trainer, recipe)
    before = trainer.v1.build_objective(args)
    want, g_want = _loss_and_grads(to, lambda p: before(trainer.lib.v2_corresps(p), batch))
    rec, state, sinks = _recorder(trainer, trainer.build_train_objective(args))
    got, g_got = _loss_and_grads(to, lambda p: rec(p, batch))
    assert torch.equal(got, want)
    assert len(g_got) == len(g_want)
    for a, b in zip(g_got, g_want, strict=True):
        assert (a is None and b is None) or torch.equal(a, b)
    assert any(g is not None and float(g.abs().max()) > 0 for g in g_got)
    # the records: one loss_log row (v1's schema), one terms row per RobustLosses value
    assert state["step"] == 1
    (row,) = list(csv.reader(io.StringIO(sinks["loss"].getvalue())))
    assert row[:3] == ["1", "hs_native", f"{float(want) * 4:.5f}"]
    terms = {r[2]: float(r[3]) for r in csv.reader(io.StringIO(sinks["terms"].getvalue()))}
    for s in (16, 4, 2, 1):
        assert f"delta_regression_loss_{s}" in terms and f"delta_certainty_loss_{s}" in terms
    assert terms["total"] == pytest.approx(float(want) * 4, rel=1e-7)


def test_v2_objective_is_the_rebuilt_one_and_logs_every_term(trainer, objective_fixtures):
    to, batch = objective_fixtures
    args = _parse(trainer, ROUND1_NATIVE)
    ref = trainer.gobj.build_objective_v2(trainer.gobj.ObjectiveCfg.from_args(args))
    want, g_want = _loss_and_grads(to, lambda p: ref(p, batch)[0])
    rec, _, sinks = _recorder(trainer, trainer.build_train_objective(args))
    got, g_got = _loss_and_grads(to, lambda p: rec(p, batch))
    assert torch.equal(got, want)
    for a, b in zip(g_got, g_want, strict=True):
        assert (a is None and b is None) or torch.equal(a, b)
    assert g_got[2] is not None and float(g_got[2].abs().max()) > 0  # attention NLL trains
    rows = list(csv.reader(io.StringIO(sinks["terms"].getvalue())))
    assert {r[0] for r in rows} == {"1"} and {r[1] for r in rows} == {"hs_native"}
    names = [r[2] for r in rows]
    assert len(names) == len(set(names))
    want_terms = set(trainer.gobj.ObjectiveCfg(loss_depth_read="nearest").weights())
    assert want_terms | {"attn_valid", "valid_1", "prec_valid_1", "prec_bad_det_1", "total"} <= set(
        names
    )
    assert float(dict((r[2], r[3]) for r in rows)["total"]) == pytest.approx(float(want) * 4)


def test_objective_v2_with_attention_weight_zero_is_announced_as_an_ablation(trainer, capsys):
    trainer.print_recipe_header(_parse(trainer, ROUND1_NATIVE, "--override", "attn_weight=0"))
    assert "ABLATION" in capsys.readouterr().out
    trainer.print_recipe_header(_parse(trainer, ROUND1_NATIVE))
    trainer.print_recipe_header(_parse(trainer, ROUND1))
    assert "ABLATION" not in capsys.readouterr().out


# the stream scheme in every checkpoint
@pytest.mark.parametrize(
    ("recipe", "scheme", "pairs"),
    [
        (B201, "SCHEME", "slots24"),
        (ROUND1, "SCHEME_EPOCH", "all"),
        (ROUND1_NATIVE, "SCHEME_EPOCH", "all"),
    ],
)
def test_every_checkpoint_names_the_recipes_stream(trainer, recipe, scheme, pairs):
    smp = trainer.smp
    args = _parse(trainer, recipe)
    m = TinyRoMa()
    groups = lib.partition_params(m.named_parameters())
    opt = lib.make_optimizer(groups, dict.fromkeys(lib.PARAM_GROUPS, 1e-3), 0.0)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[], gamma=0.2)
    env = {"local_corr": "native", "torch_flags": {}, "code_sha256": {}}
    ck = trainer.checkpoint_dict(m, opt, sched, None, 1, args, env, 0)
    assert ck["sampling"] == getattr(smp, scheme)
    assert (ck["sampling_seed"], ck["sampling_multilum_pairs"]) == (0, pairs)
    assert smp.check_stream_resume(ck, 0, **trainer.v1.stream_kw(args)) is None


# Hypersim tranches: the download check before any cell is built
def _tranche_scenes(tranches) -> list[str]:
    return [
        s
        for t in tranches
        for s in json.loads(
            (REPO / "configs" / f"hypersim_train_tranche{t}.json").read_text(encoding="utf-8")
        )["scenes"]
    ]


def test_build_cells_refuses_a_tranche_scene_without_its_sentinel(trainer, tmp_path, monkeypatch):
    from training_exclusions import load_exclusions

    built = []
    monkeypatch.setattr(
        trainer.v1,
        "build_cells",
        lambda a, s: built.append(s) or ({}, {k: v for k, v in s.items() if v > 0}, {}, {}),
    )
    monkeypatch.setattr(trainer.v1, "build_train_loaders", lambda ds, a, w: {})
    argv = ("--data-root", str(tmp_path), "--override", "hypersim_tranches=[1,2]")
    args = _parse(trainer, ROUND1, *argv)
    scenes = _tranche_scenes((1, 2))
    excluded = set(load_exclusions("hypersim"))
    needed = [s for s in scenes if s not in excluded]
    assert len(needed) < len(scenes)  # ai_039_010 (tranche 2) is excluded: no sentinel needed
    with pytest.raises(SystemExit, match=rf"{len(needed)} scene\(s\) without \.downloaded"):
        trainer.build_cells(args, dict(args.shares))
    for s in needed[:-1]:
        (tmp_path / "hypersim" / s).mkdir(parents=True)
        (tmp_path / "hypersim" / s / ".downloaded").write_text("ok\n")
    with pytest.raises(SystemExit, match=rf"1 scene\(s\).*{needed[-1]}"):
        trainer.build_cells(args, dict(args.shares))
    assert not built  # refused before v1.build_cells
    (tmp_path / "hypersim" / needed[-1]).mkdir(parents=True)
    (tmp_path / "hypersim" / needed[-1] / ".downloaded").write_text("ok\n")
    trainer.build_cells(args, dict(args.shares))
    assert built == [dict(args.shares)]  # v1.build_cells gets the recipe's shares dict
    # tranche 3 needs its own scenes
    args3 = _parse(trainer, ROUND1, "--data-root", str(tmp_path))
    with pytest.raises(SystemExit, match=r"hypersim_tranches \[1, 2, 3\]"):
        trainer.build_cells(args3, dict(args3.shares))
    # F1: v1 dropped a cell whose data directory is absent and renormalised; v2 refuses
    monkeypatch.setattr(trainer.v1, "build_cells", lambda a, s: ({}, {"hs_native": 1.0}, {}, {}))
    with pytest.raises(SystemExit, match=r"missing.*replay_megadepth"):
        trainer.build_cells(args, dict(args.shares))


def test_a_bypass_flag_is_recorded_and_announced(trainer, capsys):
    # accum_steps=1 breaks the product 64 whatever micro-batch the recipe pins
    args = _parse(trainer, ROUND1, "--override", "accum_steps=1", "--allow-effective-batch")
    assert args.allow_effective_batch is True
    assert "EFFECTIVE-BATCH RULE BYPASSED" in capsys.readouterr().out
    assert _parse(trainer, ROUND1).allow_effective_batch is False


def test_parse_args_refuses_a_micro_batch_that_breaks_the_effective_batch(trainer):
    with pytest.raises(SystemExit, match="64"):
        _parse(trainer, ROUND1, "--override", "accum_steps=1")  # breaks 64 whatever the micro-batch
    with pytest.raises(SystemExit, match="64"):  # a resolution override does not switch it off
        _parse(trainer, ROUND1, "--override", "accum_steps=1", "--override", "ht=224")
    _parse(trainer, ROUND1, "--override", "batch_size=4", "--override", "accum_steps=16")
    _parse(trainer, ROUND1, "--override", "batch_size=4", "--allow-effective-batch")


def test_run_code_files_hash_every_tranche_the_recipe_reads(trainer):
    names = {p.name for p in trainer.run_code_files(_parse(trainer, ROUND1))}
    assert {"hypersim_train_tranche1.json", "hypersim_train_tranche3.json"} <= names
    b201 = {p.name for p in trainer.run_code_files(_parse(trainer, B201))}
    assert "hypersim_train_tranche2.json" in b201 and "hypersim_train_tranche3.json" not in b201


# CPU dry mode hides the GPU
def test_cpu_dry_hides_the_gpu_with_minus_one():
    to = pytest.importorskip("tests.unit.test_geowarp_v2_objective")
    if to.CLONE is None:
        pytest.skip("patched romatch clone not found")
    code = (
        "import os, sys; sys.path[:0] = sys.argv[1:3]; import train_geowarp_v2 as t; "
        "print(os.environ['CUDA_VISIBLE_DEVICES'], t.torch.cuda.is_available(), t.CPU_DRY)"
    )
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    env["GEOWARP_CPU_DRY"] = "1"
    paths = [str(to.CLONE), str(REPO / "scripts" / "training")]
    r = subprocess.run(
        [sys.executable, "-c", code, *paths], env=env, capture_output=True, text=True, timeout=600
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split()[-3:] == ["-1", "False", "True"]


def test_cuda_peak_memory_is_none_off_cuda():
    assert lib.cuda_peak_memory("cpu") is None
    assert lib.cuda_peak_memory(torch.device("cpu")) is None


def test_item_key_and_multilum_pairs_need_builders_that_read_them(trainer, monkeypatch):
    monkeypatch.setattr(trainer.v1, "SUPPORTS_ITEM_KEY", False, raising=False)
    with pytest.raises(SystemExit, match="item_key"):
        trainer.check_wired(_parse(trainer, ROUND1))
    with pytest.raises(SystemExit, match="multilum_pairs"):
        trainer.check_wired(_parse(trainer, ROUND1, "--override", "item_key=index"))
    trainer.check_wired(_parse(trainer, B201))  # index + slots24: what the builders do
    monkeypatch.delattr(trainer.v1, "SUPPORTS_ITEM_KEY")  # absent counts as False
    with pytest.raises(SystemExit, match="item_key"):
        trainer.check_wired(_parse(trainer, ROUND1))
    monkeypatch.setattr(trainer.v1, "SUPPORTS_ITEM_KEY", True, raising=False)
    args = _parse(trainer, ROUND1)
    trainer.check_wired(args)
    assert (args.item_key, args.multilum_pairs) == ("epoch", "all")


def _lrs(r: dict) -> dict:
    return lib.group_lrs(
        r["batch_size"] * r["accum_steps"],
        base_lr=r["base_lr"],
        matcher_batch=r["matcher_batch"],
        refine_batch=r["refine_batch"],
        feat_lr_mult=r["feat_lr_mult"],
        lr_mult=r["lr_mult"],
    )


# what the first round changes against the B scouts; every other key is B's
ROUND1_CHANGES = {
    "ht": 640,
    "wt": 640,
    "steps": 6000,
    "base_lr": 5e-5,
    "weight_decay": 0.0,
    "ema_decay": 0.999,
    "mask_resize": "nearest-exact",
    "epsilon_rescale": "on",
    "loss_depth_read": "nearest",
    "multilum_drift": "relabel",
    "item_key": "epoch",
    "multilum_pairs": "all",
    "hypersim_tranches": [1, 2, 3],
    "hypersim_pair_exclusions": True,
}


def test_round1_recipe_differs_from_scout_only_in_specified_fields(trainer):
    b = _parse(trainer, B201).recipe
    r1 = _parse(trainer, ROUND1).recipe
    assert {k: r1[k] for k in ROUND1_CHANGES} == ROUND1_CHANGES
    micro = {"batch_size", "accum_steps"}  # the measured H100 micro-batch is written later
    assert {k: r1[k] for k in r1 if k not in set(ROUND1_CHANGES) | micro} == {
        k: b[k] for k in b if k not in ROUND1_CHANGES and k not in micro
    }
    assert r1["batch_size"] * r1["accum_steps"] == 64
    r1n = _parse(trainer, ROUND1_NATIVE).recipe
    assert (r1n["batch_size"], r1n["accum_steps"]) == (r1["batch_size"], r1["accum_steps"])
    # per-step LR as scouted (matcher 2.5e-5, refiners 5e-5, VGG 5e-6) at batch 64
    assert _lrs(r1) == pytest.approx(_lrs(b), rel=1e-12)
    assert _lrs(r1) == pytest.approx({"matcher": 2.5e-5, "refiners": 5e-5, "features": 5e-6})
    # The two trainers share default label settings.
    dz, lfx = trainer.dz, trainer.lfx
    assert r1["depth_resize"] == dz.TRAINER_DEFAULT
    assert r1["mask_resize"] == dz.MASK_RESIZE_TRAINER_DEFAULT
    assert r1["epsilon_rescale"] == lfx.EPSILON_RESCALE_TRAINER_DEFAULT
    assert r1["loss_depth_read"] == lfx.LOSS_DEPTH_READ_TRAINER_DEFAULT
    assert r1["multilum_drift"] == lfx.MULTILUM_DRIFT_TRAINER_DEFAULT
    assert {k: b[k] for k in lfx.LEGACY} == lfx.LEGACY


# trainer: main() on CPU with a tiny model
class TinyCell(torch.utils.data.Dataset):
    """Items are pure functions of their index, as the real cells are."""

    def __init__(self, n: int, salt: int = 0):
        self.n, self.salt = n, salt

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> dict:
        g = torch.Generator().manual_seed(1000 * self.salt + i)
        im = torch.rand(2, 3, 16, 16, generator=g)
        norm = lib.imagenet_normalize(im)
        return {"im_A": norm[0], "im_B": norm[1], "target": torch.rand(2, generator=g)}


class SquaredErrorObjective:
    """Stands in for build_train_objective's objective (contract C4: (loss, terms));
    records whether each call ran with gradients (training) or without (val)."""

    def __init__(self) -> None:
        self.grad_calls: list[bool] = []

    def __call__(self, preds, batch):
        self.grad_calls.append(torch.is_grad_enabled())
        err = (preds["out"] - batch["target"]) ** 2
        loss = err.mean()
        terms = {
            "sq_x": float(err[:, 0].mean().detach()),
            "sq_y": float(err[:, 1].mean().detach()),
            "items": float(err.shape[0]),
            "total": float(loss.detach()),
        }
        return loss, terms


class PreemptedError(Exception):
    pass


@pytest.fixture
def fake_run(trainer, monkeypatch, tmp_path):
    """The trainer's main() with the romav2 model, the cells and the objective replaced
    by tiny CPU stand-ins; the loop, checkpoints, EMA, resume and logs are the real
    ones. run.objectives lists every objective build_train_objective handed out."""
    v1 = trainer.v1
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setattr(v1, "SUPPORTS_ITEM_KEY", True, raising=False)

    def setup_model(args):
        env = {"weights": "tiny", "local_corr": "native", "torch_flags": {}, "code_sha256": {}}
        return TinyRoMa(seed=1234), env, torch.device("cpu")

    def build_cells(args, cell_shares):
        dl = v1.make_train_loader(
            "hs_native", TinyCell(16), 0, batch_size=args.batch_size, seed=args.seed
        )
        return {"hs_native": dl}, {"hs_native": 1.0}, {"gate_fp": {}}

    monkeypatch.setattr(trainer, "setup_model", setup_model)
    monkeypatch.setattr(trainer, "build_cells", build_cells)
    monkeypatch.setattr(trainer, "build_val_cells", lambda args, ctx: {"hs_native": TinyCell(8, 9)})
    objectives: list[SquaredErrorObjective] = []

    def build_train_objective(args):
        objectives.append(SquaredErrorObjective())
        return objectives[-1]

    monkeypatch.setattr(trainer, "build_train_objective", build_train_objective)
    monkeypatch.setattr(trainer.lib, "forward_train", lambda model, a, b, **kw: {"out": model(a)})
    tiny = {
        **json.loads(ROUND1.read_text(encoding="utf-8")),
        "ht": 16,
        "wt": 16,
        "batch_size": 2,  # pinned: the round-1 recipe's micro-batch is the H100 value
        "accum_steps": 2,
        "steps": 4,
        "ckpt_every": 2,
        "val_batches": 1,
        "ema_decay": 0.9,
    }
    recipe = _write(tmp_path, tiny, "tiny.json")

    def run(run_id: str, *extra: str) -> int:
        argv = [
            "--recipe",
            str(recipe),
            "--run-id",
            run_id,
            "--seed",
            "3",
            "--allow-effective-batch",
        ]
        return trainer.main([*argv, "--override", "clip=0.05", *extra])

    run.recipe = recipe
    run.dir = lambda run_id: tmp_path / "runs" / "geowarp" / run_id
    run.objectives = objectives
    return run


def _load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=True)


def _loss_rows(run_dir: Path) -> list[tuple[str, str, str]]:
    with (run_dir / "loss_log.csv").open(encoding="utf-8") as fh:
        return [(r["step"], r["cell"], r["loss"]) for r in csv.DictReader(fh)]


def _csv(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh))


def test_terms_go_to_their_own_log_and_val_runs_the_training_objective(fake_run):
    assert fake_run("t") == 0
    run_dir = fake_run.dir("t")
    (obj,) = fake_run.objectives  # one objective for training and val
    # 4 steps x accum 2 with gradients; 2 val events x (EMA + raw) x 1 batch without
    assert obj.grad_calls.count(True) == 8 and obj.grad_calls.count(False) == 4
    loss = _csv(run_dir / "loss_log.csv")
    assert loss[0] == ["step", "cell", "loss", "secs"]  # v1's schema, unchanged
    terms = _csv(run_dir / "terms_log.csv")
    assert terms[0] == ["step", "cell", "term", "value"]
    by_step: dict[str, dict[str, str]] = {}
    for step, cell, term, value in terms[1:]:
        assert cell == "hs_native"
        by_step.setdefault(step, {})[term] = value
    assert list(by_step) == [r[0] for r in loss[1:]] == [str(i) for i in range(1, 9)]
    for (step, _, value, _), t in zip(loss[1:], by_step.values(), strict=True):
        assert set(t) == {"sq_x", "sq_y", "items", "total"}
        assert float(t["total"]) == pytest.approx(float(value), abs=1e-5), step
        assert t["items"] == "2"


def test_epoch_keyed_checkpoints_name_the_epoch_scheme_and_resume_refuses_another(
    trainer, fake_run
):
    smp = trainer.smp
    with pytest.raises(PreemptedError):
        _preempt_after_step_2(fake_run, "s")
    ck_path = fake_run.dir("s") / "ckpt_step000002.pt"
    ck = _load(ck_path)
    assert ck["sampling"] == smp.SCHEME_EPOCH  # the tiny recipe is round 1's: item_key epoch
    assert (ck["sampling_seed"], ck["sampling_multilum_pairs"]) == (3, "all")
    # a checkpoint of the same recipe written under the index scheme (the trainer before
    # this fix wrote it for every recipe) cannot be continued by an epoch-keyed launch
    torch.save({**ck, "sampling": smp.SCHEME}, ck_path)
    with pytest.raises(SystemExit, match="sampling scheme"):
        fake_run("s", "--resume")
    torch.save({**ck, "sampling_multilum_pairs": "slots24"}, ck_path)
    with pytest.raises(SystemExit, match="multilum pairs"):
        fake_run("s", "--resume")
    torch.save(ck, ck_path)
    assert fake_run("s", "--resume") == 0


def test_header_names_the_recipe_and_every_checkpoint_carries_it(trainer, fake_run, capsys):
    assert fake_run("a") == 0
    out = capsys.readouterr().out
    args = _parse(trainer, fake_run.recipe, "--override", "clip=0.05", "--allow-effective-batch")
    assert f"recipe {fake_run.recipe.resolve().as_posix()} sha256 {args.recipe_sha256}" in out
    assert f"file sha256 {args.recipe_file_sha256}" in out and "clip=0.05" in out
    assert f"recipe json {lib.canonical_json(args.recipe)}" in out
    run_dir = fake_run.dir("a")
    ckpts = sorted(run_dir.glob("ckpt_step*.pt"))
    assert [p.name for p in ckpts] == ["ckpt_step000002.pt", "ckpt_step000004.pt"]
    for p in ckpts:
        ck = _load(p)
        assert ck["recipe"] == args.recipe
        assert ck["recipe_sha256"] == args.recipe_sha256 == lib.recipe_sha256(ck["recipe"])
        assert ck["recipe_file_sha256"] == args.recipe_file_sha256
        assert ck["recipe_overrides"] == ["clip=0.05"]
        assert ck["model_kind"] == "ema" and ck["ema_decay"] == 0.9
        assert ck["train_res"] == [16, 16]
        lib.load_v2_weights(TinyRoMa(seed=5), ck)  # what the probe does
    assert "optimizer" not in _load(ckpts[0]) and "ema" not in _load(ckpts[0])  # slimmed
    assert (run_dir / "TRAIN_DONE").is_file()
    with (run_dir / "val_log.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["step"] for r in rows] == ["2", "4"]
    assert all(r["val_loss"] and r["val_loss_raw"] for r in rows)


def test_resume_with_a_changed_recipe_refuses(fake_run):
    with pytest.raises(PreemptedError):
        _preempt_after_step_2(fake_run, "b")
    with pytest.raises(SystemExit, match="refusing to resume"):
        fake_run("b", "--resume", "--override", "ema_decay=0.99")
    with pytest.raises(SystemExit, match="refusing to resume"):
        fake_run("b", "--resume", "--override", "steps=6")


def _preempt_after_step_2(fake_run, run_id: str) -> None:
    lib_mod = sys.modules["geowarp_v2_lib"]
    real = lib_mod.save_atomic
    fired = []

    def save_then_stop(obj, path):
        real(obj, path)
        if obj.get("step") == 2 and not fired:
            fired.append(path)
            raise PreemptedError(path)

    lib_mod.save_atomic = save_then_stop
    try:
        fake_run(run_id)
    finally:
        lib_mod.save_atomic = real


def test_a_resumed_run_ends_bit_identical_to_the_uninterrupted_one(fake_run):
    assert fake_run("whole") == 0
    with pytest.raises(PreemptedError):
        _preempt_after_step_2(fake_run, "split")
    assert not (fake_run.dir("split") / "TRAIN_DONE").exists()
    assert fake_run("split", "--resume") == 0
    a = _load(fake_run.dir("whole") / "ckpt_step000004.pt")
    b = _load(fake_run.dir("split") / "ckpt_step000004.pt")
    for key in ("model", "model_raw"):
        assert set(a[key]) == set(b[key])
        for k in a[key]:
            assert torch.equal(a[key][k], b[key][k]), (key, k)
    assert a["ema"]["updates"] == b["ema"]["updates"] == 4
    for k in a["ema"]["shadow"]:
        assert torch.equal(a["ema"]["shadow"][k], b["ema"]["shadow"][k]), k
    for i, sa in a["optimizer"]["state"].items():
        for name, t in sa.items():
            assert torch.equal(t, b["optimizer"]["state"][i][name]), (i, name)
    assert _loss_rows(fake_run.dir("whole")) == _loss_rows(fake_run.dir("split"))
    whole, split = (_csv(fake_run.dir(r) / "terms_log.csv") for r in ("whole", "split"))
    assert whole == split and len(whole) == 1 + 8 * 4
    assert a["recipe_sha256"] == b["recipe_sha256"]
    assert a["sampling"] == b["sampling"] == sys.modules["sampling"].SCHEME_EPOCH
