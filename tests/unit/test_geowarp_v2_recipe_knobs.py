"""Test group-wise gradient clipping and the choice of trainable weights.

With joint clipping the matcher can dominate the gradient norm and suppress
updates of the refiners and VGG features."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "training"))

import geowarp_v2_lib as lib  # noqa: E402

CLIP = 0.01


class TinyRoMa(nn.Module):
    """Same top-level names as RoMaV2: f (frozen DINOv3), matcher, refiners,
    refiner_features."""

    def __init__(self):
        super().__init__()
        self.f = nn.Linear(3, 3)
        self.f.requires_grad_(False)
        self.matcher = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 2))
        self.refiners = nn.ModuleDict({"4": nn.Linear(4, 2), "2": nn.Linear(4, 2)})
        self.refiner_features = nn.Conv2d(3, 4, 1)


def dominated_groups():
    """A large matcher gradient (norm 400) next to a small refiner gradient
    (norm 0.004 < CLIP) and an empty features group."""
    big = nn.Parameter(torch.zeros(1600))
    small = nn.Parameter(torch.zeros(4))
    big.grad = torch.full((1600,), 10.0)
    small.grad = torch.full((4,), 0.002)
    return {"matcher": [("matcher.w", big)], "refiners": [("refiners.w", small)], "features": []}


# clipping
def test_per_group_clip_leaves_a_small_group_unscaled():
    groups = dominated_groups()
    small_before = groups["refiners"][0][1].grad.clone()
    post, clipped = lib.clip_grads(groups, CLIP, "per-group")
    assert torch.equal(groups["refiners"][0][1].grad, small_before)
    assert post["refiners"] == pytest.approx(0.004, rel=1e-5)
    assert post["matcher"] == pytest.approx(CLIP, rel=1e-4)
    assert post["features"] == 0.0
    assert clipped


def test_joint_clip_scales_both_groups_by_one_factor():
    groups = dominated_groups()
    post, clipped = lib.clip_grads(groups, CLIP, "joint")
    assert post["total"] == pytest.approx(CLIP, rel=1e-4)
    factor = post["matcher"] / 400.0
    assert post["refiners"] == pytest.approx(0.004 * factor, rel=1e-3)
    assert post["refiners"] < 1e-6  # the small group is starved, the pilot's failure
    assert clipped


def test_clip_reports_not_clipped_below_threshold():
    groups = dominated_groups()
    groups["matcher"][0][1].grad.fill_(1e-6)
    for mode in lib.CLIP_MODES:
        _, clipped = lib.clip_grads(groups, CLIP, mode)
        assert not clipped


def test_unknown_clip_mode_raises():
    with pytest.raises(ValueError):
        lib.clip_grads(dominated_groups(), CLIP, "global")


# trainable
def test_refiners_mode_freezes_the_matcher_and_keeps_it_out_of_the_optimizer():
    m = TinyRoMa()
    n = lib.apply_trainable(m, "refiners")
    assert n == sum(p.numel() for p in m.matcher.parameters())
    assert all(not p.requires_grad for p in m.matcher.parameters())
    assert all(p.requires_grad for p in m.refiners.parameters())
    assert all(p.requires_grad for p in m.refiner_features.parameters())
    groups = lib.partition_params(m.named_parameters())
    assert groups["matcher"] == []
    pg = lib.optimizer_param_groups(groups, {"matcher": 1e-5, "refiners": 5e-5, "features": 5e-6})
    assert [g["name"] for g in pg] == ["refiners", "features"]  # no empty group
    opt = torch.optim.AdamW(pg)
    in_opt = {id(p) for g in opt.param_groups for p in g["params"]}
    assert not in_opt & {id(p) for p in m.matcher.parameters()}


def test_full_mode_trains_all_three_groups():
    m = TinyRoMa()
    assert lib.apply_trainable(m, "full") == 0
    pg = lib.optimizer_param_groups(
        lib.partition_params(m.named_parameters()),
        {"matcher": 1e-5, "refiners": 5e-5, "features": 5e-6},
    )
    assert [g["name"] for g in pg] == ["matcher", "refiners", "features"]


def test_refiners_mode_still_checkpoints_the_unchanged_matcher():
    m = TinyRoMa()
    before = {k: v.clone() for k, v in m.matcher.state_dict().items()}
    lib.apply_trainable(m, "refiners")
    sd = lib.strip_excluded(m.state_dict())
    for k, v in before.items():
        assert torch.equal(sd[f"matcher.{k}"], v)


def test_unknown_trainable_raises():
    with pytest.raises(ValueError):
        lib.apply_trainable(TinyRoMa(), "matcher")


# update ratio
def test_update_ratio_is_step_norm_over_weight_norm_per_group():
    groups = dominated_groups()
    big, small = groups["matcher"][0][1], groups["refiners"][0][1]
    with torch.no_grad():
        big.fill_(2.0)  # |p| = 2 * 40 = 80
        small.fill_(1.0)  # |p| = 2
    before = lib.snapshot_params(groups)
    with torch.no_grad():
        big.add_(0.001)  # |dp| = 0.001 * 40 = 0.04
        small.sub_(0.5)  # |dp| = 0.5 * 2 = 1
    ratio = lib.group_update_ratios(groups, before)
    assert ratio["matcher"] == pytest.approx(0.04 / 80, rel=1e-4)
    assert ratio["refiners"] == pytest.approx(0.5, rel=1e-6)
    assert ratio["features"] != ratio["features"]  # empty group: NaN, not 0


def test_snapshot_is_a_copy_not_a_view():
    groups = dominated_groups()
    before = lib.snapshot_params(groups)
    with torch.no_grad():
        groups["refiners"][0][1].add_(1.0)
    assert torch.equal(before["refiners"][0], torch.zeros(4))


# lr multiplier, logged update ratio
def test_lr_mult_scales_all_three_groups_together():
    base = lib.group_lrs(8)
    x4 = lib.group_lrs(8, lr_mult=4.0)
    for g in lib.PARAM_GROUPS:
        assert x4[g] == pytest.approx(4.0 * base[g], rel=1e-12)
    # --feat-lr-mult still applies on top of the scaled refiner LR
    assert x4["features"] == pytest.approx(0.1 * x4["refiners"], rel=1e-12)
    assert x4["refiners"] == pytest.approx(4 * 4e-4 * 8 / 64, rel=1e-12)


def _toy_group(value=1.0, grad=0.5, n=4):
    p = nn.Parameter(torch.full((n,), value))
    p.grad = torch.full((n,), grad)
    return {"matcher": [("matcher.w", p)], "refiners": [], "features": []}, p


def test_update_ratio_is_measured_on_a_logging_step():
    groups, p = _toy_group()
    opt = torch.optim.SGD([p], lr=0.1)
    ratio = lib.step_with_update_ratio(opt, groups, measure=True)
    # SGD: |dp| = 0.1 * 0.5 * 2 = 0.1, |p_before| = 1 * 2 = 2
    assert ratio["matcher"] == pytest.approx(0.05, rel=1e-6)
    assert torch.allclose(p.detach(), torch.full((4,), 0.95))
    cells = lib.update_ratio_cells(ratio)
    assert len(cells) == len(lib.PARAM_GROUPS)
    assert float(cells[0]) == pytest.approx(0.05, rel=1e-5)
    assert cells[1] == "nan"  # empty group on a logging step: measured, nothing there


def test_update_ratio_is_empty_and_copy_free_on_other_steps(monkeypatch):
    groups, p = _toy_group()
    opt = torch.optim.SGD([p], lr=0.1)

    def no_copy(_groups):
        raise AssertionError("snapshot taken on a non-logging step")

    monkeypatch.setattr(lib, "snapshot_params", no_copy)
    assert lib.step_with_update_ratio(opt, groups, measure=False) is None
    assert torch.allclose(p.detach(), torch.full((4,), 0.95))  # still stepped
    assert lib.update_ratio_cells(None) == [""] * len(lib.PARAM_GROUPS)
    assert [lib.update_ratio_due(s, 10) for s in (1, 9, 10, 11, 20)] == [
        False,
        False,
        True,
        False,
        True,
    ]
    assert not lib.update_ratio_due(10, 0)  # 0 = never
