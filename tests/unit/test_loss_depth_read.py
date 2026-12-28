"""The loss's depth read.

romatch's RobustLosses stores ``depth_interpolation_mode`` but its forward never passes
it to get_gt_warp (robust_loss.py, the get_gt_warp call), so every label was built with
a bilinear depth read even when the maps were resized nearest-exact. The GeoWarp clone
patch scripts/training/romatch_geowarp_loss_depth_read.patch passes it through; the
trainers build the objective with ``--loss-depth-read`` (default nearest, measured in
runs/gt_audit/loss_read) and refuse a clone without the patch. CPU only.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
# the patched RoMa clone first: the installed upstream romatch lacks both GeoWarp patches
sys.path.insert(0, str(ROOT / "external" / "clones" / "roma_v1"))

torch = pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("romatch", reason="romatch not installed")
pytest.importorskip("h5py", reason="h5py not installed")

import romatch.losses.robust_loss as rl  # noqa: E402

v1 = pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")


def _batch_and_corresps(h: int = 4):
    r = 4 * h
    batch = {
        "im_A_depth": torch.full((1, r, r), 2.0),
        "im_B_depth": torch.full((1, r, r), 2.0),
        "T_1to2": torch.eye(4)[None],
        "K1": torch.tensor([[[20.0, 0, r / 2], [0, 20.0, r / 2], [0, 0, 1]]]),
        "K2": torch.tensor([[[20.0, 0, r / 2], [0, 20.0, r / 2], [0, 0, 1]]]),
    }
    corresps = {16: {"certainty": torch.zeros(1, 1, h, h), "flow": torch.zeros(1, 2, h, h)}}
    return batch, corresps


@pytest.mark.parametrize("mode", ["bilinear", "nearest"])
def test_the_patched_loss_reads_depth_with_its_own_mode(monkeypatch, mode):
    seen = []
    real = rl.get_gt_warp

    def spy(*a, **k):
        seen.append(k.get("depth_interpolation_mode", "bilinear (default)"))
        return real(*a, **k)

    monkeypatch.setattr(rl, "get_gt_warp", spy)
    monkeypatch.setattr(rl.wandb, "log", lambda *a, **k: None)
    loss = rl.RobustLosses(
        ce_weight=0.01, local_dist={1: 4, 2: 4, 4: 8, 8: 8}, local_largest_scale=8,
        depth_interpolation_mode=mode, alpha=0.5, c=1e-4,
    )  # fmt: skip
    batch, corresps = _batch_and_corresps()
    assert torch.isfinite(loss(corresps, batch))
    assert seen == [mode]


def test_the_trainer_refuses_a_romatch_without_the_patches():
    assert v1.missing_romatch_patches(rl.RobustLosses) == []

    class Unpatched:
        def forward(self, corresps, batch):  # upstream: no nomatch_B, mode not passed
            return None

    missing = v1.missing_romatch_patches(Unpatched)
    assert len(missing) == 2 and any("loss_depth_read" in m for m in missing)


def test_both_trainers_build_the_objective_from_the_flag():
    v2 = pytest.importorskip("train_geowarp_v2", reason="trainer needs the patched RoMa clone")
    # v2 takes the read from its recipe; the round-1 recipe has the fix
    v2_argv = ["--recipe", str(ROOT / "configs" / "recipes" / "v2_round1_current.json")]
    v2_argv += ["--run-id", "t", "--seed", "0"]
    cases = (
        (v1, [], ["--loss-depth-read", "bilinear"]),
        (v2, v2_argv, [*v2_argv, "--override", "loss_depth_read=bilinear"]),
    )
    for trainer, fixed, legacy in cases:
        args = trainer.parse_args(fixed)
        assert args.loss_depth_read == "nearest"
        assert trainer.build_objective(args).depth_interpolation_mode == "nearest"
        old = trainer.parse_args(legacy)
        assert trainer.build_objective(old).depth_interpolation_mode == "bilinear"
    # v1 and v2 keep one loss configuration apart from the read
    a, b = v1.build_objective(v1.parse_args([])), v2.build_objective(v2.parse_args(v2_argv))
    for k in ("ce_weight", "local_dist", "local_largest_scale", "alpha", "c"):
        assert getattr(a, k) == getattr(b, k), k


def test_a_checkpoint_before_the_flag_counts_as_bilinear_on_resume():
    args = v1.parse_args([])
    with pytest.raises(SystemExit, match="loss_depth_read bilinear -> nearest"):
        v1.lfx.check_resume({"label_fixes": {"mask_resize": "nearest-exact"}}, args)


def test_the_patch_files_are_hashed_into_every_checkpoint():
    names = {p.name for p in v1.run_code_files(ROOT / "configs")}
    assert {f for f, _ in v1.ROMATCH_PATCHES.values()} <= names
    assert "robust_loss.py" in names  # and the patched file itself, from the clone
