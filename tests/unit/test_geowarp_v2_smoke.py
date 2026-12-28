"""The RoMa v2 trainer smoke (scripts/training/train_geowarp_v2_smoke.py) on the recipe
CLI: it reads a recipe file plus --override exactly as the trainer does and
keeps only the parity and gradient checks (VRAM and timing are the trainer's own now);
--cpu-dry hides the GPU with CUDA_VISIBLE_DEVICES=-1 (an empty value deletes the
variable on Windows). CPU only, no romav2 model.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
TRAINING = REPO / "scripts" / "training"
sys.path.insert(0, str(TRAINING))
RECIPES = REPO / "configs" / "recipes"


@pytest.fixture(scope="module")
def smoke():
    to = pytest.importorskip("tests.unit.test_geowarp_v2_objective")
    if to.CLONE is None:
        pytest.skip("patched romatch clone not found")
    pytest.importorskip("train_geowarp_v2", reason="trainer needs the patched RoMa clone")
    import train_geowarp_v2_smoke as s

    return s


def test_the_smoke_reads_the_recipe_as_the_trainer_does(smoke, monkeypatch, tmp_path):
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    recipe = RECIPES / "v2_round1_native.json"
    argv = ["--recipe", str(recipe), "--override", "ht=224", "--override", "wt=224", "--cpu-dry"]
    a, targs = smoke.parse_args(argv)
    assert (targs.ht, targs.wt, targs.objective, targs.attn_weight) == (224, 224, "v2", 1.0)
    assert targs.recipe_overrides == ["ht=224", "wt=224"]
    assert targs.recipe_path == "configs/recipes/v2_round1_native.json"
    assert targs.cpu_dry is True and targs.run_id == "geowarp_v2_smoke"
    assert Path(a.out_dir) == tmp_path / "geowarp_v2_smoke"
    a, targs = smoke.parse_args(["--recipe", str(RECIPES / "b201_scout.json")])
    assert (targs.ht, targs.objective, targs.cpu_dry) == (560, "v1robust", False)
    with pytest.raises(SystemExit):  # a recipe key is not a smoke flag
        smoke.parse_args(["--recipe", str(recipe), "--ht", "224"])


def test_the_smoke_keeps_only_parity_and_gradient_checks(smoke, capsys):
    with pytest.raises(SystemExit) as exc:
        smoke.build_parser().parse_args(["--help"])
    assert exc.value.code == 0
    flags = set(re.findall(r"(?<![\w-])--[a-z][a-z0-9-]*", capsys.readouterr().out))
    for old in ("--res", "--mb", "--accum", "--time-steps", "--watch-steps", "--shares"):
        assert old not in flags, old
    assert {"--recipe", "--override", "--cpu-dry", "--synthetic", "--only"} <= flags
    assert smoke.build_parser().parse_args(["--recipe", "r"]).only == "0,1,2"


def test_cpu_dry_hides_the_gpu_with_minus_one(smoke):
    code = (
        "import os, sys; sys.path.insert(0, sys.argv[1]); sys.argv[1:] = ['--cpu-dry']; "
        "import train_geowarp_v2_smoke as s; "
        "print(os.environ['CUDA_VISIBLE_DEVICES'], s.torch.cuda.is_available())"
    )
    env = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    r = subprocess.run(
        [sys.executable, "-c", code, str(TRAINING)],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split()[-2:] == ["-1", "False"]
