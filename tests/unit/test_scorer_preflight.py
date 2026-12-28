"""Check the scorer's checkpoint, head and evaluation sidecar using synthetic inputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gconbench.metrics import geometry_scorer as gs
from gconbench.metrics.geowarp_v2 import CKPT_ENV, SHA_ENV
from gconbench.scorer import maps as M  # noqa: N812
from gconbench.scorer.head import HeadConfig, ScorerHead, save_head
from gconbench.utils.hashing import sha256_file

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import scorer_preflight as pf  # noqa: E402

# stand-ins (no checkpoint, no worker)
_RECORD = {
    "metric": "geometry_scorer",
    "checkpoint": "geowarp/x/ckpt_step009000.pt",
    "weights_sha256": "a" * 64,
    "matcher": "romav2_201_ft_x_s009000_aaaaaaaaaaaaaaaa_r640",
    "head": "scorer/final/head.pt",
    "head_sha256": "b" * 64,
}


def _stand_in(monkeypatch, value: float, skipped: bool = False, raises: bool = False):
    closed: list[bool] = []
    result = SimpleNamespace(value=value, skipped=skipped, skip_reason="device cpu unsupported")

    def score(pair):
        if raises:
            raise gs.GeometryScorerUnavailableError("RuntimeError: romav2 worker died")
        return result

    monkeypatch.setattr(
        pf, "resolve_setup", lambda: (SimpleNamespace(record=lambda: dict(_RECORD)), None)
    )
    monkeypatch.setattr(pf, "read_manifest", lambda path: iter([SimpleNamespace(pair_id="abc123")]))
    monkeypatch.setattr(
        pf, "GeometryScorer", lambda: SimpleNamespace(close=lambda: closed.append(True))
    )
    monkeypatch.setattr(pf, "IsolatedMetric", lambda metric: score)
    return closed


@pytest.mark.parametrize(("value", "finite"), [(1.234567, "True"), (float("nan"), "False")])
def test_the_preflight_names_the_pair_and_prints_no_value(monkeypatch, capsys, value, finite):
    closed = _stand_in(monkeypatch, value)
    assert pf.main(["--manifest", "runs/x/manifest.jsonl", "--tag", "t1"]) == 0
    got = capsys.readouterr()
    assert json.loads(got.out) == {**_RECORD, "tag": "t1"}  # the sidecar the wrapper writes
    assert got.err.strip() == f"preflight: abc123 scored, value finite: {finite}"
    assert "1.234567" not in got.err and "nan" not in got.err.lower()
    assert closed == [True]  # the worker is released


def test_a_skipped_or_failing_first_pair_fails_the_preflight(monkeypatch, capsys):
    _stand_in(monkeypatch, float("nan"), skipped=True)
    assert pf.main(["--manifest", "runs/x/manifest.jsonl"]) == 1
    got = capsys.readouterr()
    assert "skipped: device cpu unsupported" in got.err and got.out == ""
    closed = _stand_in(monkeypatch, 0.5, raises=True)
    assert pf.main(["--manifest", "runs/x/manifest.jsonl"]) == 1
    got = capsys.readouterr()
    assert "first pair abc123 failed" in got.err and got.out == ""
    assert closed == [True]


def test_without_a_manifest_only_the_pins_are_checked(monkeypatch, capsys):
    _stand_in(monkeypatch, 0.5)
    assert pf.main([]) == 0
    got = capsys.readouterr()
    assert json.loads(got.out) == _RECORD and got.err == ""


# the sidecar of an existing eval file
def test_sidecar_check(tmp_path):
    want = {**_RECORD, "tag": "t1"}
    csv = tmp_path / "eval_scorer_t1.csv"
    assert pf.check_sidecar(csv, want) is None  # nothing exists yet: a fresh file
    for leftover in (csv, Path(str(csv) + ".attempts")):
        leftover.write_text("x\n", encoding="utf-8")
        assert "cannot be attributed" in pf.check_sidecar(csv, want)
        leftover.unlink()
    side = pf.sidecar_of(csv)
    # as PowerShell 5.1 writes it (a BOM), with the manifest record added later
    side.write_text(json.dumps({**want, "manifest_records": [{"rows": 3}]}), encoding="utf-8-sig")
    csv.write_text("x\n", encoding="utf-8")
    assert pf.check_sidecar(csv, want) is None
    for key, other in (
        ("head_sha256", "c" * 64),
        ("weights_sha256", "d" * 64),
        ("matcher", "m"),
        ("tag", "t2"),
    ):
        why = pf.check_sidecar(csv, {**want, key: other})
        assert why is not None and key in why


def test_a_refused_sidecar_fails_the_preflight(monkeypatch, capsys, tmp_path):
    _stand_in(monkeypatch, 0.5)
    csv = tmp_path / "eval_scorer_t1.csv"
    csv.write_text("x\n", encoding="utf-8")
    assert pf.main(["--csv", str(csv), "--tag", "t1"]) == 1
    got = capsys.readouterr()
    assert "refused" in got.err and got.out == ""


# the real pins on fake files (CPU, no worker)
@pytest.fixture
def tag_registry():
    matchers, infos = dict(M.MATCHERS), dict(M.V2_INFO)
    yield
    M.MATCHERS.clear()
    M.MATCHERS.update(matchers)
    M.V2_INFO.clear()
    M.V2_INFO.update(infos)


@pytest.fixture
def fake_pins(tmp_path, monkeypatch, tag_registry):
    model = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    ckpt = tmp_path / "ckpt_step009000.pt"
    torch.save(
        {
            "model": model,
            "model_kind": "ema",
            "steps": 9000,
            "run_id": "geowarp_v2_test_s3",
            "base": M.ROMAV2_BASE_TAG,
            "base_sha256": M.ROMAV2_BASE_SHA256,
            "train_res": [640, 640],
        },
        ckpt,
    )
    wsha = M.state_dict_sha256(model)
    tag = M.v2_finetune_tag(wsha, "geowarp_v2_test_s3", 9000)
    head = tmp_path / "head.pt"
    save_head(head, ScorerHead(HeadConfig(widths=(8, 16, 16, 24, 32), arm="AB")), matcher=tag)
    monkeypatch.setenv(CKPT_ENV, str(ckpt))
    monkeypatch.setenv(SHA_ENV, wsha)
    monkeypatch.setenv(gs.HEAD_ENV, str(head))
    monkeypatch.setenv(gs.HEAD_SHA_ENV, sha256_file(head))
    return SimpleNamespace(ckpt=ckpt, wsha=wsha, tag=tag, head=head, hsha=sha256_file(head))


def test_the_cpu_preflight_on_real_pins_prints_the_sidecar(fake_pins, capsys):
    assert pf.main(["--tag", "t1"]) == 0
    got = capsys.readouterr()
    assert json.loads(got.out) == {
        "metric": "geometry_scorer",
        "checkpoint": str(fake_pins.ckpt),
        "weights_sha256": fake_pins.wsha,
        "matcher": fake_pins.tag,
        "head": str(fake_pins.head),
        "head_sha256": fake_pins.hsha,
        "tag": "t1",
    }


@pytest.mark.parametrize(
    ("env", "value", "match"),
    [
        (gs.HEAD_SHA_ENV, "0" * 64, "head sha256 mismatch"),
        (gs.HEAD_ENV, None, "GCONBENCH_SCORER_HEAD is not set"),
        (SHA_ENV, "0" * 64, "weights sha256 mismatch"),
    ],
)
def test_the_cpu_preflight_refuses_a_bad_pin(fake_pins, monkeypatch, capsys, env, value, match):
    if value is None:
        monkeypatch.delenv(env)
    else:
        monkeypatch.setenv(env, value)
    assert pf.main([]) == 1
    got = capsys.readouterr()
    assert match in got.err and got.out == ""


def test_the_cpu_preflight_refuses_a_head_of_another_tag(fake_pins, monkeypatch, tmp_path, capsys):
    other = tmp_path / "raw_head.pt"
    save_head(other, ScorerHead(HeadConfig(widths=(8, 16, 16, 24, 32))), matcher=M.V2_RAW_TAG)
    monkeypatch.setenv(gs.HEAD_ENV, str(other))
    monkeypatch.setenv(gs.HEAD_SHA_ENV, sha256_file(other))
    assert pf.main([]) == 1
    assert M.V2_RAW_TAG in capsys.readouterr().err
