"""Tests for scripts/geowarp_probe_guards.py: the sidecar, the failure budget and
the header guard shared by geowarp_probe.py and geowarp_probe_v2.py.

CPU-only: synthetic CSVs, tiny PNGs, a stub matcher; no model.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import geowarp_probe_guards as g

FIELDS = ["pair_id", "run", "disp_med_conf", "secs"]
KEYS = ("backbone", "checkpoint", "model_sha256", "setting", "model_kind")
META = {
    "backbone": "romav2_2.0.1",
    "checkpoint": "ck.pt",
    "model_sha256": "abc",
    "setting": {"H_lr": 560},
    "model_kind": "raw",
}


def _stats(warp, cert):
    return {"disp_med_conf": float(warp.mean())}


def _tasks(tmp_path: Path, n: int) -> list[dict]:
    p = tmp_path / "im.png"
    Image.new("RGB", (4, 4)).save(p)
    return [{"pair_id": f"p{i}", "run": "r", "_in": p, "_out": p} for i in range(n)]


def _ids(csv_path: Path) -> list[str]:
    with csv_path.open(newline="", encoding="utf-8") as fh:
        return [r["pair_id"] for r in csv.DictReader(fh)]


def _score(match, tasks, out, max_fail=0):
    g.score_pairs(match, tasks, out, max_fail, fields=FIELDS, stats_fn=_stats)


def _ok(im_a, im_b):
    return torch.ones(1), torch.ones(1)


# sidecar
def test_new_csv_writes_sidecar(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    g.check_meta(out, META, KEYS)
    assert json.loads(g.sidecar_path(out).read_text()) == META


def test_same_setup_is_accepted(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    g.check_meta(out, META, KEYS)
    _score(_ok, _tasks(tmp_path, 2), out)
    g.check_meta(out, dict(META, torch="other version"), KEYS)  # unpinned key ignored


def test_different_weights_hash_refused(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    g.check_meta(out, META, KEYS)
    _score(_ok, _tasks(tmp_path, 2), out)
    with pytest.raises(SystemExit, match="model_sha256"):
        g.check_meta(out, dict(META, model_sha256="def"), KEYS)


def test_different_setting_and_kind_refused(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    g.check_meta(out, META, KEYS)
    _score(_ok, _tasks(tmp_path, 2), out)
    with pytest.raises(SystemExit, match="setting"):
        g.check_meta(out, dict(META, setting={"H_lr": 640}), KEYS)
    with pytest.raises(SystemExit, match="model_kind"):
        g.check_meta(out, dict(META, model_kind="ema"), KEYS)


def test_rows_without_sidecar_refused(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    _score(_ok, _tasks(tmp_path, 2), out)
    with pytest.raises(SystemExit, match=r"no probe_scores_t\.meta\.json"):
        g.check_meta(out, META, KEYS)


def test_old_sidecar_without_model_kind_accepted_for_raw_only(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    old = {k: v for k, v in META.items() if k != "model_kind"}
    g.sidecar_path(out).write_text(json.dumps(old))
    _score(_ok, _tasks(tmp_path, 2), out)
    g.check_meta(out, META, KEYS)  # raw: unchanged tag still accepted
    with pytest.raises(SystemExit, match="model_kind"):
        g.check_meta(out, dict(META, model_kind="ema"), KEYS)


def test_sidecar_rewritten_when_csv_has_no_rows(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    g.check_meta(out, META, KEYS)
    out.write_text("")  # the crashed-at-start case: sidecar from the dead run, no rows
    g.check_meta(out, dict(META, model_sha256="def"), KEYS)
    assert json.loads(g.sidecar_path(out).read_text())["model_sha256"] == "def"


# header guard
def test_zero_byte_csv_is_new_and_header_flushed(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    out.write_text("")
    assert g.prepare_scores_csv(out, FIELDS) == set()
    assert out.read_text(encoding="utf-8").splitlines() == [",".join(FIELDS)]


def test_headerless_csv_is_new_and_kept_aside(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    out.write_text("p0,r,1.0,0.1\n", encoding="utf-8")
    assert g.prepare_scores_csv(out, FIELDS) == set()
    assert out.read_text(encoding="utf-8").splitlines() == [",".join(FIELDS)]
    assert (tmp_path / "probe_scores_t.csv.headerless").read_text() == "p0,r,1.0,0.1\n"
    assert not g.csv_has_rows(out)


def test_header_is_on_disk_before_the_first_pair_is_scored(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    seen = []

    def match(im_a, im_b):
        seen.append(out.read_text(encoding="utf-8"))
        return torch.ones(1), torch.ones(1)

    _score(match, _tasks(tmp_path, 1), out)
    assert [s.splitlines() for s in seen] == [[",".join(FIELDS)]]


def test_resume_skips_done_pairs(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    tasks = _tasks(tmp_path, 3)
    _score(_ok, tasks[:2], out)
    _score(_ok, tasks, out)
    assert _ids(out) == ["p0", "p1", "p2"]


# failure budget
def _flaky(bad: set[int]):
    state = {"i": -1}

    def match(im_a, im_b):
        state["i"] += 1
        if state["i"] in bad:
            raise RuntimeError("boom")
        return torch.ones(1), torch.ones(1)

    return match


def test_default_budget_aborts_on_first_failure(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    with pytest.raises(SystemExit, match="max-fail 0"):
        _score(_flaky({1}), _tasks(tmp_path, 3), out)
    assert _ids(out) == ["p0"]  # the pair before the failure is on disk


def test_budget_allows_up_to_max_fail(tmp_path):
    out = tmp_path / "probe_scores_t.csv"
    _score(_flaky({1}), _tasks(tmp_path, 3), out, max_fail=1)
    assert _ids(out) == ["p0", "p2"]
    out2 = tmp_path / "probe_scores_u.csv"
    with pytest.raises(SystemExit):
        _score(_flaky({0, 1}), _tasks(tmp_path, 3), out2, max_fail=1)


# CLI defaults of both probes
def test_both_probes_default_max_fail_zero_and_use_the_guards():
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    for name in ("geowarp_probe.py", "geowarp_probe_v2.py"):
        src = (scripts / name).read_text(encoding="utf-8")
        assert '"--max-fail", type=int, default=0' in src, name
        assert "guards.check_meta" in src and "guards.score_pairs" in src, name
