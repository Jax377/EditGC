"""geowarp_select guards: duplicated pair_ids in any probe CSV are refused, and a
step whose checkpoint file is absent is dropped from the candidates with a notice.

CPU-only, synthetic probe_scores csvs in a temp runs root (the table builder is the one of
test_geowarp_select_ref_tag.py).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_geowarp_select_ref_tag import _scores

import geowarp_select as gs


@pytest.fixture
def runs_root(tmp_path, monkeypatch):
    monkeypatch.setattr(gs, "B", 30)
    d = tmp_path / "geowarp_v2"
    d.mkdir()
    for tag, off in {"v2base560": 0.0, "pilot_s000500": 0.5, "pilot_s001000": 0.2}.items():
        _scores(off).to_csv(d / f"probe_scores_{tag}.csv", index=False)
        _sidecar(d / f"probe_scores_{tag}.csv")
    return tmp_path


def _sidecar(csv_path) -> None:
    """geowarp_v2 score files need their .meta.json (the selector reads the resolution)."""
    import json

    Path(csv_path).with_suffix(".meta.json").write_text(
        json.dumps({"setting": {"H_lr": 560}}), encoding="utf-8"
    )


def _args(runs_root, *extra):
    return gs.parse_args(
        [
            "--run",
            "pilot",
            "--runs-root",
            str(runs_root),
            "--scores-subdir",
            "geowarp_v2",
            "--ref-tag",
            "v2base560",
            *extra,
        ]
    )


def _dup(path: Path) -> None:
    df = pd.read_csv(path)
    pd.concat([df, df.iloc[[3]]]).to_csv(path, index=False)


def test_duplicate_pair_id_in_candidate_refused(runs_root):
    _dup(runs_root / "geowarp_v2" / "probe_scores_pilot_s000500.csv")
    with pytest.raises(SystemExit, match="duplicated pair_id"):
        gs.compare(_args(runs_root))


def test_duplicate_pair_id_in_reference_refused(runs_root):
    _dup(runs_root / "geowarp_v2" / "probe_scores_v2base560.csv")
    with pytest.raises(SystemExit, match="duplicated pair_id"):
        gs.compare(_args(runs_root))


def test_duplicate_pair_id_in_extra_refused(runs_root):
    _scores(0.1).to_csv(runs_root / "geowarp_v2" / "probe_scores_other.csv", index=False)
    _sidecar(runs_root / "geowarp_v2" / "probe_scores_other.csv")
    _dup(runs_root / "geowarp_v2" / "probe_scores_other.csv")
    with pytest.raises(SystemExit, match=r"probe_scores_other\.csv"):
        gs.compare(_args(runs_root, "--extra", "other"))


def test_absent_checkpoint_is_dropped_with_a_notice(runs_root, capsys):
    run_dir = runs_root / "geowarp" / "pilot"
    run_dir.mkdir(parents=True)
    (run_dir / "ckpt_step001000.pt").write_bytes(b"x")  # 500 is absent
    _, _, df = gs.compare(_args(runs_root))
    assert list(df.index) == ["pilot_s001000"]
    assert df.attrs["missing_ckpt"] == ["pilot_s000500"]
    gs.main(
        [
            "--run",
            "pilot",
            "--runs-root",
            str(runs_root),
            "--scores-subdir",
            "geowarp_v2",
            "--ref-tag",
            "v2base560",
        ]
    )
    out = capsys.readouterr().out
    assert "note: pilot_s000500 dropped from the candidates, its checkpoint file is absent" in out


def test_all_checkpoints_present_keeps_every_candidate(runs_root):
    run_dir = runs_root / "geowarp" / "pilot"
    run_dir.mkdir(parents=True)
    for s in ("000500", "001000"):
        (run_dir / f"ckpt_step{s}.pt").write_bytes(b"x")
    _, _, df = gs.compare(_args(runs_root))
    assert list(df.index) == ["pilot_s000500", "pilot_s001000"]
    assert df.attrs["missing_ckpt"] == []


def test_scores_only_runs_root_has_no_checkpoint_check(runs_root):
    _, _, df = gs.compare(_args(runs_root))  # no runs/geowarp/pilot directory at all
    assert list(df.index) == ["pilot_s000500", "pilot_s001000"]
