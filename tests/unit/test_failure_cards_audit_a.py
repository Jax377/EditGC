"""The Audit A verdict of an Audit B failure card comes from the Audit A record.

``gconbench-calibrate failures --cards`` wrote the literal
"ok" into every card, whatever Audit A had found (two cards of removed metrics said
"ok" where the record says "degenerate" and "skipped"). The card now reads the status
from the record ``scripts/audit_metrics.py`` writes (``<folder>/<metric>.json``) and
says so when no record is on file.

Synthetic panel and record only; no run is read.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from gconbench.eval import failure_cli
from gconbench.viewer.metric_info import METRIC_INFO

# Expected verdict and source for a metric that passed the checks.
_OK_LINE = (
    "Audit A verdict: **ok** (no correctness bug; any failure below is conceptual; "
    "Audit A record `metric_audit`)."
)


def _geometry_metrics(n: int) -> list[str]:
    """Names of registered geometry metrics, read from the viewer's metric table."""
    names = [name for name, info in METRIC_INFO.items() if info.group == "geometry"]
    assert len(names) >= n
    return names[:n]


def _panel(metrics: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "metric": m,
                "group": "geometry",
                "illum_rho": 0.5,
                "rho_flow": 0.8,
                "rho_flow_null": 0.9,
                "rho_flow_gain": -0.1,
                "appearance_r2": 0.5,
                "floor_median": 0.01,
                "edit_median": 0.02,
                "fp_rate_vs_edit_median": 0.1,
            }
            for m in metrics
        ]
    )


def _empty_queue() -> pd.DataFrame:
    cols = (
        "metric",
        "pair_id",
        "scene",
        "rank_raw",
        "value",
        "edit_pct",
        "fp_class",
        "layers",
        "ref_dir",
        "var_dir",
    )
    return pd.DataFrame(columns=list(cols))


def _verdict_line(card: Path) -> str:
    lines = [ln for ln in card.read_text(encoding="utf-8").splitlines() if "Audit A verdict" in ln]
    assert len(lines) == 1
    return lines[0]


def test_card_takes_the_audit_a_verdict_from_the_record(tmp_path: Path) -> None:
    ok, degenerate, unrecorded, no_status = _geometry_metrics(4)
    audit_a = tmp_path / "metric_audit"
    audit_a.mkdir()
    (audit_a / f"{ok}.json").write_text(json.dumps({"metric": ok, "status": "ok"}), "utf-8")
    (audit_a / f"{degenerate}.json").write_text(
        json.dumps({"metric": degenerate, "status": "degenerate"}), "utf-8"
    )
    (audit_a / f"{no_status}.json").write_text(json.dumps({"metric": no_status}), "utf-8")

    cards = failure_cli._write_cards(
        _panel([ok, degenerate, unrecorded, no_status]),
        _empty_queue(),
        tmp_path / "cards",
        "http://127.0.0.1:8000",
        "run",
        audit_a_dir=audit_a,
    )
    by_metric = {p.stem: p for p in cards}
    assert set(by_metric) == {ok, degenerate, unrecorded, no_status}

    # An "ok" record gives the sentence of the committed cards and names the record.
    assert _verdict_line(by_metric[ok]) == _OK_LINE

    # Another status is printed as recorded, without the "no correctness bug" sentence.
    line = _verdict_line(by_metric[degenerate])
    assert "**degenerate**" in line and "`metric_audit`" in line
    assert "**ok**" not in line and "no correctness bug" not in line

    # No record, or a record without a status: the card says so. It never claims "ok".
    for m in (unrecorded, no_status):
        line = _verdict_line(by_metric[m])
        assert "**no verdict on file**" in line and "**None**" not in line
        assert "**ok**" not in line and "no correctness bug" not in line


def test_cards_need_a_named_audit_a_record(tmp_path: Path, monkeypatch) -> None:
    """``--audit-a`` has no default: the July record holds verdicts of code that has
    changed since, so ``--cards`` without a named record stops before a card is written."""
    import pytest

    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    parser = argparse.ArgumentParser()
    failure_cli.add_parser(parser.add_subparsers(dest="cmd"))

    args = parser.parse_args(["failures"])
    assert args.audit_a is None
    args = parser.parse_args(["failures", "--audit-a", "runs/metric_audit_2026-11-16"])
    assert Path(args.audit_a) == Path("runs/metric_audit_2026-11-16")

    # The check sits in cmd_failures after the panel; stub the readers so it is reached.
    stub_run = type("R", (), {"run_id": "run", "controls": [], "edits": []})()
    monkeypatch.setattr(failure_cli, "load_run", lambda *a, **k: stub_run)
    monkeypatch.setattr(failure_cli, "build_panel", lambda *a, **k: _panel([]))
    monkeypatch.setattr(failure_cli, "false_positive_queue", lambda *a, **k: _empty_queue())
    monkeypatch.setattr(failure_cli, "_write_queue_md", lambda *a, **k: None)
    written: list[str] = []
    monkeypatch.setattr(failure_cli, "_write_cards", lambda *a, **k: written.append("card"))
    args = parser.parse_args(
        ["failures", "--cards", "--hypersim", "", "--out", str(tmp_path / "out")]
    )
    with pytest.raises(SystemExit, match="--cards needs --audit-a"):
        failure_cli.cmd_failures(args)
    assert written == []
