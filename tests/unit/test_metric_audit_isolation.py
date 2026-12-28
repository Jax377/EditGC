"""The invariant battery scores each metric under its declared torch flags (CPU, no backbone).

The eval runners wrap every metric in IsolatedMetric (test_harness_isolation.py).
The battery (Audit A, gconbench.eval.metric_audit) built its metric bare, so a
battery value was only the validated value when the process happened to be in
the metric's declared state. These tests pin the battery to the same contract:
a metric that declares non-default flags sees them on every probe, a metric
that declares nothing sees torch's defaults whatever the process state was, and
the process is left as the battery found it.

Also here: the summary the driver writes carries the tilt-ladder monotonicity
as its own pass column, separate from the status (it is computed but not part
of the status; whether it becomes part of it is a panel decision).
"""

from __future__ import annotations

import csv
import importlib.util
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import gconbench.metrics as metrics_pkg
import gconbench.metrics.registry  # noqa: F401  (binds metrics_pkg.registry when run alone)
from gconbench.eval import metric_audit
from gconbench.metrics.base import MetricResult
from gconbench.schema import CanonicalPair
from gconbench.utils import torch_state as ts

_TF32_ON = replace(ts.DEFAULTS, matmul_precision="high")
_REPO = Path(__file__).resolve().parents[2]

# identity, identity rerun, reencode, resize, hue, brightness, rot90, four ladder rungs
_N_PROBES = 11


def _value(pair: CanonicalPair) -> float:
    """A well-behaved drift metric: identity 0, benign small, break large, ladder rising."""
    table = {
        "identity": 0.0,
        "reencode": 0.01,
        "resize": 0.02,
        "photo_hue": 0.05,
        "photo_brightness": 0.03,
        "break_rot90": 1.0,
    }
    if pair.pair_id.startswith("ladder_"):
        return 0.1 + float(pair.pair_id.split("_")[1])
    return table[pair.pair_id]


class _Declared:
    """Declares TF32 on (like met3r) but, unlike its backbone, never sets it itself."""

    name = "declared"
    requires: frozenset[str] = frozenset()
    supported_devices = None
    torch_globals = _TF32_ON
    seen: ClassVar[list[ts.TorchGlobals]] = []

    def __init__(self, device: str | None = None) -> None:
        pass

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        _Declared.seen.append(ts.capture())
        return MetricResult(name=self.name, value=_value(pair))


class _Plain:
    name = "plain"
    requires: frozenset[str] = frozenset()
    supported_devices = None
    seen: ClassVar[list[ts.TorchGlobals]] = []

    def __init__(self, device: str | None = None) -> None:
        pass

    def __call__(self, pair: CanonicalPair) -> MetricResult:
        _Plain.seen.append(ts.capture())
        return MetricResult(name=self.name, value=_value(pair))


def _patch_registry(monkeypatch) -> None:
    fakes = {"declared": _Declared, "plain": _Plain}
    monkeypatch.setattr(metrics_pkg, "load_all", lambda: None)
    monkeypatch.setattr(metrics_pkg.registry, "get", lambda name: fakes[name])
    _Declared.seen.clear()
    _Plain.seen.clear()


def test_battery_applies_the_declared_flags_on_every_probe(monkeypatch) -> None:
    _patch_registry(monkeypatch)
    ts.apply(ts.DEFAULTS)

    rec = metric_audit.audit_metric("declared", "cpu")

    assert rec.status == "ok", rec.to_dict()
    assert _Declared.seen == [_TF32_ON] * _N_PROBES
    assert ts.capture() == ts.DEFAULTS  # the process is left as the battery found it


def test_battery_shields_an_undeclared_metric_from_the_process_state(monkeypatch) -> None:
    _patch_registry(monkeypatch)
    ts.apply(_TF32_ON)  # an earlier backbone in the same process left TF32 on

    rec = metric_audit.audit_metric("plain", "cpu")

    assert rec.status == "ok", rec.to_dict()
    assert _Plain.seen == [ts.DEFAULTS] * _N_PROBES
    assert ts.capture() == _TF32_ON


def _load_driver():
    spec = importlib.util.spec_from_file_location(
        "audit_metrics_under_test", _REPO / "scripts" / "audit_metrics.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _record(name: str, ladder: list[float]) -> dict:
    values = {
        "identity": 0.0,
        "identity_rerun": 0.0,
        "reencode": 0.01,
        "resize": 0.02,
        "photo_hue": 0.05,
        "photo_brightness": 0.03,
        "break_rot90": 1.0,
        "ladder": [
            {"severity": s, "value": v}
            for s, v in zip(metric_audit.LADDER_SEVERITIES, ladder, strict=True)
        ],
    }
    derived, checks, status, notes = metric_audit.evaluate(
        values, group="geometry", lower_better=True
    )
    return {
        "metric": name,
        "group": "geometry",
        "lower_better": True,
        "device": "cpu",
        "status": status,
        "skipped": False,
        "skip_reason": None,
        "error": None,
        "values": values,
        "derived": derived,
        "checks": checks,
        "notes": notes,
    }


def test_summary_reports_tilt_monotonicity_as_its_own_column(tmp_path) -> None:
    driver = _load_driver()
    rising = _record("rising", [0.1, 0.2, 0.3, 0.4])
    falling = _record("falling", [0.4, 0.3, 0.2, 0.1])
    # The status does not read the tilt ladder: both are ok.
    assert rising["status"] == "ok" and falling["status"] == "ok"

    driver._write_summary([rising, falling], tmp_path)

    with (tmp_path / "summary.csv").open(encoding="utf-8") as fh:
        rows = {r["metric"]: r for r in csv.DictReader(fh)}
    assert rows["rising"]["monotonicity"] == "1.000"
    assert rows["rising"]["monotonicity_pass"] == "Y"
    assert rows["falling"]["monotonicity"] == "-1.000"
    assert rows["falling"]["monotonicity_pass"] == "N"
    assert rows["falling"]["status"] == "ok"
    md = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "mono pass" in md


def test_compare_puts_old_next_to_new_per_metric_and_check(tmp_path) -> None:
    import json

    driver = _load_driver()
    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir()
    new_dir.mkdir()
    same = _record("same", [0.1, 0.2, 0.3, 0.4])
    moved_old = _record("moved", [0.1, 0.2, 0.3, 0.4])
    moved_new = _record("moved", [0.4, 0.3, 0.2, 0.1])  # the tilt ladder turned round
    moved_new["values"]["break_rot90"] = 0.02  # and the break now reads below the recolour
    d, c, st, notes = metric_audit.evaluate(
        moved_new["values"], group="geometry", lower_better=True
    )
    moved_new.update(derived=d, checks=c, status=st, notes=notes)
    assert st == "broken"
    for folder, recs in ((old_dir, [same, moved_old, _record("gone", [0.1, 0.2, 0.3, 0.4])]),
                         (new_dir, [same, moved_new, _record("fresh", [0.1, 0.2, 0.3, 0.4])])):  # fmt: skip
        for r in recs:
            (folder / f"{r['metric']}.json").write_text(json.dumps(r), encoding="utf-8")

    text = driver.compare_runs(old_dir, new_dir)

    rows = {ln.split("|")[1].strip(): ln for ln in text.splitlines() if ln.startswith("| `")}
    lines = [ln for ln in text.splitlines() if ln.startswith("| `same`")]
    assert lines[0] == "| `same` | ok | Y | Y | Y | Y | Y | Y |"
    assert "| 10 of 10 | 0.00e+00 |" in lines[1]
    moved = [ln for ln in text.splitlines() if ln.startswith("| `moved`")]
    assert "ok -> broken" in moved[0]
    assert "Y -> N" in moved[0]  # discrimination and the tilt pass changed
    assert "| 5 of 10 |" in moved[1] and "break_rot90" in moved[1]
    assert "1.000 -> -1.000" in moved[1]
    assert "old run only" in rows["`gone`"]
    assert "new run only" in rows["`fresh`"]


def test_driver_writes_to_the_given_out_dir_and_leaves_the_default_alone(tmp_path) -> None:
    driver = _load_driver()
    assert driver.resolve_out_dir(None) == driver.OUT_DIR
    assert driver.resolve_out_dir(str(tmp_path / "rerun")) == tmp_path / "rerun"
    # A relative path is taken from the repository root, like the default.
    assert driver.resolve_out_dir("runs/metric_audit_x") == driver.REPO / "runs" / "metric_audit_x"
