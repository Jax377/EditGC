"""The default metric list of ``gconbench-diagnostics`` names only registered metrics.

The list still named ``line_vp_consistency``, removed from
the code on 2026-07-16, so the command without ``--metrics`` stopped with a KeyError at
the registry lookup. The registry is read here; no metric name is typed in this test.
"""

from __future__ import annotations

from gconbench import metrics as metrics_pkg
from gconbench.eval import diagnostics_cli
from gconbench.metrics import registry


def test_default_diagnostic_metrics_are_all_registered() -> None:
    metrics_pkg.load_all()
    known = set(registry.all_names())

    default = diagnostics_cli._select(None)
    assert default, "the default diagnostics panel is empty"
    assert diagnostics_cli._select("default") == default
    assert [m for m in default if m not in known] == []
    # The lookup main() does for every chosen name (the KeyError site before the fix).
    for name in default:
        assert registry.get(name).name == name
