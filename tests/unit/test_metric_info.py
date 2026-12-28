"""METRIC_INFO must describe every registered metric.

A new metric added to the registry without a viewer entry would render as
"unknown" with no direction/units/blurb. This test fails instead, forcing the
table to stay complete. Importing the metric modules is cheap (torch/backbone
imports are deferred to first use), so this stays a unit test.
"""

from __future__ import annotations

from gconbench import metrics as metrics_pkg
from gconbench.metrics import registry
from gconbench.viewer.metric_info import METRIC_INFO, as_json_dict


def test_metric_info_covers_every_registered_metric() -> None:
    metrics_pkg.load_all()
    registered = set(registry.all_names())
    described = set(METRIC_INFO)
    missing = registered - described
    assert not missing, f"metrics with no METRIC_INFO entry: {sorted(missing)}"


def test_short_codes_are_unique() -> None:
    shorts = [m.short for m in METRIC_INFO.values()]
    dupes = {s for s in shorts if shorts.count(s) > 1}
    assert not dupes, f"duplicate short codes: {dupes}"


def test_groups_are_valid() -> None:
    for name, info in METRIC_INFO.items():
        assert info.group in {"geometry", "appearance", "set"}, (name, info.group)


def test_all_geometry_metrics_are_lower_better() -> None:
    """The viewer dock's geometry composite (dock.js / metrics.js
    ``geometryComposite``) averages per-metric run-normalized values with NO
    per-metric direction flip, on the premise that every geometry metric is
    ``lower_better`` (larger = more change). If a future geometry metric is
    higher-better, the composite, the scatter Y axis and the matrix colouring
    would silently invert for it. Pin the invariant here.
    """
    offenders = [n for n, i in METRIC_INFO.items() if i.group == "geometry" and not i.lower_better]
    assert not offenders, (
        "geometry metrics that are not lower_better break the dock's composite "
        f"(needs a direction flip): {sorted(offenders)}"
    )


def test_as_json_dict_is_serializable_and_complete() -> None:
    js = as_json_dict()
    assert set(js) == set(METRIC_INFO)
    sample = js["pidinet_edge_consistency"]
    assert sample["label"] and sample["short"]
    assert sample["group"] == "geometry"
    assert sample["lower_better"] is True
    assert "blurb" in sample
