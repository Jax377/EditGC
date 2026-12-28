# Checks on controlled image pairs

The [audit implementation](../src/gconbench/eval/metric_audit.py) changes one
property of a synthetic image at a time. It covers repeated evaluation, JPEG
re-encoding, resizing, color and brightness changes, rotation and perspective changes.
The [driver](../scripts/audit_metrics.py) runs the selected metrics in separate processes.
The corresponding backbone and weights must be available for each metric.

## Interpreting failures

A metric can return the same value twice because it ignores the change.
The checks therefore compare differences from repeated calls with the response
to a known geometric change. The direction of each score matters, since some
metrics report similarity and others report distance.

Metric3D v2 gave a different ordering of a brightness change and a rotation on
the synthetic fixture than on a Multi-Illumination photograph. The thesis reports
this exception. The local area of EditGC also has a specific limitation here.
The geometric changes in this fixture affect the whole frame. The network learns
local changes from targets defined relative to a homography. At inference the readout
excludes cells without a confident match when the fitted homography maps them
outside the frame. We evaluate local area separately on
[constructed changes](../thesis/tables/results_known_answer.tex).

For a small example of the distinction run `python examples/readout.py` in the
[project environment](setup.md). The [implementation checks](metric_fidelity.md)
describe how the reference configurations were chosen.
