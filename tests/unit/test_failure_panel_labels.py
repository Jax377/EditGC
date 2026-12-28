"""Direct labels in the Audit B panel figure must not overlap.

The rebuilt panel of 2026-11-16 printed "DSDSS" where dino_structure,
pidinet and SSIM sit within 0.03 of each other: the old heuristic flipped all three
labels to the same below-left offset. The placer runs after the layout is final and
checks the rendered text boxes, so these tests read the boxes the figure really has.
"""

from __future__ import annotations

import itertools

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from gconbench.viz import failure_panel as fp

# The crowded corner of the rebuilt panel (illum-rho, rho-flow), plus the rest of it.
POINTS = [
    ("dino_structure_distance", "geometry", 0.935, 0.858),
    ("pidinet_edge_consistency", "geometry", 0.960, 0.855),
    ("pyiqa_ssim", "appearance", 0.961, 0.853),
    ("pyiqa_lpips", "appearance", 1.000, 0.897),
    ("metric3d_normal_consistency", "geometry", 0.855, 0.873),
    ("met3r_consistency", "geometry", 0.959, 0.786),
    ("dreamsim", "appearance", 0.957, 0.639),
    ("clip_image_similarity", "appearance", 0.815, 0.687),
    ("roma_warp_consistency", "geometry", 0.768, 0.989),
    ("depth_anything_v2_consistency", "geometry", 0.573, 0.815),
    ("geocalib_camera_drift", "geometry", 0.407, 0.641),
    ("perspective_field_apfd", "geometry", 0.483, 0.634),
    ("neurvps_vp_consistency", "geometry", 0.356, 0.546),
]


def _panel() -> pd.DataFrame:
    return pd.DataFrame(POINTS, columns=["metric", "group", "illum_rho", "rho_flow"])


def _labels(ax):
    return [a for a in ax.texts if a.get_gid() == fp.LABEL_GID]


def _figure(df: pd.DataFrame):
    fig = plt.figure(figsize=(9.2, 5.6))
    ax = fig.add_subplot(111)
    fp._scatter(ax, df, "rho_flow")
    ax.set_xlim(0, 1.06)
    ax.set_ylim(0, 1.02)
    fp._place_labels(fig)
    return fig, ax


def test_every_point_keeps_one_label_and_no_two_labels_overlap() -> None:
    fig, ax = _figure(_panel())
    labels = _labels(ax)
    assert len(labels) == len(POINTS)
    r = fig.canvas.get_renderer()
    boxes = [a.get_window_extent(r) for a in labels]
    for (i, a), (j, b) in itertools.combinations(enumerate(boxes), 2):
        assert not a.overlaps(b), (labels[i].get_text(), labels[j].get_text())
    plt.close(fig)


def test_labels_stay_next_to_their_point() -> None:
    fig, ax = _figure(_panel())
    r = fig.canvas.get_renderer()
    for a in _labels(ax):
        px, py = ax.transData.transform(a.xy)
        bb = a.get_window_extent(r)
        # within ~30 points of the marker (100 dpi canvas: 1 pt = 1.39 px)
        gap_x = max(bb.x0 - px, px - bb.x1, 0)
        gap_y = max(bb.y0 - py, py - bb.y1, 0)
        assert gap_x <= 42 and gap_y <= 42, a.get_text()
    plt.close(fig)


def test_each_label_sits_nearer_its_own_point_than_any_other() -> None:
    # Except for a point whose marker overlaps the label's own (pidinet 0.960/0.855 and
    # SSIM 0.961/0.853 sit about one pixel apart): no position tells those two apart.
    fig, ax = _figure(_panel())
    r = fig.canvas.get_renderer()
    labels = _labels(ax)
    pts = [ax.transData.transform(a.xy) for a in labels]
    touching = 2 * fp._MARKER_HALF_PT * fig.dpi / 72.0
    for i, a in enumerate(labels):
        bb = a.get_window_extent(r)
        cx, cy = (bb.x0 + bb.x1) / 2, (bb.y0 + bb.y1) / 2
        d = [(cx - p[0]) ** 2 + (cy - p[1]) ** 2 for p in pts]
        for j in range(len(pts)):
            if j != i and d[j] < d[i]:
                sep = ((pts[i][0] - pts[j][0]) ** 2 + (pts[i][1] - pts[j][1]) ** 2) ** 0.5
                assert sep < touching, (a.get_text(), labels[j].get_text())
    plt.close(fig)


def test_placement_is_deterministic() -> None:
    a_fig, a_ax = _figure(_panel())
    b_fig, b_ax = _figure(_panel())
    assert [t.xyann for t in _labels(a_ax)] == [t.xyann for t in _labels(b_ax)]
    plt.close(a_fig)
    plt.close(b_fig)
