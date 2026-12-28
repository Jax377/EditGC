"""Readout of the learned scorer on synthetic maps (spec: Readout).

Whole-picture move = mean displacement (ref-px) of the best-fit homography of the
confident A->B field; local violated area = percent of the frame above the cut, with
cells the whole-picture move carries out of frame left out; median = the shipped
readout, unchanged. Synthetic maps whose answer is known by construction.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from gconbench.metrics.geowarp import median_confident_readout
from gconbench.scorer.grid import REFPX, cell_centers
from gconbench.scorer.maps import maps_from_match
from gconbench.scorer.readout import (
    explained_by_whole_picture,
    local_area,
    median_readout,
    readout,
    whole_picture_move,
)

G = 48


def _maps(shift_x_refpx: float = 0.0, g: int = G) -> dict[str, np.ndarray]:
    d = np.zeros((g, g, 2), np.float32)
    d[..., 0] = shift_x_refpx / REFPX
    return {
        "disp_ab": d.copy(),
        "cert_ab": np.ones((g, g), np.float32),
        "disp_ba": -d,
        "cert_ba": np.ones((g, g), np.float32),
    }


def test_identity_moves_nothing():
    m = _maps()
    move, h = whole_picture_move(m["disp_ab"], m["cert_ab"])
    assert move == pytest.approx(0.0, abs=1e-9)
    np.testing.assert_allclose(h, np.eye(3), atol=1e-9)


def test_whole_frame_shift_reads_as_the_shift():
    m = _maps(shift_x_refpx=6.0)
    move, _ = whole_picture_move(m["disp_ab"], m["cert_ab"])
    assert move == pytest.approx(6.0, abs=1e-4)


def test_whole_picture_move_ignores_unconfident_cells():
    m = _maps(shift_x_refpx=6.0)
    m["disp_ab"][:10] = 0.3  # garbage where the matcher is not confident
    m["cert_ab"][:10] = 0.1
    move, _ = whole_picture_move(m["disp_ab"], m["cert_ab"])
    assert move == pytest.approx(6.0, abs=1e-4)


def test_no_confident_cell_gives_nan_move():
    m = _maps()
    m["cert_ab"][:] = 0.0
    move, h = whole_picture_move(m["disp_ab"], m["cert_ab"])
    assert math.isnan(move) and h is None


def test_local_area_is_the_fraction_above_the_cut_in_percent():
    p = np.zeros((G, G))
    p[:12, :G] = 0.9  # a quarter of the frame
    p[12:14] = 0.5  # exactly the cut does not count
    assert local_area(p, cut=0.5) == pytest.approx(25.0)


def test_local_area_leaves_out_unmatched_cells_the_whole_picture_move_carries_out():
    p = np.ones((G, G))
    h = np.eye(3)
    h[0, 2] = 0.5  # shift right by a quarter of the frame width
    out = cell_centers(G)[..., 0] + 0.5 > 1.0
    cert = np.where(out, 0.0, 1.0)
    explained = explained_by_whole_picture(h, cert)
    assert np.array_equal(explained, out)
    assert local_area(p, cut=0.5, explained=explained) == pytest.approx(100.0 * (~out).mean())


def test_confident_cells_are_never_explained_away():
    """A fit that throws the frame out cannot hide cells the matcher is sure about."""
    h = np.eye(3)
    h[0, 2] = 5.0  # a wild fit: every cell maps out of frame
    cert = np.ones((G, G))
    cert[:4] = 0.0
    explained = explained_by_whole_picture(h, cert)
    assert np.array_equal(explained, cert == 0.0)
    assert local_area(np.ones((G, G)), explained=explained) == pytest.approx(100.0 * (G - 4) / G)


def test_readout_arms_combine_directions():
    m = _maps()
    p_ab = np.zeros((G, G))
    p_ba = np.zeros((G, G))
    p_ab[:6] = 1.0  # 12.5 %
    p_ba[:12] = 1.0  # 25 %
    r = readout(m, p_ab, p_ba, arm="SYM")
    assert r.local_area_pct == pytest.approx(25.0)
    assert r.local_area_ab_pct == pytest.approx(12.5)
    assert r.local_area_ba_pct == pytest.approx(25.0)
    assert readout(m, p_ab, None, arm="AB").local_area_pct == pytest.approx(12.5)
    assert readout(m, None, p_ba, arm="BA").local_area_pct == pytest.approx(25.0)


def test_readout_reports_the_shipped_median_beside():
    rng = np.random.default_rng(0)
    m = _maps()
    m["disp_ab"] = rng.normal(0, 0.01, size=(G, G, 2)).astype(np.float32)
    m["cert_ab"] = rng.uniform(0, 1, size=(G, G)).astype(np.float32)
    r = readout(m, np.zeros((G, G)), np.zeros((G, G)), arm="SYM")
    med, cov = median_readout(m["disp_ab"], m["cert_ab"])
    assert r.median_norm == med and r.coverage_ab == cov
    assert r.median_refpx == pytest.approx(med * REFPX)


def _random_match(g: int = G, seed: int = 0):
    rng = np.random.default_rng(seed)
    c = torch.from_numpy(cell_centers(g)).float()
    ab = torch.cat([c, c + torch.from_numpy(rng.normal(0, 0.02, (g, g, 2))).float()], dim=-1)
    ba = torch.cat([c + torch.from_numpy(rng.normal(0, 0.02, (g, g, 2))).float(), c], dim=-1)
    warp = torch.cat([ab, ba], dim=1)[None]
    cert = torch.from_numpy(rng.uniform(0, 1, (1, g, 2 * g))).float()
    return warp, cert


def test_median_readout_equals_the_shipped_metric_bit_for_bit():
    """torch's median returns the lower middle value; the numpy readout must too."""
    for seed in range(3):
        warp, cert = _random_match(seed=seed)
        maps = maps_from_match(warp, cert)
        assert median_readout(maps["disp_ab"], maps["cert_ab"]) == median_confident_readout(
            warp, cert
        )


def test_maps_match_the_sensitivity_instruments_layout():
    """Same per-pair maps as scripts/geowarp_sens_common.py, so existing DEV dumps read."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    common = pytest.importorskip("geowarp_sens_common")
    warp, cert = _random_match(seed=4)
    ours = maps_from_match(warp, cert)
    theirs = common.maps_from_match(warp, cert)
    assert set(ours) == set(theirs)
    for k in ours:
        assert np.array_equal(ours[k], theirs[k]), k


# a fit whose horizon crosses the frame
# The readout evaluates the fitted
# homography on every cell of the frame, the fit only constrains it on the confident
# cells. With few confident cells the horizon (denominator zero) can lie inside the frame;
# such a fit is counted as no fit.


def _projective(p: float) -> np.ndarray:
    """A homography whose denominator is p * x + 1 (its horizon is the line x = -1 / p)."""
    h = np.eye(3)
    h[2, 0] = p
    return h


def test_horizon_outside_the_frame_is_regular():
    from gconbench.scorer.readout import regular_on_frame

    assert regular_on_frame(np.eye(3))
    assert regular_on_frame(_projective(0.5))  # denominator between 0.5 and 1.5
    assert regular_on_frame(-_projective(0.5))  # one sign is enough, here negative
    assert regular_on_frame(_projective(-0.99))


def test_horizon_inside_or_on_the_frame_is_not_regular():
    from gconbench.scorer.readout import regular_on_frame

    assert not regular_on_frame(_projective(2.0))  # zero at x = -0.5
    assert not regular_on_frame(_projective(1.0))  # zero on the frame edge x = -1
    tilted = np.eye(3)
    tilted[2, 0], tilted[2, 1] = 0.8, 0.8  # zero only towards one corner
    assert not regular_on_frame(tilted)
    bad = np.eye(3)
    bad[2, 2] = np.nan
    assert not regular_on_frame(bad)


def test_a_fit_with_its_horizon_in_the_frame_counts_as_no_fit(monkeypatch):
    import gconbench.scorer.readout as ro

    monkeypatch.setattr(ro, "fit_direction", lambda disp, cert: _projective(2.0))
    m = _maps()
    move, h = ro.whole_picture_move(m["disp_ab"], m["cert_ab"])
    assert math.isnan(move) and h is None


def test_such_a_fit_explains_no_cell_away(monkeypatch):
    """Without the guard the cells this fit throws out of the frame (or to infinity)
    would drop out of the local area of an all-uncertain pair."""
    import gconbench.scorer.readout as ro

    m = _maps()
    m["cert_ab"][:] = 0.0
    m["cert_ba"][:] = 0.0
    flagged = np.ones((G, G), np.float32)
    wild = _projective(2.0)
    thrown = ro.explained_by_whole_picture(wild, m["cert_ab"])
    assert 0 < thrown.sum() < thrown.size  # the fixture: this fit would hide cells
    monkeypatch.setattr(ro, "fit_direction", lambda disp, cert: wild)
    for arm in ("AB", "BA", "SYM"):
        r = ro.readout(m, flagged, flagged, arm=arm)
        assert r.local_area_pct == pytest.approx(100.0)
        assert math.isnan(r.whole_picture_move_refpx)


def test_a_regular_fit_is_read_as_before(monkeypatch):
    import gconbench.scorer.readout as ro

    h = np.eye(3)
    h[0, 2] = 0.5
    monkeypatch.setattr(ro, "fit_direction", lambda disp, cert: h)
    m = _maps()
    move, got = ro.whole_picture_move(m["disp_ab"], m["cert_ab"])
    assert move == pytest.approx(0.5 * REFPX) and got is h
