"""scripts/scorer_fit_cache.py: stored readout fits, and the fit-only reading (finding A5).

Synthetic maps on a small grid; no data, no model, no GPU.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from gconbench.scorer import homography
from gconbench.scorer import readout as readout_mod
from gconbench.scorer.grid import REFPX
from gconbench.scorer.readout import readout

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import scorer_fit_cache as cli

G = 64


def _maps(shift_region: float = 0.0, shift_all: float = 0.0, hole: bool = False) -> dict:
    """Identity maps; optionally a 16 x 16 block (6.25 %) moved ``shift_region`` ref-px,
    the whole frame moved ``shift_all`` ref-px, a 8 x 8 block without confidence."""
    m = {}
    for d in ("ab", "ba"):
        disp = np.zeros((G, G, 2), dtype=np.float32)
        disp[..., 0] += shift_all / REFPX
        disp[8:24, 8:24, 0] += shift_region / REFPX
        cert = np.ones((G, G), dtype=np.float32)
        if hole:
            cert[40:48, 40:48] = 0.0
        m[f"disp_{d}"], m[f"cert_{d}"] = disp, cert
    return m


def test_fit_only_area_is_the_target_rule_on_the_maps():
    # nothing moved: nothing is marked
    assert cli.pair_record(_maps())["fit_only_area_pct"] == 0.0
    # a whole-picture shift is explained by the fit
    assert cli.pair_record(_maps(shift_all=5.0))["fit_only_area_pct"] == pytest.approx(
        0.0, abs=1e-9
    )
    # a block of 6.25 % moved 4 ref-px: exactly the block
    assert cli.pair_record(_maps(shift_region=4.0))["fit_only_area_pct"] == pytest.approx(6.25)
    # below the cut of 0.25 ref-px nothing is marked
    assert cli.pair_record(_maps(shift_region=0.2))["fit_only_area_pct"] == 0.0
    # cells without a confident counterpart count: 64 of 4096
    assert cli.pair_record(_maps(hole=True))["fit_only_area_pct"] == pytest.approx(100 * 64 / 4096)


def test_fit_only_area_leaves_out_unconfident_cells_the_move_carries_out():
    """The twin of the readout's rule: a strip without confidence at the right border,
    and a whole-picture shift to the right that carries exactly that strip out."""
    m = _maps()
    disp, cert = m["disp_ab"].copy(), m["cert_ab"].copy()
    disp[..., 0] += 3.0 * 2.0 / G  # three cells to the right
    cert[:, -3:] = 0.0
    h = readout_mod.fit_direction(disp, cert)
    assert cli.fit_only_area(disp, cert, h) == pytest.approx(0.0, abs=1e-9)
    assert cli.fit_only_area(disp, cert, None) == pytest.approx(100 * 3 / G)


def test_fit_record_reports_a_replaced_all_points_fit():
    m = _maps()
    disp = m["disp_ab"]
    disp[16:48, 16:48, 0] += 8.0 / REFPX  # 25 % of the frame, centred: pulls the all-points fit
    rec = cli.fit_record(disp, m["cert_ab"])
    assert rec["replaced"] and rec["median_all"] > 1.0 and rec["median"] < 1e-6
    assert rec["w_all"] > 1.0 and rec["w"] < 1e-6
    assert rec["fit_only_pct"] == pytest.approx(25.0)
    assert rec["fit_only_all_pct"] > 90.0
    small = cli.fit_record(_maps(shift_region=4.0)["disp_ab"], m["cert_ab"])
    assert not small["replaced"] and "h_all" not in small


def _write_cache(tmp_path: Path, rows: list[dict], version: int | None = None) -> Path:
    p = tmp_path / "t.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    meta = {"fit_version": homography.FIT_VERSION if version is None else version}
    (tmp_path / "t.meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return p


def test_fit_cache_serves_the_stored_fit_and_falls_back_on_a_miss(tmp_path, monkeypatch):
    known, other = _maps(shift_region=4.0), _maps(shift_all=2.0)
    want = np.array(cli.pair_record(known)["ab"]["h"]).reshape(3, 3)
    cache = cli.FitCache(_write_cache(tmp_path, [cli.pair_record(known)]), verify_every=1)
    calls = []
    real = cache._fit
    monkeypatch.setattr(cache, "_fit", lambda d, c: calls.append(1) or real(d, c))
    monkeypatch.setattr(readout_mod, "fit_direction", readout_mod.fit_direction)  # restored after
    cache.install()

    prob = np.zeros((G, G), dtype=np.float32)
    assert np.array_equal(readout_mod.fit_direction(known["disp_ab"], known["cert_ab"]), want)
    assert cache.hits == 1 and cache.verified == 1 and cache.misses == 0
    cache.verify_every = 0
    calls.clear()
    r = readout(known, prob, prob)  # both directions come from the cache: no fit is computed
    assert not calls and r.whole_picture_move_refpx == pytest.approx(0.0, abs=1e-9)
    r = readout(other, prob, prob)  # not in the cache: fitted as usual
    assert len(calls) == 2 and cache.misses == 2
    assert r.whole_picture_move_refpx == pytest.approx(2.0, rel=1e-6)


def test_fit_cache_refuses_a_wrong_fit_and_another_fit_version(tmp_path):
    m = _maps(shift_region=4.0)
    m["disp_ba"] = m["disp_ba"] + np.float32(1.0 / REFPX)  # the two directions differ
    row = cli.pair_record(m)
    row["ab"]["h"][2] += 1e-3  # a stored fit that is not the fit of these maps
    cache = cli.FitCache(_write_cache(tmp_path, [row]), verify_every=1)
    with pytest.raises(RuntimeError, match="disagrees"):
        cache.fit_direction(m["disp_ab"], m["cert_ab"])
    with pytest.raises(SystemExit, match="version"):
        cli.FitCache(_write_cache(tmp_path, [row], version=homography.FIT_VERSION - 1))
