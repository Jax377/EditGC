"""Check how depth interpolation at the projected position affects the loss.

The default bilinear read can still blend depths across an edge after a
nearest-exact resize. Test the combination of nearest-exact resizing and
nearest-neighbour sampling against synthetic depth.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
torch = pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("romatch", reason="romatch not installed")
pytest.importorskip("h5py", reason="h5py not installed")
pd = pytest.importorskip("pandas", reason="pandas not installed")


@pytest.fixture(autouse=True, scope="module")
def _object_strings():
    """Limit pandas string conversion to this module's synthetic data frames."""
    with pd.option_context("future.infer_string", False):
        yield


@pytest.fixture(scope="module")
def audit():
    path = ROOT / "scripts" / "gt_audit" / "resize_ops_audit.py"
    spec = importlib.util.spec_from_file_location("resize_ops_audit_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _edge_pair(audit, shift_px: float):
    """Native = 560 x 560 (nearest-exact resize is the identity), a vertical depth edge
    (1 m left, 2 m right) seen by both views, view B translated sideways so the 1 m
    surface moves by shift_px: every projected point lands between two pixels."""
    r = audit.R
    d = torch.ones(r, r)
    d[:, r // 2 :] = 2.0
    f = 400.0
    k = torch.tensor([[f, 0.0, r / 2], [0.0, f, r / 2], [0.0, 0.0, 1.0]])
    t = torch.eye(4)
    t[0, 3] = shift_px * 1.0 / f  # u' = u + f * tx / z on the 1 m surface
    return d, d.clone(), k, k.clone(), t


def test_the_nnread_op_passes_nearest_to_the_loss_read_and_resizes_nearest_exact(
    audit, monkeypatch
):
    seen = []
    real = audit.get_gt_warp

    def spy(*a, **k):
        seen.append(k.get("depth_interpolation_mode", "bilinear"))
        return real(*a, **k)

    monkeypatch.setattr(audit, "get_gt_warp", spy)
    d = torch.rand(48, 64) + 1.0
    assert torch.equal(audit.op_resize("nearest_nnread", d), audit.op_resize("nearest", d))
    args = _edge_pair(audit, 0.5)
    audit.op_labels("nearest", *args, scales=(1, 4))
    audit.op_labels("nearest_nnread", *args, scales=(1, 4))
    assert seen == ["bilinear", "bilinear", "nearest", "nearest"]


def test_at_a_depth_edge_the_nearest_read_keeps_labels_the_bilinear_read_drops(audit):
    # B-side gate: at the edge the bilinear read mixes 1 m and 2 m (relative error
    # 0.33 or 0.5 > 0.05) and drops a true correspondence; the native reference and
    # the nearest read keep it.
    args = _edge_pair(audit, 0.5)
    xy_ref, v_ref, _ = audit.reference_labels(*args, s=1)
    _, v_b = audit.op_labels("nearest", *args, scales=(1,))[0][1]
    xy_n, v_n = audit.op_labels("nearest_nnread", *args, scales=(1,))[0][1]
    fnm_b, fnm_n = int((v_ref & ~v_b).sum()), int((v_ref & ~v_n).sum())
    assert fnm_b >= audit.R - 2  # about one dropped column along the edge
    assert fnm_n < fnm_b
    joint = v_ref & v_n
    assert (xy_n - xy_ref).norm(dim=-1)[joint].max() < 1e-3


def test_ops_are_selectable_and_unknown_ops_refused(audit):
    assert audit.parse_ops("nearest,nearest_nnread") == ("nearest", "nearest_nnread")
    assert audit.parse_ops(None) == audit.OPS
    with pytest.raises(SystemExit):
        audit.parse_ops("nearest,area")
    with pytest.raises(SystemExit):
        audit.parse_ops("nearest_nnread")  # the head-to-head needs nearest as the anchor


def test_the_head_to_head_estimate_survives_an_empty_displaced_set(audit):
    # nearest_nnread and nearest share the source read at scale 1, so no label is
    # displaced between them; the estimate must still net wrong and dropped labels.
    g = pd.DataFrame(
        dict(
            n_pixels=[100, 100],
            zncc_ctrl_band=[0.6, 0.6],
            n_ctrl_band=[60, 60],
            h2h_n_only_op=[60, 60],
            h2h_zncc_op_on_only_op=[0.6, 0.6],
            h2h_zncc_null_on_only_op=[0.0, 0.0],
            h2h_n_only_near=[50, 50],
            h2h_zncc_near_on_only_near=[0.3, 0.3],
            h2h_zncc_null_on_only_near=[0.0, 0.0],
            h2h_n_disp=[0, 0],
            h2h_zncc_op_on_disp=[None, None],
            h2h_zncc_near_on_disp=[None, None],
            h2h_zncc_null_on_disp=[None, None],
        )
    )
    e = audit.h2h_estimate(g)
    assert e["op_wrong_disp"] == e["near_wrong_disp"] == 0.0
    assert e["op_wrong_accept"] == pytest.approx(0.0)  # only-op labels all real
    assert e["near_drops_real"] == pytest.approx(0.6)  # nearest misses them
    assert e["near_wrong_accept"] == pytest.approx(0.25)  # half of only-near are wrong
    assert e["dropped_diff_op_minus_near"] == pytest.approx(0.25 - 0.6)


def _image_pair(audit):
    d, d2, k1, k2, t = _edge_pair(audit, 3.0)
    g = torch.Generator().manual_seed(0)
    ha = torch.randn(audit.R, audit.R, generator=g)
    xy, _, _ = audit.reference_labels(d, d2, k1, k2, t, s=1)
    # B = A moved by the true warp, so the correct label scores high
    hb = torch.zeros_like(ha)
    ix = xy[..., 0].round().long().clamp(0, audit.R - 1)
    iy = xy[..., 1].round().long().clamp(0, audit.R - 1)
    hb[iy, ix] = ha
    return dict(pair="s0:a|b", dA=d, dB=d2, K1=k1, K2=k2, T=t, check=None, hA=ha, hB=hb)


def test_the_loss_read_op_gets_the_image_check_at_every_scale(audit):
    import numpy as np

    ops = ("nearest", "nearest_nnread")
    hist = {
        ("megadepth", o, s): np.zeros(len(audit.HIST_EDGES) - 1, np.int64)
        for o in ops
        for s in audit.SCALES
    }
    rows = audit.audit_pair("megadepth", _image_pair(audit), hist, ops)
    nn = {r["scale"]: r for r in rows if r["op"] == "nearest_nnread"}
    assert sorted(nn) == list(audit.SCALES)
    for s, r in nn.items():
        assert "h2h_n_only_op" in r and "zncc_ctrl_band" in r, s
    # the resize ops have image columns at scale 1 only
    near = {r["scale"]: r for r in rows if r["op"] == "nearest"}
    assert "zncc_ctrl_band" in near[1] and "zncc_ctrl_band" not in near[2]
    h2h = audit.head_to_head(pd.DataFrame(rows), n_boot=20)
    assert sorted(e["scale"] for e in h2h if e["op"] == "nearest_nnread") == list(audit.SCALES)
