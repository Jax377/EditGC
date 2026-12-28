"""Check SIFT residuals, pose errors and ScanNet++ pair filtering on synthetic scenes.

The index hash and depth resize mode must match the residual CSV. A changed
index requires recomputing the scene's residuals.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
sys.path.insert(0, str(ROOT / "scripts" / "gt_audit"))
# the patched RoMa clone first, so the trainer module (run header test) imports;
# its warp_kpts / get_gt_warp are the pip romatch 0.1.2 code
sys.path.insert(0, str(ROOT / "external" / "clones" / "roma_v1"))

cv2 = pytest.importorskip("cv2", reason="cv2 not installed")
torch = pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("romatch", reason="romatch not installed")

import scannetpp_crossed_dataset as xd  # noqa: E402
import scannetpp_crossed_pair_residuals as xr  # noqa: E402

GATE = {"max_median_deg": 0.30, "min_valid_inliers": 15}
COLUMNS = [
    "iphone_name",
    "dslr_name",
    "n_matches",
    "n_inliers",
    "n_valid_label_inliers",
    "med_deg",
    "p90_deg",
    "med_px_b560",
    "signed_mean_dx_b560",
    "signed_mean_dy_b560",
]

# ---------------- synthetic textured plane, two pinhole cameras ----------------
IP_W, IP_H = 960, 720  # cached iPhone frame
DS_W, DS_H = 1752, 1168  # DSLR native
PLANE_Z = 2.0  # world plane z = 2, fronto-parallel to the iPhone (world = iPhone camera)
TEX_N, TEX_HALF = 4096, 8.0  # texture covers [-8, 8] m on both axes


def _k(fx, fy, cx, cy):
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def _scaled(k, sx, sy):
    k = k.copy()
    k[0] *= sx
    k[1] *= sy
    return k


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    tex = np.zeros((TEX_N, TEX_N), np.float32)
    for n, wgt in ((64, 1.0), (256, 0.7), (1024, 0.5)):
        layer = rng.random((n, n), dtype=np.float32)
        tex += wgt * cv2.resize(layer, (TEX_N, TEX_N), interpolation=cv2.INTER_CUBIC)
    tex = (tex - tex.min()) / (tex.max() - tex.min())
    return (tex * 255).astype(np.uint8)


def _rays(k, w, h, pose):
    """World centre and per-pixel world ray (camera z = 1) through pixel centres
    (corner-origin convention: pixel j spans [j, j + 1])."""
    j, i = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    pix = np.stack([j, i, np.ones_like(j)], -1) @ np.linalg.inv(k).T
    r, t = pose[:3, :3], pose[:3, 3]
    return -r.T @ t, pix @ r  # rows of (pix @ r) are r.T @ pix


def _render(k, w, h, pose, tex):
    c, d = _rays(k, w, h, pose)
    s = (PLANE_Z - c[2]) / d[..., 2]  # camera depth, since the camera-frame ray has z = 1
    x = c + s[..., None] * d
    u = (x[..., 0] + TEX_HALF) / (2 * TEX_HALF) * TEX_N - 0.5
    v = (x[..., 1] + TEX_HALF) / (2 * TEX_HALF) * TEX_N - 0.5
    img = cv2.remap(tex, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR)
    return img, s.astype(np.float32)


def _rot_y(deg):
    a = math.radians(deg)
    r = np.eye(4)
    r[0, 0], r[0, 2], r[2, 0], r[2, 2] = math.cos(a), math.sin(a), -math.sin(a), math.cos(a)
    return r


def _dslr_pose():
    r = _rot_y(12.0)[:3, :3]
    c = np.array([0.35, 0.05, -0.25])
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, -r @ c
    return t


def _synthetic_scene(tmp: Path, *, label_dslr_pose: np.ndarray | None = None):
    """One crossed pair under tmp/scannetpp/_train_cache/s0/crossed. Images are
    rendered with the TRUE DSLR pose; the index may carry a different one."""
    root = tmp / "scannetpp"
    out = root / "_train_cache" / "s0" / "crossed"
    for sub in ("frames", "depth", "depth_dslr"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    tex = _texture()
    k_ip = _k(725.0, 725.0, 480.0, 360.0)
    k_ds = _k(466.0, 466.0, 876.0, 584.0)
    pose_a, pose_b = np.eye(4), _dslr_pose()
    img_a, _ = _render(k_ip, IP_W, IP_H, pose_a, tex)
    img_b, _ = _render(k_ds, DS_W, DS_H, pose_b, tex)
    cv2.imwrite(str(out / "frames" / "frame_000001.png"), img_a)
    cv2.imwrite(str(out / "frames" / "DSC00001.png"), img_b)
    k_ip_d = _scaled(k_ip, 560 / IP_W, 420 / IP_H)
    k_ds_d = _scaled(k_ds, 560 / DS_W, 373 / DS_H)
    _, d_a = _render(k_ip_d, 560, 420, pose_a, tex)
    _, d_b = _render(k_ds_d, 560, 373, pose_b, tex)
    np.save(out / "depth" / "frame_000001.npy", d_a.astype(np.float16))
    np.save(out / "depth_dslr" / "DSC00001.npy", d_b.astype(np.float16))
    np.savez(
        out / "index.npz",
        iphone_image=np.array(["scannetpp/_train_cache/s0/crossed/frames/frame_000001.png"]),
        dslr_image=np.array(["scannetpp/_train_cache/s0/crossed/frames/DSC00001.png"]),
        iphone_name=np.array(["frame_000001"]),
        dslr_name=np.array(["DSC00001"]),
        iphone_pose=pose_a[None],
        dslr_pose=(pose_b if label_dslr_pose is None else label_dslr_pose)[None],
        k_iphone=k_ip_d,
        k_dslr=k_ds_d,
    )
    cfg = tmp / "cfg.json"
    cfg.write_text(json.dumps({"train": ["s0"], "crossed_exclude": []}))
    return root, cfg


def test_known_pose_label_is_exact_and_sift_recovers_zero(tmp_path):
    root, cfg = _synthetic_scene(tmp_path)
    rows = xr.scene_rows(root, "s0", cfg)
    assert len(rows) == 1
    r = rows[0]
    assert (r["iphone_name"], r["dslr_name"]) == ("frame_000001", "DSC00001")
    assert r["n_valid_label_inliers"] >= 100
    assert r["n_valid_label_inliers"] <= r["n_inliers"] <= r["n_matches"]
    assert r["med_deg"] < 0.03, r
    assert r["med_px_b560"] < 0.25, r
    # SIFT's heavy localisation tail moves the MEAN by about 0.1 B-grid px here;
    # the convention itself is pinned without SIFT in the next test
    assert abs(r["signed_mean_dx_b560"]) < 0.2, r
    assert abs(r["signed_mean_dy_b560"]) < 0.2, r


def _analytic_matches(tmp: Path):
    """Exact correspondences: an iPhone pixel grid (OpenCV coords) and its projection
    through the true plane and pose into the DSLR image (OpenCV coords)."""
    j, i = np.meshgrid(np.arange(40.0, IP_W - 40, 37.0), np.arange(40.0, IP_H - 40, 29.0))
    pa = np.stack([j.ravel(), i.ravel()], 1) + 0.3  # off the pixel centres on purpose
    k_ip = _k(725.0, 725.0, 480.0, 360.0)
    k_ds = _k(466.0, 466.0, 876.0, 584.0)
    rays = np.hstack([pa + 0.5, np.ones((len(pa), 1))]) @ np.linalg.inv(k_ip).T
    xb = (rays * PLANE_Z) @ _dslr_pose()[:3, :3].T + _dslr_pose()[:3, 3]
    hb = xb @ k_ds.T
    pb = hb[:, :2] / hb[:, 2:] - 0.5
    return pa, pb


@pytest.mark.parametrize("mode", ["nearest", "bilinear"])
def test_pixel_centre_convention_is_exact_on_analytic_matches(tmp_path, mode):
    root, cfg = _synthetic_scene(tmp_path)
    ds = xd.ScanNetPPCrossed(root, config_path=cfg, paste_p=0.0, depth_resize="nearest-exact")
    geom = ds.label_geometry(0)
    pa, pb = _analytic_matches(tmp_path)
    nv, st = xr.residual_stats(geom, pa, pb, (IP_W, IP_H), (DS_W, DS_H), mode)
    assert nv > 0.9 * len(pa)
    # what remains is romatch's own projection term x / (z + 1e-4): at z = 2 m it pulls
    # the label 5e-5 of its coordinate toward the origin (about 0.013 px, 0.0055 deg);
    # the loss sees the same label, so it is part of the label, not a residual error
    assert st["med_deg"] < 0.01, st
    assert abs(st["signed_mean_dx_b560"]) < 0.02 and abs(st["signed_mean_dy_b560"]) < 0.02, st
    # a half-pixel slip on the DSLR side is 0.16 B-grid px and must be visible
    _, slip = xr.residual_stats(geom, pa, pb - 0.5, (IP_W, IP_H), (DS_W, DS_H), mode)
    assert slip["signed_mean_dx_b560"] > 0.12 and slip["signed_mean_dy_b560"] > 0.2, slip


def test_rotated_dslr_pose_recovers_the_injected_angle(tmp_path):
    root, cfg = _synthetic_scene(tmp_path, label_dslr_pose=_rot_y(0.5) @ _dslr_pose())
    r = xr.scene_rows(root, "s0", cfg)[0]
    # rays at elevation phi from the rotation plane move by about 0.5 cos(phi) deg
    assert 0.42 < r["med_deg"] < 0.51, r
    assert r["n_valid_label_inliers"] >= 100


def test_scene_rows_are_deterministic(tmp_path):
    root, cfg = _synthetic_scene(tmp_path)
    assert xr.scene_rows(root, "s0", cfg) == xr.scene_rows(root, "s0", cfg)


# ---------------- the gate in the dataset ----------------
def _fake_cache(root: Path, sid: str, n: int) -> list[tuple[str, str]]:
    out = root / "_train_cache" / sid / "crossed"
    out.mkdir(parents=True)
    eye = np.eye(4)
    keys = [(f"frame_{i:06d}", f"DSC{i:05d}") for i in range(n)]
    np.savez(
        out / "index.npz",
        iphone_image=np.array([f"scannetpp/{sid}/{a}.jpg" for a, _ in keys]),
        dslr_image=np.array([f"scannetpp/{sid}/{b}.jpg" for _, b in keys]),
        iphone_name=np.array([a for a, _ in keys]),
        dslr_name=np.array([b for _, b in keys]),
        iphone_pose=np.repeat(eye[None], n, 0),
        dslr_pose=np.repeat(eye[None], n, 0),
        k_iphone=np.eye(3),
        k_dslr=np.eye(3),
    )
    return keys


def _write_csv(
    root: Path, sid: str, rows, *, sha: str | None = None, mode: str = "bilinear", prov=True
) -> None:
    """A residual csv as the audit script writes it; provenance defaults to the
    current index and the loader's default depth resize (bilinear)."""
    out = root / "_train_cache" / sid / "crossed"
    sha = sha or xd.index_sha256(out / "index.npz")
    with (out / "label_agreement.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(COLUMNS + (["index_sha256", "depth_resize"] if prov else []))
        for ip, ds, med, nv in rows:
            med_s = "" if med is None else f"{med:.6f}"
            row = [ip, ds, 100, 60, nv, med_s, med_s, med_s, "0.0", "0.0"]
            w.writerow(row + ([sha, mode] if prov else []))


def _cfg(tmp: Path, sids, gate=GATE) -> Path:
    c = {"train": list(sids), "crossed_exclude": []}
    if gate is not None:
        c["crossed_pair_gate"] = dict(gate, unit="deg", rule="test", decided="2026-10-13")
    tmp.mkdir(parents=True, exist_ok=True)
    p = tmp / "cfg_gate.json"
    p.write_text(json.dumps(c))
    return p


def test_gate_keeps_drops_and_counts_unverifiable(tmp_path, capsys):
    spp = tmp_path / "scannetpp"
    keys = _fake_cache(spp, "s0", 5)
    _write_csv(
        spp,
        "s0",
        [
            (*keys[0], 0.10, 40),  # keep
            (*keys[1], 0.30, 15),  # keep: both bounds are inclusive
            (*keys[2], 0.31, 40),  # drop: residual
            (*keys[3], 0.05, 14),  # unverifiable: too few label-valid inliers
            (*keys[4], None, 0),  # unverifiable: no inliers, no residual
        ],
    )
    ds = xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]))
    kept = [(Path(it["ip_image"]).stem, Path(it["dslr_image"]).stem) for it in ds.items]
    assert kept == [keys[0], keys[1]]
    assert (ds.n_ungated, ds.n_unverifiable) == (5, 2)
    assert ds.gate_kept_per_scene == {"s0": (2, 5)}
    out = capsys.readouterr().out
    assert (
        "[crossed gate] kept 2 of 5 pairs (<= 0.30 deg, >= 15 inliers), 2 unverifiable dropped"
        in out
    )
    assert "of 5" in ds.gate_note


def test_gate_from_an_explicit_dict_overrides_the_config(tmp_path):
    spp = tmp_path / "scannetpp"
    keys = _fake_cache(spp, "s0", 2)
    _write_csv(spp, "s0", [(*keys[0], 0.10, 40), (*keys[1], 0.35, 40)])
    loose = {"max_median_deg": 0.40, "min_valid_inliers": 15}
    ds = xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]), gate=loose)
    assert len(ds) == 2


def test_config_without_a_gate_key_stays_ungated_but_says_so(tmp_path, capsys):
    spp = tmp_path / "scannetpp"
    _fake_cache(spp, "s0", 2)  # no residual csv: an ungated build must not look for one
    ds = xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"], gate=None))
    assert ds.gate is None and len(ds) == 2
    # a missing or misspelled key must not switch the gate off silently (review, 3)
    assert ds.gate_note == ", UNGATED: no crossed_pair_gate in the config"
    out = capsys.readouterr().out
    assert "[crossed gate] OFF: no crossed_pair_gate in" in out and "all 2 pairs kept" in out


def test_explicit_gate_none_is_quiet(tmp_path, capsys):
    spp = tmp_path / "scannetpp"
    _fake_cache(spp, "s0", 2)
    ds = xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]), gate=None)
    assert ds.gate_note == "" and "[crossed gate]" not in capsys.readouterr().out


def test_gate_dict_without_a_bound_raises(tmp_path):
    spp = tmp_path / "scannetpp"
    _fake_cache(spp, "s0", 1)
    with pytest.raises(ValueError, match="min_valid_inliers"):
        xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]), gate={"max_median_deg": 0.3})


def test_csv_from_another_cache_build_raises(tmp_path):
    spp = tmp_path / "scannetpp"
    keys = _fake_cache(spp, "s0", 2)
    # same keys, so the key check alone would pass: the residuals belong to old labels
    _write_csv(spp, "s0", [(*keys[0], 0.1, 40), (*keys[1], 0.1, 40)], sha="0" * 64)
    with pytest.raises(ValueError, match="index_sha256"):
        xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]))


def test_csv_for_another_depth_resize_raises(tmp_path):
    spp = tmp_path / "scannetpp"
    keys = _fake_cache(spp, "s0", 1)
    _write_csv(spp, "s0", [(*keys[0], 0.1, 40)], mode="nearest-exact")
    with pytest.raises(ValueError, match="depth_resize"):
        xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]))  # loader default: bilinear
    ds = xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]), depth_resize="nearest-exact")
    assert len(ds) == 1


def test_csv_without_provenance_columns_raises(tmp_path):
    spp = tmp_path / "scannetpp"
    keys = _fake_cache(spp, "s0", 1)
    _write_csv(spp, "s0", [(*keys[0], 0.1, 40)], prov=False)
    with pytest.raises(ValueError, match="index_sha256"):
        xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]))


def test_residual_script_writes_provenance_and_redoes_a_changed_index(tmp_path):
    root, cfg = _synthetic_scene(tmp_path)
    out = tmp_path / "run"
    (out / "scenes").mkdir(parents=True)
    _, n, _ = xr.run_scene(str(root), "s0", str(out), str(cfg), False)
    assert n == 1
    idx = root / "_train_cache" / "s0" / "crossed" / "index.npz"
    with (idx.parent / "label_agreement.csv").open(newline="", encoding="utf-8") as fh:
        row = next(csv.DictReader(fh))
    assert row["index_sha256"] == xd.index_sha256(idx)
    assert row["depth_resize"] == "nearest-exact"
    assert xr.run_scene(str(root), "s0", str(out), str(cfg), False)[1] is None  # up to date
    # the cache is rebuilt with the same pair selection (new labels, same keys)
    _synthetic_scene(tmp_path, label_dslr_pose=_rot_y(0.5) @ _dslr_pose())
    _, n2, _ = xr.run_scene(str(root), "s0", str(out), str(cfg), False)
    assert n2 == 1, "a stale csv was kept because both csvs existed"
    res, prov = xd.read_label_agreement(idx.parent / "label_agreement.csv")
    assert prov == {(xd.index_sha256(idx), "nearest-exact")}
    assert res[("frame_000001", "DSC00001")][0] > 0.4  # the new labels' 0.5 deg error


def test_gate_fingerprint_names_each_csv_the_gate_reads(tmp_path):
    spp = tmp_path / "scannetpp"
    for sid in ("s0", "s1", "bad"):
        keys = _fake_cache(spp, sid, 1)
        _write_csv(spp, sid, [(*keys[0], 0.1, 40)])
    cfg = _cfg(tmp_path, ["s0", "s1", "bad", "nocache"])
    c = json.loads(cfg.read_text())
    c["crossed_exclude"] = ["bad"]
    cfg.write_text(json.dumps(c))
    fp = xd.gate_fingerprint(spp, ["s0", "s1", "bad", "nocache"], config_path=cfg)
    assert sorted(fp) == [
        "scannetpp/_train_cache/s0/crossed/label_agreement.csv",
        "scannetpp/_train_cache/s1/crossed/label_agreement.csv",
    ]
    keys = _fake_cache(spp, "s2", 1)
    _write_csv(spp, "s2", [(*keys[0], 0.1, 40)])
    before = xd.gate_fingerprint(spp, ["s2"], config_path=cfg)
    _write_csv(spp, "s2", [(*keys[0], 0.2, 40)])  # a --force rerun with other residuals
    assert xd.gate_fingerprint(spp, ["s2"], config_path=cfg) != before
    ungated = _cfg(tmp_path / "u", ["s0"], gate=None)
    assert xd.gate_fingerprint(spp, ["s0"], config_path=ungated) == {}


def test_gate_none_items_follow_the_index_rows(tmp_path):
    """Independent of the gate code: gate=None lists every index row, in order,
    with the index's own fields (the ungated loader's contract)."""
    spp = tmp_path / "scannetpp"
    _fake_cache(spp, "s0", 4)
    z = np.load(spp / "_train_cache" / "s0" / "crossed" / "index.npz")
    ds = xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]), gate=None)
    assert len(ds) == len(z["iphone_image"])
    for i, it in enumerate(ds.items):
        assert it["ip_image"] == str(z["iphone_image"][i])
        assert it["dslr_image"] == str(z["dslr_image"][i])
        assert it["depth"].stem == str(z["iphone_name"][i])
        assert it["depth_b"].stem == str(z["dslr_name"][i])
        assert np.array_equal(it["ip_pose"], z["iphone_pose"][i])
        assert np.array_equal(it["dslr_pose"], z["dslr_pose"][i])


def test_missing_csv_raises(tmp_path):
    spp = tmp_path / "scannetpp"
    _fake_cache(spp, "s0", 2)
    with pytest.raises(FileNotFoundError, match="label_agreement"):
        xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]))


def test_index_row_without_residual_raises(tmp_path):
    spp = tmp_path / "scannetpp"
    keys = _fake_cache(spp, "s0", 3)
    _write_csv(spp, "s0", [(*keys[0], 0.1, 40), (*keys[1], 0.1, 40)])
    with pytest.raises(ValueError, match="without a residual"):
        xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]))


def test_residual_row_without_index_row_raises(tmp_path):
    spp = tmp_path / "scannetpp"
    keys = _fake_cache(spp, "s0", 2)
    rows = [(*keys[0], 0.1, 40), (*keys[1], 0.1, 40), ("frame_999999", "DSC99999", 0.1, 40)]
    _write_csv(spp, "s0", rows)
    with pytest.raises(ValueError, match="without an index row"):
        xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]))


def test_duplicate_residual_rows_raise(tmp_path):
    spp = tmp_path / "scannetpp"
    keys = _fake_cache(spp, "s0", 1)
    _write_csv(spp, "s0", [(*keys[0], 0.1, 40), (*keys[0], 0.2, 40)])
    with pytest.raises(ValueError, match="duplicate"):
        xd.ScanNetPPCrossed(spp, config_path=_cfg(tmp_path, ["s0"]))


def test_gate_none_is_bit_identical_to_ungated(tmp_path):
    root, _ = _synthetic_scene(tmp_path)
    kw = dict(paste_p=0.0, depth_resize="nearest-exact")
    plain = xd.ScanNetPPCrossed(root, config_path=_cfg(tmp_path / "a", ["s0"], gate=None), **kw)
    # the config HAS a gate and no residual csv exists: gate=None must not read it
    off = xd.ScanNetPPCrossed(root, config_path=_cfg(tmp_path / "b", ["s0"]), gate=None, **kw)
    assert off.gate is None and off.n_ungated == len(off) == len(plain)
    assert [str(it) for it in off.items] == [str(it) for it in plain.items]
    a, b = plain[0], off[0]
    assert a.keys() == b.keys()
    for k in a:
        if torch.is_tensor(a[k]):
            assert torch.equal(a[k], b[k]), k
        else:
            assert a[k] == b[k], k


def test_label_geometry_is_what_getitem_returns(tmp_path):
    root, cfg = _synthetic_scene(tmp_path)
    ds = xd.ScanNetPPCrossed(root, config_path=cfg, paste_p=0.0, depth_resize="nearest-exact")
    g, s = ds.label_geometry(0), ds[0]
    pairs = (
        ("d_a", "im_A_depth"),
        ("d_b", "im_B_depth"),
        ("K1", "K1"),
        ("K2", "K2"),
        ("T_1to2", "T_1to2"),
    )
    for gk, sk in pairs:
        assert torch.equal(g[gk], s[sk]), gk


def test_val_sets_are_gated_and_ungated(tmp_path):
    spp = tmp_path / "scannetpp"
    keys = _fake_cache(spp, "s0", 3)
    _write_csv(spp, "s0", [(*keys[0], 0.1, 40), (*keys[1], 0.9, 40), (*keys[2], 0.1, 3)])
    sets = xd.crossed_val_sets(spp, scenes=["s0"], config_path=_cfg(tmp_path, ["s0"]))
    assert set(sets) == {"scannetpp_crossed", "scannetpp_crossed_ungated"}
    assert len(sets["scannetpp_crossed"]) == 1
    assert len(sets["scannetpp_crossed_ungated"]) == 3
    assert sets["scannetpp_crossed_ungated"].gate is None


def test_shipped_config_pins_the_gate():
    cfg = json.loads((ROOT / "configs" / "scannetpp_eval_scenes.json").read_text(encoding="utf-8"))
    g = cfg["crossed_pair_gate"]
    assert g["max_median_deg"] == 0.30
    assert g["min_valid_inliers"] == 15
    assert g["decided"] == "2026-10-13"
    assert g["unit"] and g["rule"]


def test_run_header_cell_line_names_the_gated_count(tmp_path):
    v1 = pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")
    spp = tmp_path / "scannetpp"
    keys = _fake_cache(spp, "s0", 3)
    _write_csv(spp, "s0", [(*keys[0], 0.1, 40), (*keys[1], 0.9, 40), (*keys[2], 0.1, 3)])
    ds = xd.ScanNetPPCrossed(spp, scenes=["s0"], config_path=_cfg(tmp_path, ["s0"]))
    assert v1.cell_note("scannetpp_crossed", 0.15, ds) == (
        "scannetpp_crossed=0.150 (n=1, gated: kept 1 of 3)"
    )
    assert v1.cell_note("hs_zero", 0.025, list(range(7))) == "hs_zero=0.025 (n=7)"


def test_trainer_crossed_cells_read_the_cfg_dir_config_and_fingerprint_its_csvs(tmp_path):
    """Both trainers build the crossed cells through these v1 helpers: the gate comes
    from --cfg-dir (not the repo config), and the csvs of train AND val scenes enter
    the checkpoint fingerprint."""
    v1 = pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")
    data = tmp_path / "data"
    sids = [f"s{i}" for i in range(v1.SPP_VAL + 2)]
    for sid in sids:
        keys = _fake_cache(data / "scannetpp", sid, 2)
        _write_csv(data / "scannetpp", sid, [(*keys[0], 0.1, 40), (*keys[1], 0.35, 40)])
    cfg_dir = tmp_path / "cfg"
    cfg_dir.mkdir()
    loose = {"max_median_deg": 0.40, "min_valid_inliers": 15}  # the repo config pins 0.30
    c = {"train": sids, "crossed_exclude": [], "crossed_pair_gate": loose}
    (cfg_dir / "scannetpp_eval_scenes.json").write_text(json.dumps(c))
    ds, x_val, fp = v1.build_crossed_train(data, cfg_dir, seed=0)
    assert ds.gate == loose and len(ds) == 2 * 2  # 2 train scenes, both pairs pass 0.40
    assert x_val == sids[-v1.SPP_VAL :]
    assert len(fp) == len(sids)
    assert all(k.startswith("scannetpp/_train_cache/") for k in fp)
    val = v1.build_crossed_val(data, cfg_dir, x_val)
    assert len(val["scannetpp_crossed"]) == 2 * v1.SPP_VAL
    assert len(val["scannetpp_crossed_ungated"]) == 2 * v1.SPP_VAL
