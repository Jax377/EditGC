"""Selectable training depth resize.

romatch's shipped depth resize (``get_depth_tuple_transform_ops``: torchvision
``Resize(BILINEAR)``, antialias on) blends depths across edges and pulls zero holes
into valid pixels; the training recipe uses ``nearest-exact``.
These tests pin (a) what each op does to a hole and a depth edge, (b) that the
``bilinear`` setting of every loader is bit-identical to the romatch op runs 1 to 4
trained with, (c) the MegaDepth replay override of ``MegadepthScene.depth_transform_ops``,
(d) rank handling: ``F.interpolate`` reads a 3-D ``(1, H, W)`` tensor as 1-D
``(N, C, L)``, so the builder must wrap every rank to 4-D and restore it.
Synthetic fixtures only; no data files."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812
from PIL import Image

# scripts/training/* import romatch at module level; skip rather than error collection
pytest.importorskip("romatch", reason="romatch not installed")
pytest.importorskip("h5py", reason="h5py not installed")

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "training"))

import blendedmvs_pairs as bp
import depth_resize as dr
import h5py
import hypersim_pairs as hp
import scannetpp_crossed_dataset as xd
import scannetpp_train_pairs as sp
from romatch.utils import get_depth_tuple_transform_ops

MODES = ("bilinear", "nearest-exact")


def romatch_op(d: torch.Tensor, size) -> torch.Tensor:
    """The op runs 1 to 4 trained with, called exactly as the loaders call it."""
    return get_depth_tuple_transform_ops(resize=size)((d,))[0]


def nearest_exact(d4: torch.Tensor, size) -> torch.Tensor:
    return F.interpolate(d4, size=size, mode="nearest-exact")


def edge_hole_depth(n: int = 9) -> np.ndarray:
    """n x n (n = 3m): vertical depth edge 5 | 10 after the first third, and a
    centred (n/3) x (n/3) zero hole on the 10 side."""
    t = n // 3
    d = np.full((n, n), 10.0, dtype=np.float32)
    d[:, :t] = 5.0
    d[t : 2 * t, t : 2 * t] = 0.0
    return d


# (a) what the two ops do to a hole and an edge


def test_one_d_demo_row_blends_under_bilinear_and_stays_exact_under_nearest():
    """Resize the depth row [5,5,5,0,0,0,10,10,10] (0 = hole) resized to 3 px."""
    row = torch.tensor([5, 5, 5, 0, 0, 0, 10, 10, 10], dtype=torch.float32)[None, None, None]
    bil = dr.depth_tuple_ops((1, 3), "bilinear")((row,))[0][0, 0, 0]
    ne = dr.depth_tuple_ops((1, 3), "nearest-exact")((row,))[0][0, 0, 0]
    assert torch.allclose(bil, torch.tensor([4.375, 5.0 / 3.0, 8.75]), atol=1e-5)
    assert torch.equal(ne, torch.tensor([5.0, 0.0, 10.0]))


def test_hole_and_edge_three_times_down():
    d = torch.from_numpy(edge_hole_depth(9))[None, None]
    ne = dr.depth_tuple_ops((3, 3), "nearest-exact")((d,))[0][0, 0]
    bil = dr.depth_tuple_ops((3, 3), "bilinear")((d,))[0][0, 0]

    # nearest-exact reads native pixel 3k+1: exact native values, the hole stays 0
    assert torch.equal(ne, d[0, 0, 1::3, 1::3])
    assert torch.equal(ne, torch.tensor([[5.0, 10.0, 10.0], [5.0, 0.0, 10.0], [5.0, 10.0, 10.0]]))

    # bilinear (antialias) blends: nonzero over the pure-hole centre, values off both surfaces
    expected = torch.tensor(
        [
            [5.468750, 8.472222, 9.843750],
            [4.652778, 3.395062, 9.027779],
            [5.468750, 8.472223, 9.843750],
        ]
    )
    assert torch.allclose(bil, expected, atol=1e-5)
    assert bil[1, 1] > 0.0
    assert not torch.isin(bil, torch.tensor([0.0, 5.0, 10.0])).any()


# (b) bilinear reproduces runs 1 to 4 bit for bit


@pytest.mark.parametrize("module", [hp, sp, xd, bp], ids=lambda m: m.__name__)
@pytest.mark.parametrize("size", [(24, 32), (60, 70)], ids=["down", "up"])
def test_bilinear_builder_bit_identical_to_romatch(module, size):
    g = torch.Generator().manual_seed(0)
    d = torch.rand((1, 1, 37, 53), generator=g) * 20.0
    d[0, 0, 10:15, 20:30] = 0.0
    ours = module.depth_tuple_ops(size, "bilinear")((d, d * 0.5))
    ref = get_depth_tuple_transform_ops(resize=size)((d, d * 0.5))
    assert all(torch.equal(a, b) for a, b in zip(ours, ref, strict=True))


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError, match="depth resize"):
        dr.depth_tuple_ops((8, 8), "bicubic")


# (b) end to end through each loader

N, R = 18, 6  # native side, training side (3x down)


def _h5w(path: Path, arr) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset", data=arr)


def _rgb(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (N, N, 3), dtype=np.uint8)).save(path)


def _hypersim(tmp: Path, mode: str):
    scene = tmp / "hs" / "ai_900_001"
    final = scene / "images" / "scene_cam_00_final_hdf5"
    geom = scene / "images" / "scene_cam_00_geometry_hdf5"
    detail = scene / "_detail"
    (detail).mkdir(parents=True)
    (detail / "metadata_scene.csv").write_text(
        "parameter_name,parameter_value\nmeters_per_asset_unit,1.0\n"
    )
    (scene / ".downloaded").write_text("ok\n")
    depth = edge_hole_depth(N)
    depth[depth == 0] = np.nan  # Hypersim marks no geometry with NaN
    for i in range(2):
        rgb = np.full((N, N, 3), 0.5, dtype=np.float32)
        for layer in ("color", "diffuse_reflectance", "diffuse_illumination", "residual"):
            _h5w(final / f"frame.{i:04d}.{layer}.hdf5", rgb)
        _h5w(geom / f"frame.{i:04d}.depth_meters.hdf5", depth)
        _h5w(geom / f"frame.{i:04d}.semantic.hdf5", np.zeros((N, N), dtype=np.int16))
    _h5w(detail / "cam_00" / "camera_keyframe_orientations.hdf5", np.stack([np.eye(3)] * 2))
    _h5w(detail / "cam_00" / "camera_keyframe_positions.hdf5", np.zeros((2, 3)))
    with pytest.warns(UserWarning, match="no entry in the camera table"):
        ds = hp.HypersimPairs(
            tmp / "hs",
            ["ai_900_001"],
            ht=R,
            wt=R,
            strides=(1,),
            cells={"native": 1.0},
            paste_p=0.0,
            depth_resize=mode,
        )
        k_eff, _ = ds._camera("ai_900_001", N, N)
        native = torch.from_numpy(ds._depth_z(geom, 0, k_eff))
        sample = ds[0]
    return sample, native


def _blendedmvs(tmp: Path, mode: str):
    scene = tmp / "bmvs" / "PID0"
    for d in ("blended_images", "cams", "rendered_depth_maps"):
        (scene / d).mkdir(parents=True)
    k = np.array([[20.0, 0, N / 2], [0, 20.0, N / 2], [0, 0, 1]])
    depth = edge_hole_depth(N)
    for fid in range(2):
        _rgb(scene / "blended_images" / f"{fid:08d}.jpg")
        with open(scene / "rendered_depth_maps" / f"{fid:08d}.pfm", "wb") as f:
            f.write(b"Pf\n" + f"{N} {N}\n".encode() + b"-1.0\n")
            np.flipud(depth).astype("<f4").tofile(f)
        ext = np.eye(4)
        rows = [" ".join(f"{v:.6f}" for v in r) for r in ext]
        krows = [" ".join(f"{v:.6f}" for v in r) for r in k]
        (scene / "cams" / f"{fid:08d}_cam.txt").write_text(
            "extrinsic\n" + "\n".join(rows) + "\n\nintrinsic\n" + "\n".join(krows) + "\n\n1 2\n"
        )
    (scene / "cams" / "pair.txt").write_text("2\n0\n1 1 100.0\n1\n1 0 100.0\n")
    ds = bp.BlendedMVSPairs(tmp / "bmvs", ["PID0"], ht=R, wt=R, depth_resize=mode)
    return ds[0], torch.from_numpy(depth)


def _scannetpp(tmp: Path, mode: str):
    root = tmp / "scannetpp"
    cache = root / "_train_cache" / "s0"
    (cache / "depth").mkdir(parents=True)
    depth = edge_hole_depth(N)
    depth[depth == 0] = np.nan  # the cache marks mesh holes with NaN
    names = ["f0.jpg", "f1.jpg"]
    for n in names:
        _rgb(tmp / "scannetpp" / "s0" / n)
        np.save(cache / "depth" / f"{Path(n).stem}.npy", depth)
    np.savez(
        cache / "index.npz",
        pairs=np.array([[0, 1]]),
        images=np.array([f"scannetpp/s0/{n}" for n in names]),
        names=np.array(names),
        poses=np.stack([np.eye(4)] * 2),
        k=np.array([[20.0, 0, N / 2], [0, 20.0, N / 2], [0, 0, 1]]),
    )
    ds = sp.ScanNetPPPairs(root, scenes=["s0"], ht=R, wt=R, paste_p=0.0, depth_resize=mode)
    return ds[0], torch.from_numpy(np.nan_to_num(depth, nan=0.0))


def _scannetpp_crossed(tmp: Path, mode: str):
    root = tmp / "scannetpp"
    out = root / "_train_cache" / "s0" / "crossed"
    (out / "depth").mkdir(parents=True)
    (out / "depth_dslr").mkdir(parents=True)
    depth = edge_hole_depth(N)
    depth[depth == 0] = np.nan
    np.save(out / "depth" / "ip0.npy", depth)
    np.save(out / "depth_dslr" / "ds0.npy", depth)
    _rgb(tmp / "scannetpp" / "s0" / "ip0.jpg")
    _rgb(tmp / "scannetpp" / "s0" / "ds0.jpg")
    k = np.array([[20.0, 0, N / 2], [0, 20.0, N / 2], [0, 0, 1]])
    np.savez(
        out / "index.npz",
        iphone_image=np.array(["scannetpp/s0/ip0.jpg"]),
        dslr_image=np.array(["scannetpp/s0/ds0.jpg"]),
        iphone_name=np.array(["ip0"]),
        dslr_name=np.array(["ds0"]),
        iphone_pose=np.eye(4)[None],
        dslr_pose=np.eye(4)[None],
        k_iphone=k,
        k_dslr=k,
    )
    cfg = tmp / "cfg.json"
    cfg.write_text(json.dumps({"train": ["s0"], "crossed_exclude": []}))
    ds = xd.ScanNetPPCrossed(
        root, scenes=["s0"], config_path=cfg, ht=R, wt=R, paste_p=0.0, depth_resize=mode
    )
    return ds[0], torch.from_numpy(np.nan_to_num(depth, nan=0.0))


LOADERS = {
    "hypersim": _hypersim,
    "blendedmvs": _blendedmvs,
    "scannetpp": _scannetpp,
    "scannetpp_crossed": _scannetpp_crossed,
}


@pytest.mark.parametrize("loader", list(LOADERS))
def test_loader_sample_depth_follows_the_flag(tmp_path, loader):
    out = {}
    for mode in MODES:
        sample, native = LOADERS[loader](tmp_path / mode, mode)
        out[mode] = sample
        for key in ("im_A_depth", "im_B_depth"):
            got = sample[key]
            assert got.shape == (R, R)
            if mode == "bilinear":  # exactly what runs 1 to 4 saw
                assert torch.equal(got, romatch_op(native[None, None], (R, R))[0, 0])
            else:  # the native depth at the mapped pixel 3k+1, holes kept at 0
                assert torch.equal(got, nearest_exact(native[None, None], (R, R))[0, 0])
                assert torch.equal(got, native[1::3, 1::3])
    assert not torch.equal(out["bilinear"]["im_A_depth"], out["nearest-exact"]["im_A_depth"])


@pytest.mark.parametrize(
    "build",
    [
        lambda: hp.HypersimPairs(Path("."), [], depth_resize="area"),
        lambda: bp.BlendedMVSPairs(Path("."), [], depth_resize="area"),
        lambda: sp.ScanNetPPPairs(Path("."), scenes=[], depth_resize="area"),
        lambda: xd.ScanNetPPCrossed(Path("."), scenes=[], depth_resize="area"),
    ],
    ids=["hypersim", "blendedmvs", "scannetpp", "scannetpp_crossed"],
)
def test_loaders_refuse_an_unknown_mode_before_touching_data(build):
    with pytest.raises(ValueError, match="depth resize"):
        build()


# (c) MegaDepth replay: override MegadepthScene.depth_transform_ops


class _StubScene(torch.utils.data.Dataset):
    """Mimics the two MegadepthScene members the override touches."""

    def __init__(self, ht, wt):
        self.ht, self.wt = ht, wt
        self.depth_transform_ops = get_depth_tuple_transform_ops(resize=(ht, wt))

    def __len__(self):
        return 1

    def resized(self, a, b):  # the call MegadepthScene.__getitem__ makes
        return self.depth_transform_ops((a[None, None], b[None, None]))


def test_megadepth_override_switches_the_scene_ops():
    d = torch.from_numpy(edge_hole_depth(9))
    scenes = [_StubScene(3, 3), _StubScene(3, 3)]
    concat = torch.utils.data.ConcatDataset(scenes)
    shipped = [s.depth_transform_ops for s in scenes]

    assert dr.override_megadepth_depth_ops(concat, "bilinear") == 0
    assert [s.depth_transform_ops for s in scenes] == shipped  # runs 1 to 4: untouched
    before = scenes[0].resized(d, d)
    assert torch.equal(before[0], romatch_op(d[None, None], (3, 3)))

    assert dr.override_megadepth_depth_ops(concat, "nearest-exact") == 2
    for s in scenes:
        a, b = s.resized(d, d)
        assert torch.equal(a[0, 0], d[1::3, 1::3])
        assert torch.equal(b[0, 0], d[1::3, 1::3])
        assert a[0, 0, 1, 1] == 0.0
    assert not torch.equal(before[0], scenes[0].resized(d, d)[0])
    assert dr.override_megadepth_depth_ops(None, "nearest-exact") == 0


def test_megadepth_override_refuses_a_scene_without_the_attribute():
    class Bare(torch.utils.data.Dataset):
        ht = wt = 3

        def __len__(self):
            return 1

    with pytest.raises(AttributeError, match="depth_transform_ops"):
        dr.override_megadepth_depth_ops(torch.utils.data.ConcatDataset([Bare()]), "nearest-exact")


# (d) rank handling


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("shape", [(18, 18), (1, 18, 18), (1, 1, 18, 18)], ids=["2d", "3d", "4d"])
def test_every_rank_works_and_keeps_its_rank(mode, shape):
    d4 = torch.from_numpy(edge_hole_depth(18))[None, None]
    ref = dr.depth_tuple_ops((6, 6), mode)((d4,))[0]
    out_a, out_b = dr.depth_tuple_ops((6, 6), mode)((d4.reshape(shape), d4.reshape(shape)))
    assert out_a.shape == (*shape[:-2], 6, 6)
    assert torch.equal(out_a, ref.reshape(out_a.shape))
    assert torch.equal(out_b, out_a)
    if mode == "nearest-exact":
        assert torch.equal(out_a.reshape(6, 6), d4[0, 0, 1::3, 1::3])


# checkpoint provenance


def test_resume_mismatch_text_compares_the_checkpoint_op():
    assert dr.resume_mismatch({"depth_resize": "nearest-exact"}, "nearest-exact") is None
    msg = dr.resume_mismatch({"depth_resize": "bilinear"}, "nearest-exact")
    assert msg and "bilinear" in msg and "nearest-exact" in msg
    # checkpoints written before the flag existed (runs 1 to 4) used bilinear
    assert dr.resume_mismatch({}, "bilinear") is None
    assert "nearest-exact" in dr.resume_mismatch({}, "nearest-exact")


def test_resume_with_another_op_stops_unless_overridden():
    """A resumed run must not switch its label op mid-run on a log line alone
    (e.g. the bilinear geowarp_b_pilot resumed through a launcher that passes
    nearest-exact)."""
    assert dr.check_resume({"depth_resize": "bilinear"}, "bilinear", allow_change=False) is None
    assert dr.check_resume({}, "bilinear", allow_change=False) is None
    for ck in ({"depth_resize": "bilinear"}, {}):
        with pytest.raises(SystemExit, match="--allow-depth-resize-change"):
            dr.check_resume(ck, "nearest-exact", allow_change=False)
        warn = dr.check_resume(ck, "nearest-exact", allow_change=True)
        assert warn and warn.startswith("WARNING") and "nearest-exact" in warn


# DataLoader workers under spawn/forkserver pickle the dataset


@pytest.mark.parametrize("mode", MODES)
def test_the_op_pickles_and_resizes_the_same_after(mode):
    import pickle

    d = torch.from_numpy(edge_hole_depth(9))[None, None]
    op = dr.depth_tuple_ops((3, 3), mode)
    clone = pickle.loads(pickle.dumps(op))
    assert repr(clone) == repr(op)
    assert torch.equal(clone((d,))[0], op((d,))[0])
