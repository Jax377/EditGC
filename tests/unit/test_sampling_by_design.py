"""Sampling by design: every random draw of a GeoWarp training
item is keyed on (run seed, cell name, item index), the cell schedule and every cell's
index stream are pure functions of the run seed, so the same index gives the same item
in any construction, worker or val pass, and a resume reproduces the uninterrupted
stream. CPU only, tiny synthetic fixtures, no checkpoint and no GPU.

Replaces the c1-hs-native-worker-rng-dup tests of test_train_geowarp_v1_fixes.py
(the --reseed-worker-rng patch they pinned is gone).
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
# the patched RoMa clone first, so the trainer module (nomatch_B guard) imports
sys.path.insert(0, str(ROOT / "external" / "clones" / "roma_v1"))

torch = pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("romatch", reason="romatch not installed")
h5py = pytest.importorskip("h5py", reason="h5py not installed")

import blendedmvs_pairs as bp  # noqa: E402
import extra_cells as ec  # noqa: E402
import hypersim_pairs as hp  # noqa: E402
import sampling as smp  # noqa: E402
import scannetpp_crossed_dataset as xd  # noqa: E402
import scannetpp_train_pairs as sp  # noqa: E402

v1 = pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")

pytestmark = pytest.mark.filterwarnings("ignore:.*no entry in the camera table")

W, H = 64, 48  # native fixture frames; ht = wt = R on the loader grid
R = 32


def _h5w(path: Path, arr) -> None:
    with h5py.File(path, "w") as f:
        f.create_dataset("dataset", data=np.asarray(arr))


def _texture(k: int, w: int = W, h: int = H) -> np.ndarray:
    """A distinct smooth RGB pattern per k (uint8), so every donor and frame differs."""
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    base = 90 + 60 * np.sin(2 * np.pi * (uu * (k + 1) / w + vv / (h + k)))
    return np.clip(np.stack([base, base * 0.8 + 20 * k, 255 - base], -1), 0, 255).astype(np.uint8)


def _write_hypersim(root: Path, n_frames: int = 4, name: str = "ai_900_001") -> None:
    scene = root / name
    final = scene / "images" / "scene_cam_00_final_hdf5"
    geom = scene / "images" / "scene_cam_00_geometry_hdf5"
    detail = scene / "_detail"
    for p in (final, geom, detail / "cam_00"):
        p.mkdir(parents=True)
    (detail / "metadata_scene.csv").write_text(
        "parameter_name,parameter_value\nmeters_per_asset_unit,1.0\n"
    )
    (scene / ".downloaded").write_text("ok\n")
    for i in range(n_frames):
        refl = _texture(i).astype(np.float32) / 255.0
        illum = np.full((H, W, 3), 0.9 + 0.05 * i, dtype=np.float32)
        resid = np.full((H, W, 3), 0.02, dtype=np.float32)
        _h5w(final / f"frame.{i:04d}.diffuse_reflectance.hdf5", refl)
        _h5w(final / f"frame.{i:04d}.diffuse_illumination.hdf5", illum)
        _h5w(final / f"frame.{i:04d}.residual.hdf5", resid)
        _h5w(final / f"frame.{i:04d}.color.hdf5", refl * illum + resid)
        _h5w(geom / f"frame.{i:04d}.depth_meters.hdf5", np.full((H, W), 2.0 + i, np.float32))
    _h5w(detail / "cam_00" / "camera_keyframe_orientations.hdf5", np.stack([np.eye(3)] * n_frames))
    pos = np.zeros((n_frames, 3))
    pos[:, 0] = 0.05 * np.arange(n_frames)
    _h5w(detail / "cam_00" / "camera_keyframe_positions.hdf5", pos)


def _write_multilum(root: Path, scenes=("sc_a", "sc_b"), n_illum: int = 3) -> None:
    for s_i, s in enumerate(scenes):
        d = root / s
        d.mkdir(parents=True)
        for i in range(n_illum):
            Image.fromarray(_texture(3 * s_i + i, 96, 64)).save(d / f"dir_{i}_mip2.jpg", quality=95)


def _write_bmvs(root: Path) -> None:
    scene = root / "PID0"
    for d in ("blended_images", "cams", "rendered_depth_maps"):
        (scene / d).mkdir(parents=True)
    k = np.array([[40.0, 0, W / 2], [0, 40.0, H / 2], [0, 0, 1]])
    for fid in range(2):
        Image.fromarray(_texture(fid)).save(scene / "blended_images" / f"{fid:08d}.jpg")
        with open(scene / "rendered_depth_maps" / f"{fid:08d}.pfm", "wb") as f:
            f.write(b"Pf\n" + f"{W} {H}\n".encode() + b"-1.0\n")
            np.full((H, W), 3.0, "<f4").tofile(f)
        rows = [" ".join(f"{v:.6f}" for v in r) for r in np.eye(4)]
        krows = [" ".join(f"{v:.6f}" for v in r) for r in k]
        (scene / "cams" / f"{fid:08d}_cam.txt").write_text(
            "extrinsic\n" + "\n".join(rows) + "\n\nintrinsic\n" + "\n".join(krows) + "\n\n1 2\n"
        )
    (scene / "cams" / "pair.txt").write_text("2\n0\n1 1 100.0\n1\n1 0 100.0\n")


def _write_scannetpp(root: Path, sid: str = "s0") -> None:
    """One scene id with both caches: a replay index (3 frames) and a crossed index
    (2 iPhone/DSLR rows)."""
    k = np.array([[40.0, 0, W / 2], [0, 40.0, H / 2], [0, 0, 1]])
    cache = root / "_train_cache" / sid
    (cache / "depth").mkdir(parents=True)
    (root / sid).mkdir()
    names = [f"f{i}.jpg" for i in range(3)]
    for i, n in enumerate(names):
        Image.fromarray(_texture(10 + i)).save(root / sid / n)
        np.save(cache / "depth" / f"{Path(n).stem}.npy", np.full((H, W), 2.0 + i, np.float32))
    np.savez(
        cache / "index.npz",
        pairs=np.array([[0, 1], [1, 2], [2, 0]]),
        images=np.array([f"scannetpp/{sid}/{n}" for n in names]),
        names=np.array(names),
        poses=np.stack([np.eye(4)] * 3),
        k=k,
    )
    out = cache / "crossed"
    (out / "depth").mkdir(parents=True)
    (out / "depth_dslr").mkdir(parents=True)
    for i in range(2):
        Image.fromarray(_texture(20 + i)).save(root / sid / f"ip{i}.jpg")
        Image.fromarray(_texture(30 + i)).save(root / sid / f"ds{i}.jpg")
        np.save(out / "depth" / f"ip{i}.npy", np.full((H, W), 2.0, np.float32))
        np.save(out / "depth_dslr" / f"ds{i}.npy", np.full((H, W), 2.0, np.float32))
    np.savez(
        out / "index.npz",
        iphone_image=np.array([f"scannetpp/{sid}/ip{i}.jpg" for i in range(2)]),
        dslr_image=np.array([f"scannetpp/{sid}/ds{i}.jpg" for i in range(2)]),
        iphone_name=np.array(["ip0", "ip1"]),
        dslr_name=np.array(["ds0", "ds1"]),
        iphone_pose=np.stack([np.eye(4)] * 2),
        dslr_pose=np.stack([np.eye(4)] * 2),
        k_iphone=k,
        k_dslr=k,
    )
    cfg = root.parent / "spp_cfg.json"
    if not cfg.is_file():
        cfg.write_text(json.dumps({"train": [sid], "crossed_exclude": []}))


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("data")
    _write_hypersim(root / "hypersim")
    _write_multilum(root / "multilum")
    _write_bmvs(root / "bmvs")
    _write_scannetpp(root / "scannetpp")
    return root


# Every keyed cell, built as the trainer builds it, with every augmentation switched on
# (paste_p = 1) so an item carries as many draws as possible.
def _hs(cells):
    def build(data, seed, stream):
        return hp.HypersimPairs(
            data / "hypersim",
            ["ai_900_001"],
            ht=R,
            wt=R,
            cells=cells,
            paste_p=1.0,
            seed=seed,
            stream=stream,
        )

    return build


KEYED = {
    "hs_native": _hs({"native": 1.0}),
    "hs_zero": _hs({"zero_appearance": 1.0}),
    "hs_crossed": _hs({"crossed": 1.0}),
    "mm_zero": lambda data, seed, stream: ec.MultilumZeroMotion(
        data / "multilum", ht=R, wt=R, paste_p=1.0, seed=seed, stream=stream
    ),
    "homography": lambda data, seed, stream: ec.HomographyPlanarPairs(
        data / "multilum", ht=R, wt=R, relight_p=0.7, paste_p=1.0, seed=seed, stream=stream
    ),
    "replay_scannetpp": lambda data, seed, stream: sp.ScanNetPPPairs(
        data / "scannetpp", scenes=["s0"], ht=R, wt=R, paste_p=1.0, seed=seed, stream=stream
    ),
    "scannetpp_crossed": lambda data, seed, stream: xd.ScanNetPPCrossed(
        data / "scannetpp",
        scenes=["s0"],
        config_path=data / "spp_cfg.json",
        ht=R,
        wt=R,
        paste_p=1.0,
        seed=seed,
        stream=stream,
    ),
}


def _bmvs(data):
    return bp.BlendedMVSPairs(data / "bmvs", ["PID0"], ht=R, wt=R)


def same(a: dict, b: dict) -> bool:
    if a.keys() != b.keys():
        return False
    return all(torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k] for k in a)


# an item is a function of its index, never of what was drawn before
@pytest.mark.parametrize("cell", list(KEYED))
def test_an_item_does_not_depend_on_what_was_drawn_before(data, cell):
    ds = KEYED[cell](data, 0, cell)
    n = len(ds)
    first = [ds[i] for i in range(n)]
    again = KEYED[cell](data, 0, cell)
    for i in reversed(range(n)):  # another construction, opposite order, each index twice
        assert same(again[i], first[i]), (cell, i)
        assert same(again[i], first[i]), (cell, i)


def test_blendedmvs_draws_nothing(data):
    ds = _bmvs(data)
    a = [ds[i] for i in range(len(ds))]
    assert all(same(ds[i], a[i]) for i in reversed(range(len(ds))))
    assert all(same(_bmvs(data)[i], a[i]) for i in range(len(ds)))


@pytest.mark.parametrize("cell", list(KEYED))
def test_seed_stream_and_index_change_the_draws(data, cell):
    base = KEYED[cell](data, 0, cell)
    other_seed = KEYED[cell](data, 1, cell)
    other_stream = KEYED[cell](data, 0, cell + "_other")
    for i in range(len(base)):
        assert not same(base[i], other_seed[i]), (cell, i)
        assert not same(base[i], other_stream[i]), (cell, i)
    assert not same(base[0], base[1])


# two run seeds share no paste tuple
def test_two_run_seeds_share_no_paste_tuple_over_1000_draws(tmp_path, monkeypatch):
    # Audit c1: per-cell seeds seed+0..+4 made run 1's hs_native stream run
    # 0's hs_zero stream, 2.4 to 5 % of paste tuples were shared between A1 seeds.
    _write_multilum(tmp_path / "mm")
    drawn: list[tuple] = []
    real = ec.paste_foreign

    def spy(rng, im, donor, nomatch):
        box = real(rng, im, donor, nomatch)
        drawn.append((donor.tobytes(), *box))
        return box

    monkeypatch.setattr(ec, "paste_foreign", spy)
    tuples = {}
    for seed in (0, 1):
        for cell, cls in (
            ("mm_zero", ec.MultilumZeroMotion),
            ("homography", ec.HomographyPlanarPairs),
        ):
            ds = cls(
                tmp_path / "mm",
                ht=R,
                wt=R,
                paste_p=1.0,
                pairs_per_scene=500,
                seed=seed,
                stream=cell,
            )
            assert len(ds) == 1000
            drawn.clear()
            for i in range(len(ds)):
                ds[i]
            tuples[seed, cell] = set(drawn)
            assert len(drawn) == 1000 and len(tuples[seed, cell]) > 990
    run0 = tuples[0, "mm_zero"] | tuples[0, "homography"]
    run1 = tuples[1, "mm_zero"] | tuples[1, "homography"]
    assert not run0 & run1


# MegaDepth replay: romatch draws from the global numpy RNG
class GlobalRngScene(torch.utils.data.Dataset):
    """Stands in for romatch's MegadepthScene: shake and flip from np.random inside
    __getitem__ (plus python random, which the adapter seeds too)."""

    def __len__(self) -> int:
        return 6

    def __getitem__(self, i):
        shake = np.random.choice(range(-32, 33), size=2)
        flip = np.random.rand() > 0.5
        return {"i": torch.tensor(i), "draws": torch.tensor([*shake, flip, random.random()])}


def _md(seed, stream="replay_megadepth"):
    return smp.KeyedGlobalRng(GlobalRngScene(), seed=seed, stream=stream)


def test_megadepth_adapter_keys_the_global_rng_draws_and_restores_the_global_state():
    np.random.seed(5)
    random.seed(5)
    np_before, py_before = np.random.get_state(), random.getstate()
    a = _md(0)
    first = [a[i] for i in range(len(a))]
    np_after, py_after = np.random.get_state(), random.getstate()
    assert all(np.array_equal(x, y) for x, y in zip(np_before[1:3], np_after[1:3], strict=True))
    assert py_before == py_after
    b = _md(0)
    assert all(same(b[i], first[i]) for i in reversed(range(len(b))))
    assert len(a) == 6
    for i in range(len(a)):
        assert not same(_md(1)[i], first[i])
        assert not same(_md(0, "other")[i], first[i])
    assert not torch.equal(first[0]["draws"], first[1]["draws"])


# across DataLoader workers
def test_two_workers_give_the_same_item_for_the_same_index(data):
    # Audit c1-hs-native-worker-rng-dup: each worker held a copy of one instance RNG,
    # so an item depended on how many items that worker had drawn before. Batch b goes
    # to worker b % 2; per cell, worker 0 reads (first, last) and worker 1 (last, first).
    parts = [KEYED[c](data, 0, c) for c in KEYED] + [_bmvs(data), _md(0)]
    cat = torch.utils.data.ConcatDataset(parts)
    pairs = [(s - n, s - 1) for s, n in zip(cat.cumulative_sizes, map(len, parts), strict=True)]
    order = [j for a, b in pairs for j in (a, b, b, a)]
    batches = list(torch.utils.data.DataLoader(cat, batch_size=1, sampler=order, num_workers=2))
    fresh = torch.utils.data.ConcatDataset(
        [KEYED[c](data, 0, c) for c in KEYED] + [_bmvs(data), _md(0)]
    )
    collate = torch.utils.data.default_collate
    for k, (a, b) in enumerate(pairs):
        w0_a, w1_b, w0_b, w1_a = batches[4 * k : 4 * k + 4]
        assert same(w0_a, w1_a) and same(w0_b, w1_b), (a, b)
        assert same(w0_a, collate([fresh[a]])) and same(w0_b, collate([fresh[b]])), (a, b)


# the training stream: schedule x index streams x items, resumable
SHARES = {
    "hs_native": 0.3,
    "mm_zero": 0.2,
    "homography": 0.2,
    "replay_bmvs": 0.1,
    "replay_megadepth": 0.2,
}
MD_WEIGHTS = torch.tensor([1.0, 0.0, 2.0, 1.0, 0.0, 3.0], dtype=torch.double)


def _stream(data, seed: int, start: int, n: int) -> list[tuple[str, dict]]:
    """n micro-batches of a toy run from micro-step `start`: five cells, batch 2, hs_native
    on two persistent workers as in the trainer, MegaDepth by romatch's scene weights."""
    cells = {
        "hs_native": KEYED["hs_native"](data, seed, "hs_native"),
        "mm_zero": KEYED["mm_zero"](data, seed, "mm_zero"),
        "homography": KEYED["homography"](data, seed, "homography"),
        "replay_bmvs": _bmvs(data),
        "replay_megadepth": _md(seed),
    }
    loaders = {
        k: v1.make_train_loader(
            k, d, 2 if k == "hs_native" else 0, batch_size=2, seed=seed, md_weights=MD_WEIGHTS
        )
        for k, d in cells.items()
    }
    state: dict = {}
    mix = v1.mixed_iter(loaders, SHARES, seed, state, start=start)
    out = []
    for _ in range(n):
        batch = next(mix)
        out.append((state["cell"], batch))
    return out


def _ids(batch: dict) -> list:
    return batch["i"].tolist() if "i" in batch else list(batch["im_A_identifier"])


def test_a_resumed_stream_equals_the_uninterrupted_one(data):
    # Audit c1-resume-replays-stream: a resume restarted every stream at micro-batch 0.
    full = _stream(data, 0, 0, 60)
    k = 23
    resumed = _stream(data, 0, k, 60 - k)
    assert [c for c, _ in resumed] == [c for c, _ in full[k:]]  # cell order
    for (_, a), (_, b) in zip(resumed, full[k:], strict=True):
        assert same(a, b)  # indices and every augmentation draw
    cells = [c for c, _ in full]
    assert set(cells) == set(SHARES)
    md = [i for c, b in full if c == "replay_megadepth" for i in _ids(b)]
    assert md and set(md) <= {0, 2, 3, 5}  # weighted: zero-weight items never drawn
    bmvs = [i for c, b in full if c == "replay_bmvs" for i in _ids(b)]
    assert len(bmvs) > 2  # crossed an epoch of the 2-pair cell: the stream is endless


def test_another_run_seed_gives_another_stream(data):
    a, b = _stream(data, 0, 0, 30), _stream(data, 1, 0, 30)
    assert [c for c, _ in a] != [c for c, _ in b]  # schedule
    hs_a = [_ids(x) for c, x in a if c == "hs_native"]
    hs_b = [_ids(x) for c, x in b if c == "hs_native"]
    assert hs_a[:3] != hs_b[:3]  # index order


# val is fixed by construction
def test_two_val_passes_are_identical(data):
    # Audit c1-val-batches-not-fixed: hs_zero, mm_zero, homography and MegaDepth val
    # redrew rebuilds, illuminations, planes and shake/flip on every pass.
    seed = smp.VAL_SEED
    val = {
        "hs_zero": hp.HypersimPairs(
            data / "hypersim",
            ["ai_900_001"],
            ht=R,
            wt=R,
            cells={"zero_appearance": 1.0},
            paste_p=0.0,
            seed=seed,
            stream="hs_zero",
        ),
        "mm_zero": ec.MultilumZeroMotion(data / "multilum", ht=R, wt=R, paste_p=0.0, seed=seed),
        "homography": ec.HomographyPlanarPairs(
            data / "multilum", ht=R, wt=R, relight_p=0.7, paste_p=0.0, seed=seed
        ),
        "replay_megadepth": _md(seed),
    }
    for name, d in val.items():
        one = list(v1.val_loader(d, 2, 3))
        two = list(v1.val_loader(d, 2, 3))
        assert len(one) == 2 if name == "hs_zero" else len(one) == 3, name
        assert all(same(a, b) for a, b in zip(one, two, strict=True)), name


# the trainer keys every cell on (run seed, its own name)
def _md_scene_info(n_pairs: int, n_imgs: int = 6) -> dict:
    rng = np.random.default_rng(n_pairs)
    return {
        "image_paths": [f"img/{i}.jpg" for i in range(n_imgs)],
        "depth_paths": [f"depth/{i}.h5" for i in range(n_imgs)],
        "intrinsics": [np.eye(3) for _ in range(n_imgs)],
        "poses": [np.eye(4) for _ in range(n_imgs)],
        "pairs": rng.integers(0, n_imgs, size=(n_pairs, 2)),
        "overlaps": rng.uniform(0.4, 0.9, size=n_pairs),
    }


@pytest.fixture(scope="module")
def run_root(tmp_path_factory) -> tuple[Path, Path]:
    """(data root, cfg dir) with every source the v1 trainer reads, a few files each:
    4 Hypersim scenes (1 train, 3 val), 31 multilum scenes (1 train, 30 val), 3
    MegaDepth scene infos (1 train, 2 val), 6 BlendedMVS pair lists (1 train, 5 val),
    6 ScanNet++ scenes with caches for 2 (1 train, 1 of the 5 val)."""
    droot = tmp_path_factory.mktemp("run_data")
    cfg = tmp_path_factory.mktemp("run_cfg")
    hs = [f"ai_90{i}_001" for i in range(4)]
    for name in hs:
        _write_hypersim(droot / "hypersim", n_frames=2, name=name)
    (cfg / "hypersim_train_tranche1.json").write_text(json.dumps({"scenes": hs}))
    (cfg / "hypersim_train_tranche2.json").write_text(json.dumps({"scenes": []}))
    _write_multilum(droot / "multilum" / "train", [f"mm_{i:02d}" for i in range(31)], 2)
    prep = droot / "megadepth" / "prep_scene_info"
    prep.mkdir(parents=True)
    for n, sid in enumerate(("0001", "0002", "0003")):
        np.save(prep / f"{sid}.npy", _md_scene_info(20 + n), allow_pickle=True)
    for n in range(6):
        (droot / "blendedmvs" / f"PID{n}" / "cams").mkdir(parents=True)
        (droot / "blendedmvs" / f"PID{n}" / "cams" / "pair.txt").write_text(
            "2\n0\n1 1 100.0\n1\n1 0 100.0\n"
        )
    spp = [f"s{i}" for i in range(6)]
    (droot / "spp_cfg.json").write_text(json.dumps({"train": spp, "crossed_exclude": []}))
    (cfg / "scannetpp_eval_scenes.json").write_text(
        json.dumps({"train": spp, "crossed_exclude": []})
    )
    for sid in ("s0", "s1"):
        _write_scannetpp(droot / "scannetpp", sid)
    return droot, cfg


ALL_ON = "replay_scannetpp=0.1,scannetpp_crossed=0.1"


def test_every_cell_draws_from_the_run_seed_and_its_own_name(run_root):
    # Audit c1: the cells got seed+0..+6, so one run's cell k was another
    # run's cell k+1. Now every cell gets the run seed and its own stream name.
    droot, cfg = run_root
    args = v1.parse_args(
        [
            "--data-root",
            str(droot),
            "--cfg-dir",
            str(cfg),
            "--seed",
            "7",
            "--ht",
            "16",
            "--wt",
            "16",
            "--shares",
            ALL_ON,
            "--md-scenes",
            "0001,0002,0003",
        ]
    )
    ds, shares, md_weights, ctx = v1.build_cells(args, v1.apply_shares(args))
    assert set(ds) == set(shares) == set(v1.CELL_SHARES)
    for name, d in ds.items():
        if name == "replay_bmvs":
            assert not hasattr(d, "seed")  # draws nothing
            continue
        assert (d.seed, d.stream) == (7, name), name
    # every cell sits inside the epsilon rescale, which draws nothing
    assert isinstance(ds["replay_megadepth"].dataset, smp.KeyedGlobalRng)
    assert len(md_weights) == len(ds["replay_megadepth"])
    val = v1.build_val_cells(args, ctx)
    assert set(val) == set(v1.CELL_SHARES) - {"hs_crossed"} | {"scannetpp_crossed_ungated"}
    for name, d in val.items():
        if name != "replay_bmvs":
            assert (d.seed, d.stream) == (smp.VAL_SEED, name), name
    loaders = v1.build_train_loaders(ds, args, md_weights)
    assert {k: dl.num_workers for k, dl in loaders.items()} == {
        k: 2 if k in ("hs_native", "replay_megadepth") else 1 for k in ds
    }
    assert all(dl.sampler.stream == k and dl.sampler.seed == 7 for k, dl in loaders.items())


# the key itself
TRAINER_CELLS = (
    "replay_scannetpp", "scannetpp_crossed", "replay_megadepth", "replay_bmvs", "hs_native",
    "hs_zero", "mm_zero", "hs_crossed", "homography",
)  # fmt: skip


def test_every_seed_cell_and_index_has_its_own_item_stream():
    # The old seed+k scheme gave run 1's hs_native the stream of run 0's hs_zero; keys
    # now differ by name, so (seed, cell, index) never collide across runs or cells.
    first = {
        (s, c, i): smp.item_rng(s, c, i).random()
        for s in (0, 1, 2)
        for c in TRAINER_CELLS
        for i in range(1000)
    }
    assert len(set(first.values())) == len(first)
    assert smp.item_rng(0, "hs_native", 5).random() == first[0, "hs_native", 5]


# a checkpoint names the stream it continues
def test_resume_refuses_another_sampling_scheme_or_run_seed():
    ck = smp.sampling_state(3)
    assert smp.check_stream_resume(ck, 3) is None
    with pytest.raises(SystemExit, match="before keyed sampling"):
        smp.check_stream_resume({"step": 500}, 3)  # a scout checkpoint: the old instance-RNG stream
    with pytest.raises(SystemExit, match="seed 3"):
        smp.check_stream_resume(ck, 4)
    with pytest.raises(SystemExit, match="scheme"):
        smp.check_stream_resume({**ck, "sampling": "something-else"}, 3)
