"""Data at scale: the epoch enters the item key, and each
multilum scene contributes every unordered pair of its illuminations.

Under ``--item-key epoch`` a cell's index stream yields ``sampling.Draw(index, epoch,
repeat)`` and pass e of index i draws from its own key, so a run that passes over a
cell several times sees fresh pastes, swaps, gains, planes and illumination draws on
the same underlying pair; pass 0 is the legacy item. ``--multilum-pairs all`` gives
each multilum scene C(n, 2) items (300 for 25 illuminations), the direction drawn per
item. The defaults (``index``, ``slots24``) reproduce the legacy stream exactly: the
golden values below were taken with the code at 6849fe1.
CPU only, the synthetic fixtures of test_sampling_by_design.py.
"""

from __future__ import annotations

import hashlib
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
sys.path.insert(0, str(ROOT / "external" / "clones" / "roma_v1"))

torch = pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("romatch", reason="romatch not installed")
pytest.importorskip("h5py", reason="h5py not installed")

import PIL  # noqa: E402

from tests.unit import test_sampling_by_design as ts  # noqa: E402
from tests.unit.test_sampling_by_design import data, run_root  # noqa: E402, F401  (fixtures)

smp, hp, ec, sp, xd, v1 = ts.smp, ts.hp, ts.ec, ts.sp, ts.xd, ts.v1
same, R = ts.same, ts.R
Draw = smp.Draw

pytestmark = pytest.mark.filterwarnings("ignore:.*no entry in the camera table")

# golden values of the legacy code (6849fe1), seed 0, the ts fixtures
# Per item: (index, [(MT state of its item_rng at creation, at the end)], im_A
# identifier, im_B identifier, sha256 over every entry). The RNG states and the
# identifiers are platform-independent; the full digests hold in GOLDEN_ENV.
GOLDEN_ENV = ("win32", "2.5.1+cu121", "2.2.6", "12.2.0")
EXACT_ENV = (sys.platform, torch.__version__, np.__version__, PIL.__version__) == GOLDEN_ENV
HS = "ai_900_001_cam_00_"
GOLDEN_ITEMS = {
    "hs_native": (5, [
        (0, [("ce2e68be31dd1d3a", "2835f56aad67247b")], HS + "0000_native", HS + "0001_native", "4e8728596ae09f6b"),
        (1, [("ab2ac3898e8ecc50", "36bf8ad0cbdfb8b4")], HS + "0000_native", HS + "0002_native", "cc6521b5be9f6a21"),
        (2, [("d7dc242b1cdd961a", "a419b1b4e5011630")], HS + "0001_native", HS + "0002_native", "b0a94fd0751c6ee5"),
        (4, [("9c13cf03fe32e721", "ae5fd326f30e0b28")], HS + "0002_native", HS + "0003_native", "fd8b17bf0b53240a"),
    ]),
    "hs_zero": (5, [
        (0, [("6fc99690b509894e", "baaf7f091d735054")], HS + "0000_zero_appearance", HS + "0000_zero_appearance", "885f0f22e3273a4b"),
        (1, [("0cb187e16a6eba06", "ad196c9cbea55b7e")], HS + "0000_zero_appearance", HS + "0000_zero_appearance", "3eef8cfe6f13ff5a"),
        (2, [("4b331e95a6b164f6", "9a113926860713eb")], HS + "0001_zero_appearance", HS + "0001_zero_appearance", "48c11d202f65226a"),
        (4, [("6af988d363adc56e", "5741abcf1cecd631")], HS + "0002_zero_appearance", HS + "0002_zero_appearance", "9973ac32b7b5dfd7"),
    ]),
    "hs_crossed": (5, [
        (0, [("f7251ff87f7d55a8", "2f88efd2bd5721e9")], HS + "0000_crossed", HS + "0001_crossed", "41ff1a1fabc35ee9"),
        (1, [("1f01eea94043c3aa", "244a715715d59fab")], HS + "0000_crossed", HS + "0002_crossed", "7de1420d46e68423"),
        (2, [("2fb489c82b940859", "5b52855c0a5842d2")], HS + "0001_crossed", HS + "0002_crossed", "7608c15181c34e1d"),
        (4, [("23b2d22b1a64657e", "93a4ec24761f7fcc")], HS + "0002_crossed", HS + "0003_crossed", "0f8f45c20feb5e75"),
    ]),
    "mm_zero": (48, [
        (0, [("9027bd62710f7863", "0e88b63cee59a62c")], "sc_a_dir_1_mip2.jpg_zero", "sc_a_dir_0_mip2.jpg_zero", "c7e924fc4c41a1ab"),
        (1, [("161a031a11635a95", "e07504f4265330ca")], "sc_a_dir_1_mip2.jpg_zero", "sc_a_dir_0_mip2.jpg_zero", "6949104c63019063"),
        (24, [("9f4ad3092f1e31fb", "da66dd572a96210a")], "sc_b_dir_2_mip2.jpg_zero", "sc_b_dir_1_mip2.jpg_zero", "cd10ecdd27823a49"),
        (47, [("65c90c6c64dfbdb8", "d79631487e54fcc9")], "sc_b_dir_1_mip2.jpg_zero", "sc_b_dir_0_mip2.jpg_zero", "45fdab7ca7241288"),
    ]),
    "homography": (48, [
        (0, [("a9d811863a32f60b", "433b704c4e2e316d")], "sc_a_dir_1_mip2.jpg_homog", "sc_a_dir_0_mip2.jpg_homog", "e7f1bc438703da15"),
        (1, [("b569305fe6c209b6", "ebcd56f997b590aa")], "sc_a_dir_1_mip2.jpg_homog", "sc_a_dir_1_mip2.jpg_homog", "fb522c7d9711f612"),
        (24, [("9439bdbfd700bb8f", "a5ce4f2823811e0e")], "sc_b_dir_2_mip2.jpg_homog", "sc_b_dir_0_mip2.jpg_homog", "24d1cdfe04b6ce6f"),
        (47, [("20857fe5a8d4cd11", "18c76978398f3e01")], "sc_b_dir_2_mip2.jpg_homog", "sc_b_dir_0_mip2.jpg_homog", "8411c2e17d931594"),
    ]),
    "replay_scannetpp": (3, [
        (0, [("d4887cbe775af48a", "71ce654134fcd384")], "s0_f0.jpg", "s0_f1.jpg", "968922864aa5fb0b"),
        (1, [("7959606fff696c92", "2d09bb06dc6f579e")], "s0_f1.jpg", "s0_f2.jpg", "64eb9df37c055ae1"),
        (2, [("062868e2d6ef13d5", "778b5577707c77e7")], "s0_f2.jpg", "s0_f0.jpg", "8eac82ec372c659b"),
    ]),
    "scannetpp_crossed": (2, [
        (0, [("e6b0f58e530e1695", "0b5f0dfde147e48c")], "s0_iphone_ip0", "s0_dslr_ds0", "8cb44e603ce62237"),
        (1, [("b6f415f1e586ecd8", "811cb5f3defa33f5")], "s0_iphone_ip1", "s0_dslr_ds1", "680c54ddbac52aa6"),
    ]),
    "replay_bmvs": (2, [
        (0, [], "PID0_00000000_bmvs", "PID0_00000001_bmvs", "816268d81ded1747"),
        (1, [], "PID0_00000001_bmvs", "PID0_00000000_bmvs", "77378acdb23a361c"),
    ]),
}  # fmt: skip
GOLDEN_MD_DRAWS = [
    ["-26.0", "25.0", "1.0", "0.17374826967716217"],
    ["31.0", "-23.0", "0.0", "0.45495113730430603"],
    ["30.0", "-22.0", "0.0", "0.831436812877655"],
    ["-11.0", "-7.0", "1.0", "0.5420539379119873"],
    ["28.0", "22.0", "0.0", "0.6890497207641602"],
    ["10.0", "19.0", "0.0", "0.8293945789337158"],
]
GOLDEN_PERM_STREAM = [1, 0, 2, 3, 4, 0, 2, 1, 4, 3, 4, 3, 2, 0, 1]  # n 5, seed 0, "x"
GOLDEN_WEIGHTED_STREAM = [2, 5, 5, 5, 2, 2, 3, 3, 5, 5, 2, 0, 2, 2, 5, 2, 5, 5]  # ts.MD_WEIGHTS
# ts._stream(data, 0, 0, 40): cell order (one code per micro-step, CELL_CODES),
# identifiers of the first eight batches (MegaDepth: indices), digest
CELL_CODES = {
    "hs": "hs_native",
    "ho": "homography",
    "mm": "mm_zero",
    "md": "replay_megadepth",
    "bm": "replay_bmvs",
}
GOLDEN_STREAM_CELLS = (
    "hs hs hs ho hs mm hs md hs md hs ho ho hs mm md md hs md mm "
    "hs mm bm md hs hs ho md hs bm mm ho hs mm md bm bm bm bm md"
)
GOLDEN_STREAM_HEAD_IDS = [
    [HS + "0002_native", HS + "0000_native"],
    [HS + "0000_native", HS + "0001_native"],
    [HS + "0001_native", HS + "0000_native"],
    ["sc_a_dir_1_mip2.jpg_homog", "sc_b_dir_0_mip2.jpg_homog"],
    [HS + "0002_native", HS + "0001_native"],
    ["sc_a_dir_2_mip2.jpg_zero", "sc_a_dir_0_mip2.jpg_zero"],
    [HS + "0001_native", HS + "0000_native"],
    [2, 5],
]
GOLDEN_STREAM_DIGEST = "a9638757084c58b7"
GOLDEN_ITEM_SEEDS = {
    (0, "hs_native", 5): 47122838320312206,
    (7, "mm_zero", 123): 4570436345442199683,
    (999, "homography", 0): 7935242867718560262,
}


def item_digest(item: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(item):
        v = item[k]
        h.update(k.encode())
        if torch.is_tensor(v):
            t = v.detach().cpu().contiguous()
            h.update(f"{t.dtype}{tuple(t.shape)}".encode())
            h.update(t.numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()[:16]


def _mt(rng) -> str:
    """The Mersenne-twister state of a random.Random (no gauss cache: libm-free)."""
    return hashlib.sha256(repr(rng.getstate()[1]).encode()).hexdigest()[:16]


def _cell(name: str, root: Path, seed: int = 0, pair_mode: str | None = None):
    if name == "replay_bmvs":
        return ts._bmvs(root)
    if name == "replay_megadepth":
        return ts._md(seed)
    if pair_mode is None:
        return ts.KEYED[name](root, seed, name)
    cls = {"mm_zero": ec.MultilumZeroMotion, "homography": ec.HomographyPlanarPairs}[name]
    return cls(
        root / "multilum", ht=R, wt=R, paste_p=1.0, seed=seed, stream=name, pair_mode=pair_mode
    )


# the defaults are the legacy stream, bit for bit
@pytest.mark.parametrize("cell", list(GOLDEN_ITEMS))
def test_defaults_reproduce_the_legacy_items(data, cell, monkeypatch):  # noqa: F811
    real = smp.item_rng
    made: list = []

    def spy(*a, **kw):
        rng = real(*a, **kw)
        made.append((_mt(rng), rng))
        return rng

    for mod in (hp, ec, sp, xd):
        monkeypatch.setattr(mod, "item_rng", spy)
    n, rows = GOLDEN_ITEMS[cell]
    ds = _cell(cell, data)
    assert len(ds) == n
    for i, trace, id_a, id_b, digest in rows:
        made.clear()
        item = ds[i]
        assert [(start, _mt(rng)) for start, rng in made] == trace, (cell, i)
        assert (item["im_A_identifier"], item["im_B_identifier"]) == (id_a, id_b), (cell, i)
        if EXACT_ENV:
            assert item_digest(item) == digest, (cell, i)


def test_defaults_reproduce_the_legacy_megadepth_draws_and_index_streams():
    md = ts._md(0)
    assert [[repr(float(x)) for x in md[i]["draws"]] for i in range(len(md))] == GOLDEN_MD_DRAWS
    perm = iter(smp.CellIndexStream(5, seed=0, stream="x"))
    assert [next(perm) for _ in range(15)] == GOLDEN_PERM_STREAM
    w = iter(smp.CellIndexStream(6, seed=0, stream="replay_megadepth", weights=ts.MD_WEIGHTS))
    got = [next(w) for _ in range(18)]
    assert got == GOLDEN_WEIGHTED_STREAM and all(type(i) is int for i in got)
    for key, value in GOLDEN_ITEM_SEEDS.items():
        assert smp.item_seed(*key) == value == smp.item_seed(*key, 0, 0)


def test_the_default_training_stream_reproduces_legacy(data):  # noqa: F811
    full = ts._stream(data, 0, 0, 40)
    assert [c for c, _ in full] == [CELL_CODES[c] for c in GOLDEN_STREAM_CELLS.split()]
    assert [ts._ids(b) for _, b in full[: len(GOLDEN_STREAM_HEAD_IDS)]] == GOLDEN_STREAM_HEAD_IDS
    if EXACT_ENV:
        h = hashlib.sha256()
        for _, b in full:
            h.update(item_digest(b).encode())
        assert h.hexdigest()[:16] == GOLDEN_STREAM_DIGEST


# the key
def test_the_epoch_key_extends_the_index_key_without_collisions():
    keys = {
        smp.item_seed(s, c, i, e, r)
        for s in (0, 1)
        for c in ts.TRAINER_CELLS
        for i in range(150)
        for e in range(4)
        for r in range(2)
    }
    assert len(keys) == 2 * len(ts.TRAINER_CELLS) * 150 * 4 * 2
    assert smp.split_key(7) == (7, 0, 0) and smp.split_key(Draw(7, 2, 1)) == (7, 2, 1)
    assert smp.split_key(np.int64(3)) == (3, 0, 0)


def test_every_draw_of_an_epoch_stream_has_its_own_key():
    perm = smp.CellIndexStream(5, seed=0, stream="x", item_key="epoch")
    draws = [d for _, d in zip(range(15), perm, strict=False)]
    assert all(type(d) is Draw for d in draws)
    assert [d.index for d in draws] == GOLDEN_PERM_STREAM  # the order is the legacy order
    assert [(d.epoch, d.repeat) for d in draws] == [(p // 5, 0) for p in range(15)]
    w = smp.CellIndexStream(6, seed=0, stream="replay_megadepth", weights=ts.MD_WEIGHTS)
    we = smp.CellIndexStream(
        6, seed=0, stream="replay_megadepth", weights=ts.MD_WEIGHTS, item_key="epoch"
    )
    plain = [i for _, i in zip(range(60), w, strict=False)]
    keyed = [d for _, d in zip(range(60), we, strict=False)]
    assert [d.index for d in keyed] == plain
    assert len(set(keyed)) == len(keyed)  # with replacement, every repeat its own key
    for p, d in enumerate(keyed):
        assert d.epoch == p // 6
        assert d.repeat == sum(x.index == d.index for x in keyed[p - p % 6 : p])
    with pytest.raises(ValueError, match="item_key"):
        smp.CellIndexStream(5, seed=0, stream="x", item_key="draw")


def test_a_resumed_epoch_stream_seeks_by_position():
    s = smp.CellIndexStream(5, seed=3, stream="x", item_key="epoch")
    full = [d for _, d in zip(range(23), s, strict=False)]
    s.seek(7)
    assert [d for _, d in zip(range(16), s, strict=False)] == full[7:]


# two passes over one index: fresh draws, same pair
def _pair(cell: str, item: dict) -> tuple:
    a, b = item["im_A_identifier"], item["im_B_identifier"]
    return (a, b) if cell.startswith("hs_") else frozenset((a, b))


@pytest.mark.parametrize("cell", ["hs_native", "hs_zero", "hs_crossed"])
def test_a_second_pass_redraws_a_hypersim_item_on_the_same_pair(data, cell):  # noqa: F811
    ds = _cell(cell, data)
    for i in range(len(ds)):
        p0, p1, p2 = ds[Draw(i, 0)], ds[Draw(i, 1)], ds[Draw(i, 2)]
        assert same(p0, ds[i])  # pass 0 is the legacy item
        assert not same(p1, p0) and not same(p2, p1) and not same(p2, p0), (cell, i)
        assert same(ds[Draw(i, 1)], p1)  # a pass is a pure function of (index, pass)
        assert _pair(cell, p0) == _pair(cell, p1) == _pair(cell, p2)


@pytest.mark.parametrize("cell", ["mm_zero", "homography"])
@pytest.mark.parametrize("pair_mode", ["slots24", "all"])
def test_a_second_pass_redraws_a_multilum_item(data, cell, pair_mode):  # noqa: F811
    ds = _cell(cell, data, pair_mode=pair_mode)
    assert len(ds) == (48 if pair_mode == "slots24" else 6)  # 2 scenes x C(3, 2)
    for i in range(0, len(ds), 5 if pair_mode == "slots24" else 1):
        p0, p1, p2 = ds[Draw(i, 0)], ds[Draw(i, 1)], ds[Draw(i, 2)]
        assert same(p0, ds[i])
        assert not same(p1, p0) and not same(p2, p1) and not same(p2, p0), (cell, i)
        assert same(ds[Draw(i, 1)], p1)
        scenes = {x["im_A_identifier"][:4] for x in (p0, p1, p2)}
        assert len(scenes) == 1  # the scene is the index's
        if pair_mode == "all":  # and so is the illumination pair: scene-major combinations
            scene, (a, b) = ("sc_a", "sc_b")[i // 3], list(combinations(range(3), 2))[i % 3]
            suffix = "zero" if cell == "mm_zero" else "homog"
            pair = {f"{scene}_dir_{j}_mip2.jpg_{suffix}" for j in (a, b)}
            files = set().union(*(_pair(cell, x) for x in (p0, p1, p2)))
            assert files == pair if cell == "mm_zero" else files <= pair, (i, files)


def test_megadepth_and_blendedmvs_take_draw_keys(data):  # noqa: F811
    md = ts._md(0)
    for i in range(len(md)):
        assert same(md[Draw(i, 0)], md[i])
        assert not same(md[Draw(i, 1)], md[i])
        assert not same(md[Draw(i, 0, 1)], md[i])  # a repeat within the pass redraws too
        assert not same(md[Draw(i, 1)], md[Draw(i, 0, 1)])
    bm = ts._bmvs(data)
    assert all(same(bm[Draw(i, 3, 1)], bm[i]) for i in range(len(bm)))  # draws nothing


# the training stream under the epoch key
def _stream(root, seed, start, n, item_key, pair_mode="slots24"):
    """Five training cells, batch 2, hs_native on two
    persistent workers, MegaDepth by scene weights."""
    cells = {
        "hs_native": _cell("hs_native", root, seed),
        "mm_zero": _cell("mm_zero", root, seed, pair_mode),
        "homography": _cell("homography", root, seed, pair_mode),
        "replay_bmvs": ts._bmvs(root),
        "replay_megadepth": ts._md(seed),
    }
    loaders = {
        k: v1.make_train_loader(
            k,
            d,
            2 if k == "hs_native" else 0,
            batch_size=2,
            seed=seed,
            md_weights=ts.MD_WEIGHTS,
            item_key=item_key,
        )
        for k, d in cells.items()
    }
    state: dict = {}
    mix = v1.mixed_iter(loaders, ts.SHARES, seed, state, start=start)
    out = []
    for _ in range(n):
        batch = next(mix)
        out.append((state["cell"], batch))
    return out


def _cells_of(stream):
    return [c for c, _ in stream]


def test_a_resumed_epoch_stream_equals_the_uninterrupted_one_across_epoch_boundaries(data):  # noqa: F811
    full = _stream(data, 0, 0, 60, "epoch", "all")
    k = 23
    resumed = _stream(data, 0, k, 60 - k, "epoch", "all")
    assert _cells_of(resumed) == _cells_of(full[k:])
    for (_, a), (_, b) in zip(resumed, full[k:], strict=True):
        assert same(a, b)  # indices, epochs and every augmentation draw
    # the index order is the legacy order; only the passes after the first redraw
    index = _stream(data, 0, 0, 60, "index", "all")
    assert _cells_of(index) == _cells_of(full)
    hs = [(xe, xi) for (c, xe), (_, xi) in zip(full, index, strict=True) if c == "hs_native"]
    assert len(hs) * 2 > 3 * 5  # hs_native (5 items) went through more than three passes
    for b, (x_epoch, x_index) in enumerate(hs):  # batch b = stream positions 2b, 2b + 1
        passes = {(2 * b) // 5, (2 * b + 1) // 5}
        assert ts._ids(x_epoch) == ts._ids(x_index)
        if passes == {0}:
            assert same(x_epoch, x_index), b
        elif 0 not in passes:
            assert not same(x_epoch, x_index), b


# every unordered illumination pair
@pytest.mark.parametrize("cls", [ec.MultilumZeroMotion, ec.HomographyPlanarPairs])
def test_a_multilum_scene_yields_all_300_unordered_illumination_pairs(tmp_path, cls):
    ts._write_multilum(tmp_path / "mm", scenes=("big",), n_illum=25)
    ts._write_multilum(tmp_path / "mm", scenes=("small",), n_illum=3)  # e.g. a drift scene
    kw = dict(ht=R, wt=R, paste_p=0.0, seed=0, stream=cls.__name__)
    if cls is ec.HomographyPlanarPairs:
        kw["relight_p"] = 1.0  # B always the other illumination: the pair is visible
    ds = cls(tmp_path / "mm", pair_mode="all", **kw)
    assert len(ds) == 300 + 3
    assert len(cls(tmp_path / "mm", **kw)) == 2 * 24  # slots24, the default
    seen: dict[str, list] = {"big": [], "small": []}
    for i in range(len(ds)):
        item = ds[i]
        scene_a, file_a = item["im_A_identifier"].split("_dir_")
        scene_b, file_b = item["im_B_identifier"].split("_dir_")
        assert scene_a == scene_b
        seen[scene_a].append((int(file_a.split("_")[0]), int(file_b.split("_")[0])))
    for scene, n in (("big", 25), ("small", 3)):
        unordered = {frozenset(p) for p in seen[scene]}
        assert unordered == {frozenset(p) for p in combinations(range(n), 2)}
        assert len(seen[scene]) == len(unordered)  # each pair exactly once per pass
    forward = sum(a < b for a, b in seen["big"])
    assert 100 < forward < 200  # the direction is drawn per item
    with pytest.raises(ValueError, match="pair_mode"):
        cls(tmp_path / "mm", pair_mode="every", **kw)


# the trainer wiring
def _argv(roots, *extra) -> list[str]:
    droot, cfg = roots
    return [
        "--data-root", str(droot), "--cfg-dir", str(cfg), "--seed", "7", "--ht", "16",
        "--wt", "16", "--md-scenes", "0001,0002,0003", *extra,
    ]  # fmt: skip


def test_build_cells_wires_the_item_key_and_the_pair_mode(run_root, capsys):  # noqa: F811
    assert v1.SUPPORTS_ITEM_KEY is True
    args = v1.parse_args(_argv(run_root))
    assert (args.item_key, args.multilum_pairs) == ("index", "slots24")
    ds, _, md_weights, _ = v1.build_cells(args, v1.apply_shares(args))
    out = capsys.readouterr().out
    assert f"item_key=index ({smp.SCHEME})" in out and "multilum_pairs=slots24" in out
    assert len(ds["mm_zero"]) == len(ds["homography"]) == 24  # 1 train scene, 2 illuminations
    loaders = v1.build_train_loaders(ds, args, md_weights)
    assert {dl.sampler.item_key for dl in loaders.values()} == {"index"}

    args = v1.parse_args(_argv(run_root, "--item-key", "epoch", "--multilum-pairs", "all"))
    ds, _, md_weights, ctx = v1.build_cells(args, v1.apply_shares(args))
    out = capsys.readouterr().out
    assert f"item_key=epoch ({smp.SCHEME_EPOCH})" in out and "multilum_pairs=all" in out
    assert "mm_zero=" in out and "(n=1)" in out  # the cell lengths are in the header
    assert len(ds["mm_zero"]) == len(ds["homography"]) == 1
    assert ds["mm_zero"].pair_mode == ds["homography"].pair_mode == "all"
    loaders = v1.build_train_loaders(ds, args, md_weights)
    assert {dl.sampler.item_key for dl in loaders.values()} == {"epoch"}
    val = v1.build_val_cells(args, ctx)
    assert len(val["mm_zero"]) == len(val["homography"]) == 30  # 30 val scenes x C(2, 2)
    assert val["mm_zero"].pair_mode == "all"


def test_a_namespace_without_the_flags_gets_the_legacy_stream(run_root):  # noqa: F811
    # train_geowarp_v2's own parser does not define the flags
    args = v1.parse_args(_argv(run_root))
    del args.item_key, args.multilum_pairs
    assert v1.stream_kw(args) == {"item_key": "index", "multilum_pairs": "slots24"}
    ds, _, md_weights, _ = v1.build_cells(args, v1.apply_shares(args))
    assert len(ds["mm_zero"]) == 24
    loaders = v1.build_train_loaders(ds, args, md_weights)
    assert {dl.sampler.item_key for dl in loaders.values()} == {"index"}
    args.item_key = "draw"
    with pytest.raises(SystemExit, match="item_key"):
        v1.stream_kw(args)


def test_epoch_keys_refuse_a_cell_that_cannot_take_them(run_root):  # noqa: F811
    # the ScanNet++ cells index their lists with the key itself: under the epoch key they
    # would fail in a worker when first scheduled, so the loader refuses them up front
    args = v1.parse_args(_argv(run_root, "--shares", ts.ALL_ON, "--item-key", "epoch"))
    ds, _, md_weights, _ = v1.build_cells(args, v1.apply_shares(args))
    with pytest.raises(SystemExit, match=r"scannetpp.*Draw"):
        v1.build_train_loaders(ds, args, md_weights)


@pytest.mark.parametrize("pairs", ["slots24", "all"])
def test_val_is_identical_across_passes_and_item_keys(run_root, pairs):  # noqa: F811
    vals = {}
    for key in ("index", "epoch"):
        args = v1.parse_args(_argv(run_root, "--item-key", key, "--multilum-pairs", pairs))
        _, _, _, ctx = v1.build_cells(args, v1.apply_shares(args))
        val = v1.build_val_cells(args, ctx)
        vals[key] = {}
        for name in ("hs_native", "hs_zero", "mm_zero", "homography"):
            one = list(v1.val_loader(val[name], 2, 3))
            two = list(v1.val_loader(val[name], 2, 3))
            assert one and all(same(a, b) for a, b in zip(one, two, strict=True)), name
            vals[key][name] = one
    for name, batches in vals["index"].items():  # val draws from (VAL_SEED, name, index)
        assert all(same(a, b) for a, b in zip(batches, vals["epoch"][name], strict=True))


# a checkpoint names the stream it continues
def test_the_resume_guard_refuses_across_item_keys_and_pair_modes():
    old = {"sampling": "keyed-seed-cell-index/2026-10-14", "sampling_seed": 3}
    assert smp.sampling_state(3)["sampling"] == old["sampling"] == smp.SCHEME
    assert smp.check_stream_resume(old, 3) is None
    assert smp.check_stream_resume(smp.sampling_state(3), 3) is None
    epoch = smp.sampling_state(3, item_key="epoch")
    assert epoch["sampling"] == smp.SCHEME_EPOCH != smp.SCHEME
    assert smp.check_stream_resume(epoch, 3, item_key="epoch") is None
    with pytest.raises(SystemExit, match="scheme"):
        smp.check_stream_resume(epoch, 3)
    with pytest.raises(SystemExit, match="scheme"):
        smp.check_stream_resume(old, 3, item_key="epoch")
    with pytest.raises(SystemExit, match="seed 3"):
        smp.check_stream_resume(epoch, 4, item_key="epoch")
    allp = smp.sampling_state(3, multilum_pairs="all")
    assert smp.check_stream_resume(allp, 3, multilum_pairs="all") is None
    with pytest.raises(SystemExit, match="multilum"):
        smp.check_stream_resume(allp, 3)
    with pytest.raises(SystemExit, match="multilum"):
        smp.check_stream_resume(old, 3, multilum_pairs="all")  # legacy setting
    with pytest.raises(ValueError, match="item_key"):
        smp.sampling_state(3, item_key="draw")
