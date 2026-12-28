"""Registration of the downscaled nomatch_B paste mask (audit c2-nomatch-mask-nearest,
2026-10-13). hypersim_pairs, scannetpp_train_pairs and scannetpp_crossed_dataset
paste at native resolution and then resize the mask to the training size. The
image (bicubic TupleResize), the nearest-exact depth and the loss's
grid_sample(align_corners=False) all register on pixel centres; legacy
F.interpolate(mode="nearest") samples floor(j * s), half an output pixel up-left,
so one boundary row and column of every block take the wrong label. The helper
keeps "nearest" as the default (runs 1-4, A1/A2 scouts) and offers nearest-exact.
CPU only, synthetic masks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
# the patched RoMa clone first, so the trainer module (nomatch_B guard) imports
sys.path.insert(0, str(ROOT / "external" / "clones" / "roma_v1"))

pytest.importorskip("romatch", reason="romatch not installed")
pytest.importorskip("h5py", reason="h5py not installed")
torch = pytest.importorskip("torch", reason="torch not installed")

import depth_resize as dr  # noqa: E402
import hypersim_pairs as hp  # noqa: E402
import scannetpp_crossed_dataset as xd  # noqa: E402
import scannetpp_train_pairs as sp  # noqa: E402

from tests.unit import test_depth_resize_op as fx  # noqa: E402


def _block_mask(h, w, y0, y1, x0, x1) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.float32)
    m[y0:y1, x0:x1] = 1.0
    return m


def _centre_footprint(h, w, ht, wt, y0, y1, x0, x1) -> np.ndarray:
    """1 where the output pixel's centre, mapped to native coordinates, lies in
    the block: the pixel-centre convention of the image and the loss."""
    cy = (np.arange(ht) + 0.5) * h / ht
    cx = (np.arange(wt) + 0.5) * w / wt
    iny = (cy >= y0) & (cy < y1)
    inx = (cx >= x0) & (cx < x1)
    return (iny[:, None] & inx[None, :]).astype(np.float32)


@pytest.mark.parametrize(
    "h,w,ht,wt",
    [(768, 1024, 560, 560), (373, 560, 560, 560)],
    ids=["hypersim-native", "scannetpp-cache"],
)
def test_nearest_exact_mask_matches_the_pixel_centre_footprint(h, w, ht, wt):
    rng = np.random.default_rng(0)
    for _ in range(20):
        ph, pw = rng.integers(h // 6, h // 3), rng.integers(w // 6, w // 3)
        y0, x0 = rng.integers(0, h - ph), rng.integers(0, w - pw)
        m = _block_mask(h, w, y0, y0 + ph, x0, x0 + pw)
        want = _centre_footprint(h, w, ht, wt, y0, y0 + ph, x0, x0 + pw)
        got = dr.resize_nomatch_mask(m, ht, wt, "nearest-exact")
        assert got.shape == (ht, wt) and got.dtype == torch.float32
        assert np.array_equal(got.numpy(), want)


def test_legacy_nearest_stays_the_default_and_is_bit_identical_to_the_old_op():
    m = _block_mask(768, 1024, 100, 300, 200, 500)
    old = torch.nn.functional.interpolate(
        torch.from_numpy(m)[None, None], size=(560, 560), mode="nearest"
    )[0, 0]
    assert dr.MASK_RESIZE_DEFAULT == "nearest"
    assert torch.equal(dr.resize_nomatch_mask(m, 560, 560), old)
    # and it is the registration error the audit measured: a nonzero mismatch
    want = _centre_footprint(768, 1024, 560, 560, 100, 300, 200, 500)
    assert not np.array_equal(old.numpy(), want)


def test_unknown_mask_mode_is_refused():
    with pytest.raises(ValueError):
        dr.resize_nomatch_mask(np.zeros((4, 4), np.float32), 2, 2, "bilinear")
    for build in (
        lambda: hp.HypersimPairs(Path("."), [], mask_resize="area"),
        lambda: sp.ScanNetPPPairs(Path("."), scenes=[], mask_resize="area"),
        lambda: xd.ScanNetPPCrossed(Path("."), scenes=[], mask_resize="area"),
    ):
        with pytest.raises(ValueError):
            build()


@pytest.mark.parametrize("loader", ["hypersim", "scannetpp", "scannetpp_crossed"])
def test_loaders_resize_the_mask_through_the_helper_with_their_mode(tmp_path, loader, monkeypatch):
    mod, cls = {
        "hypersim": (hp, hp.HypersimPairs),
        "scannetpp": (sp, sp.ScanNetPPPairs),
        "scannetpp_crossed": (xd, xd.ScanNetPPCrossed),
    }[loader]
    seen = []

    def spy(mask, ht, wt, mode=dr.MASK_RESIZE_DEFAULT):
        seen.append(mode)
        return dr.resize_nomatch_mask(mask, ht, wt, mode)

    monkeypatch.setattr(mod, "resize_nomatch_mask", spy)
    real_init = cls.__init__

    def init_exact(self, *a, **k):  # the fixtures build with the default mode
        real_init(self, *a, **{**k, "mask_resize": "nearest-exact"})

    monkeypatch.setattr(cls, "__init__", init_exact)
    sample, _native = fx.LOADERS[loader](tmp_path, "nearest-exact")
    assert seen == ["nearest-exact"]
    assert sample["nomatch_B"].shape == (fx.R, fx.R)


def test_trainers_default_to_nearest_exact_and_keep_the_legacy_op_selectable():
    # nearest-exact is the recipe value of every new run; the loaders keep
    # "nearest" as their constructor default (audit and instrument scripts build them),
    # and --mask-resize nearest still reproduces runs 1-4 and the pilot runs.
    v1 = pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")
    v2 = pytest.importorskip("train_geowarp_v2", reason="trainer needs the patched RoMa clone")
    assert dr.MASK_RESIZE_DEFAULT == "nearest"
    assert v1.parse_args([]).mask_resize == "nearest-exact"
    assert v1.parse_args(["--mask-resize", "nearest"]).mask_resize == "nearest"
    # v2 takes the op from its recipe: fixed in round 1, legacy in the scouts
    recipes = ROOT / "configs" / "recipes"
    for name, op in (("v2_round1_current", "nearest-exact"), ("b201_scout", "nearest")):
        argv = ["--recipe", str(recipes / f"{name}.json"), "--run-id", "t", "--seed", "0"]
        assert v2.parse_args(argv).mask_resize == op, name
