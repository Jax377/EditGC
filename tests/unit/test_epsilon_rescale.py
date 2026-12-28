"""romatch's +1e-4 depth epsilon.

warp_kpts projects with x / (z + 1e-4) (clone utils.py:423), which pulls every label
toward pixel (0, 0) by u * 1e-4 / z: up to 0.37 px on Hypersim identity pairs and
0.54 px at BlendedMVS corners (14 of 113 scenes have depth below 0.5). The fix is
loader-side: every sample's depths and translation are multiplied by one power of
two, which leaves every other step of the warp bit-exact (projection, covisibility
and the relative depth gate are scale-free) and makes the epsilon negligible. One
dataset wrapper (label_fixes.EpsilonRescale) is applied to every train and val cell
in train_geowarp.build_cells / build_val_cells. CPU only, synthetic fixtures.
"""

from __future__ import annotations

import pickle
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
pytest.importorskip("h5py", reason="h5py not installed")

import blendedmvs_pairs as bp  # noqa: E402
import hypersim_pairs as hp  # noqa: E402
import label_fixes as lf  # noqa: E402
from romatch.utils.utils import get_gt_warp  # noqa: E402

from tests.unit import test_sampling_by_design as ts  # noqa: E402
from tests.unit.test_sampling_by_design import run_root  # noqa: E402, F401  (fixture)

v1 = pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")

pytestmark = pytest.mark.filterwarnings("ignore:.*no entry in the camera table")

R = 64  # label grid; native fixture frames are ts.W x ts.H = 64 x 48


def _label_px(item: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """romatch's scale-1 label of one item: (R, R, 2) px at R, (R, R) valid."""
    x2, prob = get_gt_warp(
        item["im_A_depth"][None],
        item["im_B_depth"][None],
        item["T_1to2"][None],
        item["K1"][None],
        item["K2"][None],
        H=R,
        W=R,
    )
    return ((x2[0] + 1) * R / 2).double(), prob[0] > 0


def _grid_px() -> torch.Tensor:
    c = torch.arange(R, dtype=torch.float64) + 0.5
    gy, gx = torch.meshgrid(c, c, indexing="ij")
    return torch.stack([gx, gy], -1)


def _exact_px(item: dict) -> torch.Tensor:
    """The same label in float64 WITHOUT the epsilon: unproject each pixel centre at its
    A depth, move by T_1to2, project with K2."""
    g = _grid_px().reshape(-1, 2)
    z = item["im_A_depth"].double().reshape(-1)
    p = torch.cat([g, torch.ones(len(g), 1, dtype=torch.float64)], 1).T * z
    t = item["T_1to2"].double()
    cam = t[:3, :3] @ (item["K1"].double().inverse() @ p) + t[:3, [3]]
    h = item["K2"].double() @ cam
    return (h[:2] / h[2]).T.reshape(R, R, 2)


@pytest.fixture(scope="module")
def hs_root(tmp_path_factory) -> Path:
    """A Hypersim scene whose surfaces are 5 cm from the camera (the epsilon's worst case)."""
    root = tmp_path_factory.mktemp("hs_eps")
    ts._write_hypersim(root, n_frames=2)
    geom = root / "ai_900_001" / "images" / "scene_cam_00_geometry_hdf5"
    for i in range(2):
        ts._h5w(geom / f"frame.{i:04d}.depth_meters.hdf5", np.full((ts.H, ts.W), 0.05, np.float32))
    return root


def _hs_zero(root: Path) -> hp.HypersimPairs:
    return hp.HypersimPairs(
        root, ["ai_900_001"], ht=R, wt=R, cells={"zero_appearance": 1.0}, stream="hs_zero"
    )


def test_an_hs_zero_item_reaches_the_identity_below_1e3_px(hs_root):
    raw = _hs_zero(hs_root)
    item = raw[0]
    assert torch.equal(item["T_1to2"], torch.eye(4))  # same frame: GT is the identity
    xy, valid = _label_px(item)
    err = (xy - _grid_px()).norm(dim=-1)[valid]
    # romatch's covisibility test (0 < x < w - 1) drops the last row and column
    assert valid[:-1, :-1].all() and err.max() > 0.05  # the defect: 64 * 1e-4 / 0.05 m
    xy, valid = _label_px(lf.EpsilonRescale(raw)[0])
    err = (xy - _grid_px()).norm(dim=-1)[valid]
    assert valid[:-1, :-1].all() and err.max() < 1e-3


@pytest.fixture(scope="module")
def bmvs_root(tmp_path_factory) -> Path:
    """One BlendedMVS pair at depth 0.3, view 1 translated sideways and down."""
    root = tmp_path_factory.mktemp("bmvs_eps")
    scene = root / "PID0"
    for d in ("blended_images", "cams", "rendered_depth_maps"):
        (scene / d).mkdir(parents=True)
    k = np.array([[40.0, 0, ts.W / 2], [0, 40.0, ts.H / 2], [0, 0, 1]])
    for fid, t in ((0, (0.0, 0.0, 0.0)), (1, (0.02, 0.01, 0.0))):
        Image.fromarray(ts._texture(fid)).save(scene / "blended_images" / f"{fid:08d}.jpg")
        with open(scene / "rendered_depth_maps" / f"{fid:08d}.pfm", "wb") as f:
            f.write(b"Pf\n" + f"{ts.W} {ts.H}\n".encode() + b"-1.0\n")
            np.full((ts.H, ts.W), 0.3, "<f4").tofile(f)
        ext = np.eye(4)
        ext[:3, 3] = t  # world-to-cam; the plane z = 0.3 stays at depth 0.3 in both views
        rows = [" ".join(f"{v:.6f}" for v in r) for r in ext]
        krows = [" ".join(f"{v:.6f}" for v in r) for r in k]
        (scene / "cams" / f"{fid:08d}_cam.txt").write_text(
            "extrinsic\n" + "\n".join(rows) + "\n\nintrinsic\n" + "\n".join(krows) + "\n\n1 2\n"
        )
    (scene / "cams" / "pair.txt").write_text("2\n0\n1 1 100.0\n1\n1 0 100.0\n")
    return root


def test_a_bmvs_pair_at_depth_03_matches_its_exact_label_below_1e3_px(bmvs_root):
    raw = bp.BlendedMVSPairs(bmvs_root, ["PID0"], ht=R, wt=R)
    item = raw[0]
    exact = _exact_px(item)
    xy, valid = _label_px(item)
    assert valid.sum() > 0.8 * R * R
    err = (xy - exact).norm(dim=-1)[valid]
    assert err.max() > 0.01  # the defect: about 64 * 1e-4 / 0.3 = 0.021 px at the far corner
    xy, valid = _label_px(lf.EpsilonRescale(raw)[0])
    assert valid.sum() > 0.8 * R * R
    assert (xy - exact).norm(dim=-1)[valid].max() < 1e-3


def test_the_rescale_is_a_power_of_two_on_depth_and_translation_only(bmvs_root):
    raw = bp.BlendedMVSPairs(bmvs_root, ["PID0"], ht=R, wt=R)
    item, out = raw[0], lf.EpsilonRescale(raw)[0]
    s = lf.DEPTH_POSE_SCALE
    assert s > 1 and float(np.log2(s)).is_integer()  # exact in float32: no rounding anywhere
    assert set(out) == set(item)
    for key in ("im_A_depth", "im_B_depth"):
        assert torch.equal(out[key], item[key] * s) and torch.equal(out[key] / s, item[key])
    assert torch.equal(out["T_1to2"][:3, 3], item["T_1to2"][:3, 3] * s)
    assert torch.equal(out["T_1to2"][:3, :3], item["T_1to2"][:3, :3])
    assert torch.equal(out["T_1to2"][3], item["T_1to2"][3])
    for key in set(item) - {"im_A_depth", "im_B_depth", "T_1to2"}:
        a, b = item[key], out[key]
        assert torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b, key
    assert torch.equal(raw[0]["im_A_depth"], item["im_A_depth"])  # the inner item is untouched


def test_the_wrapper_delegates_to_its_cell_and_pickles(hs_root):
    raw = _hs_zero(hs_root)
    wrapped = lf.EpsilonRescale(raw)
    assert len(wrapped) == len(raw)
    assert (wrapped.seed, wrapped.stream, wrapped.ht) == (raw.seed, raw.stream, raw.ht)
    assert getattr(wrapped, "gate_note", "") == ""  # cell_note reads it with a default
    back = pickle.loads(pickle.dumps(wrapped))  # DataLoader workers under spawn
    assert torch.equal(back[0]["im_A_depth"], wrapped[0]["im_A_depth"])


def _args(droot: Path, cfg: Path, *extra: str):
    return v1.parse_args(
        [
            "--data-root", str(droot), "--cfg-dir", str(cfg), "--seed", "7",
            "--ht", "16", "--wt", "16", "--shares", ts.ALL_ON,
            "--md-scenes", "0001,0002,0003", *extra,
        ]
    )  # fmt: skip


@pytest.mark.parametrize("mode", ["on", "off"])
def test_build_cells_wraps_every_train_and_val_cell(run_root, mode):  # noqa: F811
    droot, cfg = run_root
    args = _args(droot, cfg, "--epsilon-rescale", mode)
    ds, _, _, ctx = v1.build_cells(args, v1.apply_shares(args))
    val = v1.build_val_cells(args, ctx)
    assert set(ds) == set(v1.CELL_SHARES)
    for name, d in [*ds.items(), *val.items()]:
        assert isinstance(d, lf.EpsilonRescale) == (mode == "on"), name


def test_the_trainers_default_on_and_a_resume_refuses_a_label_fix_change(run_root):  # noqa: F811
    v2 = pytest.importorskip("train_geowarp_v2", reason="trainer needs the patched RoMa clone")
    droot, cfg = run_root
    # v2 takes every setting from its recipe; the round-1 recipe has the fix
    v2_argv = ["--recipe", str(ROOT / "configs" / "recipes" / "v2_round1_current.json")]
    v2_argv += ["--run-id", "t", "--seed", "7"]
    assert v1.parse_args([]).epsilon_rescale == v2.parse_args(v2_argv).epsilon_rescale == "on"
    args = _args(droot, cfg)
    ck = lf.label_fix_state(args)
    assert lf.check_resume(ck, args) is None
    with pytest.raises(SystemExit, match="epsilon_rescale off"):
        lf.check_resume({}, args)  # a checkpoint from before the fixes: legacy values
    legacy = [x for k, v in lf.LEGACY.items() for x in (f"--{k.replace('_', '-')}", v)]
    assert lf.check_resume({}, _args(droot, cfg, *legacy)) is None
    # v2 refuses a resume under any other recipe hash, a label fix included
    old = v2.parse_args([*v2_argv, "--override", "epsilon_rescale=off"])
    ck = {"recipe": old.recipe, "recipe_sha256": old.recipe_sha256}
    with pytest.raises(SystemExit, match="epsilon_rescale off -> on"):
        v2.lib.check_recipe_hash_resume(ck, v2.parse_args(v2_argv).recipe)
