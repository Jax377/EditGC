"""Check the original GeoWarp trainer on synthetic CPU fixtures.

Cover sampling, resume counters, atomic saves, code and weight fingerprints,
numerical settings and gradient logging."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
# the patched RoMa clone first, so the trainer module (nomatch_B guard) imports
sys.path.insert(0, str(ROOT / "external" / "clones" / "roma_v1"))

torch = pytest.importorskip("torch", reason="torch not installed")
pytest.importorskip("romatch", reason="romatch not installed")
pytest.importorskip("h5py", reason="h5py not installed")
v1 = pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")

MD_CAP = 100_000  # romatch MegadepthScene max_num_pairs default


def _scene_info(n_pairs: int, n_imgs: int = 50) -> dict:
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
def md_root(tmp_path_factory):
    """Three scenes: the first is train and exceeds the cap in both bands, the
    last two are val (MD_VAL = 2) and stay under it."""
    root = tmp_path_factory.mktemp("megadepth")
    prep = root / "prep_scene_info"
    prep.mkdir()
    np.save(prep / "0001.npy", _scene_info(MD_CAP + 500), allow_pickle=True)
    np.save(prep / "0002.npy", _scene_info(20), allow_pickle=True)
    np.save(prep / "0003.npy", _scene_info(30), allow_pickle=True)
    return root


def _capped_pairs(train_ds) -> list[np.ndarray]:
    return [np.asarray(s.pairs).copy() for s in train_ds.datasets]


def _build(md_root, seed):
    # the trainer seeds torch and python random only (main); numpy stays unseeded
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(None)
    train, _val, _w = v1.build_megadepth(md_root, 64, 64, depth_resize="bilinear", pool_seed=seed)
    return train


# c1-md-numpy-unseeded
def test_megadepth_pool_is_a_function_of_the_seed(md_root):
    a = _capped_pairs(_build(md_root, 0))
    b = _capped_pairs(_build(md_root, 0))
    assert all(len(p) == MD_CAP for p in a)  # both bands of 0001 hit the cap
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    c = _capped_pairs(_build(md_root, 1))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c, strict=True))


def test_megadepth_pool_seed_leaves_the_global_numpy_stream_alone(md_root):
    np.random.seed(1234)
    expect = np.random.random(3)
    np.random.seed(1234)
    v1.build_megadepth(md_root, 64, 64, depth_resize="bilinear", pool_seed=7)
    assert np.array_equal(np.random.random(3), expect)


def test_megadepth_pool_digest_names_the_selected_pairs(md_root):
    d0 = v1.megadepth_pool_digest(_build(md_root, 0))
    assert d0 == v1.megadepth_pool_digest(_build(md_root, 0))
    assert d0 != v1.megadepth_pool_digest(_build(md_root, 1))


# c1-resume-replays-stream (loss_log step counter only)
def test_resumed_loss_log_counter_counts_micro_batches():
    # recording_forward adds 1 per objective call = per micro-batch (F2)
    assert v1.loss_log_step(2500, 4) == 10000
    assert v1.loss_log_step(500, 1) == 500  # accum 1 runs upstream train_k_steps


# c3-save-nonatomic
def test_checkpoint_write_is_atomic(tmp_path, monkeypatch):
    out = tmp_path / "ckpt_step000500.pt"
    v1.save_checkpoint({"step": 500}, out)
    real_save = torch.save

    def dies_mid_write(obj, f, *a, **k):
        Path(f).write_bytes(b"partial")
        raise RuntimeError("disk full")

    monkeypatch.setattr(torch, "save", dies_mid_write)
    with pytest.raises(RuntimeError):
        v1.save_checkpoint({"step": 1000}, out)
    monkeypatch.setattr(torch, "save", real_save)
    assert torch.load(out, weights_only=True) == {"step": 500}
    assert sorted(p.name for p in tmp_path.iterdir()) == [out.name]


# c1-provenance-gaps / c3-gap-romatch-clone-unhashed
LABEL_CODE = ("utils/utils.py", "datasets/megadepth.py", "train/train.py", "losses/robust_loss.py")


def test_run_code_files_cover_the_romatch_label_code():
    pkg = Path(v1.romatch.__file__).resolve().parent
    files = {Path(f).resolve() for f in v1.run_code_files(ROOT / "configs")}
    for rel in LABEL_CODE:
        assert (pkg / rel).resolve() in files, rel


def test_v2_run_code_files_match_v1():
    v2 = pytest.importorskip("train_geowarp_v2", reason="v2 trainer imports")
    recipe = ROOT / "configs" / "recipes" / "v2_round1_current.json"
    args = v2.parse_args(["--recipe", str(recipe), "--run-id", "t", "--seed", "0"])
    assert Path(args.cfg_dir) == ROOT / "configs"  # v2 reads its own checkout's configs
    v2_files = {Path(f).resolve() for f in v2.run_code_files(args)}
    tranches = tuple(args.hypersim_tranches)  # round 1 reads tranche 3 too
    pairs = args.hypersim_pair_exclusions  # and the audit-C7 pair list (2026-10-17 18:07)
    v1_files = {
        Path(f).resolve()
        for f in v1.run_code_files(ROOT / "configs", tranches, pair_exclusions=pairs)
    }
    assert v2_files == v1_files
    assert (ROOT / "configs" / "hypersim_train_tranche3.json").resolve() in v2_files
    assert (ROOT / "configs" / "hypersim_pair_exclusions.json").resolve() in v2_files


def test_romatch_clone_state_names_head_and_cleanliness():
    st = v1.romatch_clone_state()
    assert st["path"] == str(Path(v1.romatch.__file__).resolve().parents[1])
    assert st["head"] == "unknown" or (len(st["head"]) == 40 and int(st["head"], 16) >= 0)
    assert st["clean"] in (True, False, None)


# c3-tf32-flags-unrecorded / c3-gap-env-unrecorded
def test_run_env_records_versions_and_numerics_flags():
    env = v1.run_env()
    for k in (
        "python",
        "torch",
        "cuda",
        "cudnn",
        "numpy",
        "pillow",
        "matmul_precision",
        "cudnn_allow_tf32",
        "cuda_matmul_allow_tf32",
        "cudnn_benchmark",
        "cudnn_deterministic",
        "romatch_clone",
    ):
        assert k in env, k
    assert env["torch"] == torch.__version__
    assert env["numpy"] == np.__version__


# c3-gap-weights-unverified
def test_v1_weight_pins_match_the_audit_d_pins():
    wi = pytest.importorskip("tests.unit.test_weight_integrity")
    for name, digest in v1.V1_BASE_WEIGHTS.items():
        assert wi.UPSTREAM_WEIGHTS[name] == digest, name
    assert set(v1.V1_BASE_WEIGHTS) == {"roma_indoor.pth", "dinov2_vitl14_pretrain.pth"}


def test_verify_v1_base_weights_refuses_a_mismatch_and_a_missing_file(tmp_path, monkeypatch):
    ck = tmp_path / "checkpoints"
    ck.mkdir()
    (ck / "a.pth").write_bytes(b"alpha")
    (ck / "b.pth").write_bytes(b"beta")
    good = {"a.pth": v1.lib.sha256_file(ck / "a.pth"), "b.pth": v1.lib.sha256_file(ck / "b.pth")}
    monkeypatch.setattr(v1, "V1_BASE_WEIGHTS", good)
    assert v1.verify_v1_base_weights(tmp_path) == good
    monkeypatch.setattr(v1, "V1_BASE_WEIGHTS", {**good, "b.pth": "0" * 64})
    with pytest.raises(SystemExit, match=r"b.pth"):
        v1.verify_v1_base_weights(tmp_path)
    monkeypatch.setattr(v1, "V1_BASE_WEIGHTS", {**good, "c.pth": "0" * 64})
    with pytest.raises(SystemExit, match=r"c.pth"):
        v1.verify_v1_base_weights(tmp_path)


# c3-v1-no-grad-logging
class _Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Linear(4, 1)

    def forward(self, batch):
        return self.w(batch["x"])


def _run_accum(n_0, k, poison_step=None, accum=2, clip=0.01):
    torch.manual_seed(0)
    model = _Toy()
    calls = {"n": 0}

    def objective(out, batch):
        calls["n"] += 1
        loss = (out**2).mean() * 100.0
        if poison_step is not None and (calls["n"] - 1) // accum == poison_step:
            loss = loss * float("inf")
        return loss

    def batches():
        while True:
            yield {"x": torch.randn(2, 4)}

    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda _s: 1.0)
    scaler = torch.amp.GradScaler("cpu", growth_interval=1_000_000)
    rows = []
    v1.train_k_steps_accum(
        n_0, k, batches(), model, objective, opt, sched, scaler,
        accum=accum, clip=clip, grad_log=rows.append,
    )  # fmt: skip
    return rows


def test_accum_step_logs_preclip_norm_scale_and_skips(monkeypatch):
    monkeypatch.setattr(v1, "to_cuda", lambda b: b)
    rows = _run_accum(10, 3)
    assert v1.GRAD_LOG_HEADER == [
        "step",
        "grad_norm_preclip",
        "clip",
        "clipped",
        "scale",
        "skipped",
    ]
    assert [r[0] for r in rows] == [11, 12, 13]  # optimizer steps, as in the checkpoints
    for _step, norm, clip, clipped, scale, skipped in rows:
        assert float(norm) > 0.01 and clipped == 1 and skipped == 0
        assert float(clip) == 0.01 and float(scale) == 65536.0


def test_accum_step_logs_a_nonfinite_step_as_skipped(monkeypatch):
    monkeypatch.setattr(v1, "to_cuda", lambda b: b)
    rows = _run_accum(0, 3, poison_step=1)
    assert [r[5] for r in rows] == [0, 1, 0]
    assert [float(r[4]) for r in rows] == [65536.0, 65536.0, 32768.0]  # scale used per step
