"""RoMa v2 at its native grid: gconbench.metrics.romav2_native + scripts/romav2_native_worker.py.

CPU tests (no romav2, no weights): the worker's layout is lib.v1_layout at native resolution
with v1_oob on (no pooling), its model_kind check runs before anything is loaded, it imports
no gconbench; the handle against a stub worker speaking the real protocol: shapes and values
pass through, every ready-frame check (weights sha256, model_kind, v1_oob, grid, operating
point, device) refuses a mismatch, a wrong reply grid and a worker error raise.

GPU test (skipped unless a CUDA GPU is visible AND GCONBENCH_RUN_GPU_PARITY=1): the real
worker on untrained 2.0.1, pooled to 560, equals the scorer's V2MapProducer.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

from gconbench.metrics import romav2_native as RN  # noqa: N812
from gconbench.scorer import maps as M  # noqa: N812

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "training"))

import geowarp_v2_lib as lib  # noqa: E402

import romav2_native_worker as W  # noqa: E402, N812


@pytest.fixture
def registry():
    """Private copies of the global tag registries, so a registered tag does not leak."""
    matchers, infos = dict(M.MATCHERS), dict(M.V2_INFO)
    yield
    M.MATCHERS.clear()
    M.MATCHERS.update(matchers)
    M.V2_INFO.clear()
    M.V2_INFO.update(infos)


def _ckpt(path: Path, **over) -> Path:
    g = torch.Generator().manual_seed(0)
    ck = {
        "model": {"a.weight": torch.randn(3, 4, generator=g)},
        "model_kind": "ema",
        "steps": 500,
        "run_id": "geowarp_v2_r1",
        "base": lib.BASE_TAG,
        "base_sha256": lib.ROMAV2_SHA256,
        "excluded_prefixes": list(lib.EXCLUDED_PREFIXES),
    }
    ck.update(over)
    torch.save(ck, path)
    return path


def _preds(r: int, shift=(0.0, 0.0), seed: int = 0) -> dict:
    """v2 match() outputs on an r x r grid: warp = grid + shift (+ noise), overlap (1,r,r,1)."""
    g = torch.Generator().manual_seed(seed)
    grid = lib.normalized_grid(r, r)
    noise = 0.002 * torch.randn(1, r, r, 2, generator=g)
    warp = grid + torch.tensor(shift) + noise
    ov = torch.rand(1, r, r, 1, generator=g)
    return {
        "warp_AB": warp,
        "overlap_AB": ov,
        "warp_BA": grid - torch.tensor(shift),
        "overlap_BA": ov,
    }


# worker side
def test_native_layout_is_the_probes_v1_layout_unpooled():
    p = _preds(640, (0.01, -0.02))
    warp, cert = W.native_layout(p)
    want_w, want_c = lib.v1_layout(
        p["warp_AB"], p["overlap_AB"], p["warp_BA"], p["overlap_BA"], v1_oob=True
    )
    assert warp.shape == (1, 640, 1280, 4) and cert.shape == (1, 640, 1280)
    assert torch.equal(warp, want_w) and torch.equal(cert, want_c)
    # A half: (A grid, matched B) at the native grid, nothing resampled
    assert torch.equal(warp[0, :, :640, :2], lib.normalized_grid(640, 640)[0])


def test_native_layout_applies_v1_oob():
    p = _preds(32, (0.5, 0.0))  # the right part of A leaves B's frame
    warp, cert = W.native_layout(p)
    left = p["warp_AB"][0, ..., 0] > 1
    assert left.any()
    assert (cert[0, :, :32][left] == 0).all()
    assert warp[0, :, :32, 2].max() <= 1.0


def test_model_kind_of_checkpoints(tmp_path):
    assert W.checkpoint_model_kind(None) == "base"
    assert W.checkpoint_model_kind(str(_ckpt(tmp_path / "e.pt"))) == "ema"
    no_key = _ckpt(tmp_path / "r.pt")
    ck = torch.load(no_key, weights_only=True)
    ck.pop("model_kind")
    torch.save(ck, no_key)
    assert W.checkpoint_model_kind(str(no_key)) == "raw"


def test_worker_refuses_a_wrong_model_kind_before_loading(tmp_path, monkeypatch):
    ck = str(_ckpt(tmp_path / "e.pt"))

    def never(*a, **k):
        raise AssertionError("load_model must not run")

    monkeypatch.setattr(W.base_worker, "load_model", never)
    with pytest.raises(SystemExit, match="model_kind 'ema' != the tag's 'raw'"):
        W.main(["--checkpoint", ck, "--expect-sha256", "0" * 64, "--expect-model-kind", "raw"])
    with pytest.raises(SystemExit, match="--expect-model-kind is required"):
        W.main(["--checkpoint", ck, "--expect-sha256", "0" * 64])
    with pytest.raises(SystemExit, match="'base' != the tag's 'ema'"):
        W.main(["--expect-model-kind", "ema"])  # untrained 2.0.1 is "base"


def test_worker_hands_the_hash_check_to_load_model(tmp_path, monkeypatch):
    """The sha256 check is scorer_v2_worker.load_model's (tested in test_scorer_v2_maps);
    this worker passes the tag's hash and the probe setting (precise False) to it."""
    ck = str(_ckpt(tmp_path / "e.pt"))
    seen = {}

    def fake_load(checkpoint, sha, res, precise):
        seen.update(checkpoint=checkpoint, sha=sha, res=res, precise=precise)
        raise SystemExit("stop after the call")

    monkeypatch.setattr(W.base_worker, "load_model", fake_load)
    with pytest.raises(SystemExit, match="stop after the call"):
        W.main(["--checkpoint", ck, "--expect-sha256", "ab" * 32, "--expect-model-kind", "ema"])
    assert seen == {"checkpoint": ck, "sha": "ab" * 32, "res": 640, "precise": False}


def test_worker_imports_no_gconbench():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import romav2_native_worker; "
        "print(sorted(m for m in sys.modules if m.split('.')[0] == 'gconbench'))"
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    out = subprocess.run(
        [sys.executable, "-c", code, str(REPO / "scripts")],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert out.stdout.strip() == "[]"


# handle vs a stub worker
_STUB = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {scripts!r})
    import numpy as np
    import geowarp_sens_v2 as b
    ready = {ready!r}
    native = {native!r}
    error = {error!r}
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr
    b._send(out, dict(ready, argv=sys.argv[1:]))
    while True:
        h, payload = b._recv(inp)
        if h is None or h.get("quit"):
            break
        if error:
            b._send(out, {{"ok": False, "error": error}})
            continue
        n = h["ha"] * h["wa"] * 3
        a = np.frombuffer(payload[:n], np.uint8)
        hh, ww = native
        warp = np.arange(hh * 2 * ww * 4, dtype="<f4").reshape(1, hh, 2 * ww, 4) * 1e-7
        warp += float(a[0]) / 255.0
        cert = np.full((1, hh, 2 * ww), 0.25, "<f4")
        b._send(out, {{"ok": True, "info": {{"native": native}}}}, warp.tobytes() + cert.tobytes())
    """
)


def _ready(info: M.V2TagInfo, **over) -> dict:
    head = {
        "ready": True,
        "device": "cpu",
        "base_sha256": M.ROMAV2_BASE_SHA256,
        "weights_sha256": info.weights_sha256,
        "setting": {"H_lr": info.res, "W_lr": info.res, "H_hr": None, "W_hr": None},
        "torch_flags": {},
        "model_kind": info.model_kind,
        "v1_oob": True,
        "grid": "native",
    }
    head.update(over)
    return head


def _stub(tmp_path: Path, ready: dict, native=(640, 640), error=None) -> Path:
    p = tmp_path / "stub_native_worker.py"
    p.write_text(
        _STUB.format(scripts=str(REPO / "scripts"), ready=ready, native=list(native), error=error),
        encoding="utf-8",
    )
    return p


def _producer(info, worker, device="cpu"):
    return RN.RomaV2NativeProducer(info, device, python=Path(sys.executable), worker=worker)


def _im(value: int = 255):
    from PIL import Image

    return Image.fromarray(np.full((24, 40, 3), value, np.uint8))


def test_producer_returns_the_native_layout_unchanged(tmp_path):
    info = M.v2_info(M.V2_RAW_TAG)
    with _producer(info, _stub(tmp_path, _ready(info))) as prod:
        assert prod.device == "cpu"
        assert prod.ready["model_kind"] == "base" and prod.ready["grid"] == "native"
        assert prod.ready["argv"][-2:] == ["--expect-model-kind", "base"]
        assert "--checkpoint" not in prod.ready["argv"]
        warp, cert = prod.match(_im(255), _im(0))
    assert warp.shape == (1, 640, 1280, 4) and cert.shape == (1, 640, 1280)
    assert warp.dtype == torch.float32 and cert.dtype == torch.float32
    assert warp.device.type == "cpu"
    want = np.arange(640 * 1280 * 4, dtype="<f4").reshape(1, 640, 1280, 4) * np.float32(1e-7)
    assert np.array_equal(warp.numpy(), want + np.float32(1.0))
    assert (cert == 0.25).all()


def test_submit_collect_is_one_match_and_guards_its_order(tmp_path):
    info = M.v2_info(M.V2_RAW_TAG)
    with _producer(info, _stub(tmp_path, _ready(info))) as prod:
        with pytest.raises(RuntimeError, match="without submit"):
            prod.collect()
        prod.submit(_im(0), _im(0))
        with pytest.raises(RuntimeError, match="twice"):
            prod.submit(_im(0), _im(0))
        warp, _ = prod.collect()
        assert float(warp[0, 0, 0, 0]) == 0.0


def test_finetune_tag_command_and_ready(tmp_path, registry):
    tag = M.register_v2_finetune(_ckpt(tmp_path / "ckpt.pt"))
    info = M.v2_info(tag)
    cmd = RN.native_worker_command(info, Path("py"), Path("w.py"))
    assert cmd[:2] == ["py", "w.py"]
    assert cmd[cmd.index("--checkpoint") + 1] == str(tmp_path / "ckpt.pt")
    assert cmd[cmd.index("--expect-sha256") + 1] == info.weights_sha256
    assert cmd[cmd.index("--expect-model-kind") + 1] == "ema"
    assert cmd[cmd.index("--res") + 1] == "640"
    with _producer(info, _stub(tmp_path, _ready(info))) as prod:
        assert prod.ready["weights_sha256"] == info.weights_sha256


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"weights_sha256": "f" * 64}, "weights"),
        ({"base_sha256": "0" * 64}, "base weights"),
        ({"model_kind": "ema"}, "model_kind"),
        ({"model_kind": None}, "model_kind"),
        ({"v1_oob": False}, "native-grid v1_oob"),
        ({"grid": "560"}, "native-grid v1_oob"),
        ({"setting": {"H_lr": 560, "W_lr": 560, "H_hr": None}}, "operating point"),
        ({"setting": {"H_lr": 640, "W_lr": 640, "H_hr": 1280}}, "operating point"),
        ({"device": "cuda:0"}, "worker runs on"),
    ],
)
def test_producer_refuses_a_worker_that_does_not_match_its_tag(tmp_path, over, match):
    info = M.v2_info(M.V2_RAW_TAG)
    with pytest.raises(RuntimeError, match=match):
        _producer(info, _stub(tmp_path, _ready(info, **over)))


def test_producer_refuses_a_finetune_worker_with_the_raw_weights(tmp_path, registry):
    info = M.v2_info(M.register_v2_finetune(_ckpt(tmp_path / "ckpt.pt")))
    with pytest.raises(RuntimeError, match="weights"):
        _producer(info, _stub(tmp_path, _ready(info, weights_sha256=None)))


def test_producer_refuses_a_reply_on_another_grid(tmp_path):
    info = M.v2_info(M.V2_RAW_TAG)
    stub = _stub(tmp_path, _ready(info), native=(560, 560))
    with _producer(info, stub) as prod, pytest.raises(RuntimeError, match="native grid"):
        prod.match(_im(), _im())


def test_producer_raises_the_workers_error(tmp_path):
    info = M.v2_info(M.V2_RAW_TAG)
    stub = _stub(tmp_path, _ready(info), error="boom: CUDA OOM")
    with _producer(info, stub) as prod, pytest.raises(RuntimeError, match="boom: CUDA OOM"):
        prod.match(_im(), _im())


def test_producer_raises_when_the_worker_dies_on_start(tmp_path):
    info = M.v2_info(M.V2_RAW_TAG)
    dead = tmp_path / "dead.py"
    dead.write_text("import sys\nsys.stderr.write('no weights here')\nsys.exit(3)\n", "utf-8")
    with pytest.raises(RuntimeError, match=r"failed to start(.|\n)*no weights here"):
        _producer(info, dead)


def test_producer_refuses_another_resolution():
    info = M.V2TagInfo("x", "raw", 560, weights_sha256=None, model_kind="base")
    with pytest.raises(ValueError, match="runs at 640"):
        RN.RomaV2NativeProducer(info, "cpu")


def test_producer_refuses_a_tag_without_model_kind():
    info = M.V2TagInfo("x", "raw", 640, weights_sha256=None, model_kind=None)
    with pytest.raises(ValueError, match="model_kind"):
        RN.native_worker_command(info, Path("py"), Path("w.py"))


# GPU parity (opt-in)
_GPU = torch.cuda.is_available() and os.environ.get("GCONBENCH_RUN_GPU_PARITY") == "1"


@pytest.mark.gpu
@pytest.mark.skipif(not _GPU, reason="needs a free CUDA GPU and GCONBENCH_RUN_GPU_PARITY=1")
def test_gpu_native_worker_pooled_equals_the_scorer_producer():
    """Untrained 2.0.1 at 640 on one real-looking pair: the native warp pooled with the
    scorer's own pooling (geowarp_sens_v2.v2_to_v1_layout) equals V2MapProducer's maps.
    Both workers share scorer_v2_worker.load_model, so only the layout step differs."""
    from PIL import Image

    import geowarp_sens_v2 as bridge
    from gconbench.scorer.v2_maps import V2MapProducer

    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    big = np.kron(base, np.ones((8, 8, 1), np.uint8))  # 384 x 512, blocky texture
    im_a = Image.fromarray(big)
    im_b = Image.fromarray(np.roll(big, 6, axis=1))
    info = M.v2_info(M.V2_RAW_TAG)
    with RN.RomaV2NativeProducer(info, "cuda") as prod:
        warp, cert = prod.match(im_a, im_b)
    assert warp.shape == (1, 640, 1280, 4)
    w = 640
    a_half, b_half = warp[:, :, :w], warp[:, :, w:]
    pooled_w, pooled_c = bridge.v2_to_v1_layout(
        a_half[..., 2:], cert[:, :, :w], b_half[..., :2], cert[:, :, w:], 560, True
    )
    with V2MapProducer(info, "cuda") as ref:
        ref_w, ref_c = ref.match(im_a, im_b)
    assert torch.allclose(pooled_w, ref_w, atol=1e-5)
    assert torch.allclose(pooled_c, ref_c, atol=1e-5)
