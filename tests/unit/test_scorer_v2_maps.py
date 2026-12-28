"""RoMa v2 map path of the learned scorer (spec: Map producer).

CPU tests: tag registration and the weights hash, refusal of mixed tags (cache builder,
tracer, dump directories), the 640 -> 560 pooling against the sensitivity bridge, the
unchanged per-pair dump format, and the producer protocol against a stub worker.

GPU test (skipped unless a CUDA GPU is visible AND GCONBENCH_RUN_GPU_PARITY=1, so a
default run never touches a busy card): the real worker against the existing bridge.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest
import torch

from gconbench.scorer import maps as M  # noqa: N812
from gconbench.scorer.cache import read_entry, write_entry
from gconbench.scorer.v2_maps import V2MapProducer, check_ready, worker_command, worker_python

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "scripts" / "training"))

import geowarp_v2_lib as lib  # noqa: E402

import geowarp_sens_common as common  # noqa: E402
import geowarp_sens_v2 as bridge  # noqa: E402
import scorer_eval_tracer as tracer  # noqa: E402
import scorer_v2_worker as worker  # noqa: E402


@pytest.fixture
def registry():
    """Private copies of the global tag registries, so a registered tag does not leak."""
    matchers, infos = dict(M.MATCHERS), dict(M.V2_INFO)  # mutated in place: scripts import the dict
    yield
    M.MATCHERS.clear()
    M.MATCHERS.update(matchers)
    M.V2_INFO.clear()
    M.V2_INFO.update(infos)


def _state(seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {"a.weight": torch.randn(3, 4, generator=g), "b.bias": torch.randn(5, generator=g)}


def _ckpt(path: Path, state: dict | None = None, **over) -> Path:
    ck = {
        "model": state if state is not None else _state(),
        "model_kind": "ema",
        "steps": 500,
        "step": 500,
        "run_id": "geowarp_v2_r1",
        "base": lib.BASE_TAG,
        "base_sha256": lib.ROMAV2_SHA256,
        "excluded_prefixes": list(lib.EXCLUDED_PREFIXES),
        "optimizer": {"state": {}},
    }
    ck.update(over)
    torch.save(ck, path)
    return path


# tags and the hash
def test_raw_tag_is_registered_and_pinned_to_the_base_weights():
    assert M.V2_RAW_TAG in M.MATCHERS and "romav1_raw" in M.MATCHERS
    info = M.v2_info(M.V2_RAW_TAG)
    assert (info.kind, info.res, info.weights_sha256) == ("raw", 640, None)
    assert M.v2_info("romav1_raw") is None
    assert M.ROMAV2_BASE_SHA256 == lib.ROMAV2_SHA256
    assert M.ROMAV2_BASE_TAG == lib.BASE_TAG
    assert M.V2_RES == 640


def test_state_dict_sha256_equals_the_probe_library_hash():
    sd = _state(3)
    assert M.state_dict_sha256(sd) == lib.state_dict_sha256(sd)


def test_finetune_registration_records_hash_run_and_step(tmp_path, registry):
    sd = _state()
    tag = M.register_v2_finetune(_ckpt(tmp_path / "ckpt.pt", sd))
    sha = lib.state_dict_sha256(sd)
    assert tag == f"romav2_201_ft_geowarp_v2_r1_s000500_{sha[:16]}_r640"
    info = M.v2_info(tag)
    assert (info.kind, info.weights_sha256, info.run_id, info.step, info.model_kind) == (
        "finetune",
        sha,
        "geowarp_v2_r1",
        500,
        "ema",
    )
    assert tag in M.MATCHERS
    assert info.as_record()["weights_sha256"] == sha
    assert info.as_record()["base_sha256"] == lib.ROMAV2_SHA256
    assert M.register_v2_finetune(tmp_path / "ckpt.pt") == tag  # idempotent


def test_tag_follows_weights_run_and_step(tmp_path, registry):
    base = M.register_v2_finetune(_ckpt(tmp_path / "a.pt"))
    other_w = M.register_v2_finetune(_ckpt(tmp_path / "b.pt", _state(1)))
    other_step = M.register_v2_finetune(_ckpt(tmp_path / "c.pt", steps=1000))
    other_run = M.register_v2_finetune(_ckpt(tmp_path / "d.pt", run_id="geowarp_v2_r2"))
    assert len({base, other_w, other_step, other_run}) == 4
    # slimming a checkpoint (no optimizer) leaves the weights, so the tag
    slim = M.register_v2_finetune(_ckpt(tmp_path / "e.pt", optimizer=None))
    assert slim == base


def test_registration_refuses_unattributable_checkpoints(tmp_path, registry):
    with pytest.raises(ValueError, match=r"not RoMa v2 2.0.1"):
        M.register_v2_finetune(_ckpt(tmp_path / "x.pt", base="romav2_2.0.0"))
    with pytest.raises(ValueError, match=r"not RoMa v2 2.0.1"):
        M.register_v2_finetune(_ckpt(tmp_path / "y.pt", base_sha256="0" * 64))
    with pytest.raises(ValueError, match="attributed"):
        M.register_v2_finetune(_ckpt(tmp_path / "z.pt", run_id=None))
    with pytest.raises(ValueError, match="64 lowercase hex"):
        M.v2_finetune_tag("abc", "run", 1)
    with pytest.raises(KeyError, match="unknown matcher tag"):
        M.load_matcher("romav2_201_ft_nope", "cpu")


# refusing mixed tags
def test_check_matcher_accepts_one_tag_and_refuses_every_mix():
    M.check_matcher("t", "t", "x")
    M.check_matcher("t", ["t", "t"], "x")
    for bad in ("u", ["t", "u"], [None], None, []):
        with pytest.raises(ValueError, match="matcher"):
            M.check_matcher("t", bad, "x")


def test_dump_directory_is_bound_to_its_tag(tmp_path):
    d = tmp_path / "dump"
    meta = M.claim_dump_dir(d, "tagA")
    meta["median_norm"]["p1"] = 0.25
    M.save_dump_meta(d, meta)
    assert M.claim_dump_dir(d, "tagA")["median_norm"] == {"p1": 0.25}
    with pytest.raises(ValueError, match="matcher"):
        M.claim_dump_dir(d, "tagB")


def test_builder_refuses_to_resume_a_cache_under_another_tag(tmp_path, registry):
    import scorer_build_cache as cli

    plan = [{"item": "s/a/b", "recipe": "camera", "seed": 0, "params": {}}]
    p = tmp_path / "plan.json"
    p.write_text(json.dumps({"args": {"matcher": M.V2_RAW_TAG}, "plan": plan}))
    cli.check_resume(p, plan, "no_loss", M.V2_RAW_TAG)
    with pytest.raises(SystemExit, match="matcher"):
        cli.check_resume(p, plan, "no_loss", "romav1_raw")
    p.write_text(json.dumps({"args": {}, "plan": plan}))  # before the v2 tags: v1
    cli.check_resume(p, plan, "no_loss", "romav1_raw")
    with pytest.raises(SystemExit, match="matcher"):
        cli.check_resume(p, plan, "no_loss", M.V2_RAW_TAG)


def test_builder_matcher_resolution(tmp_path, registry):
    import scorer_build_cache as cli

    assert cli.resolve_matcher(None, None) == "romav1_raw"
    assert cli.resolve_matcher(M.V2_RAW_TAG, None) == M.V2_RAW_TAG
    ck = _ckpt(tmp_path / "ckpt.pt")
    tag = cli.resolve_matcher(None, str(ck))
    assert M.v2_info(tag).kind == "finetune"
    assert cli.resolve_matcher(tag, str(ck)) == tag
    with pytest.raises(SystemExit, match="not the tag"):
        cli.resolve_matcher(M.V2_RAW_TAG, str(ck))
    with pytest.raises(SystemExit, match="unknown matcher"):
        cli.resolve_matcher("romav3_raw", None)


def test_builder_main_refuses_an_existing_cache_of_another_tag(tmp_path, monkeypatch):
    """The index records, not only plan.json, bind a cache to its tag."""
    import scorer_build_cache as cli

    class _Src:
        dataset, removed = "d", []

    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    monkeypatch.setattr(cli, "get_source", lambda name: lambda split: _Src())
    plan = [{"item": "s/a/b", "recipe": "relight", "seed": 0, "params": {}}]
    monkeypatch.setattr(cli, "heldout_plan", lambda *a, **k: plan)
    out = tmp_path / "c"
    out.mkdir()
    (out / "index.jsonl").write_text(json.dumps({"stem": "s1", "matcher": "romav1_raw"}) + "\n")
    argv = ["--plan", "heldout", "--split", "dev", "--out", "c", "--device", "cpu"]
    with pytest.raises(SystemExit, match="matcher"):
        cli.main([*argv, "--matcher", M.V2_RAW_TAG])


def test_tracer_runs_only_on_the_heads_own_tag(tmp_path, registry):
    assert tracer.resolve_head_matcher("romav1_raw", None) == "romav1_raw"
    assert tracer.resolve_head_matcher(M.V2_RAW_TAG, None) == M.V2_RAW_TAG
    with pytest.raises(ValueError, match="--v2-checkpoint"):
        tracer.resolve_head_matcher("romav2_201_ft_run_s000500_0123456789abcdef_r640", None)
    ck = _ckpt(tmp_path / "ckpt.pt")
    tag = M.register_v2_finetune(ck)
    assert tracer.resolve_head_matcher(tag, str(ck)) == tag
    with pytest.raises(ValueError, match="matcher"):  # a head of the raw tag, another ckpt
        tracer.resolve_head_matcher(M.V2_RAW_TAG, str(ck))


def test_tracer_main_refuses_a_cache_of_another_matcher(tmp_path, monkeypatch):
    from gconbench.scorer.head import HeadConfig, ScorerHead, save_head

    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    save_head(
        tmp_path / "head.pt",
        ScorerHead(HeadConfig(widths=(8, 8), attn_layers=0)),
        matcher=M.V2_RAW_TAG,
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "index.jsonl").write_text(json.dumps({"stem": "s", "matcher": "romav1_raw"}) + "\n")
    with pytest.raises(SystemExit, match="matcher"):
        tracer.main(["--head", "head.pt", "--heldout", "cache", "--out", "o", "--device", "cpu"])


# pooling 640 -> 560
def _native_preds(n: int, shift=(0.0, 0.0), ov_left: float = 1.0, ov_right: float = 1.0):
    g = bridge.normalized_grid(n, n)
    ov = torch.ones(1, n, n, 1)
    ov[:, :, : n // 2] = ov_left
    ov[:, :, n // 2 :] = ov_right
    s = torch.tensor(shift)
    return {"warp_AB": g + s, "overlap_AB": ov, "warp_BA": g - s, "overlap_BA": ov.clone()}


def test_640_pooling_equals_the_bridge_on_synthetic_arrays():
    g = torch.Generator().manual_seed(0)
    n = 640
    preds = {
        "warp_AB": bridge.normalized_grid(n, n) + 0.05 * torch.randn(1, n, n, 2, generator=g),
        "overlap_AB": torch.rand(1, n, n, 1, generator=g),
        "warp_BA": bridge.normalized_grid(n, n) + 0.05 * torch.randn(1, n, n, 2, generator=g),
        "overlap_BA": torch.rand(1, n, n, 1, generator=g),
    }
    for oob in (True, False):
        warp, cert = worker.to_v1_layout(preds, oob)
        ref_w, ref_c = bridge.v2_to_v1_layout(
            preds["warp_AB"],
            preds["overlap_AB"],
            preds["warp_BA"],
            preds["overlap_BA"],
            grid=560,
            oob=oob,
        )
        assert warp.shape == (1, 560, 1120, 4) and cert.shape == (1, 560, 1120)
        assert torch.equal(warp, ref_w) and torch.equal(cert, ref_c)


def test_640_pooling_values_by_hand():
    # constant shift survives the pooling exactly; sign convention of the two halves
    m = common.maps_from_match(*worker.to_v1_layout(_native_preds(640, (0.02, -0.01)), oob=False))
    assert m["disp_ab"][..., 0].mean() == pytest.approx(0.02, abs=1e-6)
    assert m["disp_ab"][..., 1].mean() == pytest.approx(-0.01, abs=1e-6)
    assert m["disp_ba"][..., 0].mean() == pytest.approx(-0.02, abs=1e-6)
    assert np.abs(m["disp_ab"] - np.array([0.02, -0.01])).max() < 1e-6
    # displacement is overlap-weighted: garbage warp where overlap is 0 does not leak into
    # confident cells (the left half), nor into the interior of the pooled map
    p = _native_preds(640, (0.02, 0.0), ov_left=1.0, ov_right=0.0)
    p["warp_AB"] = p["warp_AB"].clone()
    p["warp_AB"][:, :, 320:] = 0.3  # junk, in range so the OOB rule is not what hides it
    m = common.maps_from_match(*worker.to_v1_layout(p))
    assert np.abs(m["disp_ab"][:, :270, 0] - 0.02).max() < 1e-5
    assert (m["cert_ab"][:, :270] > 0.999).all() and (m["cert_ab"][:, 290:] < 1e-6).all()
    # out-of-bounds warp zeroes the certainty at native resolution (v1 rule)
    p = _native_preds(640, (0.0, 0.0))
    p["warp_AB"] = p["warp_AB"].clone()
    p["warp_AB"][:, :, :64] = 1.5
    m = common.maps_from_match(*worker.to_v1_layout(p))
    assert m["cert_ab"][:, :50].max() < 1e-6 and m["cert_ab"][:, 80:].min() > 0.999


def test_operating_point_is_the_probes_at_640():
    class _M:
        def apply_setting(self, name):
            self.setting = name
            self.H_lr = self.W_lr = 800
            self.H_hr = self.W_hr = 1280
            self.bidirectional, self.threshold = False, 0.5

    m = _M()
    s = worker.configure_operating_point(m, 640)
    assert s == {
        "H_lr": 640,
        "W_lr": 640,
        "H_hr": None,
        "W_hr": None,
        "bidirectional": True,
        "threshold": None,
    }
    assert worker.configure_operating_point(_M(), 640, precise=True)["H_hr"] == 1280


# the dump format
def _maps560(seed: int = 0) -> dict:
    r = np.random.default_rng(seed)
    return {
        "disp_ab": r.normal(size=(560, 560, 2)).astype(np.float32),
        "cert_ab": r.random((560, 560)).astype(np.float32),
        "disp_ba": r.normal(size=(560, 560, 2)).astype(np.float32),
        "cert_ba": r.random((560, 560)).astype(np.float32),
    }


def test_dump_format_is_the_existing_one(tmp_path):
    maps = _maps560()
    new, old = tmp_path / "new.npz", tmp_path / "old.npz"
    M.write_dump(new, maps)
    common.save_maps(old, maps)
    with np.load(new) as a, np.load(old) as b:
        assert sorted(a.files) == sorted(b.files) == sorted(M.MAP_KEYS)
        for k in M.MAP_KEYS:
            assert a[k].dtype == b[k].dtype == np.float32
            assert np.array_equal(a[k], b[k])
    back = M.load_dump(new)
    assert all(np.array_equal(back[k], maps[k]) for k in M.MAP_KEYS)


def test_producer_layout_flows_into_the_cache_unchanged(tmp_path):
    """worker layout -> maps_from_match -> write_entry/read_entry: same keys, same shapes."""
    maps = M.maps_from_match(*worker.to_v1_layout(_native_preds(640, (0.01, 0.0))))
    assert {k: v.shape for k, v in maps.items()} == {
        "disp_ab": (560, 560, 2),
        "cert_ab": (560, 560),
        "disp_ba": (560, 560, 2),
        "cert_ba": (560, 560),
    }
    tgt = np.zeros((560, 560), np.uint8)
    write_entry(tmp_path, "s1", maps, tgt, tgt, {"matcher": M.V2_RAW_TAG}, dtype="float32")
    got = read_entry(tmp_path, "s1")
    assert sorted(got) == sorted([*M.MAP_KEYS, "target_ab", "target_ba"])
    assert all(np.array_equal(got[k], maps[k]) for k in M.MAP_KEYS)


# producer protocol
_STUB = textwrap.dedent(
    """
    import sys
    sys.path.insert(0, {scripts!r})
    import numpy as np
    import geowarp_sens_v2 as b
    G = 560
    ready = {ready!r}
    native = {native!r}
    out, inp = sys.stdout.buffer, sys.stdin.buffer
    sys.stdout = sys.stderr
    b._send(out, dict(ready, ready=True, device="cpu"))
    while True:
        h, payload = b._recv(inp)
        if h is None or h.get("quit"):
            break
        n = h["ha"] * h["wa"] * 3
        a = np.frombuffer(payload[:n], np.uint8)
        warp = np.zeros((1, G, 2 * G, 4), "<f4") + float(a[0]) / 255.0
        cert = np.ones((1, G, 2 * G), "<f4")
        b._send(out, {{"ok": True, "info": {{"native": native}}}}, warp.tobytes() + cert.tobytes())
    """
)


def _stub(tmp_path: Path, ready: dict, native=(640, 640)) -> Path:
    p = tmp_path / "stub_worker.py"
    p.write_text(
        _STUB.format(scripts=str(REPO / "scripts"), ready=ready, native=list(native)),
        encoding="utf-8",
    )
    return p


def _ready(info: M.V2TagInfo) -> dict:
    return {
        "base_sha256": M.ROMAV2_BASE_SHA256,
        "weights_sha256": info.weights_sha256,
        "setting": {"H_lr": info.res, "W_lr": info.res, "H_hr": None},
    }


def test_producer_returns_the_v1_layout_from_a_worker(tmp_path):
    from PIL import Image

    info = M.v2_info(M.V2_RAW_TAG)
    with V2MapProducer(
        info, "cpu", python=Path(sys.executable), worker=_stub(tmp_path, _ready(info))
    ) as prod:
        im = Image.fromarray(np.full((32, 48, 3), 255, np.uint8))
        maps = M.match_maps(prod, np.asarray(im), np.asarray(im), "cpu")
    assert maps["disp_ab"].shape == (560, 560, 2)
    assert maps["cert_ba"].shape == (560, 560) and maps["cert_ab"].min() == 1.0
    assert np.allclose(maps["disp_ab"], 0.0)  # warp = shift in both columns pairs: matched - own


def test_producer_refuses_a_worker_that_does_not_match_its_tag(tmp_path, registry):
    info = M.v2_info(M.V2_RAW_TAG)
    wrong = dict(_ready(info), weights_sha256="f" * 64)
    with pytest.raises(RuntimeError, match="weights"):
        V2MapProducer(info, "cpu", python=Path(sys.executable), worker=_stub(tmp_path, wrong))
    ok = _stub(tmp_path, _ready(info), native=(1280, 1280))
    with V2MapProducer(info, "cpu", python=Path(sys.executable), worker=ok) as prod:
        from PIL import Image

        im = Image.fromarray(np.zeros((8, 8, 3), np.uint8))
        with pytest.raises(RuntimeError, match="native grid"):
            prod.match(im, im)


def test_ready_check_and_command_for_finetunes(tmp_path, registry):
    tag = M.register_v2_finetune(_ckpt(tmp_path / "ckpt.pt"))
    info = M.v2_info(tag)
    cmd = worker_command(info, Path("py"), Path("w.py"))
    assert cmd[cmd.index("--checkpoint") + 1] == str(tmp_path / "ckpt.pt")
    assert cmd[cmd.index("--expect-sha256") + 1] == info.weights_sha256
    assert "--checkpoint" not in worker_command(M.v2_info(M.V2_RAW_TAG), Path("py"), Path("w.py"))
    check_ready(info, _ready(info))
    with pytest.raises(RuntimeError, match="weights"):
        check_ready(info, dict(_ready(info), weights_sha256=None))
    with pytest.raises(RuntimeError, match="operating point"):
        check_ready(info, dict(_ready(info), setting={"H_lr": 800, "W_lr": 800, "H_hr": 1280}))


def test_worker_refuses_a_checkpoint_whose_hash_is_not_the_tags(tmp_path):
    import types

    ck = _ckpt(tmp_path / "ckpt.pt")
    # the hash check runs after the (stubbed) model build, before any weights are loaded
    fake_lib = types.SimpleNamespace(
        verify_base_weights=lambda: None,
        set_local_corr=lambda m: m,
        pin_torch_flags=lambda **k: {},
        build_romav2=lambda **k: object(),
        state_dict_sha256=lib.state_dict_sha256,
    )
    sys.modules["geowarp_v2_lib"], real = fake_lib, sys.modules["geowarp_v2_lib"]
    try:
        with pytest.raises(SystemExit, match="sha256"):
            worker.load_model(str(ck), "0" * 64, 640, False)
        with pytest.raises(SystemExit, match="--expect-sha256"):
            worker.load_model(str(ck), None, 640, False)
    finally:
        sys.modules["geowarp_v2_lib"] = real


# GPU parity (opt-in)
_GPU = torch.cuda.is_available() and os.environ.get("GCONBENCH_RUN_GPU_PARITY") == "1"


@pytest.mark.gpu
@pytest.mark.skipif(not _GPU, reason="needs a free CUDA GPU and GCONBENCH_RUN_GPU_PARITY=1")
def test_gpu_parity_untrained_v2_against_the_bridge():
    """Untrained 2.0.1: (a) the worker in the bridge's own setting (--precise) gives the
    bridge's maps; (b) the 640 producer gives well-formed maps. The geometry of both
    matchers is pinned by test_scorer_v2_geometry.py."""
    import subprocess

    from PIL import Image

    py = worker_python()
    tasks = common.multilum_controls()[:3]
    if not tasks:
        pytest.skip("no DEV tripod pairs on disk")
    pairs = [
        (
            Image.open(t["_in"]).convert("RGB"),
            Image.open(t["_out"]).convert("RGB"),
        )
        for t in tasks
    ]

    ref = bridge.V2Bridge("cuda")
    ref_maps = [common.maps_from_match(*ref.match(a, b)) for a, b in pairs]
    ref.close()

    proc = subprocess.Popen(
        [str(py), str(REPO / "scripts" / "scorer_v2_worker.py"), "--precise"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    head, _ = bridge._recv(proc.stdout)
    assert head["ready"] and head["weights_sha256"] is None
    for (a, b), want in zip(pairs, ref_maps, strict=True):
        ia, ib = np.asarray(a), np.asarray(b)
        bridge._send(
            proc.stdin,
            {"ha": ia.shape[0], "wa": ia.shape[1], "hb": ib.shape[0], "wb": ib.shape[1]},
            ia.tobytes() + ib.tobytes(),
        )
        h, body = bridge._recv(proc.stdout)
        assert h["ok"] and h["info"]["native"] == [1280, 1280]
        nw = 560 * 1120 * 4
        warp = torch.from_numpy(
            np.frombuffer(body[: nw * 4], "<f4").reshape(1, 560, 1120, 4).copy()
        )
        cert = torch.from_numpy(np.frombuffer(body[nw * 4 :], "<f4").reshape(1, 560, 1120).copy())
        got = M.maps_from_match(warp, cert)
        for k in M.MAP_KEYS:
            np.testing.assert_allclose(got[k], want[k], atol=1e-4, err_msg=k)
    bridge._send(proc.stdin, {"quit": True})
    proc.wait(timeout=30)

    # the 640 operating point is checked for geometry in test_scorer_v2_geometry.py
    with V2MapProducer(M.v2_info(M.V2_RAW_TAG), "cuda") as prod:
        for a, b in pairs:
            got = M.match_maps(prod, np.asarray(a), np.asarray(b), "cuda")
            assert all(np.isfinite(got[k]).all() for k in M.MAP_KEYS)
            assert got["disp_ab"].shape == (560, 560, 2)


@pytest.mark.gpu
@pytest.mark.skipif(
    not (_GPU and os.environ.get("GCONBENCH_V2_TEST_CKPT")),
    reason="needs a free GPU, GCONBENCH_RUN_GPU_PARITY=1 and GCONBENCH_V2_TEST_CKPT=<ckpt>",
)
def test_gpu_finetune_checkpoint_loads_strictly_and_matches_its_tag(registry):
    from PIL import Image

    tag = M.register_v2_finetune(os.environ["GCONBENCH_V2_TEST_CKPT"])
    with M.load_matcher(tag, "cuda") as prod:
        assert prod.ready["weights_sha256"] == M.v2_info(tag).weights_sha256
        im = Image.fromarray(np.random.default_rng(0).integers(0, 255, (96, 128, 3), np.uint8))
        got = M.match_maps(prod, np.asarray(im), np.asarray(im), "cuda")
        assert all(np.isfinite(got[k]).all() for k in M.MAP_KEYS)
