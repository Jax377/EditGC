"""The "v2ft" tag of the GeoWarp sensitivity instruments.

``geowarp_sens_common.load_model("v2ft")`` must give the instruments the SAME maps as the
shipped metric: the checkpoint the metric reads (GCONBENCH_GEOWARP_V2_CKPT +
GCONBENCH_GEOWARP_V2_SHA256, or =untrained-2.0.1), the same checks (gconbench.metrics.
geowarp_v2.tag_info) and the same producer (romav2_native at the native 640 grid). The
producer is faked here; no model, no GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import geowarp_sens_common as common
from gconbench.metrics import geowarp_v2 as gv2
from gconbench.scorer import maps as scorer_maps


class FakeProducer:
    def __init__(self, info, device):
        self.info, self.opened_on = info, device
        self.seen = []

    def match(self, im_a, im_b, device=None):
        self.seen.append((im_a.mode, im_b.mode))
        g = torch.zeros(1, gv2.RES, 2 * gv2.RES, 4)
        return g, torch.ones(1, gv2.RES, 2 * gv2.RES)

    def close(self):
        pass


@pytest.fixture
def opened(monkeypatch):
    log = []

    def factory(info, device):
        p = FakeProducer(info, device)
        log.append(p)
        return p

    monkeypatch.setattr(gv2, "open_producer", factory)
    monkeypatch.delenv(gv2.CKPT_ENV, raising=False)
    monkeypatch.delenv(gv2.SHA_ENV, raising=False)
    return log


def _write_ckpt(path: Path) -> str:
    model = {"matcher.w": torch.arange(4, dtype=torch.float32)}
    torch.save(
        {
            "model": model,
            "model_kind": "ema",
            "base": scorer_maps.ROMAV2_BASE_TAG,
            "base_sha256": scorer_maps.ROMAV2_BASE_SHA256,
            "run_id": "synthetic",
            "steps": 6000,
            "train_res": [640, 640],
        },
        path,
    )
    return scorer_maps.state_dict_sha256(model)


def test_v2ft_is_a_tag_and_the_old_v2_bridge_tag_stays():
    assert "v2ft" in common.CHECKPOINTS
    assert (
        "v2" in common.CHECKPOINTS
    )  # untrained V2Bridge (precise, pooled 560): the 2026-10-13 record


def test_v2ft_untrained_only_by_the_explicit_value(opened, monkeypatch):
    monkeypatch.setenv(gv2.CKPT_ENV, gv2.UNTRAINED)
    p = common.load_model("v2ft", "cuda")
    (q,) = opened
    assert p is q and q.opened_on == "cuda"
    assert q.info.kind == "raw" and q.info.res == gv2.RES


def test_v2ft_opens_the_pinned_fine_tune(opened, monkeypatch, tmp_path):
    ck = tmp_path / "ckpt.pt"
    sha = _write_ckpt(ck)
    monkeypatch.setenv(gv2.CKPT_ENV, str(ck))
    monkeypatch.setenv(gv2.SHA_ENV, sha)
    common.load_model("v2ft", "cuda")
    (q,) = opened
    assert (q.info.kind, q.info.weights_sha256, q.info.model_kind) == ("finetune", sha, "ema")


def test_v2ft_refuses_a_hash_mismatch_before_any_worker(opened, monkeypatch, tmp_path):
    ck = tmp_path / "ckpt.pt"
    _write_ckpt(ck)
    monkeypatch.setenv(gv2.CKPT_ENV, str(ck))
    monkeypatch.setenv(gv2.SHA_ENV, "0" * 64)
    with pytest.raises(ValueError, match="sha256 mismatch"):
        common.load_model("v2ft", "cuda")
    assert opened == []


def test_v2ft_unset_raises_and_never_falls_back(opened, monkeypatch):
    """No default checkpoint: nothing opens, neither base 2.0.1 nor the V2Bridge."""
    called = []
    monkeypatch.setitem(sys.modules, "geowarp_sens_v2", type(sys)("geowarp_sens_v2_trap"))
    sys.modules["geowarp_sens_v2"].V2Bridge = lambda *a, **k: called.append("bridge")
    with pytest.raises(ValueError, match=gv2.CKPT_ENV):
        common.load_model("v2ft", "cuda")
    assert opened == [] and called == []


# output binding
class _Info:
    def __init__(self, tag):
        self.tag, self.checkpoint, self.weights_sha256, self.res = tag, "ck.pt", "a" * 64, 640


class _Model:
    def __init__(self, tag):
        self.info = _Info(tag)


def test_bind_outputs_claims_a_fresh_output_and_accepts_the_same_matcher(tmp_path):
    out = tmp_path / "dev_maps_v2ft.csv"
    out.write_text("pair_id\n", encoding="utf-8")  # the appender's header only: not started
    maps = tmp_path / "dump_v2ft"
    common.bind_outputs(_Model("m1"), out, maps, has_rows=False)
    common.bind_outputs(_Model("m1"), out, maps, has_rows=True)  # a resume, same checkpoint


def test_bind_outputs_refuses_another_matcher(tmp_path):
    """One tag (v2ft) serves whichever checkpoint the env pins; its outputs must never mix two."""
    out = tmp_path / "dev_maps_v2ft.csv"
    common.bind_outputs(_Model("m1"), out, tmp_path / "dump_v2ft", has_rows=False)
    with pytest.raises(RuntimeError, match="m1"):
        common.bind_outputs(_Model("m2"), out, tmp_path / "dump_v2ft", has_rows=True)


@pytest.mark.parametrize("started", ["rows", "maps"])
def test_bind_outputs_refuses_an_unattributed_start(tmp_path, started):
    out = tmp_path / "dev_maps_v2ft.csv"
    maps = tmp_path / "dump_v2ft"
    if started == "maps":
        maps.mkdir()
        (maps / "p1.npz").write_bytes(b"x")
    with pytest.raises(RuntimeError, match="cannot be attributed"):
        common.bind_outputs(_Model("m1"), out, maps, has_rows=started == "rows")


def test_bind_outputs_is_a_no_op_for_fixed_tags(tmp_path):
    """r3, base and the V2Bridge name one fixed checkpoint each: nothing to bind."""
    out = tmp_path / "dev_maps_r3.csv"
    common.bind_outputs(object(), out, tmp_path / "dump_r3", has_rows=True)
    assert not list(tmp_path.iterdir())


def test_match_routes_the_native_producer(opened, monkeypatch):
    monkeypatch.setenv(gv2.CKPT_ENV, gv2.UNTRAINED)
    p = common.load_model("v2ft", "cuda")
    a = Image.new("L", (8, 6))
    b = Image.new("RGBA", (8, 6))
    warp, cert = common.match(p, a, b, "cuda")
    assert tuple(warp.shape) == (1, gv2.RES, 2 * gv2.RES, 4)
    assert tuple(cert.shape) == (1, gv2.RES, 2 * gv2.RES)
    assert p.seen == [("RGB", "RGB")]  # converted like the romatch call
    maps = common.maps_from_match(warp, cert)
    assert maps["cert_ab"].shape == (gv2.RES, gv2.RES)
