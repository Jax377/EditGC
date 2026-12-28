"""The learned scorer as registered metrics.

``geometry_scorer``: the final head on the checkpoint the shipped metric reads. CPU tests
with the romav2 worker replaced by a stub producer that returns known maps, and with the
pins run for real on a fake fine-tune checkpoint and a tiny saved head: the pins (no
default, hashes, the head's matcher tag), failures as raised errors (error rows, retried),
the device gate as the only skip, the worker's release, the no-value facts of a and w and
the 560 median, and that the producer sees the images the eval runner loads.

``geometry_scorer_v1raw`` (development only): the plumbing on synthetic maps with a
stand-in head; a missing or mismatched head now raises. The trained head on the real
matcher is checked by the GPU tests at the end.
"""

from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import gconbench.metrics.geometry_scorer as gs
from gconbench.data.manifest import write_manifest
from gconbench.eval import incremental
from gconbench.eval.runner import EVAL_CSV_COLUMNS, _evaluate_one
from gconbench.metrics import load_all
from gconbench.metrics.geometry_scorer import (
    EXTRA_COLUMNS,
    GeometryScorer,
    GeometryScorerUnavailableError,
    GeometryScorerV1Raw,
)
from gconbench.metrics.geowarp_v2 import CKPT_ENV, SHA_ENV, UNTRAINED
from gconbench.metrics.registry import get
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.scorer import maps as M  # noqa: N812
from gconbench.scorer.grid import GRID, REFPX, cell_centers
from gconbench.scorer.head import HeadCheckpoint, HeadConfig, ScorerHead, save_head
from gconbench.utils.hashing import sha256_file
from gconbench.utils.paths import runs_root
from gconbench.utils.torch_state import DEFAULTS, IsolatedMetric


class _HoleHead(torch.nn.Module):
    """Stand-in: violated wherever the matcher is not confident."""

    cfg = HeadConfig(arm="SYM")

    def forward(self, disp_ab, cert_ab, disp_ba, cert_ba):
        return 20.0 * (0.5 - cert_ab), 20.0 * (0.5 - cert_ba)


def _warp(disp_ab: np.ndarray, cert_ab: np.ndarray, disp_ba: np.ndarray, cert_ba: np.ndarray):
    """A symmetric RoMa-layout warp (1, G, 2G, 4) and certainty (1, G, 2G) from maps."""
    g = cert_ab.shape[0]
    c = torch.from_numpy(cell_centers(g)).float()
    ab = torch.cat([c, c + torch.from_numpy(disp_ab)], dim=-1)
    ba = torch.cat([c + torch.from_numpy(disp_ba), c], dim=-1)
    warp = torch.cat([ab, ba], dim=1)[None]
    cert = torch.cat([torch.from_numpy(cert_ab), torch.from_numpy(cert_ba)], dim=1)[None]
    return warp, cert


def _flat(value: float = 0.0, g: int = GRID) -> np.ndarray:
    d = np.zeros((g, g, 2), np.float32)
    d[..., 0] = value
    return d


def _ones(g: int = GRID) -> np.ndarray:
    return np.ones((g, g), np.float32)


# ============================================================================ geometry_scorer
@pytest.fixture
def tag_registry():
    """Private copies of the global tag registries, so a registered tag does not leak."""
    matchers, infos = dict(M.MATCHERS), dict(M.V2_INFO)
    yield
    M.MATCHERS.clear()
    M.MATCHERS.update(matchers)
    M.V2_INFO.clear()
    M.V2_INFO.update(infos)


def _fake_checkpoint(path: Path, seed: int = 0) -> tuple[Path, str]:
    g = torch.Generator().manual_seed(seed)
    model = {"a.weight": torch.randn(3, 4, generator=g), "b.bias": torch.randn(5, generator=g)}
    torch.save(
        {
            "model": model,
            "model_kind": "ema",
            "steps": 9000,
            "run_id": "geowarp_v2_test_s3",
            "base": M.ROMAV2_BASE_TAG,
            "base_sha256": M.ROMAV2_BASE_SHA256,
            "train_res": [640, 640],
        },
        path,
    )
    return path, M.state_dict_sha256(model)


def _save_head(path: Path, matcher: str) -> str:
    """A tiny head that reads every cell as preserved (its last layer gives logit -10), so
    a known answer is 0; the plumbing is what is tested."""
    head = ScorerHead(HeadConfig(widths=(8, 16, 16, 24, 32), arm="AB", kind="unet_plain"))
    with torch.no_grad():
        head.stream.out.weight.zero_()
        head.stream.out.bias.fill_(-10.0)
    save_head(path, head, matcher=matcher)
    return sha256_file(path)


class _StubProducer:
    """The romav2 worker's handle, replaced: returns the maps of ``maps_fn(a, b)`` and
    records the images it was sent."""

    def __init__(self, maps_fn, device: str = "cpu") -> None:
        self.maps_fn, self.device = maps_fn, device
        self.ready = {"torch_flags": {"stub": True}}
        self.seen: list[tuple[np.ndarray, np.ndarray]] = []
        self.closed = False

    def match(self, im_a, im_b, device=None):
        a, b = np.asarray(im_a), np.asarray(im_b)
        self.seen.append((a, b))
        return _warp(*self.maps_fn(a, b))

    def close(self) -> None:
        self.closed = True


def _identity_maps(a, b):
    return _flat(), _ones(), _flat(), _ones()


@pytest.fixture
def pins(tmp_path, monkeypatch, tag_registry):
    """A fake fine-tune checkpoint and a tiny head on its tag, both pinned; the producer is
    a stub (``pins.opened`` lists every producer the metric started)."""
    ckpt, wsha = _fake_checkpoint(tmp_path / "ckpt_step009000.pt")
    tag = M.v2_finetune_tag(wsha, "geowarp_v2_test_s3", 9000)
    head = tmp_path / "head.pt"
    hsha = _save_head(head, tag)
    monkeypatch.setenv(CKPT_ENV, str(ckpt))
    monkeypatch.setenv(SHA_ENV, wsha)
    monkeypatch.setenv(gs.HEAD_ENV, str(head))
    monkeypatch.setenv(gs.HEAD_SHA_ENV, hsha)
    ns = SimpleNamespace(
        ckpt=ckpt, wsha=wsha, tag=tag, head=head, hsha=hsha, opened=[], maps_fn=_identity_maps
    )

    def fake_load_matcher(t, device):
        assert t == ns.tag, "the producer must be started for the checkpoint's scorer tag"
        p = _StubProducer(lambda a, b: ns.maps_fn(a, b))
        ns.opened.append(p)
        return p

    monkeypatch.setattr(gs, "load_matcher", fake_load_matcher)
    monkeypatch.setattr(GeometryScorer, "supported_devices", None)  # past the gate on CPU
    return ns


def _image(path: Path, h: int = 24, w: int = 32, seed: int = 0) -> ImageRef:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)
    return ImageRef(
        path=path.name, sha256=sha256_file(path), height=h, width=w, channels=3, colorspace="sRGB"
    )


@pytest.fixture
def pair(tmp_path, monkeypatch) -> CanonicalPair:
    root = tmp_path / "data"
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(root))
    return CanonicalPair(
        pair_id="p0",
        source_id="s",
        source_version="v1",
        pair_kind="model_edit",
        input=_image(root / "in.png", seed=1),
        output=_image(root / "out.png", seed=2),
        geometry=Geometry(),
        license="X",
        provenance={},
    )


def test_registered_with_its_contract():
    load_all()
    assert get("geometry_scorer") is GeometryScorer
    assert GeometryScorer.requires == frozenset()
    assert GeometryScorer.supported_devices == frozenset({"cuda"})
    assert GeometryScorer.torch_globals == DEFAULTS
    assert GeometryScorer.extra_csv_columns == EXTRA_COLUMNS
    assert EXTRA_COLUMNS == ("whole_picture_move_refpx", "scorer_median_refpx")
    assert not set(EXTRA_COLUMNS) & set(EVAL_CSV_COLUMNS)


def test_not_in_the_default_panel_nor_the_diagnostics_default():
    from gconbench.eval import cli, diagnostics_cli

    for name in ("geometry_scorer", "geometry_scorer_v1raw"):
        assert name not in cli._DEFAULT_METRICS
        assert name not in diagnostics_cli._select(None)


def test_metric_info_has_unit_and_direction():
    from gconbench.viewer.metric_info import METRIC_INFO

    info = METRIC_INFO["geometry_scorer"]
    assert (info.group, info.lower_better, info.unit) == ("geometry", True, "%")


def test_constructing_resolves_nothing(monkeypatch, tag_registry):
    """A constructor failure would leave the incremental runner without any row, so no
    pin is read before the first pair."""
    for env in (CKPT_ENV, SHA_ENV, gs.HEAD_ENV, gs.HEAD_SHA_ENV):
        monkeypatch.delenv(env, raising=False)
    m = GeometryScorer(device="cpu")
    assert m._producer is None and m._head is None


def test_a_scored_pair(pins, pair):
    m = GeometryScorer(device="cpu")
    r = m(pair)
    assert not r.skipped and r.value == 0.0
    d = r.diagnostic
    assert d["certainty_coverage"] == 1.0
    assert d["whole_picture_move_refpx"] == pytest.approx(0.0, abs=1e-6)
    assert d["scorer_median_refpx"] == 0.0
    assert (d["matcher"], d["weights_sha256"], d["checkpoint"]) == (
        pins.tag,
        pins.wsha,
        str(pins.ckpt),
    )
    assert (d["head"], d["head_sha256"], d["head_path"]) == (
        str(pins.head),
        pins.hsha,
        str(pins.head),
    )
    assert (d["arm"], d["cut"], d["kind"]) == ("AB", 0.5, "unet_plain")
    assert (d["run_id"], d["step"], d["res"], d["grid"]) == ("geowarp_v2_test_s3", 9000, 640, 560)
    # not the shipped D's name, and no B->A column of the GeoWarp pair
    assert "median_refpx" not in d and "certainty_coverage_ba" not in d
    assert len(pins.opened) == 1
    m(pair)
    assert len(pins.opened) == 1  # the producer is kept between pairs
    m.close()
    assert pins.opened[0].closed and m._producer is None
    m.close()  # idempotent


def test_the_producer_sees_the_images_the_eval_runner_loads(pins, pair):
    """An aligned pair: the input crop and the output's resample box are applied by the
    one loader every metric uses (gconbench.metrics._image), before the producer."""
    from gconbench.metrics._image import load_rgb_uint8

    aligned = pair.model_copy(
        update={
            "input": pair.input.model_copy(update={"crop": (2, 1, 30, 21)}),
            "output": pair.output.model_copy(update={"resample_box": (0.5, 0.25, 31.0, 23.5)}),
        }
    )
    GeometryScorer(device="cpu")(aligned)
    ((a, b),) = pins.opened[0].seen
    np.testing.assert_array_equal(a, load_rgb_uint8(aligned.input))
    np.testing.assert_array_equal(b, load_rgb_uint8(aligned.output))
    assert a.shape == (20, 28, 3)


def test_untrained_reads_the_raw_tag(pins, pair, monkeypatch, tmp_path):
    monkeypatch.setenv(CKPT_ENV, UNTRAINED)
    monkeypatch.delenv(SHA_ENV)
    head = tmp_path / "raw_head.pt"
    monkeypatch.setenv(gs.HEAD_ENV, str(head))
    monkeypatch.setenv(gs.HEAD_SHA_ENV, _save_head(head, M.V2_RAW_TAG))
    pins.tag = M.V2_RAW_TAG
    r = GeometryScorer(device="cpu")(pair)
    assert r.diagnostic["matcher"] == M.V2_RAW_TAG and r.diagnostic["checkpoint"] == UNTRAINED
    assert r.diagnostic["weights_sha256"] is None


# refusals: raised, never a skip, before any worker starts
def _refused(m: GeometryScorer, pair, pins, match: str) -> None:
    """Raised (the runner's 150-character reason keeps the head and tail of the message;
    the full refusal is the cause), never a skip, and no producer was started."""
    with pytest.raises(GeometryScorerUnavailableError) as ei:
        m(pair)
    cause = ei.value.__cause__
    assert cause is not None
    assert match in f"{type(cause).__name__}: {cause}", f"{type(cause).__name__}: {cause}"
    assert len(str(ei.value)) <= 150
    assert pins.opened == [], "a producer was started before every pin was checked"
    row = _evaluate_one(pair, IsolatedMetric(m), device="cpu")
    assert row["skipped"] is True and row["reason"].startswith(
        "error: GeometryScorerUnavailableError"
    )
    assert pins.opened == []


@pytest.mark.parametrize(
    ("env", "value", "match"),
    [
        (gs.HEAD_ENV, None, "GCONBENCH_SCORER_HEAD is not set"),
        (gs.HEAD_SHA_ENV, None, "SHA256 is unset"),
        (gs.HEAD_SHA_ENV, "ABC", "64 lowercase hex"),
        (gs.HEAD_SHA_ENV, "A" * 64, "64 lowercase hex"),
        (gs.HEAD_SHA_ENV, "0" * 64, "head sha256 mismatch"),
        (CKPT_ENV, None, "no default checkpoint"),
        (SHA_ENV, None, "is unset"),
        (SHA_ENV, "0" * 64, "weights sha256 mismatch"),
    ],
)
def test_a_bad_pin_is_an_error(pins, pair, monkeypatch, env, value, match):
    if value is None:
        monkeypatch.delenv(env)
    else:
        monkeypatch.setenv(env, value)
    _refused(GeometryScorer(device="cpu"), pair, pins, match)


def test_a_missing_head_file_is_an_error(pins, pair, monkeypatch, tmp_path):
    monkeypatch.setenv(gs.HEAD_ENV, str(tmp_path / "no_head.pt"))
    _refused(GeometryScorer(device="cpu"), pair, pins, "FileNotFoundError: scorer head not found")


def test_a_missing_checkpoint_is_an_error(pins, pair, monkeypatch, tmp_path):
    monkeypatch.setenv(CKPT_ENV, str(tmp_path / "no_ckpt.pt"))
    _refused(GeometryScorer(device="cpu"), pair, pins, "FileNotFoundError")


def test_a_head_of_another_matcher_tag_is_an_error(pins, pair, monkeypatch, tmp_path):
    other = tmp_path / "other_head.pt"
    monkeypatch.setenv(gs.HEAD_ENV, str(other))
    monkeypatch.setenv(gs.HEAD_SHA_ENV, _save_head(other, M.V2_RAW_TAG))
    _refused(GeometryScorer(device="cpu"), pair, pins, "matcher")


def test_a_head_of_the_raw_tag_is_refused_on_a_fine_tune_and_vice_versa(pins, pair, monkeypatch):
    monkeypatch.setenv(CKPT_ENV, UNTRAINED)
    monkeypatch.delenv(SHA_ENV)
    _refused(GeometryScorer(device="cpu"), pair, pins, "matcher")  # the fine-tune head


def test_a_non_ema_checkpoint_is_refused_as_by_the_shipped_metric(
    pins, pair, monkeypatch, tmp_path
):
    ck = torch.load(pins.ckpt, weights_only=True)
    ck["model_kind"] = "raw"
    p = tmp_path / "raw_kind.pt"
    torch.save(ck, p)
    monkeypatch.setenv(CKPT_ENV, str(p))
    _refused(GeometryScorer(device="cpu"), pair, pins, "model_kind")


def test_the_only_skip_is_the_device_gate(pair, monkeypatch):
    monkeypatch.setattr(GeometryScorer, "supported_devices", frozenset({"cuda"}))
    r = GeometryScorer(device="cpu")(pair)
    assert r.skipped and "not supported" in r.skip_reason and math.isnan(r.value)


def test_a_worker_on_the_cpu_is_refused_when_the_metric_runs_on_cuda(pins, pair, monkeypatch):
    monkeypatch.setattr(gs, "resolve_device", lambda device=None: "cuda")
    with pytest.raises(GeometryScorerUnavailableError, match="silent CPU fallback"):
        GeometryScorer()(pair)
    assert len(pins.opened) == 1 and pins.opened[0].closed


def test_a_worker_failure_drops_the_producer_and_the_next_pair_starts_a_fresh_one(pins, pair):
    def dies(a, b):
        raise RuntimeError("romav2 worker died: CUDA error: an illegal memory access")

    m = GeometryScorer(device="cpu")
    pins.maps_fn = dies
    with pytest.raises(GeometryScorerUnavailableError, match="RuntimeError: romav2 worker died"):
        m(pair)
    assert pins.opened[0].closed and m._producer is None and m._head is None
    pins.maps_fn = _identity_maps
    assert not m(pair).skipped
    assert len(pins.opened) == 2


def test_maps_on_another_grid_are_an_error(pins, pair):
    pins.maps_fn = lambda a, b: (_flat(g=640), _ones(640), _flat(g=640), _ones(640))
    with pytest.raises(GeometryScorerUnavailableError, match="560 grid"):
        GeometryScorer(device="cpu")(pair)


def test_a_crash_is_an_error_row_and_is_retried_by_the_incremental_runner(
    pins, pair, tmp_path, monkeypatch
):
    monkeypatch.setattr(incremental, "load_all", lambda: None)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [pair])
    out = tmp_path / "eval_scorer_x.csv"

    def dies(a, b):
        raise RuntimeError("CUDA out of memory (stand-in)")

    pins.maps_fn = dies
    assert (
        incremental.run_incremental(manifest, ["geometry_scorer"], out, device="cpu")["written"]
        == 1
    )
    (row,) = list(csv.DictReader(out.open(encoding="utf-8")))
    assert row["skipped"] == "True" and row["reason"].startswith(
        "error: GeometryScorerUnavailableError"
    )
    assert incremental._is_exception_row(row)
    pins.maps_fn = _identity_maps
    stats = incremental.run_incremental(manifest, ["geometry_scorer"], out, device="cpu")
    assert stats == {"written": 1, "remaining_before": 1}
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    assert rows[-1]["skipped"] == "False"
    assert list(rows[-1]) == [*EVAL_CSV_COLUMNS, *EXTRA_COLUMNS]


# no-value facts (stub maps)
def _cert_where(mask: np.ndarray) -> np.ndarray:
    return np.where(mask, 1.0, 0.0).astype(np.float32)


def _row_of(pins, pair, tmp_path, monkeypatch, maps_fn) -> dict:
    """One pair through the incremental runner, as the rescore writes it."""
    monkeypatch.setattr(incremental, "load_all", lambda: None)
    manifest = tmp_path / "m.jsonl"
    write_manifest(manifest, [pair])
    out = tmp_path / f"eval_{len(list(tmp_path.glob('eval_*.csv')))}.csv"
    pins.maps_fn = maps_fn
    incremental.run_incremental(manifest, ["geometry_scorer"], out, device="cpu")
    (row,) = list(csv.DictReader(out.open(encoding="utf-8")))
    return row


def test_no_confident_cell_gives_a_value_without_w_and_without_the_560_median(
    pins, pair, tmp_path, monkeypatch
):
    zero = np.zeros((GRID, GRID), np.float32)
    row = _row_of(pins, pair, tmp_path, monkeypatch, lambda a, b: (_flat(0.3), zero, _flat(), zero))
    assert row["skipped"] == "False" and row["reason"] == ""
    a = float(row["value"])
    assert math.isfinite(a) and 0.0 <= a <= 100.0
    assert math.isnan(float(row["whole_picture_move_refpx"]))
    assert math.isnan(float(row["scorer_median_refpx"]))
    assert float(row["certainty_coverage"]) == 0.0


def test_fewer_than_16_confident_cells_give_no_w_but_a_median(pins, pair, tmp_path, monkeypatch):
    mask = np.zeros((GRID, GRID), bool)
    mask[100, 100:115] = True  # 15 cells
    row = _row_of(
        pins,
        pair,
        tmp_path,
        monkeypatch,
        lambda a, b: (_flat(0.01), _cert_where(mask), _flat(), _ones()),
    )
    assert row["skipped"] == "False"
    assert math.isnan(float(row["whole_picture_move_refpx"]))
    assert float(row["scorer_median_refpx"]) == pytest.approx(0.01 * REFPX, rel=1e-5)
    assert 0.0 <= float(row["value"]) <= 100.0


def test_a_degenerate_confident_set_gives_no_w(pins, pair, tmp_path, monkeypatch):
    mask = np.zeros((GRID, GRID), bool)
    mask[200, :] = True  # 560 confident cells, all on one line
    row = _row_of(
        pins,
        pair,
        tmp_path,
        monkeypatch,
        lambda a, b: (_flat(0.01), _cert_where(mask), _flat(), _ones()),
    )
    assert row["skipped"] == "False"
    assert math.isnan(float(row["whole_picture_move_refpx"]))
    assert math.isfinite(float(row["scorer_median_refpx"]))


def test_sixteen_spread_confident_cells_give_w(pins, pair, tmp_path, monkeypatch):
    mask = np.zeros((GRID, GRID), bool)
    mask[np.ix_([50, 200, 350, 500], [60, 210, 360, 510])] = True  # 16 cells on a 4 x 4 lattice
    shift = 6.0
    row = _row_of(
        pins,
        pair,
        tmp_path,
        monkeypatch,
        lambda a, b: (_flat(shift / REFPX), _cert_where(mask), _flat(), _ones()),
    )
    assert float(row["whole_picture_move_refpx"]) == pytest.approx(shift, rel=1e-4)
    assert float(row["scorer_median_refpx"]) == pytest.approx(shift, rel=1e-4)


def _pin_live_head(pins, tmp_path, monkeypatch) -> None:
    """A tiny head whose output depends on the maps (seeded weights, the last layer scaled
    so its logits straddle 0), pinned in place of the fixture's constant head."""
    torch.manual_seed(0)
    head = ScorerHead(HeadConfig(widths=(8, 16, 16, 24, 32), arm="AB", kind="unet_plain"))
    with torch.no_grad():
        head.stream.out.weight.mul_(LIVE_HEAD_GAIN)
        head.stream.out.bias.zero_()
    p = tmp_path / "live_head.pt"
    save_head(p, head, matcher=pins.tag)
    monkeypatch.setenv(gs.HEAD_ENV, str(p))
    monkeypatch.setenv(gs.HEAD_SHA_ENV, sha256_file(p))


LIVE_HEAD_GAIN = 20.0


def _random_maps(seed: int, cert_ab: np.ndarray | None = None):
    rng = np.random.default_rng(seed)
    disp_ab = rng.normal(0, 0.05, (GRID, GRID, 2)).astype(np.float32)
    c_ab = rng.uniform(0, 1, (GRID, GRID)).astype(np.float32) if cert_ab is None else cert_ab
    disp_ba = rng.normal(0, 0.05, (GRID, GRID, 2)).astype(np.float32)
    return disp_ab, c_ab, disp_ba, rng.uniform(0, 1, (GRID, GRID)).astype(np.float32)


def test_a_head_that_reads_the_maps_gives_an_area_inside_the_range(
    pins, pair, tmp_path, monkeypatch
):
    """The metric's value is the live head's area: strictly between 0 and 100 on random
    maps, and another map gives another area (a constant head could pass neither)."""
    _pin_live_head(pins, tmp_path, monkeypatch)
    m = GeometryScorer(device="cpu")
    pins.maps_fn = lambda a, b: _random_maps(1)
    r1 = m(pair)
    assert not r1.skipped and 0.0 < r1.value < 100.0
    pins.maps_fn = lambda a, b: _random_maps(2)
    r2 = m(pair)
    assert not r2.skipped and 0.0 <= r2.value <= 100.0 and r2.value != r1.value
    # the metric's value is the scorer's own readout of those maps through the pinned head
    from gconbench.scorer.head import load_head, score_maps

    ck = load_head(Path(os.environ[gs.HEAD_ENV]))
    want = score_maps(ck.head, dict(zip(M.MAP_KEYS, _random_maps(2), strict=True)), "cpu")
    assert r2.value == want.local_area_pct


def test_no_confident_a_to_b_cell_with_a_live_head(pins, pair, tmp_path, monkeypatch):
    _pin_live_head(pins, tmp_path, monkeypatch)
    pins.maps_fn = lambda a, b: _random_maps(3, cert_ab=np.zeros((GRID, GRID), np.float32))
    r = GeometryScorer(device="cpu")(pair)
    assert not r.skipped and math.isfinite(r.value) and 0.0 <= r.value <= 100.0
    assert math.isnan(r.diagnostic["scorer_median_refpx"])
    assert math.isnan(r.diagnostic["whole_picture_move_refpx"])
    assert r.diagnostic["certainty_coverage"] == 0.0


def test_fewer_than_16_confident_cells_with_a_live_head(pins, pair, tmp_path, monkeypatch):
    _pin_live_head(pins, tmp_path, monkeypatch)
    cert = np.zeros((GRID, GRID), np.float32)
    cert[np.ix_([40, 280, 520], [30, 150, 270, 390, 510])] = 1.0  # 15 spread cells
    pins.maps_fn = lambda a, b: _random_maps(4, cert_ab=cert)
    r = GeometryScorer(device="cpu")(pair)
    assert not r.skipped and math.isfinite(r.value) and 0.0 <= r.value <= 100.0
    assert math.isnan(r.diagnostic["whole_picture_move_refpx"])
    assert math.isfinite(r.diagnostic["scorer_median_refpx"])


# the producer's maps must be finite (a NaN map would read as a = 0)
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("key", M.MAP_KEYS)
def test_a_non_finite_map_is_an_error_row(pins, pair, key, bad):
    def maps_fn(a, b):
        m = dict(zip(M.MAP_KEYS, _identity_maps(a, b), strict=True))
        m[key] = m[key].copy()
        m[key][10, 20] = bad  # one cell (both components of a displacement)
        return tuple(m[k] for k in M.MAP_KEYS)

    pins.maps_fn = maps_fn
    m = GeometryScorer(device="cpu")
    with pytest.raises(GeometryScorerUnavailableError, match="not finite"):
        m(pair)
    row = _evaluate_one(pair, IsolatedMetric(m), device="cpu")
    assert row["skipped"] is True
    assert row["reason"].startswith("error: GeometryScorerUnavailableError")
    pins.maps_fn = _identity_maps  # finite maps still pass, on a fresh producer
    assert not m(pair).skipped


# ======================================================================= geometry_scorer_v1raw
def _metric(monkeypatch, warp_cert) -> GeometryScorerV1Raw:
    monkeypatch.setattr(GeometryScorerV1Raw, "supported_devices", None)
    m = GeometryScorerV1Raw(device="cpu")
    m._head = HeadCheckpoint(head=_HoleHead(), matcher="romav1_raw")
    monkeypatch.setattr(m, "_match", lambda a, b: warp_cert)
    return m


# the stubbed matcher ignores the images
_PAIR = CanonicalPair.model_construct(pair_id="p0", input=None, output=None, geometry=Geometry())


def test_v1raw_registered_and_development_only():
    load_all()
    assert get("geometry_scorer_v1raw") is GeometryScorerV1Raw
    assert GeometryScorerV1Raw.matcher_tag == "romav1_raw"
    assert "Development baseline" in GeometryScorerV1Raw.__doc__


def test_identical_pair_gives_zero_and_zero(monkeypatch):
    ones = _ones()
    m = _metric(monkeypatch, _warp(_flat(), ones, _flat(), ones))
    r = m(_PAIR)
    assert not r.skipped
    assert r.value == 0.0
    assert r.diagnostic["whole_picture_move_refpx"] == pytest.approx(0.0, abs=1e-6)
    assert r.diagnostic["median_refpx"] == 0.0
    assert r.diagnostic["certainty_coverage"] == 1.0


def test_whole_frame_shift_is_whole_picture_move_with_no_local_area(monkeypatch):
    shift = 8.0  # ref-px to the right
    d = shift / REFPX
    x = cell_centers(GRID)[..., 0]
    cert_ab = np.where(x + d > 1.0, 0.0, 1.0).astype(np.float32)  # leaves B's frame
    cert_ba = np.where(x - d < -1.0, 0.0, 1.0).astype(np.float32)  # enters from outside A
    m = _metric(monkeypatch, _warp(_flat(d), cert_ab, _flat(-d), cert_ba))
    r = m(_PAIR)
    assert r.diagnostic["whole_picture_move_refpx"] == pytest.approx(shift, rel=1e-3)
    assert r.value == 0.0
    assert r.diagnostic["median_refpx"] == pytest.approx(shift, rel=1e-3)


def test_pasted_region_gives_its_size(monkeypatch):
    cert = _ones()
    cert[100:225, 200:450] = 0.05  # 125 x 250 cells = 9.97 % of the frame
    d = _flat()
    d[100:225, 200:450] = 0.3  # the matcher's guess inside pasted content is garbage
    m = _metric(monkeypatch, _warp(d, cert, d.copy(), cert.copy()))
    r = m(_PAIR)
    assert r.value == pytest.approx(100.0 * 125 * 250 / GRID**2, abs=1e-6)
    assert r.diagnostic["whole_picture_move_refpx"] == pytest.approx(0.0, abs=1e-6)


class _OneFrame:
    """Single-frame builder source (B = A, identity truth) on a smooth texture."""

    dataset = "hypersim"

    def __init__(self, w: int = 320, h: int = 240) -> None:
        rng = np.random.default_rng(0)
        small = (rng.uniform(0, 1, (h // 8, w // 8, 3)) * 255).astype(np.uint8)
        self.a = np.array(Image.fromarray(small).resize((w, h), Image.BICUBIC))

    def items(self):
        return ["s/0"]

    def scene_of(self, item):
        return "s"

    def load(self, item):
        from gconbench.scorer.builder import Base, Truth

        return Base("hypersim", "s", item, self.a, self.a.copy(), Truth.identity())


def _constructed(tmp_path, recipe, **params):
    """One builder example with no exclusions."""
    import json

    from gconbench.scorer.builder import build_example

    excl = tmp_path / "excl.json"
    excl.write_text(json.dumps({"hypersim": []}), encoding="utf-8")
    return build_example(_OneFrame(), "s/0", recipe, seed=1, params=params, exclusions=excl)


def _exact_maps(truth):
    """The maps a perfect matcher would give for a known truth: the displacement where a
    counterpart exists (certainty 1), certainty 0 where it does not."""
    c = cell_centers(GRID)
    out = []
    for m in (truth.match_ab, truth.match_ba):
        ok = np.isfinite(m).all(-1)
        out += [np.where(ok[..., None], m - c, 0.0).astype(np.float32), ok.astype(np.float32)]
    return out


@pytest.mark.parametrize(
    ("recipe", "params"),
    [
        ("wp_shift", {"shift": 12.0, "direction_deg": 200.0}),
        ("wp_zoom", {"scale": 1.06}),
        ("wp_rotate", {"angle_deg": -4.0}),
        ("wp_tilt", {"angle_deg": 6.0, "axis_deg": 30.0, "focal": 0.9}),
    ],
)
def test_constructed_whole_picture_move_reads_as_move_with_no_local_area(
    monkeypatch, tmp_path, recipe, params
):
    """A whole-picture recipe of the builder, read through the metric on the
    maps a perfect matcher gives, is the constructed move and no local area, although
    the stand-in head flags every cell without a counterpart (the padded border)."""
    ex = _constructed(tmp_path, recipe, relit=False, **params)
    d_ab, c_ab, d_ba, c_ba = _exact_maps(ex.truth)
    assert c_ab.min() == 0.0 or c_ba.min() == 0.0  # the move does leave a border
    m = _metric(monkeypatch, _warp(d_ab, c_ab, d_ba, c_ba))
    r = m(_PAIR)
    assert r.value == 0.0
    assert r.diagnostic["whole_picture_move_refpx"] == pytest.approx(
        ex.meta["move_refpx"], rel=1e-4
    )


def test_v1raw_missing_head_is_an_error_and_loads_no_matcher(monkeypatch, tmp_path):
    """No catch-all any more: an error row, retried."""
    monkeypatch.setattr(GeometryScorerV1Raw, "supported_devices", None)
    monkeypatch.setenv(GeometryScorerV1Raw.head_env, str(tmp_path / "no_head.pt"))
    m = GeometryScorerV1Raw(device="cpu")

    def boom(*a):  # the matcher must not even be loaded without a head
        raise AssertionError("matcher called")

    monkeypatch.setattr(m, "_match", boom)
    with pytest.raises(FileNotFoundError, match=r"no_head\.pt"):
        m(_PAIR)
    row = _evaluate_one(_PAIR, IsolatedMetric(m), device="cpu")
    assert row["skipped"] is True and row["reason"].startswith("error: FileNotFoundError")


def test_v1raw_head_for_another_matcher_is_an_error(monkeypatch, tmp_path):
    p = tmp_path / "other.pt"
    save_head(p, ScorerHead(HeadConfig(widths=(8, 16, 16, 24, 32))), matcher="romav2_raw")
    monkeypatch.setattr(GeometryScorerV1Raw, "supported_devices", None)
    monkeypatch.setenv(GeometryScorerV1Raw.head_env, str(p))
    with pytest.raises(ValueError, match="romav2_raw"):
        GeometryScorerV1Raw(device="cpu")(_PAIR)


def test_v1raw_matcher_failure_is_an_error(monkeypatch):
    monkeypatch.setattr(GeometryScorerV1Raw, "supported_devices", None)
    m = GeometryScorerV1Raw(device="cpu")
    m._head = HeadCheckpoint(head=_HoleHead(), matcher="romav1_raw")

    def oom(*a):
        raise RuntimeError("CUDA out of memory (stand-in)")

    monkeypatch.setattr(m, "_match", oom)
    row = _evaluate_one(_PAIR, IsolatedMetric(m), device="cpu")
    assert row["skipped"] is True and row["reason"].startswith("error: RuntimeError: CUDA out")


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_v1raw_non_finite_maps_are_an_error(monkeypatch, bad):
    d = _flat()
    d[10, 20] = bad
    m = _metric(monkeypatch, _warp(d, _ones(), _flat(), _ones()))
    with pytest.raises(RuntimeError, match="not finite"):
        m(_PAIR)
    ones = _ones()
    assert not _metric(monkeypatch, _warp(_flat(), ones, _flat(), ones))(_PAIR).skipped


def test_head_path_resolution(monkeypatch):
    monkeypatch.delenv(GeometryScorerV1Raw.head_env, raising=False)
    assert GeometryScorerV1Raw.resolve_head() == runs_root() / GeometryScorerV1Raw.head_default
    monkeypatch.setenv(GeometryScorerV1Raw.head_env, "scorer/x/head.pt")
    assert GeometryScorerV1Raw.resolve_head() == runs_root() / "scorer/x/head.pt"


def test_cpu_is_not_a_supported_device():
    r = GeometryScorerV1Raw(device="cpu")(_PAIR)
    assert r.skipped and "not supported" in r.skip_reason


def test_metric_and_map_cache_load_the_matcher_through_one_loader(monkeypatch):
    """The head must be scored on maps from the same matcher setup it was trained on:
    both the metric and scripts/scorer_build_cache.py go through maps.load_matcher,
    which reuses roma_warp_consistency's own setup."""
    from gconbench.metrics import roma_warp

    sentinel = object()

    def fake(self):
        self._model = sentinel
        return sentinel

    monkeypatch.setattr(roma_warp.RoMaWarpConsistency, "_ensure_model", fake)
    assert M.load_matcher("romav1_raw", "cpu") is sentinel
    assert GeometryScorerV1Raw(device="cpu")._ensure_model() is sentinel
    with pytest.raises(KeyError, match="unknown matcher"):
        M.load_matcher("romav9_raw", "cpu")


# the trained v1 head on the real matcher (GPU, weights on disk)


def _gpu_ready() -> str | None:
    if os.environ.get("GCONBENCH_SKIP_GPU_TESTS"):
        return "GCONBENCH_SKIP_GPU_TESTS set"
    if not GeometryScorerV1Raw.resolve_head().is_file():
        return f"no trained head at {GeometryScorerV1Raw.resolve_head()}"
    if not torch.cuda.is_available():
        return "no CUDA"
    try:
        import romatch  # noqa: F401
    except ImportError:
        return "romatch not installed"
    return None


@pytest.mark.gpu
@pytest.mark.skipif(_gpu_ready() is not None, reason=str(_gpu_ready()))
def test_trained_head_on_real_matcher(tmp_path, monkeypatch):
    """Tiny real fixtures through the whole metric: a textured image against itself,
    against a 16 native px crop-shift of itself, and with a donor rectangle pasted."""
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    rng = np.random.default_rng(0)
    big = (rng.uniform(0, 1, (48, 64, 3)) * 255).astype(np.uint8)
    big = np.array(Image.fromarray(big).resize((704, 528), Image.BICUBIC))  # smooth texture
    a = big[:512, :640]
    shifted = big[:512, 16:656]
    pasted = a.copy()
    pasted[150:278, 200:360] = 255 - pasted[150:278, 200:360, ::-1]  # 6.25 % of the frame
    names = {}
    for n, img in (("a", a), ("shift", shifted), ("paste", pasted)):
        Image.fromarray(img).save(tmp_path / f"{n}.png")
        names[n] = ImageRef(
            path=f"{n}.png", sha256="0" * 64, width=640, height=512, channels=3, colorspace="sRGB"
        )

    def pair(b):
        return CanonicalPair.model_construct(input=names["a"], output=names[b])

    m = GeometryScorerV1Raw(device="cuda")
    same = m(pair("a"))
    assert not same.skipped, same.skip_reason
    assert same.value < 0.5
    assert same.diagnostic["whole_picture_move_refpx"] < 0.5
    sh = m(pair("shift"))
    want = 16 * 512 / 640  # ref-px of a 16 native px shift on a 640 px wide frame
    assert sh.diagnostic["whole_picture_move_refpx"] == pytest.approx(want, rel=0.1)
    pa = m(pair("paste"))
    assert pa.value == pytest.approx(6.25, abs=3.0)


@pytest.mark.gpu
@pytest.mark.skipif(_gpu_ready() is not None, reason=str(_gpu_ready()))
def test_trained_head_reads_a_constructed_whole_picture_shift(tmp_path, monkeypatch):
    """On the real matcher, the builder's wp_shift on a smooth texture reads
    as the constructed move within 10 % and almost no local area. Needs a head trained
    with the whole-picture recipes (GCONBENCH_SCORER_V1RAW_HEAD)."""
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(tmp_path))
    ex = _constructed(tmp_path, "wp_shift", shift=12.0, direction_deg=20.0, relit=False)
    names = {}
    for n, img in (("a", ex.image_a), ("b", ex.image_b)):
        Image.fromarray(img).save(tmp_path / f"{n}.png")
        h, w = img.shape[:2]
        names[n] = ImageRef(
            path=f"{n}.png", sha256="0" * 64, width=w, height=h, channels=3, colorspace="sRGB"
        )
    r = GeometryScorerV1Raw(device="cuda")(
        CanonicalPair.model_construct(input=names["a"], output=names["b"])
    )
    assert not r.skipped, r.skip_reason
    assert r.diagnostic["whole_picture_move_refpx"] == pytest.approx(ex.meta["move_refpx"], rel=0.1)
    assert r.value < 0.5
