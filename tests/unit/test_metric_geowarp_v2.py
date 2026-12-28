"""Check the RoMa v2 metric with synthetic checkpoints and a stub producer.

The optional parity test compares saved probe and worker outputs on the same
images. Both paths use the same matcher parameters and grid.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from gconbench.eval.runner import EVAL_CSV_COLUMNS, _evaluate_one
from gconbench.metrics import geowarp_v2 as gv2
from gconbench.metrics.geowarp_v2 import (
    CKPT_ENV,
    RES,
    SHA_ENV,
    UNTRAINED,
    GeoWarpV2Consistency,
    resolve_checkpoint,
    reverse_median_readout,
)
from gconbench.scorer import maps as scorer_maps
from gconbench.utils.paths import runs_root
from gconbench.utils.torch_state import DEFAULTS, IsolatedMetric

Unavailable = gv2.GeoWarpV2UnavailableError

REPO = Path(__file__).resolve().parents[2]


# helpers
def _identity(h: int = 8, w: int = 6):
    """v1 layout (1, H, 2W, 4) / (1, H, 2W): zero displacement, every pixel confident."""
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    grid = torch.stack([xs, ys, xs, ys], dim=-1)
    return torch.cat([grid, grid], dim=1).unsqueeze(0), torch.ones(1, h, 2 * w)


class FakeProducer:
    """Stands in for the native-640 producer: records how it was opened, serves maps."""

    def __init__(self, info, device, warp=None, cert=None, worker_device="cuda:0"):
        self.info = info
        self.opened_on = device
        w, c = _identity(RES, RES)
        self.warp = w if warp is None else warp
        self.cert = c if cert is None else cert
        self.device = worker_device
        self.ready = {"weights_sha256": info.weights_sha256, "setting": {"H_lr": info.res}}
        self.closed = False
        self.calls = 0

    def match(self, im_a, im_b, device=None):
        self.calls += 1
        return self.warp.clone(), self.cert.clone()

    def close(self):
        self.closed = True


@pytest.fixture
def opened(monkeypatch):
    """Patch the producer seam; returns the list of producers opened (in order)."""
    log: list[FakeProducer] = []

    def factory(info, device):
        p = FakeProducer(info, device)
        log.append(p)
        return p

    monkeypatch.setattr(gv2, "open_producer", factory)
    return log


def _cuda_metric(monkeypatch) -> GeoWarpV2Consistency:
    """A metric that believes it runs on CUDA without touching the GPU."""
    monkeypatch.setattr(gv2, "resolve_device", lambda override=None: "cuda")
    return GeoWarpV2Consistency()


def _write_ckpt(path: Path, **over) -> str:
    """A synthetic v2 fine-tune checkpoint; returns the sha256 of its ``model`` weights."""
    model = {
        "matcher.w": torch.arange(6, dtype=torch.float32).reshape(2, 3),
        "refiner.b": torch.ones(4),
    }
    ck = {
        "model": model,
        "model_kind": "ema",
        "base": scorer_maps.ROMAV2_BASE_TAG,
        "base_sha256": scorer_maps.ROMAV2_BASE_SHA256,
        "run_id": "geowarp_v2_synthetic",
        "steps": 500,
        "train_res": [640, 640],
    }
    ck.update(over)
    torch.save(ck, path)
    return scorer_maps.state_dict_sha256(model)


@pytest.fixture
def no_env(monkeypatch):
    monkeypatch.delenv(CKPT_ENV, raising=False)
    monkeypatch.delenv(SHA_ENV, raising=False)


# contract
def test_registered_under_the_thesis_name():
    from gconbench.metrics import load_all
    from gconbench.metrics.registry import get

    load_all()
    assert get("geowarp_consistency") is GeoWarpV2Consistency
    assert GeoWarpV2Consistency.name == "geowarp_consistency"


def test_open_producer_starts_the_native_producer(monkeypatch):
    """The seam hands the tag and the metric's device to the shared native-640 producer."""
    from gconbench.metrics import romav2_native

    seen = []
    monkeypatch.setattr(
        romav2_native, "RomaV2NativeProducer", lambda info, device: seen.append((info, device))
    )
    info = scorer_maps.V2_INFO[scorer_maps.V2_RAW_TAG]
    gv2.open_producer(info, "cuda")
    assert seen == [(info, "cuda")]


def test_declares_requires_devices_and_flags():
    assert GeoWarpV2Consistency.requires == frozenset()
    assert GeoWarpV2Consistency.supported_devices == frozenset({"cuda"})
    # the worker owns its own numerics flags; the main process runs at torch defaults
    assert GeoWarpV2Consistency.torch_globals is DEFAULTS
    assert RES == 640


def test_device_goes_through_resolve_device(monkeypatch):
    seen = []

    def fake_resolve(override=None):
        seen.append(override)
        return "cuda"

    monkeypatch.setattr(gv2, "resolve_device", fake_resolve)
    assert GeoWarpV2Consistency()._device == "cuda"
    assert GeoWarpV2Consistency(device="cuda")._device == "cuda"
    assert seen == [None, "cuda"]


def test_unsupported_device_skips_without_opening_a_producer(
    synthetic_pair, opened, no_env, monkeypatch
):
    monkeypatch.setenv(CKPT_ENV, UNTRAINED)
    m = GeoWarpV2Consistency(device="cpu")
    r = m(synthetic_pair)
    assert r.skipped and "not supported" in r.skip_reason
    assert opened == []


def test_worker_on_cpu_is_refused_when_the_metric_runs_cuda(synthetic_pair, no_env, monkeypatch):
    """No silent CPU fallback: a worker that came up on the CPU is
    closed and the pair raises (an exception row, retried on a relaunch)."""
    monkeypatch.setenv(CKPT_ENV, UNTRAINED)
    made = []

    def factory(info, device):
        p = FakeProducer(info, device, worker_device="cpu")
        made.append(p)
        return p

    monkeypatch.setattr(gv2, "open_producer", factory)
    m = _cuda_metric(monkeypatch)
    with pytest.raises(Unavailable, match="cpu"):
        m(synthetic_pair)
    assert made[0].closed and m._model is None


# checkpoints
def test_unset_checkpoint_raises_and_never_starts_untrained(
    synthetic_pair, opened, no_env, monkeypatch
):
    m = _cuda_metric(monkeypatch)
    with pytest.raises(Unavailable, match=CKPT_ENV):
        m(synthetic_pair)
    assert opened == []


def test_untrained_only_by_the_explicit_value(synthetic_pair, opened, no_env, monkeypatch):
    monkeypatch.setenv(CKPT_ENV, UNTRAINED)
    m = _cuda_metric(monkeypatch)
    r = m(synthetic_pair)
    assert not r.skipped
    (p,) = opened
    assert p.info.kind == "raw" and p.info.res == RES and p.info.weights_sha256 is None
    assert p.opened_on == "cuda"
    assert r.diagnostic["checkpoint"] == UNTRAINED


def test_untrained_with_a_sha_is_refused(no_env, monkeypatch):
    monkeypatch.setenv(CKPT_ENV, UNTRAINED)
    monkeypatch.setenv(SHA_ENV, "0" * 64)
    with pytest.raises(ValueError, match="untrained"):
        resolve_checkpoint()


def test_finetune_without_sha_is_refused(synthetic_pair, opened, no_env, monkeypatch, tmp_path):
    ck = tmp_path / "ckpt.pt"
    _write_ckpt(ck)
    monkeypatch.setenv(CKPT_ENV, str(ck))
    m = _cuda_metric(monkeypatch)
    with pytest.raises(Unavailable, match=SHA_ENV):
        m(synthetic_pair)
    assert opened == []


def test_malformed_sha_is_refused(no_env, monkeypatch, tmp_path):
    monkeypatch.setenv(CKPT_ENV, str(tmp_path / "ckpt.pt"))
    monkeypatch.setenv(SHA_ENV, "ABC")
    with pytest.raises(ValueError, match="64"):
        resolve_checkpoint()


def test_relative_checkpoint_resolves_under_runs_root(no_env, monkeypatch):
    monkeypatch.setenv(CKPT_ENV, "geowarp/some_run/ckpt_step006000.pt")
    monkeypatch.setenv(SHA_ENV, "a" * 64)
    spec = resolve_checkpoint()
    assert spec.path == runs_root() / "geowarp/some_run/ckpt_step006000.pt"
    assert spec.expected_sha256 == "a" * 64


def test_weights_sha_mismatch_is_refused(synthetic_pair, opened, no_env, monkeypatch, tmp_path):
    ck = tmp_path / "ckpt.pt"
    sha = _write_ckpt(ck)
    wrong = ("f" if sha[0] != "f" else "e") + sha[1:]
    monkeypatch.setenv(CKPT_ENV, str(ck))
    monkeypatch.setenv(SHA_ENV, wrong)
    m = _cuda_metric(monkeypatch)
    with pytest.raises(Unavailable, match="sha256 mismatch"):
        m(synthetic_pair)
    assert opened == [], "no worker may start on a checkpoint whose weights do not match the pin"
    assert m._model is None


def test_matching_sha_opens_the_pinned_checkpoint(
    synthetic_pair, opened, no_env, monkeypatch, tmp_path
):
    ck = tmp_path / "ckpt.pt"
    sha = _write_ckpt(ck)
    monkeypatch.setenv(CKPT_ENV, str(ck))
    monkeypatch.setenv(SHA_ENV, sha)
    m = _cuda_metric(monkeypatch)
    r = m(synthetic_pair)
    assert not r.skipped
    (p,) = opened
    i = p.info
    assert (i.kind, i.res, i.checkpoint, i.weights_sha256) == ("finetune", RES, str(ck), sha)
    assert (i.run_id, i.step, i.model_kind) == ("geowarp_v2_synthetic", 500, "ema")
    d = r.diagnostic
    assert d["weights_sha256"] == sha and d["checkpoint"] == str(ck) and d["matcher"] == i.tag


def test_tag_equals_the_scorer_tag_for_the_same_weights(no_env, monkeypatch, tmp_path):
    """One set of weights, one tag: the metric names a checkpoint exactly as the learned
    scorer's register_v2_finetune does."""
    monkeypatch.setattr(scorer_maps, "MATCHERS", dict(scorer_maps.MATCHERS))
    monkeypatch.setattr(scorer_maps, "V2_INFO", dict(scorer_maps.V2_INFO))
    ck = tmp_path / "ckpt.pt"
    sha = _write_ckpt(ck)
    monkeypatch.setenv(CKPT_ENV, str(ck))
    monkeypatch.setenv(SHA_ENV, sha)
    assert gv2.tag_info(resolve_checkpoint()).tag == scorer_maps.register_v2_finetune(ck)


@pytest.mark.parametrize(
    ("over", "match"),
    [
        ({"model_kind": "raw"}, "ema"),
        ({"base_sha256": "0" * 64}, "base"),
        ({"base": "romav2_2.0.0"}, "base"),
        ({"run_id": None}, "run_id"),
        ({"train_res": [560, 560]}, "train_res"),
    ],
)
def test_checkpoint_metadata_is_checked(no_env, monkeypatch, tmp_path, over, match):
    ck = tmp_path / "ckpt.pt"
    sha = _write_ckpt(ck, **over)
    monkeypatch.setenv(CKPT_ENV, str(ck))
    monkeypatch.setenv(SHA_ENV, sha)
    with pytest.raises(ValueError, match=match):
        gv2.tag_info(resolve_checkpoint())


def test_failed_checkpoint_load_does_not_fall_back_to_base_weights(
    synthetic_pair, no_env, monkeypatch, tmp_path
):
    """The v2 analogue of test_failed_checkpoint_load_does_not_cache_base_model (Audit D):
    a fine-tune that fails to load leaves nothing cached, the pair raises, and the next
    pair tries the SAME checkpoint again. Untrained 2.0.1 is never opened in its place."""
    ck = tmp_path / "ckpt.pt"
    sha = _write_ckpt(ck)
    monkeypatch.setenv(CKPT_ENV, str(ck))
    monkeypatch.setenv(SHA_ENV, sha)
    tried = []

    def failing(info, device):
        tried.append(info)
        raise RuntimeError("romav2 worker failed to start: weights sha256 mismatch")

    monkeypatch.setattr(gv2, "open_producer", failing)
    m = _cuda_metric(monkeypatch)
    for _ in range(2):
        with pytest.raises(Unavailable, match="failed to start"):
            m(synthetic_pair)
        assert m._model is None
    assert [i.kind for i in tried] == ["finetune", "finetune"]
    assert all(i.weights_sha256 == sha for i in tried)


def test_missing_checkpoint_file_raises_without_opening(
    synthetic_pair, opened, no_env, monkeypatch, tmp_path
):
    monkeypatch.setenv(CKPT_ENV, str(tmp_path / "gone.pt"))
    monkeypatch.setenv(SHA_ENV, "a" * 64)
    m = _cuda_metric(monkeypatch)
    with pytest.raises(Unavailable, match="not found"):
        m(synthetic_pair)
    assert opened == [] and m._model is None


# readout
def _metric_on(monkeypatch, warp, cert) -> GeoWarpV2Consistency:
    monkeypatch.setenv(CKPT_ENV, UNTRAINED)
    monkeypatch.setattr(
        gv2, "open_producer", lambda info, device: FakeProducer(info, device, warp, cert)
    )
    return _cuda_metric(monkeypatch)


def test_identity_pair(synthetic_pair, no_env, monkeypatch):
    warp, cert = _identity(RES, RES)
    r = _metric_on(monkeypatch, warp, cert)(synthetic_pair)
    d = r.diagnostic
    assert r.value == 0.0 and not r.skipped
    assert d["certainty_coverage"] == 1.0 and d["certainty_coverage_ba"] == 1.0
    assert d["median_confident_displacement_ba"] == 0.0
    assert d["saturated"] is False and d["lower_better"] is True


def test_value_is_the_ab_median_over_confident_pixels_only(synthetic_pair, no_env, monkeypatch):
    warp, cert = _identity(RES, RES)
    half = RES // 2
    warp[0, :half, :RES, 2] += 0.5  # A->B match of the top half moved by 0.5 in x
    cert[0, :, :RES] = 0.0
    cert[0, :half, :RES] = 1.0  # only the moved half is confident
    warp[0, :, RES:, 0] += 0.25  # B->A half moved by 0.25: must not reach the value
    r = _metric_on(monkeypatch, warp, cert)(synthetic_pair)
    assert math.isclose(r.value, 0.5, rel_tol=1e-6)
    assert math.isclose(r.diagnostic["certainty_coverage"], 0.5, rel_tol=1e-6)
    assert math.isclose(r.diagnostic["median_confident_displacement_ba"], 0.25, rel_tol=1e-6)


def test_hole_is_the_ba_half_at_t_05_strict(synthetic_pair, no_env, monkeypatch):
    """The hole is the share of OUTPUT pixels (B->A half, B's grid) with
    certainty <= 0.5. Certainty exactly 0.5 is a hole; the A->B half does not enter."""
    warp, cert = _identity(RES, RES)
    cert[0, :, :RES] = 0.0  # A->B half all unconfident: no effect on the hole
    cert[0, :, RES:] = 0.5
    cert[0, : RES // 4, RES:] = 0.51  # a quarter of the B cells confident
    r = _metric_on(monkeypatch, warp, cert)(synthetic_pair)
    assert math.isclose(r.diagnostic["certainty_coverage_ba"], 0.25, rel_tol=1e-6)
    assert math.isnan(r.value) and r.diagnostic["saturated"] is True and not r.skipped


def test_pooled_grid_is_refused(synthetic_pair, no_env, monkeypatch):
    """The readout grid is v2's native 640: maps pooled
    to the scorer's 560 grid would be a different estimator, so they are refused."""
    warp, cert = _identity(560, 560)
    with pytest.raises(Unavailable, match="grid"):
        _metric_on(monkeypatch, warp, cert)(synthetic_pair)


def test_saturated_ba_half_is_nan_not_zero():
    warp, cert = _identity()
    cert[0, :, cert.shape[2] // 2 :] = 0.0
    assert math.isnan(reverse_median_readout(warp, cert))


def test_four_per_half_numbers_and_seven_eval_columns(synthetic_pair, no_env, monkeypatch):
    warp, cert = _identity(RES, RES)
    warp[0, :, :RES, 2] += 0.1
    cert[0, :, RES:] = 0.0
    cert[0, : RES // 2, RES:] = 0.9
    m = _metric_on(monkeypatch, warp, cert)
    row = _evaluate_one(synthetic_pair, IsolatedMetric(m), device="cuda")
    assert EVAL_CSV_COLUMNS == (
        "pair_id",
        "metric",
        "value",
        "skipped",
        "reason",
        "certainty_coverage",
        "certainty_coverage_ba",
    )
    assert set(EVAL_CSV_COLUMNS) <= set(row)
    assert row["metric"] == GeoWarpV2Consistency.name and row["skipped"] is False
    assert math.isclose(row["value"], 0.1, rel_tol=1e-6)
    assert row["certainty_coverage"] == 1.0
    assert math.isclose(row["certainty_coverage_ba"], 0.5, rel_tol=1e-6)
    d = m(synthetic_pair).diagnostic
    for k in (
        "median_confident_displacement",
        "certainty_coverage",
        "median_confident_displacement_ba",
        "certainty_coverage_ba",
    ):
        assert k in d


def test_readout_matches_the_probe_pair_stats():
    """The metric's readouts are the probe's (roma_v1_probe.pair_stats, which
    geowarp_probe_v2 scores with) up to the probe's printed precision."""
    sys.path.insert(0, str(REPO / "scripts"))
    from roma_v1_probe import pair_stats

    g = torch.Generator().manual_seed(0)
    warp, _ = _identity(h=16, w=12)
    warp = warp + 0.02 * torch.randn(warp.shape, generator=g)
    cert = torch.rand(1, 16, 24, generator=g)
    s = pair_stats(warp, cert)
    med, cov = gv2.median_confident_readout(warp, cert)
    assert abs(med - float(s["disp_med_conf"])) <= 5e-7
    assert abs(cov - float(s["coverage_ab"])) <= 5e-5
    assert abs(reverse_median_readout(warp, cert) - float(s["disp_med_conf_ba"])) <= 5e-7
    assert abs(gv2.reverse_coverage(cert) - float(s["coverage_ba"])) <= 5e-5


def test_dead_worker_is_dropped_and_the_next_pair_reopens_the_same_checkpoint(
    synthetic_pair, no_env, monkeypatch
):
    """A worker that died mid-run is dropped: the pair raises (an exception row, retried
    on a relaunch) and the next pair starts a fresh worker on the same checkpoint."""

    class DeadProc:
        def poll(self):
            return 1

    made = []

    def factory(info, device):
        p = FakeProducer(info, device)
        if not made:  # the first worker dies on its first pair
            p.proc = DeadProc()

            def die(*a, **k):
                raise RuntimeError("romav2 native worker died")

            p.match = die
        made.append(p)
        return p

    monkeypatch.setenv(CKPT_ENV, UNTRAINED)
    monkeypatch.setattr(gv2, "open_producer", factory)
    m = _cuda_metric(monkeypatch)
    with pytest.raises(Unavailable, match="worker died"):
        m(synthetic_pair)
    assert m._model is None and made[0].closed
    r2 = m(synthetic_pair)
    assert not r2.skipped and r2.value == 0.0
    assert [p.info.tag for p in made] == [made[0].info.tag] * 2


def test_an_error_from_a_live_worker_also_restarts_it(synthetic_pair, no_env, monkeypatch):
    """A worker that keeps serving after an error (a sticky CUDA error, a desynchronised
    pipe) would fail every later pair; the metric restarts it on the same checkpoint."""
    made = []

    def factory(info, device):
        p = FakeProducer(info, device)
        made.append(p)
        return p

    monkeypatch.setenv(CKPT_ENV, UNTRAINED)
    monkeypatch.setattr(gv2, "open_producer", factory)
    m = _cuda_metric(monkeypatch)
    m(synthetic_pair)
    prod = m._model

    def bad(*a, **k):
        raise RuntimeError("romav2 native worker error: CUDA error: an illegal memory access")

    prod.match = bad
    with pytest.raises(Unavailable, match="illegal memory access"):
        m(synthetic_pair)
    assert prod.closed and m._model is None
    assert not m(synthetic_pair).skipped
    assert len(made) == 2 and made[1].info.tag == made[0].info.tag


def test_long_failure_keeps_the_tail_of_the_message(synthetic_pair, no_env, monkeypatch):
    def failing(info, device):
        raise RuntimeError(
            "romav2 native worker failed to start:\n" + "x" * 3000 + "\nOSError: hub dir missing"
        )

    monkeypatch.setenv(CKPT_ENV, UNTRAINED)
    monkeypatch.setattr(gv2, "open_producer", failing)
    with pytest.raises(Unavailable) as ei:
        _cuda_metric(monkeypatch)(synthetic_pair)
    msg = str(ei.value)
    # the runners keep 150 characters of the reason (gconbench.eval.incremental)
    assert len(msg) <= 150
    assert "failed to start" in msg and "hub dir missing" in msg
    assert isinstance(ei.value.__cause__, RuntimeError)


def test_an_infrastructure_failure_becomes_an_exception_row(synthetic_pair, no_env, monkeypatch):
    """The eval runner writes an exception row ("error: ...", gconbench.eval.csv_rows) for a
    raising metric; since 89dafd5 such a cell is retried on a relaunch, unlike a skip."""
    from gconbench.eval.csv_rows import ERROR_PREFIX

    monkeypatch.setenv(CKPT_ENV, UNTRAINED)

    def failing(info, device):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(gv2, "open_producer", failing)
    row = _evaluate_one(synthetic_pair, IsolatedMetric(_cuda_metric(monkeypatch)), device="cuda")
    assert row["skipped"] is True and row["reason"].startswith(ERROR_PREFIX)
    assert "out of memory" in row["reason"]


def test_close_closes_the_producer(synthetic_pair, opened, no_env, monkeypatch):
    monkeypatch.setenv(CKPT_ENV, UNTRAINED)
    m = _cuda_metric(monkeypatch)
    m(synthetic_pair)
    m.close()
    assert opened[0].closed and m._model is None


# parity (GPU job)
# Both paths use the same checkpoint and operations,
# so the maps and the readouts are expected to agree to float32 rounding.
PARITY_DIR = REPO / "runs" / "geowarp" / "v2metric_parity"
PARITY_N_PAIRS = 8
PARITY_MAP_TOL = 1e-6  # max |diff| over warp and certainty, per pair
PARITY_VALUE_TOL = 1e-6  # vs the probe's disp_med_conf (printed %.6f: rounding <= 5e-7)
PARITY_COVERAGE_TOL = 1e-6  # full precision, recomputed on the probe's own maps
# The probe prints coverage_ab / coverage_ba with %.4f (roma_v1_probe.py:126,129), so
# against the printed value only its rounding bound applies.
PARITY_PRINTED_COVERAGE_TOL = 5e-5


def _close(a: float, b: float, tol: float) -> bool:
    """Within ``tol``; two NaNs (both sides saturated) agree."""
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol


def _read_csv(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return {r["pair_id"]: r for r in csv.DictReader(fh)}


@pytest.mark.skipif(
    not (PARITY_DIR / "PARITY_DONE").is_file(), reason="parity job outputs not present"
)
@pytest.mark.integration
def test_parity_against_the_probe_on_untrained_201():
    pairs = json.loads((PARITY_DIR / "pairs.json").read_text(encoding="utf-8"))
    ref = _read_csv(PARITY_DIR / "reference.csv")
    got = _read_csv(PARITY_DIR / "metric.csv")
    assert len(pairs) == PARITY_N_PAIRS
    assert set(ref) == set(got) == {p["pair_id"] for p in pairs}
    for pid in sorted(ref):
        r, g = ref[pid], got[pid]
        assert g["skipped"] == "False", (pid, g["reason"])
        with (
            np.load(PARITY_DIR / "maps" / f"{pid}_reference.npz") as zr,
            np.load(PARITY_DIR / "maps" / f"{pid}_metric.npz") as zg,
        ):
            assert zr["warp"].shape == zg["warp"].shape == (1, RES, 2 * RES, 4), pid
            dw = float(np.abs(zr["warp"] - zg["warp"]).max())
            dc = float(np.abs(zr["cert"] - zg["cert"]).max())
            assert dw <= PARITY_MAP_TOL and dc <= PARITY_MAP_TOL, (pid, dw, dc)
            rw, rc = torch.from_numpy(zr["warp"]), torch.from_numpy(zr["cert"])
        value = float(g["value"])
        assert _close(value, float(r["disp_med_conf"]), PARITY_VALUE_TOL), pid
        assert _close(
            float(g["median_confident_displacement_ba"]),
            float(r["disp_med_conf_ba"]),
            PARITY_VALUE_TOL,
        ), pid
        _, cov_ref = gv2.median_confident_readout(rw, rc)
        assert abs(float(g["certainty_coverage"]) - cov_ref) <= PARITY_COVERAGE_TOL, pid
        assert (
            abs(float(g["certainty_coverage_ba"]) - gv2.reverse_coverage(rc)) <= PARITY_COVERAGE_TOL
        ), pid
        assert (
            abs(float(g["certainty_coverage"]) - float(r["coverage_ab"]))
            <= PARITY_PRINTED_COVERAGE_TOL
        ), pid
        assert (
            abs(float(g["certainty_coverage_ba"]) - float(r["coverage_ba"]))
            <= PARITY_PRINTED_COVERAGE_TOL
        ), pid
