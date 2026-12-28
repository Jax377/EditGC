"""Compare the registered scorer with the direct map and head computation.

The two paths load each image independently. Compare the maps before checking
local area, whole-picture movement and the median on the 560 grid. A deliberate
crop in one loader checks that a preprocessing difference would be detected.

The CPU fixture maps image bytes to deterministic predictions. The optional
GPU test requires GCONBENCH_RUN_GPU_PARITY=1, the RoMa v2 environment, all four
weight pins and the Multi-Illumination manifest."""

from __future__ import annotations

import csv
import hashlib
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

import gconbench.metrics.geometry_scorer as gs
import gconbench.scorer.head as head_mod
from gconbench.data.manifest import read_manifest
from gconbench.eval.runner import _evaluate_one
from gconbench.metrics.geowarp_v2 import CKPT_ENV, SHA_ENV
from gconbench.schema import CanonicalPair, Geometry, ImageRef
from gconbench.scorer import maps as M  # noqa: N812
from gconbench.scorer.grid import GRID, cell_centers
from gconbench.scorer.head import HeadCheckpoint, HeadConfig, ScorerHead, save_head, score_maps
from gconbench.utils.hashing import sha256_file
from gconbench.utils.torch_state import IsolatedMetric

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import geowarp_sens_common as common  # noqa: E402
import scorer_build_cache as builder_script  # noqa: E402
import scorer_eval_tracer as tracer  # noqa: E402

# tolerances (fixed 2026-11-20)
# Fixed before any run. Both sides start the same producer class on the same weights and get
# the same images when the loading agrees, and run the same head and readout. The maps are
# then expected to agree to float32 rounding: 1e-6 in normalized units
# (0.000256 ref-px), the tier that passed for the shipped metric. The readouts follow from
# the maps; their tiers leave room only for GPU rounding at a decision edge:
PARITY_MAP_TOL = 1e-6  # max |diff| over each of the four maps
PARITY_AREA_TOL_PCT = 3 * 100.0 / GRID**2  # a: three cells of the 560 grid may flip at the cut
PARITY_W_TOL_REFPX = 0.01  # w: an inlier at the fit's threshold may flip
PARITY_D_TOL_REFPX = 1e-3  # the 560 median: a cell at the certainty cut may flip
PARITY_N_TRIPODS = 4  # the first DEV tripod relights of multilum_test, manifest order
# constructed pairs, as the cache builder's plan entries describe them
PARITY_CONSTRUCTED = (
    {"item": "s/0", "recipe": "identity", "seed": 1, "params": {}},
    {
        "item": "s/0",
        "recipe": "wp_shift",
        "seed": 1,
        "params": {"shift": 12.0, "direction_deg": 200.0, "relit": False},
    },
    {
        "item": "s/0",
        "recipe": "stretch",
        "seed": 1,
        "params": {"area": 0.05, "peak": 16.0, "relit": False},
    },
)


def _close(a: float, b: float, tol: float) -> bool:
    """Within ``tol``; two NaNs (both without a number) agree, one NaN does not."""
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= tol


def outside_tolerance(ref: dict[str, dict], got: dict[str, dict]) -> list[str]:
    """The pair ids where the metric differs from the scorer's own path (maps first, then a,
    w and the 560 median). Returns ids only, so a failing assert prints no value."""
    bad = []
    for pid in sorted(set(ref) | set(got)):
        r, g = ref.get(pid), got.get(pid)
        if r is None or g is None:
            bad.append(pid)
            continue
        maps_ok = all(
            r["maps"][k].shape == g["maps"][k].shape
            and float(np.abs(r["maps"][k] - g["maps"][k]).max()) <= PARITY_MAP_TOL
            for k in M.MAP_KEYS
        )
        nums_ok = (
            _close(r["a"], g["a"], PARITY_AREA_TOL_PCT)
            and _close(r["w"], g["w"], PARITY_W_TOL_REFPX)
            and _close(r["d"], g["d"], PARITY_D_TOL_REFPX)
        )
        if not (maps_ok and nums_ok):
            bad.append(pid)
    return bad


# the two sides
def scorer_track_side(head, producer, controls, plan, source, tmp: Path, device: str) -> dict:
    """The scorer track's own path: tripods through the tracer (raw files, stored maps),
    constructed pairs through the cache builder's dataset and match_maps."""
    out: dict[str, dict] = {}
    if controls:
        dump = tmp / "tripod_dump"
        tracer.build_tripod_dump("parity", controls, dump, device, producer=producer)
        trip_csv = tmp / "tripods.csv"
        with trip_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["pair_id", "pair_kind", "scene"])
            w.writeheader()
            w.writerows(
                {"pair_id": c["pair_id"], "pair_kind": "real_real", "scene": ""} for c in controls
            )
        for row in tracer.score_tripods(head, trip_csv, dump, device, parity_csv=False):
            pid = row["pair_id"]
            out[pid] = {
                "maps": M.load_dump(dump / f"{pid}.npz"),
                "a": row["local_area_pct"],
                "w": row["whole_picture_move_refpx"],
                "d": row["median_refpx"],
            }
    examples = builder_script._Examples(source, list(plan))
    for i in range(len(examples)):
        item = examples[i]
        maps = M.match_maps(producer, item["image_a"], item["image_b"], device)
        r = score_maps(head, maps, device)
        out[f"built_{i}"] = {
            "maps": maps,
            "a": r.local_area_pct,
            "w": r.whole_picture_move_refpx,
            "d": r.median_refpx,
            "_images": (item["image_a"], item["image_b"]),
        }
    return out


def metric_side(metric: gs.GeometryScorer, pairs: list[CanonicalPair], device: str) -> dict:
    """The registered metric through the eval runner, its maps captured at its own seam."""
    captured: dict[str, dict] = {}
    original = metric.maps

    def capture(pair):
        maps = original(pair)
        captured[pair.pair_id] = maps
        return maps

    metric.maps = capture
    harness = IsolatedMetric(metric)
    out = {}
    try:
        for p in pairs:
            row = _evaluate_one(p, harness, device=device)
            if row["skipped"]:  # an error or skip row is a failed pair, reported by id
                continue
            out[p.pair_id] = {
                "maps": captured[p.pair_id],
                "a": row["value"],
                "w": row["whole_picture_move_refpx"],
                "d": row["scorer_median_refpx"],
            }
    finally:
        metric.close()
    return out


def _ref(path: Path, root: Path) -> ImageRef:
    with Image.open(path) as im:
        w, h = im.size
    return ImageRef(
        path=path.relative_to(root).as_posix(),
        sha256=sha256_file(path),
        height=h,
        width=w,
        channels=3,
        colorspace="sRGB",
    )


def _pair(pid: str, a: ImageRef, b: ImageRef) -> CanonicalPair:
    return CanonicalPair(
        pair_id=pid,
        source_id="parity",
        source_version="v1",
        pair_kind="real_real",
        input=a,
        output=b,
        geometry=Geometry(),
        license="X",
        provenance={},
    )


def built_pairs(ref: dict, root: Path) -> list[CanonicalPair]:
    """The builder's arrays written as lossless PNGs, read back by the eval runner."""
    pairs = []
    for pid in sorted(k for k in ref if k.startswith("built_")):
        a, b = ref[pid].pop("_images")
        pa, pb = root / "built" / f"{pid}_a.png", root / "built" / f"{pid}_b.png"
        pa.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(a).save(pa)
        Image.fromarray(b).save(pb)
        pairs.append(_pair(pid, _ref(pa, root), _ref(pb, root)))
    return pairs


class _OneFrame:
    """Single-frame builder source on a smooth texture (no data on disk)."""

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


# ================================================================ CPU version (stub producer)
def _warp(disp_ab, cert_ab, disp_ba, cert_ba):
    c = torch.from_numpy(cell_centers(GRID)).float()
    ab = torch.cat([c, c + torch.from_numpy(disp_ab)], dim=-1)
    ba = torch.cat([c + torch.from_numpy(disp_ba), c], dim=-1)
    return (
        torch.cat([ab, ba], dim=1)[None],
        torch.cat([torch.from_numpy(cert_ab), torch.from_numpy(cert_ba)], dim=1)[None],
    )


def _stub_maps(a: np.ndarray, b: np.ndarray):
    """Maps that are a deterministic function of the two images' bytes and shapes: an affine
    whole-picture field and an unconfident rectangle whose place depends on the images."""
    digest = hashlib.sha256(a.tobytes() + b.tobytes() + repr((a.shape, b.shape)).encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    c = cell_centers(GRID)
    lin = np.eye(2) + rng.normal(0.0, 0.01, (2, 2))
    disp = (c @ lin.T + rng.normal(0.0, 0.02, 2) - c).astype(np.float32)
    cert = np.ones((GRID, GRID), np.float32)
    y0, x0 = rng.integers(0, GRID - 120, 2)
    cert[y0 : y0 + 80, x0 : x0 + 100] = 0.05
    return disp, cert, (-disp).astype(np.float32), cert.copy()


class _StubProducer:
    device = "cpu"

    def __init__(self) -> None:
        self.ready = {"torch_flags": {"stub": True}}

    def match(self, im_a, im_b, device=None):
        return _warp(*_stub_maps(np.asarray(im_a), np.asarray(im_b)))

    def close(self) -> None:
        pass


class _HoleHead(torch.nn.Module):
    """Deterministic stand-in for the trained head: violated where the matcher is unsure."""

    cfg = HeadConfig(arm="SYM")

    def forward(self, disp_ab, cert_ab, disp_ba, cert_ba):
        return 20.0 * (0.5 - cert_ab), 20.0 * (0.5 - cert_ba)


@pytest.fixture
def tag_registry():
    matchers, infos = dict(M.MATCHERS), dict(M.V2_INFO)
    yield
    M.MATCHERS.clear()
    M.MATCHERS.update(matchers)
    M.V2_INFO.clear()
    M.V2_INFO.update(infos)


@pytest.fixture
def stub_setup(tmp_path, monkeypatch, tag_registry):
    """Real pins on a fake checkpoint and a saved head; the stub producer on both sides; the
    head file is loaded and checked for real, its network replaced by the stand-in."""
    model = {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    ckpt = tmp_path / "ckpt_step009000.pt"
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
        ckpt,
    )
    wsha = M.state_dict_sha256(model)
    tag = M.v2_finetune_tag(wsha, "geowarp_v2_test_s3", 9000)
    head = tmp_path / "head.pt"
    save_head(head, ScorerHead(HeadConfig(widths=(8, 16, 16, 24, 32))), matcher=tag)
    monkeypatch.setenv(CKPT_ENV, str(ckpt))
    monkeypatch.setenv(SHA_ENV, wsha)
    monkeypatch.setenv(gs.HEAD_ENV, str(head))
    monkeypatch.setenv(gs.HEAD_SHA_ENV, sha256_file(head))
    real_load_head = head_mod.load_head

    def load_head(path, device="cpu"):
        ck = real_load_head(path, device)  # format, matcher tag
        return HeadCheckpoint(head=_HoleHead().to(device), matcher=ck.matcher, meta=ck.meta)

    monkeypatch.setattr(head_mod, "load_head", load_head)
    monkeypatch.setattr(gs, "load_matcher", lambda t, device: _StubProducer())
    monkeypatch.setattr(gs.GeometryScorer, "supported_devices", None)
    return load_head(head).head


def _tripod_files(root: Path, n: int = 3):
    """Real-photo-shaped pairs on disk (an RGBA output, so convert('RGB') matters too)."""
    files = []
    rng = np.random.default_rng(3)
    for i in range(n):
        h, w = 96 + 8 * i, 128
        a = (rng.uniform(0, 255, (h, w, 3))).astype(np.uint8)
        b = np.clip(a.astype(int) + rng.integers(-20, 20, a.shape), 0, 255).astype(np.uint8)
        pa, pb = root / "trip" / f"t{i}_in.png", root / "trip" / f"t{i}_out.png"
        pa.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(a).save(pa)
        mode_b = Image.fromarray(b).convert("RGBA") if i == 1 else Image.fromarray(b)
        mode_b.save(pb)
        files.append((f"t{i}", pa, pb))
    return files


def test_cpu_parity_with_the_scorer_tracks_own_path(stub_setup, tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(root))
    files = _tripod_files(root)
    controls = [{"pair_id": pid, "_in": pa, "_out": pb} for pid, pa, pb in files]
    monkeypatch.setattr(common, "multilum_controls", lambda: controls)
    ref = scorer_track_side(
        stub_setup, _StubProducer(), controls, PARITY_CONSTRUCTED, _OneFrame(), tmp_path, "cpu"
    )
    pairs = [_pair(pid, _ref(pa, root), _ref(pb, root)) for pid, pa, pb in files]
    pairs += built_pairs(ref, root)
    got = metric_side(gs.GeometryScorer(device="cpu"), pairs, "cpu")
    assert len(ref) == len(got) == len(files) + len(PARITY_CONSTRUCTED)
    assert outside_tolerance(ref, got) == []
    # not a vacuous comparison: the stand-in head marks a region, w and the median exist
    assert all(g["a"] > 0 for g in got.values())
    assert all(math.isfinite(g["w"]) and math.isfinite(g["d"]) for g in got.values())


def test_cpu_parity_sees_a_loading_difference(stub_setup, tmp_path, monkeypatch):
    """Negative control: an input crop is applied by the eval runner's loader only, so the
    tracer's raw-file path gives other maps and the comparison names that pair."""
    root = tmp_path / "data"
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(root))
    files = _tripod_files(root, 2)
    controls = [{"pair_id": pid, "_in": pa, "_out": pb} for pid, pa, pb in files]
    monkeypatch.setattr(common, "multilum_controls", lambda: controls)
    ref = scorer_track_side(stub_setup, _StubProducer(), controls, (), _OneFrame(), tmp_path, "cpu")
    pairs = [_pair(pid, _ref(pa, root), _ref(pb, root)) for pid, pa, pb in files]
    pairs[1] = pairs[1].model_copy(
        update={"input": pairs[1].input.model_copy(update={"crop": (4, 4, 124, 100)})}
    )
    got = metric_side(gs.GeometryScorer(device="cpu"), pairs, "cpu")
    assert outside_tolerance(ref, got) == ["t1"]


# ================================================================ GPU version (opt-in)
def _gpu_skip_reason() -> str | None:
    # the opt-in first, so a default run never asks the (busy) card anything
    if os.environ.get("GCONBENCH_RUN_GPU_PARITY") != "1":
        return "opt-in: GCONBENCH_RUN_GPU_PARITY=1"
    for env in (CKPT_ENV, gs.HEAD_ENV, gs.HEAD_SHA_ENV):
        if not os.environ.get(env):
            return f"needs the pins of the run ({env} unset)"
    if not (common.RUNS_ROOT / "multilum_test" / "manifest.jsonl").is_file():
        return "no runs/multilum_test/manifest.jsonl"
    if not torch.cuda.is_available():
        return "no CUDA"
    return None


@pytest.mark.gpu
@pytest.mark.skipif(_gpu_skip_reason() is not None, reason=str(_gpu_skip_reason()))
def test_gpu_parity_with_the_scorer_tracks_own_path(tmp_path, monkeypatch):
    """The pinned checkpoint and head, the real producer: the registered metric through the
    eval runner against the tracer's tripod path and the cache builder's path."""
    setup, ck = gs.resolve_setup()
    head = ck.head.to("cuda").eval()
    controls = common.multilum_controls()[:PARITY_N_TRIPODS]
    assert len(controls) == PARITY_N_TRIPODS
    producer = M.load_matcher(setup.tag, "cuda")
    try:
        ref = scorer_track_side(
            head, producer, controls, PARITY_CONSTRUCTED, _OneFrame(), tmp_path, "cuda"
        )
    finally:
        producer.close()
    ids = {c["pair_id"] for c in controls}
    tripods = [
        p
        for p in read_manifest(common.RUNS_ROOT / "multilum_test" / "manifest.jsonl")
        if p.pair_id in ids
    ]
    assert all(p.input.crop is None and p.output.resample_box is None for p in tripods)
    got = metric_side(gs.GeometryScorer(device="cuda"), tripods, "cuda")
    built_root = tmp_path / "data"
    built = built_pairs(ref, built_root)
    monkeypatch.setenv("GCONBENCH_DATA_ROOT", str(built_root))  # the constructed pairs' files
    got.update(metric_side(gs.GeometryScorer(device="cuda"), built, "cuda"))
    assert outside_tolerance(ref, got) == []
