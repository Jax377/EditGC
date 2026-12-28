"""Known-geometry checks of the scorer's map producers, and the plumbing around them.

GPU tests (skipped unless a CUDA GPU is visible AND GCONBENCH_RUN_GPU_PARITY=1): the SAME
assertions run for RoMa v1 (``load_matcher("romav1_raw")``) and v2 (the producer), on a real
DEV tripod image: identity, a known shift, a known zoom. Tolerances are in ref-px (normalized
x 256). One cell of the 560 grid is 2/560 normalized = 0.91 ref-px, so a half-cell offset is
0.457 ref-px and TOL_REFPX = 0.4 fails it (a grid offset is a constant bias in
disp = warp - grid). If a matcher is itself biased by more than TOL on a pure shift, the
first run shows it in the printed values: that is a finding, not a reason to loosen silently.

CPU tests: the camera evaluation's tag check, the tripod dump build (resumable, tag-bound)
and the v2 parity field.
"""

from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from gconbench.scorer import maps as M  # noqa: N812

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import geowarp_sens_common as common  # noqa: E402
import geowarp_sens_v2 as bridge  # noqa: E402
import scorer_eval_camera as cam  # noqa: E402
import scorer_eval_tracer as tracer  # noqa: E402

_GPU = torch.cuda.is_available() and os.environ.get("GCONBENCH_RUN_GPU_PARITY") == "1"
HALF_CELL_REFPX = 0.5 * (2 / 560) * 256
TOL_REFPX = 0.4
SIZE = 500  # square test images: the matchers squash to a square anyway
SHIFT_PX = 30  # 2k/W = 0.12 normalized = 30.7 ref-px
ZOOM = 1.25
G = 560


# GPU: known geometry
@pytest.fixture(scope="module", params=["romav1_raw", M.V2_RAW_TAG])
def gpu_matcher(request):
    if not _GPU:
        pytest.skip("needs a free CUDA GPU and GCONBENCH_RUN_GPU_PARITY=1")
    model = M.load_matcher(request.param, "cuda")
    yield request.param, model
    if hasattr(model, "close"):
        model.close()


@pytest.fixture(scope="module")
def base_image() -> np.ndarray:
    from PIL import Image

    tasks = common.multilum_controls()
    if not tasks:
        pytest.skip("no DEV tripod images on disk")
    return np.asarray(Image.open(tasks[0]["_in"]).convert("RGB").resize((SIZE, SIZE)))


def _maps(gpu_matcher, a, b):
    return M.match_maps(gpu_matcher[1], a, b, "cuda")


def _shifted_right(img: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros_like(img)
    out[:, k:] = img[:, :-k]  # content moves right by k; the left strip has no counterpart
    return out


def _zoomed(img: np.ndarray, s: float) -> np.ndarray:
    from PIL import Image

    c = round(SIZE / s)
    o = (SIZE - c) // 2
    crop = Image.fromarray(img[o : o + c, o : o + c])
    return np.asarray(crop.resize((SIZE, SIZE), Image.BICUBIC))


def _px(x: float) -> float:
    return float(x) * 256.0


@pytest.mark.gpu
def test_gpu_identity_has_zero_signed_displacement_both_directions(gpu_matcher, base_image):
    m = _maps(gpu_matcher, base_image, base_image)
    for d in ("ab", "ba"):
        conf = m[f"cert_{d}"] > 0.5
        assert conf.mean() > 0.5
        mean = m[f"disp_{d}"][conf].mean(axis=0)
        print(gpu_matcher[0], d, "mean signed disp ref-px", _px(mean[0]), _px(mean[1]))
        assert abs(_px(mean[0])) < TOL_REFPX and abs(_px(mean[1])) < TOL_REFPX


@pytest.mark.gpu
def test_gpu_known_shift_is_plus_2k_over_w_ab_minus_ba_and_y_zero(gpu_matcher, base_image):
    k = SHIFT_PX
    want = 2 * k / SIZE  # normalized, A->B; B->A is -want
    m = _maps(gpu_matcher, base_image, _shifted_right(base_image, k))
    margin, cut = 40, round(G * k / SIZE)  # cells off the border; cells of the empty strip
    cols = {"ab": np.zeros((G, G), bool), "ba": np.zeros((G, G), bool)}
    cols["ab"][:, margin : G - cut - margin] = True  # A cells whose counterpart is inside B
    cols["ba"][:, cut + margin : G - margin] = True  # B cells right of the strip
    for d, sign in (("ab", 1.0), ("ba", -1.0)):
        sel = (m[f"cert_{d}"] > 0.5) & cols[d]
        assert sel.sum() > 20000, f"{gpu_matcher[0]} {d}: only {sel.sum()} confident cells"
        dx = np.median(m[f"disp_{d}"][..., 0][sel])
        dy = np.median(m[f"disp_{d}"][..., 1][sel])
        print(gpu_matcher[0], d, "x err ref-px", _px(dx - sign * want), "y ref-px", _px(dy))
        assert abs(_px(dx - sign * want)) < TOL_REFPX, (d, _px(dx), _px(sign * want))
        assert abs(_px(dy)) < TOL_REFPX, (d, _px(dy))


@pytest.mark.gpu
def test_gpu_known_zoom_field_is_linear_in_position(gpu_matcher, base_image):
    """B = the central 1/ZOOM of A scaled up. A point at normalized position u (centre 0)
    lands at ZOOM*u in B: disp_ab(u) = (ZOOM - 1) u where ZOOM*|u| < 1, and disp_ba(v) =
    (1/ZOOM - 1) v everywhere. Slope and intercept of the fit on the confident interior say
    where the pooled values sit: a half-cell offset moves the intercept, swapped x/y puts
    the slope on the other axis (cross slope), a unit error scales the slope."""
    from gconbench.scorer.grid import cell_centers

    m = _maps(gpu_matcher, base_image, _zoomed(base_image, ZOOM))
    xy = cell_centers()  # (560, 560, 2) normalized (x, y)
    inside = (np.abs(xy) < (0.85 / ZOOM)).all(axis=-1)  # well inside both frames
    for d, slope in (("ab", ZOOM - 1.0), ("ba", 1.0 / ZOOM - 1.0)):
        sel = (m[f"cert_{d}"] > 0.5) & inside
        assert sel.sum() > 20000, f"{gpu_matcher[0]} {d}: only {sel.sum()} confident cells"
        for axis, name in ((0, "x"), (1, "y")):
            val = m[f"disp_{d}"][..., axis][sel]
            got_slope, got_icpt = np.polyfit(xy[..., axis][sel], val, 1)
            cross = np.polyfit(xy[..., 1 - axis][sel], val, 1)[0]
            print(
                gpu_matcher[0], d, name, "slope", got_slope, "want", slope,
                "intercept ref-px", _px(got_icpt), "cross slope", cross,
            )  # fmt: skip
            assert abs(got_slope - slope) < 0.02, (d, name, got_slope, slope)
            assert abs(_px(got_icpt)) < TOL_REFPX, (d, name, _px(got_icpt))
            assert abs(cross) < 0.02, (d, name, cross)


@pytest.mark.gpu
@pytest.mark.skipif(not _GPU, reason="needs a free CUDA GPU and GCONBENCH_RUN_GPU_PARITY=1")
def test_gpu_rebuilt_v1_tripod_maps_match_the_stored_dump_base(tmp_path):
    """build_tripod_dump through load_matcher("romav1_raw") reproduces dump_base (the
    geowarp_sens_common.load_model path) on a few DEV tripods."""
    from gconbench.scorer.paths import runs_path

    old = runs_path("geowarp/sens/dump_base")
    controls = tracer.tripod_controls(runs_path("geowarp/sens/dev_maps_base.csv"), 3)
    if not controls or not (old / f"{controls[0]['pair_id']}.npz").is_file():
        pytest.skip("stored dump_base not on disk")
    tracer.build_tripod_dump("romav1_raw", controls, tmp_path / "d", "cuda")
    cmp = tracer.compare_with_dump(tmp_path / "d", old, [c["pair_id"] for c in controls])
    print(cmp)
    assert max(cmp["max_abs_diff"].values()) < 1e-3, cmp


# CPU: camera eval tags
def test_camera_eval_refuses_a_head_of_another_tag_than_the_cache():
    def head(tag):
        return types.SimpleNamespace(matcher=tag)

    v1_recs = [{"stem": "a"}, {"stem": "b", "matcher": "romav1_raw"}]  # old records: v1
    assert cam.check_tags({"h": head("romav1_raw")}, v1_recs, "c") == "romav1_raw"
    with pytest.raises(ValueError, match="matcher"):  # a v2 head on the v1 cache
        cam.check_tags({"h": head(M.V2_RAW_TAG)}, v1_recs, "c")
    v2_recs = [{"stem": "a", "matcher": M.V2_RAW_TAG}]
    assert cam.check_tags({"h": head(M.V2_RAW_TAG)}, v2_recs, "c") == M.V2_RAW_TAG
    with pytest.raises(ValueError, match="matcher"):  # a v1 head on the v2 cache
        cam.check_tags({"h": head("romav1_raw")}, v2_recs, "c")
    with pytest.raises(ValueError, match="matcher"):  # two heads of different tags
        cam.check_tags({"a": head("romav1_raw"), "b": head(M.V2_RAW_TAG)}, v1_recs, "c")


def test_camera_eval_main_refuses_before_scoring(tmp_path, monkeypatch):
    from gconbench.scorer.head import HeadConfig, ScorerHead, save_head

    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(tmp_path))
    head = ScorerHead(HeadConfig(widths=(8, 8), attn_layers=0))
    save_head(tmp_path / "h.pt", head, M.V2_RAW_TAG)
    cache = tmp_path / "c"
    cache.mkdir()
    (cache / "index.jsonl").write_text(json.dumps({"stem": "s", "matcher": "romav1_raw"}) + "\n")
    with pytest.raises(SystemExit, match="matcher"):
        cam.main(["--cache", "c", "--head", "x=h.pt", "--out", "o", "--device", "cpu"])


# CPU: tripod dump
class _StubProducer:
    """match(PIL, PIL, device) -> a v1-layout (warp, cert); raises on call number fail_on."""

    def __init__(self, fail_on: int | None = None) -> None:
        self.calls, self.fail_on = 0, fail_on

    def match(self, im_a, im_b, device=None):
        self.calls += 1
        if self.fail_on == self.calls:
            raise RuntimeError("worker died")
        g = bridge.normalized_grid(G, G)
        shift = 0.001 * self.calls
        warp = torch.cat((torch.cat((g, g + shift), -1), torch.cat((g - shift, g), -1)), dim=2)
        return warp, torch.ones(1, G, 2 * G)


def _tripod_tasks(tmp_path: Path, controls: list[dict]) -> list[dict]:
    from PIL import Image

    tasks = []
    for c in controls:
        paths = {}
        for side in ("in", "out"):
            paths[side] = tmp_path / f"{c['pair_id']}_{side}.png"
            Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(paths[side])
        tasks.append({"pair_id": c["pair_id"], "_in": paths["in"], "_out": paths["out"]})
    return tasks


def test_tripod_dump_build_resumes_after_a_crash_and_is_tag_bound(tmp_path, monkeypatch):
    controls = [{"pair_id": f"p{i}"} for i in range(3)]
    tasks = _tripod_tasks(tmp_path, controls)
    monkeypatch.setattr(common, "multilum_controls", lambda: tasks)
    dump = tmp_path / "dump"
    with pytest.raises(RuntimeError, match="worker died"):
        tracer.build_tripod_dump("romav1_raw", controls, dump, "cpu", _StubProducer(fail_on=2))
    assert (dump / "p0.npz").is_file()
    # an npz without its median (crash between the two writes) must not break reruns
    maps = {k: np.zeros((G, G, 2) if k.startswith("disp") else (G, G)) for k in M.MAP_KEYS}
    M.write_dump(dump / "p1.npz", maps)
    prod = _StubProducer()
    med = tracer.build_tripod_dump("romav1_raw", controls, dump, "cpu", prod)
    assert sorted(med) == ["p0", "p1", "p2"]
    again = _StubProducer()
    assert tracer.build_tripod_dump("romav1_raw", controls, dump, "cpu", again) == med
    assert again.calls == 0
    with pytest.raises(ValueError, match="matcher"):  # the folder belongs to its tag
        tracer.build_tripod_dump(M.V2_RAW_TAG, controls, dump, "cpu", again)


def test_v2_tripod_rows_carry_no_self_parity(tmp_path, monkeypatch):
    csvp = tmp_path / "d.csv"
    csvp.write_text("pair_id,pair_kind,scene,disp_med_conf\np0,real_real,s,0.01\n")
    cols = dict.fromkeys(tracer.COLS, 0.0)
    cols.update(coverage_ab=1.0, coverage_ba=1.0)
    res = types.SimpleNamespace(as_dict=lambda: cols, **cols)
    monkeypatch.setattr(tracer, "score_maps", lambda *a, **k: res)
    monkeypatch.setattr(tracer, "load_dump", lambda p: {})
    v2 = tracer.score_tripods(None, csvp, tmp_path, "cpu", parity_csv=False)
    v1 = tracer.score_tripods(None, csvp, tmp_path, "cpu")
    assert v2[0]["probe_median_refpx"] is None
    assert v1[0]["probe_median_refpx"] == pytest.approx(0.01 * 256)
