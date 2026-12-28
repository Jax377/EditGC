"""Multilum camera drift relabelled as flow.

Five multilum train scenes were excluded because the camera drifts 2 to 4 px across
illuminations (audit 2026-10-11, G5), which breaks the zero-motion label. The fit
tool (scripts/gt_audit/multilum_drift_fit.py) fits one offset per illumination from
pairwise SIFT translations, validates it against held-out SIFT pairs and a
second-motion check, and writes configs/multilum_drift.json. The two multilum
cells read it: mm_zero labels the pair with the drift instead of the identity, the
homography cell samples the relit source at the drifted position so its label stays
the homography. A scene that does not validate stays excluded. CPU only.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
sys.path.insert(0, str(ROOT / "external" / "clones" / "roma_v1"))

torch = pytest.importorskip("torch", reason="torch not installed")
cv2 = pytest.importorskip("cv2", reason="opencv not installed")
pytest.importorskip("romatch", reason="romatch not installed")
pytest.importorskip("h5py", reason="h5py not installed")

import extra_cells as ec  # noqa: E402
import label_fixes as lf  # noqa: E402
import multilum_drift as md  # noqa: E402
from romatch.utils.utils import get_gt_warp  # noqa: E402

v1 = pytest.importorskip("train_geowarp", reason="trainer needs the patched RoMa clone")

NW, NH = 480, 320  # native fixture size (aspect 3:2 like the 1500 x 1000 mip2 frames)


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def reg():
    return _load(
        "multilum_drift_registration_under_test", "scripts/gt_audit/multilum_drift_registration.py"
    )


@pytest.fixture(scope="module")
def fit():
    path = ROOT / "scripts" / "gt_audit" / "multilum_drift_fit.py"
    spec = importlib.util.spec_from_file_location("multilum_drift_fit_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _base(seed: int = 0, w: int = NW + 40, h: int = NH + 40) -> np.ndarray:
    """A SIFT-friendly gray texture: blurred noise plus random rectangles and discs."""
    rng = np.random.default_rng(seed)
    img = cv2.GaussianBlur(rng.uniform(0, 255, (h, w)).astype(np.float32), (0, 0), 2.0)
    for _ in range(120):
        x, y = int(rng.integers(0, w - 20)), int(rng.integers(0, h - 20))
        val = float(rng.uniform(0, 255))
        if rng.random() < 0.5:
            cv2.rectangle(
                img, (x, y), (x + int(rng.integers(6, 30)), y + int(rng.integers(6, 30))), val, -1
            )
        else:
            cv2.circle(img, (x, y), int(rng.integers(3, 14)), val, -1)
    return img


def _shifted(base: np.ndarray, dx: float, dy: float) -> np.ndarray:
    """The NW x NH view of base whose content moved by (+dx, +dy) px."""
    m = np.array([[1, 0, dx - 20], [0, 1, dy - 20]], np.float32)
    return cv2.warpAffine(
        base, m, (NW, NH), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REFLECT
    )


def _relit(img: np.ndarray, k: int) -> np.ndarray:
    gain, gamma = 0.7 + 0.05 * k, 0.85 + 0.03 * k
    return np.clip(255.0 * (np.clip(img, 0, 255) / 255.0) ** gamma * gain, 0, 255)


TRUE_DRIFT = [(-0.18 * k, -0.08 * k) for k in range(12)]  # monotone, 2 px by k = 11


def _scene(local_motion: bool = False, seed: int = 0) -> list[np.ndarray]:
    base = _base(seed)
    out = []
    for k, (dx, dy) in enumerate(TRUE_DRIFT):
        img = _shifted(base, dx, dy)
        if local_motion and k >= 6:  # an object in the left half moves by 3 px from k = 6 on
            moved = _shifted(base, dx + 3.0, dy + 2.0)
            img[:, : NW // 2] = moved[:, : NW // 2]
        out.append(_relit(img, k))
    return out


def test_the_fit_recovers_a_global_drift_and_validates(fit):
    imgs = _scene()
    res = fit.fit_scene(imgs, [f"dir_{k}_mip2.jpg" for k in range(len(imgs))])
    assert res["verdict"] == "relabel", res["validation"]
    off = res["offsets_px"]
    for k, (dx, dy) in enumerate(TRUE_DRIFT):
        got = np.subtract(off[f"dir_{k}_mip2.jpg"], off["dir_0_mip2.jpg"])
        assert np.hypot(*(got - (dx, dy))) < 0.1, (k, got)
    v = res["validation"]
    assert v["cv_p95_px"] <= fit.CV_P95_MAX and v["two_mode_frac"] <= fit.TWO_MODE_MAX


def test_a_scene_with_local_motion_does_not_validate(fit):
    imgs = _scene(local_motion=True)
    res = fit.fit_scene(imgs, [f"dir_{k}_mip2.jpg" for k in range(len(imgs))])
    assert res["verdict"] == "exclude"
    assert res["validation"]["two_mode_frac"] > fit.TWO_MODE_MAX


# the loaders
LOADER_DRIFT = [(-1.5 * k, -0.8 * k) for k in range(4)]  # 4.5 px by k = 3: easy to see
R = 64


def _write_scene(root: Path, name: str, imgs: list[np.ndarray]) -> None:
    d = root / name
    d.mkdir(parents=True)
    for k, g in enumerate(imgs):
        rgb = np.repeat(np.clip(g, 0, 255).astype(np.uint8)[..., None], 3, -1)
        Image.fromarray(rgb).save(d / f"dir_{k}_mip2.jpg", quality=98)


@pytest.fixture(scope="module")
def mm_root(tmp_path_factory) -> tuple[Path, Path, Path, Path]:
    """(data root, exclusions json, no-exclusions json, drift json): 'drifty' is excluded
    for drift and has a validated drift entry, 'still' is a normal scene."""
    root = tmp_path_factory.mktemp("mm_drift")
    base = _base(3)
    _write_scene(
        root,
        "drifty",
        [_relit(_shifted(base, dx, dy), k) for k, (dx, dy) in enumerate(LOADER_DRIFT)],
    )
    _write_scene(root, "still", [_relit(_shifted(_base(4), 0, 0), k) for k in range(3)])
    exc = root / "exclusions.json"
    exc.write_text(
        json.dumps({"multilum": [{"scene": "drifty", "reason": "drift G5", "date": "2026-10-12"}]})
    )
    none = root / "no_exclusions.json"
    none.write_text(json.dumps({"multilum": []}))
    drift = root / "drift.json"
    offsets = {f"dir_{k}_mip2.jpg": list(LOADER_DRIFT[k]) for k in range(4)}
    drift.write_text(
        json.dumps(
            {
                "scenes": {
                    "drifty": {
                        "verdict": "relabel",
                        "replaces_exclusion": "drift G5",
                        "native_wh": [NW, NH],
                        "offsets_px": offsets,
                    },
                    "other": {"verdict": "exclude", "native_wh": [NW, NH], "offsets_px": {}},
                }
            }
        )
    )
    return root, exc, none, drift


def _label_px(item: dict, h: int, w: int) -> tuple[torch.Tensor, torch.Tensor]:
    x2, p = get_gt_warp(
        item["im_A_depth"][None], item["im_B_depth"][None], item["T_1to2"][None],
        item["K1"][None], item["K2"][None], H=h, W=w,
    )  # fmt: skip
    return (x2[0] + 1) * torch.tensor([w / 2, h / 2]), p[0] > 0


def _grid(h: int, w: int) -> torch.Tensor:
    gy, gx = torch.meshgrid(torch.arange(h) + 0.5, torch.arange(w) + 0.5, indexing="ij")
    return torch.stack([gx, gy], -1).double()


def _files(item: dict, tag: str) -> tuple[int, int]:
    """Illumination indices of an item from its identifiers ('{scene}_{file}_{tag}')."""
    f = [
        item[k].split("_", 1)[1].rsplit(f"_{tag}", 1)[0]
        for k in ("im_A_identifier", "im_B_identifier")
    ]
    return int(f[0].split("_")[1]), int(f[1].split("_")[1])


def test_drift_labels_readmit_only_validated_scenes_and_change_no_other(mm_root):
    root, exc, _, drift = mm_root
    d = md.load_drift(drift)
    assert set(d) == {"drifty"}  # an "exclude" verdict is not a drift label
    plain = ec.MultilumZeroMotion(root, ["drifty", "still"], ht=R, wt=R, exclusions=exc)
    assert plain.scenes == ["still"]
    both = ec.MultilumZeroMotion(root, ["drifty", "still"], ht=R, wt=R, exclusions=exc, drift=d)
    assert both.scenes == ["drifty", "still"]
    one = ec.MultilumZeroMotion(root, ["still"], ht=R, wt=R, exclusions=exc, drift=d)
    for i in range(one.pairs_per_scene):  # a scene without drift labels: bit-identical items
        a, b = plain[i], one[i]
        for k in ("im_A", "im_B", "im_A_depth", "im_B_depth", "T_1to2", "K1", "nomatch_B"):
            assert torch.equal(a[k], b[k]), (i, k)


def test_a_drift_label_never_readmits_a_scene_excluded_for_another_reason(mm_root, tmp_path):
    # e.g. a test slice of the shared split: only the exclusion the fit replaced may go
    root, _, _, drift = mm_root
    other = tmp_path / "exclusions.json"
    other.write_text(
        json.dumps(
            {"multilum": [{"scene": "drifty", "reason": "test slice", "date": "2026-10-14"}]}
        )
    )
    with pytest.raises(ValueError, match="test slice"):
        ec.MultilumZeroMotion(
            root, ["drifty"], ht=R, wt=R, exclusions=other, drift=md.load_drift(drift)
        )


def test_mm_zero_labels_a_drift_scene_with_its_measured_drift(mm_root):
    root, exc, _, drift = mm_root
    ds = ec.MultilumZeroMotion(
        root, ["drifty"], ht=R, wt=R, exclusions=exc, drift=md.load_drift(drift), paste_p=0.0
    )
    seen = set()
    for i in range(ds.pairs_per_scene):
        item = lf.rescale_item(ds[i])
        ka, kb = _files(item, "zero")
        seen.add((ka, kb))
        want = np.subtract(LOADER_DRIFT[kb], LOADER_DRIFT[ka]) * (R / NW, R / NH)
        xy, valid = _label_px(item, R, R)
        err = (xy - _grid(R, R) - torch.tensor(want)).norm(dim=-1)[valid]
        assert valid.sum() > 0.8 * R * R and err.max() < 1e-3, (ka, kb)
    assert len(seen) > 3  # several different pairs were checked


def test_the_homography_cell_samples_the_relit_source_at_its_drift(mm_root, reg):
    root, exc, none, drift = mm_root
    h, w = 240, 360
    kw = dict(ht=h, wt=w, paste_p=0.0, relight_p=1.0)
    fixed = ec.HomographyPlanarPairs(
        root, ["drifty"], exclusions=exc, drift=md.load_drift(drift), **kw
    )
    before = ec.HomographyPlanarPairs(root, ["drifty"], exclusions=none, **kw)  # the old cell
    z_fixed, z_before = [], []
    for i in range(fixed.pairs_per_scene):
        it, it0 = fixed[i], before[i]
        assert it["im_A_identifier"] == it0["im_A_identifier"]
        assert torch.equal(it["T_1to2"], it0["T_1to2"])  # same draws: the label is untouched
        ka, kb = _files(it, "homog")
        if np.hypot(*np.subtract(LOADER_DRIFT[kb], LOADER_DRIFT[ka])) < 3:
            continue
        z_fixed.append(reg.zncc_along_label(lf.rescale_item(it), h, w))
        z_before.append(reg.zncc_along_label(lf.rescale_item(it0), h, w))
    assert len(z_fixed) >= 3
    # registered: about 0.85 (bilinear resampling and the relit gamma cap it); before: ~0
    assert min(z_fixed) > 0.75 and max(z_before) < min(z_fixed) - 0.3, (z_fixed, z_before)


def test_the_trainer_flag_and_its_legacy_value():
    v2 = pytest.importorskip("train_geowarp_v2", reason="trainer needs the patched RoMa clone")
    # v2 takes the mode from its recipe; the round-1 recipe has the fix
    v2_argv = ["--recipe", str(ROOT / "configs" / "recipes" / "v2_round1_current.json")]
    v2_argv += ["--run-id", "t", "--seed", "0"]
    assert v1.parse_args([]).multilum_drift == v2.parse_args(v2_argv).multilum_drift == "relabel"
    assert lf.LEGACY["multilum_drift"] == "exclude"
    names = {p.name for p in v1.run_code_files(ROOT / "configs")}
    assert "multilum_drift.json" in names
    assert md.load_drift(None) == md.load_drift(md.DRIFT_CONFIG)  # default = the repo config


def test_an_override_keeps_a_validated_scene_out_and_records_why(fit):
    # kingston_storage8 passed the pre-registered rule narrowly; a static second mode in
    # the pairs across its step and no registration gain kept it out
    verdict, why = fit.final_verdict("kingston_storage8", "relabel")
    assert verdict == "exclude" and "second" in why
    assert fit.final_verdict("elm_basebath3", "relabel") == ("relabel", None)
    assert fit.final_verdict("elm_storage21", "exclude") == ("exclude", None)
    cfg = json.loads(md.DRIFT_CONFIG.read_text(encoding="utf-8"))["scenes"]["kingston_storage8"]
    assert (cfg["verdict"], cfg["rule_verdict"]) == ("exclude", "relabel") and cfg["override"]
    assert "kingston_storage8" not in md.load_drift()


def test_the_registration_check_reports_the_gain_of_a_drift_label(mm_root, reg):
    # the evidence behind a verdict: relit homography items registered to their label with
    # the drift (fixed) and without it (before), from the config entry whatever its verdict
    root, _, _, drift = mm_root
    entry = json.loads(drift.read_text(encoding="utf-8"))["scenes"]["drifty"]
    r = reg.registration(root, "drifty", entry, min_shift_px=0.7, ht=240, wt=360)
    assert r["n_items"] >= 3 and r["fixed_better"] == r["n_items"]
    assert r["zncc_fixed_mean"] > r["zncc_before_mean"] + 0.3


def test_the_fit_records_the_second_mode_and_writes_lf(fit, tmp_path):
    imgs = _scene(local_motion=True)
    rows = fit.fit_scene(imgs, [f"dir_{k}_mip2.jpg" for k in range(len(imgs))])["pairs"]
    two = [r for r in rows if r["two_mode"]]
    assert two and all(abs(r["dx2"] - r["dx"]) + abs(r["dy2"] - r["dy"]) >= 1.0 for r in two)
    out = tmp_path / "x.json"
    fit.write_json(out, {"a": [1, 2]})
    assert b"\r\n" not in out.read_bytes()
