"""Real camera pairs as a scorer source: depth-tested truth and its targets.

Spec test point 2 on a synthetic depth scene whose answer is known by construction.
The frame is 560 x 560 with focal 560 px, so native pixel (i, j) is grid cell (i, j)
and every expected target is a plain array slice.

The scene, seen by A: a background plane at depth 4, a foreground square at depth 2
and a small patch at depth 32 / 8.2. Camera B is A moved sideways by TX, so content at
depth z moves F * TX / z px to the right: background 8 px, square 16 px, patch 8.2 px.
The best-fit homography is the background's 8 px shift. What each cell must get:

* square: residual 8 px = 7.3 ref-px -> violated (parallax), both directions
* patch: residual 0.2 px = 0.18 ref-px -> no loss (the band below 0.25 ref-px)
* A->B, the 8 background columns right of the square: they land behind B's square
  -> occluded -> violated
* B->A, the 8 background columns left of B's square: their origin in A is behind
  A's square -> disoccluded -> violated
* the 8 columns that the whole-picture shift carries out of the other frame (A's
  right edge, B's left edge) -> no loss
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gconbench.scorer.builder import Base, build_example, get_recipe
from gconbench.scorer.builder.camera import (
    MIXED,
    OCCLUDED,
    OUT_OF_FRAME,
    UNKNOWN_A,
    UNKNOWN_B,
    VISIBLE,
    DepthView,
    camera_truth,
    direction_strata,
)
from gconbench.scorer.builder.targets import direction_target
from gconbench.scorer.grid import GRID, REFPX, cell_centers, in_frame
from gconbench.scorer.homography import apply_homography

N = GRID
F = 560.0
K = np.array([[F, 0.0, N / 2], [0.0, F, N / 2], [0.0, 0.0, 1.0]])
Z_BG, Z_FG = 4.0, 2.0
TX = 8.0 * Z_BG / F  # background moves 8 px
D_BG, D_FG, D_PATCH = 8, 16, 8.2
Z_PATCH = F * TX / D_PATCH
Y0, X0, S = 252, 200, 56  # the square: rows Y0..Y0+S, cols X0..X0+S
Y1, X1, S1 = 60, 380, 40  # the patch


def _pose(r: np.ndarray | None = None, t: tuple[float, float, float] = (0, 0, 0)) -> np.ndarray:
    out = np.eye(4)
    if r is not None:
        out[:3, :3] = r
    out[:3, 3] = t
    return out


def _sideways_scene() -> tuple[DepthView, DepthView, np.ndarray]:
    da = np.full((N, N), Z_BG)
    da[Y0 : Y0 + S, X0 : X0 + S] = Z_FG
    da[Y1 : Y1 + S1, X1 : X1 + S1] = Z_PATCH
    db = np.full((N, N), Z_BG)
    db[Y0 : Y0 + S, X0 + D_FG : X0 + S + D_FG] = Z_FG
    # B pixels whose centre c + 0.5 lies inside the patch's span [X1 + 8.2, X1 + S1 + 8.2)
    db[Y1 : Y1 + S1, X1 + 8 : X1 + S1 + 8] = Z_PATCH
    return DepthView(da, K), DepthView(db, K), _pose(t=(TX, 0.0, 0.0))


def _cols(c0: int, c1: int, r0: int = 0, r1: int = N) -> np.ndarray:
    m = np.zeros((N, N), dtype=bool)
    m[r0:r1, c0:c1] = True
    return m


SQUARE_A = _cols(X0, X0 + S, Y0, Y0 + S)
SQUARE_B = _cols(X0 + D_FG, X0 + S + D_FG, Y0, Y0 + S)
OCCLUDED_A = _cols(X0 + S, X0 + S + (D_FG - D_BG), Y0, Y0 + S)
DISOCCLUDED_B = _cols(X0 + D_BG, X0 + D_FG, Y0, Y0 + S)
PATCH_A = _cols(X1, X1 + S1, Y1, Y1 + S1)
PATCH_B = _cols(X1 + 8, X1 + S1 + 8, Y1, Y1 + S1)
LEAVES_A = _cols(N - D_BG, N)  # carried out of B's frame by the 8 px shift
LEAVES_B = _cols(0, D_BG)  # their origin lies left of A's frame


# the truth


def test_sideways_strata_and_correspondence_are_exact() -> None:
    va, vb, t = _sideways_scene()
    ct = camera_truth(va, vb, t)
    s_ab, s_ba = ct.strata_ab, ct.strata_ba
    assert np.array_equal(s_ab == OCCLUDED, OCCLUDED_A)
    assert np.array_equal(s_ab == OUT_OF_FRAME, LEAVES_A)
    assert np.array_equal(s_ab == VISIBLE, ~(OCCLUDED_A | LEAVES_A))
    assert np.array_equal(s_ba == OCCLUDED, DISOCCLUDED_B)
    assert np.array_equal(s_ba == OUT_OF_FRAME, LEAVES_B)
    assert np.array_equal(s_ba == VISIBLE, ~(DISOCCLUDED_B | LEAVES_B))

    c = cell_centers()
    shift_a = np.where(SQUARE_A, D_FG, np.where(PATCH_A, D_PATCH, D_BG)) * 2.0 / N
    vis = s_ab == VISIBLE
    m = ct.truth.match_ab
    assert np.allclose(m[vis, 0], c[vis, 0] + shift_a[vis], atol=1e-12)
    assert np.allclose(m[vis, 1], c[vis, 1], atol=1e-12)
    assert np.isnan(m[~vis]).all()
    shift_b = np.where(SQUARE_B, D_FG, np.where(PATCH_B, D_PATCH, D_BG)) * 2.0 / N
    vis_b = s_ba == VISIBLE
    assert np.allclose(ct.truth.match_ba[vis_b, 0], c[vis_b, 0] - shift_b[vis_b], atol=1e-12)
    assert ct.truth.unknown_ab is not None and not ct.truth.unknown_ab.any()


def test_sideways_targets_parallax_occlusion_band_and_frame() -> None:
    va, vb, t = _sideways_scene()
    ct = camera_truth(va, vb, t)
    tab = direction_target(ct.truth.match_ab, ct.truth.unknown_ab)
    tba = direction_target(ct.truth.match_ba, ct.truth.unknown_ba)

    expect_h = np.eye(3)
    expect_h[0, 2] = D_BG * 2.0 / N
    assert np.allclose(tab.homography, expect_h, atol=1e-9)
    assert np.allclose(tba.homography, np.linalg.inv(expect_h), atol=1e-9)

    assert np.array_equal(tab.violated, SQUARE_A | OCCLUDED_A)
    assert np.array_equal(tab.ignore, PATCH_A | LEAVES_A)
    assert np.array_equal(tba.violated, SQUARE_B | DISOCCLUDED_B)
    assert np.array_equal(tba.ignore, PATCH_B | LEAVES_B)

    # the square's parallax is 8 px = 7.31 ref-px, the patch's 0.2 px = 0.18 ref-px
    pred = apply_homography(tab.homography, cell_centers())
    res = np.linalg.norm(ct.truth.match_ab - pred, axis=-1) * REFPX
    assert np.allclose(res[SQUARE_A], 8 * 2 / N * REFPX)
    assert np.allclose(res[PATCH_A], 0.2 * 2 / N * REFPX)
    assert 0 < 0.2 * 2 / N * REFPX < 0.25


def test_pure_rotation_has_no_local_target_and_no_loss_where_content_leaves() -> None:
    """A camera that only turns sees no parallax: one homography (K R K^-1) explains
    the whole pair, so the local target is empty; cells it carries out of the other
    frame carry no loss."""
    a = np.deg2rad(3.0)
    r = np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
    da = np.full((N, N), Z_BG)
    # B's depth of the plane z_A = 4 along B's ray through each pixel centre
    u, v = np.meshgrid(np.arange(N) + 0.5, np.arange(N) + 0.5)
    rays_b = np.stack([(u - N / 2) / F, (v - N / 2) / F, np.ones_like(u)], axis=-1)
    db = Z_BG / (rays_b @ r)[..., 2]  # (R^T d_b)_z = (d_b^T R)_z
    ct = camera_truth(DepthView(da, K), DepthView(db, K), _pose(r))
    h = K @ r @ np.linalg.inv(K)
    for match, unknown, hh in (
        (ct.truth.match_ab, ct.truth.unknown_ab, h),
        (ct.truth.match_ba, ct.truth.unknown_ba, np.linalg.inv(h)),
    ):
        tgt = direction_target(match, unknown)
        assert not tgt.violated.any()
        # normalized homography of the pixel one: x_n = 2 u / N - 1
        a_n = np.array([[2.0 / N, 0, -1.0], [0, 2.0 / N, -1.0], [0, 0, 1.0]])
        hn = a_n @ hh @ np.linalg.inv(a_n)
        leaves = ~in_frame(apply_homography(hn, cell_centers()))
        assert leaves.sum() > 5000  # 3 degrees move about 29 columns out of the frame
        assert np.array_equal(tgt.ignore, leaves)


def test_unknown_depth_and_anonymised_pixels_carry_no_loss() -> None:
    va, vb, t = _sideways_scene()
    hole = _cols(100, 140, 400, 440)
    da = va.depth.copy()
    da[hole] = np.nan
    anon = _cols(300, 320, 420, 460)  # B pixels anonymised (valid = False)
    vb2 = DepthView(vb.depth, K, valid=~anon)
    ct = camera_truth(DepthView(da, K), vb2, t)
    # A->B: the hole is unknown in A; A cells landing on B's anonymised pixels too
    lands_on_anon = _cols(300 - D_BG, 320 - D_BG, 420, 460)
    assert np.array_equal(ct.strata_ab == UNKNOWN_A, hole)
    assert np.array_equal(ct.strata_ab == UNKNOWN_B, lands_on_anon)
    tab = direction_target(ct.truth.match_ab, ct.truth.unknown_ab)
    assert tab.ignore[hole].all() and tab.ignore[lands_on_anon].all()
    assert not tab.violated[hole | lands_on_anon].any()
    # B->A: B's anonymised pixels are unknown in B; B cells whose origin is A's hole too
    origin_in_hole = _cols(100 + D_BG, 140 + D_BG, 400, 440)
    assert np.array_equal(ct.strata_ba == UNKNOWN_A, anon)
    assert np.array_equal(ct.strata_ba == UNKNOWN_B, origin_in_hole)
    tba = direction_target(ct.truth.match_ba, ct.truth.unknown_ba)
    assert tba.ignore[anon | origin_in_hole].all()


# the depth test at an edge


def _one_point(u_land: float, z_point: float, depth_b: np.ndarray) -> int:
    """Stratum of one A point (cell centre of a 1-px-per-cell frame) that projects to
    column ``u_land`` of B's row 0 at depth ``z_point``. B is A moved sideways."""
    w = depth_b.shape[1]
    kk = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    da = np.full((1, w), z_point)
    t = _pose(t=((u_land - 0.5) * z_point, 0.0, 0.0))  # column 0's centre moves to u_land
    strata, _ = direction_strata(DepthView(da, kk), DepthView(depth_b, kk), t, grid=(1, w))
    return int(strata[0, 0])


def test_depth_test_reads_every_pixel_around_the_landing_point() -> None:
    """B's row: foreground (depth 2) on columns 0..4, background (depth 4) from column 5;
    the edge sits at u = 5. A landing point between two pixel centres reads both."""
    row = np.array([[2.0] * 5 + [4.0] * 5])
    # deep inside the foreground: a background point is hidden
    assert _one_point(2.5, 4.0, row) == OCCLUDED
    assert _one_point(2.5, 2.0, row) == VISIBLE
    # exactly on the last foreground pixel centre: only that pixel counts, also when
    # float noise in the projection puts the point a hair beside it
    assert _one_point(4.5, 4.0, row) == OCCLUDED
    assert _one_point(4.5 + 1e-9, 4.0, row) == OCCLUDED
    # between the last foreground and the first background centre, a background point
    # agrees with one pixel and lies behind the other: whether the edge hides it is decided
    # below the pixel, so no loss (neither a rounding sliver nor a trimmed occlusion)
    assert _one_point(4.8, 4.0, row) == MIXED
    # a foreground point there agrees with one pixel and lies in front of the other: it is
    # the silhouette, seen
    assert _one_point(4.8, 2.0, row) == VISIBLE
    # in front of every surface B sees there: no occlusion explains it, no loss
    assert _one_point(7.5, 2.0, row) == MIXED
    # between a pixel the point is behind and one it is in front of: no loss
    assert _one_point(4.8, 3.0, row) == MIXED
    # a pixel without depth next to the landing point: unknown
    holed = row.copy()
    holed[0, 6] = np.nan
    assert _one_point(6.2, 4.0, holed) == UNKNOWN_B


# builder and recipe


class _CameraSource:
    dataset = "scannetpp"

    def items(self) -> list[str]:
        return ["sc1/a/b"]

    def scene_of(self, item: str) -> str:
        return item.split("/")[0]

    def load(self, item: str) -> Base:
        va, vb, t = _sideways_scene()
        ct = camera_truth(va, vb, t)
        rng = np.random.default_rng(0)
        img = rng.integers(0, 256, (N, N, 3), dtype=np.uint8)
        return Base(
            dataset=self.dataset,
            scene=self.scene_of(item),
            item=item,
            image_a=img,
            image_b=img[:, ::-1].copy(),
            truth=ct.truth,
            meta=ct.fractions(),
            arrays={"strata_ab": ct.strata_ab, "strata_ba": ct.strata_ba},
        )


def _exclusions(tmp_path: Path, scenes: list[str]) -> Path:
    p = tmp_path / "exclusions.json"
    entries = [{"scene": s, "reason": "test", "date": "2026-10-15"} for s in scenes]
    p.write_text(json.dumps({"scannetpp": entries, "megadepth": entries}), encoding="utf-8")
    return p


def test_camera_recipe_builds_the_targets_of_its_truth(tmp_path: Path) -> None:
    ex = build_example(_CameraSource(), "sc1/a/b", "camera", exclusions=_exclusions(tmp_path, []))
    assert ex.violation is None and get_recipe("camera").violation is None
    assert np.array_equal(ex.target_ab.violated, SQUARE_A | OCCLUDED_A)
    assert np.array_equal(ex.target_ba.violated, SQUARE_B | DISOCCLUDED_B)
    assert np.array_equal(ex.target_ab.ignore, PATCH_A | LEAVES_A)
    assert np.array_equal(ex.image_b, _CameraSource().load("sc1/a/b").image_b)
    assert ex.meta["occ_ab"] == pytest.approx(OCCLUDED_A.mean())
    assert ex.meta["oof_ba"] == pytest.approx(LEAVES_B.mean())
    assert np.array_equal(ex.meta_arrays["strata_ab"] == OCCLUDED, OCCLUDED_A)


def test_measured_band_preserved_makes_the_patch_preserved(tmp_path: Path) -> None:
    """Camera truth is measured; with measured_band="preserved" the patch
    (0.18 ref-px of parallax, inside the band) is preserved instead of no loss, and
    nothing else changes."""
    ex_in = _exclusions(tmp_path, [])
    default = build_example(_CameraSource(), "sc1/a/b", "camera", exclusions=ex_in)
    ex = build_example(
        _CameraSource(), "sc1/a/b", "camera", exclusions=ex_in, measured_band="preserved"
    )
    assert ex.truth.measured and default.truth.measured
    assert ex.key == default.key
    for d, patch, leaves in (("ab", PATCH_A, LEAVES_A), ("ba", PATCH_B, LEAVES_B)):
        t, t0 = getattr(ex, f"target_{d}"), getattr(default, f"target_{d}")
        assert np.array_equal(t.violated, t0.violated)
        assert np.array_equal(t.ignore, leaves)
        assert (t.as_uint8()[patch] == 0).all()
    with pytest.raises(ValueError, match="measured_band"):
        build_example(_CameraSource(), "sc1/a/b", "camera", exclusions=ex_in, measured_band="x")


def test_camera_pair_of_an_excluded_scene_is_refused(tmp_path: Path) -> None:
    from gconbench.scorer.builder import ExcludedSceneError

    with pytest.raises(ExcludedSceneError):
        build_example(
            _CameraSource(), "sc1/a/b", "camera", exclusions=_exclusions(tmp_path, ["sc1"])
        )


# sources


def _scannetpp_tree(root: Path, scenes: list[str]) -> None:
    """A pair index per scene, as scripts/training/scannetpp_prep.py writes it."""
    for s in scenes:
        d = root / "scannetpp" / "_train_cache" / s
        d.mkdir(parents=True)
        np.savez(
            d / "index.npz",
            names=np.array(["DSC1.JPG", "DSC2.JPG", "DSC3.JPG"]),
            pairs=np.array([[0, 1, 0.6, 40.0], [1, 2, 0.5, 60.0]]),
        )


def test_scannetpp_splits_keep_dev_and_val_out_of_training(tmp_path: Path) -> None:
    from gconbench.scorer.builder.sources import scannetpp as sp

    dev = ["d1", "d2"]
    train_cfg = ["d1", "d2", "t1", "t2", "t3", "v1"]
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"train": train_cfg, "historical_dev": dev}), encoding="utf-8")
    _scannetpp_tree(tmp_path, train_cfg)
    excl = _exclusions(tmp_path, ["t3"])
    kw = dict(data_root=tmp_path, config_path=cfg, exclusions=excl, val_scenes=("v1",))
    train = sp.ScanNetPPSource(split="train", **kw)
    assert train.scenes == ["t1", "t2"] and train.removed == ["t3"]
    assert train.items() == [
        "t1/DSC1.JPG/DSC2.JPG",
        "t1/DSC2.JPG/DSC3.JPG",
        "t2/DSC1.JPG/DSC2.JPG",
        "t2/DSC2.JPG/DSC3.JPG",
    ]
    assert sp.ScanNetPPSource(split="val", **kw).scenes == ["v1"]
    with pytest.raises(ValueError, match="DEV"):
        sp.ScanNetPPSource(split="train", **dict(kw, val_scenes=("d1",)))


def test_scannetpp_dev_split_reads_the_dev_ladder(tmp_path: Path) -> None:
    from gconbench.scorer.builder.sources import scannetpp as sp

    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"train": ["d1", "t1"], "historical_dev": ["d1"]}), encoding="utf-8")
    man = tmp_path / "manifest.jsonl"
    rows = [
        {"pair_id": "p1", "provenance": {"scene": "d1", "frame_a": "A.JPG", "frame_b": "A.JPG"}},
        {"pair_id": "p2", "provenance": {"scene": "d1", "frame_a": "A.JPG", "frame_b": "B.JPG"}},
    ]
    man.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    src = sp.ScanNetPPSource(
        split="dev",
        data_root=tmp_path,
        config_path=cfg,
        exclusions=_exclusions(tmp_path, []),
        dev_manifest=man,
    )
    assert src.items() == ["p1", "p2"]
    assert src.scene_of("p2") == "d1"
    assert src.frames_of("p2") == ("d1", "A.JPG", "B.JPG")
    with pytest.raises(ValueError, match="not a DEV scene"):
        rows.append(
            {"pair_id": "p3", "provenance": {"scene": "t1", "frame_a": "A", "frame_b": "B"}}
        )
        man.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        sp.ScanNetPPSource(
            split="dev",
            data_root=tmp_path,
            config_path=cfg,
            exclusions=_exclusions(tmp_path, []),
            dev_manifest=man,
        )


def _megadepth_tree(root: Path, scenes: list[str]) -> None:
    """A scene info per scene as romatch reads it, with files for 3 of 4 images."""
    md = root / "megadepth"
    (md / "prep_scene_info").mkdir(parents=True)
    for s in scenes:
        ims = [f"Undistorted_SfM/{s}/images/{i}.jpg" for i in range(4)]
        dps = [f"phoenix/{s}/depths/{i}.h5" for i in range(4)]
        for p in ims[:3] + dps[:3]:
            (md / p).parent.mkdir(parents=True, exist_ok=True)
            (md / p).write_bytes(b"")
        info = {
            "image_paths": ims,
            "depth_paths": dps,
            "intrinsics": [np.eye(3)] * 4,
            "poses": np.stack([np.eye(4)] * 4),
            "pairs": np.array([[0, 1], [0, 2], [1, 2], [2, 3], [0, 3]]),
            "overlaps": np.array([0.5, 0.2, 0.9, 0.6, 0.7]),
        }
        np.save(md / "prep_scene_info" / f"{s}.npy", info, allow_pickle=True)


def test_megadepth_splits_band_and_missing_files(tmp_path: Path) -> None:
    from gconbench.scorer.builder.sources import megadepth as md

    _megadepth_tree(tmp_path, ["0001", "0002", "0003", "5006"])
    kw = dict(data_root=tmp_path, exclusions=_exclusions(tmp_path, ["0002"]), val_scenes=("5006",))
    train = md.MegaDepthSource(split="train", **kw)
    assert train.scenes == ["0001", "0003"] and train.removed == ["0002"]
    # overlap band [0.35, 1]: pairs (0,1) and (1,2); (2,3) and (0,3) need image 3, absent
    assert train.items() == ["0001/0/1", "0001/1/2", "0003/0/1", "0003/1/2"]
    assert md.MegaDepthSource(split="val", **kw).scenes == ["5006"]


# plans


class _ManyScenes:
    dataset = "scannetpp"

    def items(self) -> list[str]:
        return [f"s{k}/{i}/{i + 1}" for k in range(5) for i in range(4)]

    def scene_of(self, item: str) -> str:
        return item.split("/")[0]


def test_camera_plan_is_drawn_like_train_plan_and_grouped_by_scene() -> None:
    from gconbench.scorer.plans import camera_plan, every_item_plan, train_plan

    src = _ManyScenes()
    plan = camera_plan(src, 30, seed=3)
    assert plan == camera_plan(src, 30, seed=3)
    drawn = train_plan(src, {"camera": 30}, seed=3)
    key = lambda e: (e["item"], e["seed"])  # noqa: E731
    assert sorted(map(key, plan)) == sorted(map(key, drawn))
    scenes = [src.scene_of(e["item"]) for e in plan]
    assert scenes == sorted(scenes)
    assert all(e["recipe"] == "camera" and e["params"] == {} for e in plan)
    every = every_item_plan(src)
    assert [e["item"] for e in every] == src.items()


def test_camera_sources_refuse_a_scene_of_another_split(tmp_path: Path) -> None:
    """A DEV or val scene is not on the exclusion list, so the source itself refuses it
    before any depth is read."""
    from gconbench.scorer.builder.sources import megadepth as md
    from gconbench.scorer.builder.sources import scannetpp as sp

    cfg = tmp_path / "cfg.json"
    cfg.write_text(
        json.dumps({"train": ["d1", "t1", "v1"], "historical_dev": ["d1"]}), encoding="utf-8"
    )
    _scannetpp_tree(tmp_path, ["d1", "t1", "v1"])
    excl = _exclusions(tmp_path, [])
    train = sp.ScanNetPPSource(
        split="train", data_root=tmp_path, config_path=cfg, exclusions=excl, val_scenes=("v1",)
    )
    for item in ("d1/DSC1.JPG/DSC2.JPG", "v1/DSC1.JPG/DSC2.JPG"):
        with pytest.raises(ValueError, match="not in the train split"):
            build_example(train, item, "camera", exclusions=excl)
    _megadepth_tree(tmp_path, ["0001", "5006"])
    md_train = md.MegaDepthSource(
        split="train", data_root=tmp_path, exclusions=excl, val_scenes=("5006",)
    )
    with pytest.raises(ValueError, match="not in the train split"):
        build_example(md_train, "5006/0/1", "camera", exclusions=excl)


def test_cache_cli_refuses_camera_training_on_dev() -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import scorer_build_cache as cli

    with pytest.raises(SystemExit, match="not 'dev'"):
        cli.main(
            ["--plan", "train_camera", "--source", "scannetpp", "--split", "dev", "--out", "x"]
        )


def test_cache_cli_never_resumes_under_the_other_band_rule(tmp_path: Path) -> None:
    """A cache's targets follow one band rule; resuming it under the other
    (or under another plan) is refused, a cache from before the switch counts as no_loss."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
    import scorer_build_cache as cli

    plan = [{"item": "s/a/b", "recipe": "camera", "seed": 0, "params": {}}]
    p = tmp_path / "plan.json"
    cli.check_resume(p, plan, "preserved")  # no cache yet
    p.write_text(json.dumps({"args": {"plan": "train_camera"}, "plan": plan}))
    cli.check_resume(p, plan, "no_loss")
    with pytest.raises(SystemExit, match="measured-band"):
        cli.check_resume(p, plan, "preserved")
    with pytest.raises(SystemExit, match="different plan"):
        cli.check_resume(p, plan + plan, "no_loss")
