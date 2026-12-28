"""Hypersim pair dataset in RoMa v1's training batch contract.

Emits dicts {im_A, im_B, im_A_depth, im_B_depth, K1, K2, T_1to2} exactly like
romatch's MegadepthScene, from native Hypersim renders (both images real, labels
from GT depth+pose; no splatting anywhere).

Cells:
  native            strided trajectory frame pairs (large real motion)
  zero_appearance   same frame twice, one side intrinsically rebuilt -> GT = identity
  crossed           native pair + intrinsic rebuild on one side (appearance x motion)

Self-contained on purpose: the WSL training env only needs romatch + h5py + numpy.
The IO helpers mirror src/gconbench/data/adapters/{hypersim,_gt_io}.py; parity is
pinned by tests/unit/test_training_pairs.py in the main venv. Four deliberate
divergences since the ground-truth audit: the adapters mask ``semantic == -1`` depth to NaN, this loader keeps
it (see ``_depth_z``); pairs touching a non-orthonormal keyframe are dropped from
the index (``corrupt_keyframes``; the adapters check only the determinant); the
labels use each scene's REAL camera from configs/hypersim_cameras.json
(``scene_camera``: the adapters still assume the default 60-degree pinhole); and
the K handed to romatch is in the half-integer convention (cx = W/2 for the
default lens) while ``_intrinsics`` keeps the integer-index (W-1)/2 for callers
that index arrays.
"""

from __future__ import annotations

import json
import random
import warnings
from pathlib import Path

import h5py
import numpy as np
import torch
from depth_resize import (
    LOADER_DEFAULT,
    MASK_RESIZE_DEFAULT,
    check_mask_mode,
    check_mode,
    depth_tuple_ops,
    resize_nomatch_mask,
)
from romatch.utils import get_tuple_transform_ops
from sampling import item_rng, paste_foreign, split_key
from training_exclusions import load_exclusions, log_removed

# ---- Hypersim IO (mirrors gconbench adapters; keep in sync, see module docstring) ----

_FOV_X = np.pi / 3.0  # Hypersim default horizontal FoV (60 deg)


def _h5(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return np.array(f["dataset"])


def _intrinsics(width: int, height: int):
    fx = (width / 2.0) / np.tan(_FOV_X / 2.0)
    return fx, fx, (width - 1) / 2.0, (height - 1) / 2.0  # square px, pixel-center cx/cy


def _meters_per_asset_unit(scene_dir: Path) -> float:
    p = scene_dir / "_detail" / "metadata_scene.csv"
    for line in p.read_text(encoding="utf-8").splitlines():
        if "meters_per_asset_unit" in line:
            return float(line.split(",")[-1])
    raise ValueError(f"meters_per_asset_unit not found in {p}")


def corrupt_keyframes(orientations: np.ndarray, tol: float = 1e-3) -> set[int]:
    """Indices of keyframe orientations that are not rotations (max|O O^T - I| > tol).

    Hypersim ships 24 of 175 downloaded cameras with a corrupt keyframe 0: uniformly
    scaled copies of a rotation (det 16.78, 227, 2e6, 0.125) and mildly anisotropic
    matrices (det within 1e-3 of 1, orthonormality error 0.006 to 0.039). The eval
    adapter's det-only check catches the first kind; this loader had no check and
    put the raw matrix into T_1to2, so romatch's depth-consistency gate told the loss
    that pairs (0,1) and (0,2) of those cameras had no counterpart on 44 to 98 % of
    a matchable frame (20 of 22,457 index pairs; audit 2026-10-11). Those pairs are
    dropped from the index rather than repaired: polar normalisation recovers the
    render only for the uniformly scaled cases.
    """
    o = np.asarray(orientations, dtype=np.float64)
    err = np.abs(o @ o.transpose(0, 2, 1) - np.eye(3)).max(axis=(1, 2))
    return {int(i) for i in np.where(err > tol)[0]}


def _world_to_cam_opencv(orientation: np.ndarray, position: np.ndarray, mpu: float) -> np.ndarray:
    r_wc = np.asarray(orientation, dtype=np.float64)  # cam-to-world, Hypersim (y-up) convention
    t_wc = np.asarray(position, dtype=np.float64) * mpu
    flip = np.diag([1.0, -1.0, -1.0])  # Hypersim cam (y up, -z fwd) -> OpenCV (y down, +z fwd)
    r = flip @ r_wc.T
    t = -r @ t_wc
    rt = np.eye(4)
    rt[:3, :3] = r
    rt[:3, 3] = t
    return rt


def _tonemap_hdr(
    rgb_linear: np.ndarray, percentile: float = 90.0, target: float = 0.8, gamma: float = 2.2
) -> np.ndarray:
    # exact mirror of gconbench.data.adapters._gt_io.tonemap_hdr
    rgb = np.clip(np.asarray(rgb_linear, dtype=np.float32), 0.0, None)
    lum = rgb.mean(axis=-1) if rgb.ndim == 3 else rgb
    s = float(np.percentile(lum, percentile))
    scale = (target / s) if s > 1e-8 else 1.0
    out = np.clip(rgb * scale, 0.0, 1.0) ** (1.0 / gamma)
    return np.clip(out * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _ray_to_planar_z(depth: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    h, w = depth.shape
    u = np.arange(w) - cx
    v = np.arange(h)[:, None] - cy
    denom = np.sqrt((u / fx) ** 2 + (v / fy) ** 2 + 1.0)
    return (depth / denom).astype(np.float32)


# ---- per-scene cameras (ground-truth audit 2026-10-11) ----
#
# Hypersim does not store intrinsics next to the frames, and 67 of the 105 scenes on
# disk (44 of 69 train scenes, 68 % of the training pairs) were NOT rendered with the
# documented 60-degree pinhole: Apple's per-scene table (configs/hypersim_cameras.json,
# from ml-hypersim contrib/mikeroberts3000/metadata_camera_parameters.csv) gives each
# scene a 3x3 M_cam_from_uv with lens shift or tilt terms. Labels built with the default
# pinhole were off by 3.3 px mean at 560 on those scenes (up to 16 px mean, p95 32 px).
# Any invertible M is a pinhole K_eff seen from a frame rotated by R_eff (RQ of its
# inverse), so romatch's depth+pose machinery stays usable: planar depth is taken in
# that rotated frame and the keyframe pose is composed with R_eff. Verified exact to
# 1e-12 px against the direct M-based reprojection (audit task M11).

_CAMERAS_JSON = Path(__file__).resolve().parents[2] / "configs" / "hypersim_cameras.json"
_FLIP = np.diag([1.0, -1.0, -1.0])  # Hypersim camera (y up, z back) -> OpenCV


def _m_default(width: int, height: int) -> np.ndarray:
    t = np.tan(_FOV_X / 2.0)
    return np.diag([t, t * height / width, -1.0])


def _q_cv(m: np.ndarray, width: int, height: int) -> np.ndarray:
    """3x3 mapping a half-integer pixel (i+0.5, j+0.5, 1) to an OpenCV camera ray.

    Hypersim's convention: u = -1 + (i+0.5)*2/W, v = 1 - (j+0.5)*2/H (v up), then
    ray = M @ [u, v, 1] in the Hypersim camera frame, and depth_meters is the
    distance along that ray.
    """
    ndc = np.array([[2.0 / width, 0.0, -1.0], [0.0, -2.0 / height, 1.0], [0.0, 0.0, 1.0]])
    return _FLIP @ np.asarray(m, dtype=np.float64) @ ndc


def _rq(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RQ decomposition a = r @ q via numpy's QR (no scipy in the training env)."""
    q, r = np.linalg.qr(np.flipud(a).T)
    r = np.flipud(r.T)[:, ::-1]
    q = q.T[::-1, :]
    return r, q


def scene_camera(m: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """(K_eff, R_eff): the pinhole and the frame rotation equivalent to M_cam_from_uv.

    ``inv(Q_cv) = s * K_eff @ R_eff`` with K_eff upper-triangular (positive diagonal,
    K[2,2] = 1, half-integer pixel convention so the default scene gives cx = W/2)
    and R_eff a proper rotation. For the default M this is the documented pinhole and
    the identity.
    """
    k, r = _rq(np.linalg.inv(_q_cv(m, width, height)))
    d = np.diag(np.sign(np.diag(k)))
    k, r = k @ d, d @ r
    if np.linalg.det(r) < 0:
        raise ValueError("camera matrix cannot be factored into a positive K and a rotation")
    return k / k[2, 2], r


def _planar_z_eff(depth: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Ray length -> planar depth in the frame of the pinhole ``k`` (half-integer px)."""
    h, w = depth.shape
    j, i = np.mgrid[0:h, 0:w]
    p = np.stack([i + 0.5, j + 0.5, np.ones((h, w))], -1)
    rays = p @ np.linalg.inv(k).T
    return (depth * rays[..., 2] / np.linalg.norm(rays, axis=-1)).astype(np.float32)


def load_scene_cameras(path: Path | None = None) -> dict[str, np.ndarray]:
    p = Path(path) if path is not None else _CAMERAS_JSON
    data = json.loads(p.read_text(encoding="utf-8"))
    return {s: np.asarray(m, dtype=np.float64) for s, m in data["scenes"].items()}


def load_pair_exclusions(path: Path) -> set[tuple[str, str, int, int]]:
    """The index identities (scene, camera, frame_a, frame_b) listed in a pair-exclusions
    file (configs/hypersim_pair_exclusions.json, audit C7 of 2026-10-17: semantic -1
    depth that disagrees across frames). A malformed or repeated entry is an error, so a
    typo cannot read as "nothing listed"."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("pairs"), list):
        raise ValueError(f"{path}: expected an object with a 'pairs' list")
    out: set[tuple[str, str, int, int]] = set()
    for e in data["pairs"]:
        key = tuple(e.get(k) for k in ("scene", "camera", "frame_a", "frame_b"))
        ok = all(isinstance(x, str) and x for x in key[:2]) and all(
            isinstance(x, int) and not isinstance(x, bool) for x in key[2:]
        )
        if not ok:
            raise ValueError(f"{path}: malformed pair entry {e!r}")
        if key in out:
            raise ValueError(f"{path}: pair {key} listed twice")
        out.add(key)
    return out


# ---- the dataset ----

RELIGHT_GAIN_RANGE = (0.5, 1.6)  # per-channel gain on the illumination layer


class HypersimPairs(torch.utils.data.Dataset):
    """cells: mapping cell name -> sampling weight, e.g. {"native": 2, "zero_appearance": 1, "crossed": 2}.

    Every draw of item i (sub-cell, rebuild mode and gains, texture-swap donor, crossed
    side, paste) comes from ``sampling.item_rng(seed, stream, i)``: the trainer passes
    the run seed and the cell name, so an item is a function of its index.
    A ``sampling.Draw`` key (item_key "epoch") adds its pass to that key: the
    same frame pair, fresh draws.

    ``pair_exclusions``: a pair list (configs/hypersim_pair_exclusions.json, audit C7 of
    2026-10-17) whose (scene, camera, frame_a, frame_b) entries leave the index after the
    scene exclusions, in every cell this instance serves; None (the default) leaves the
    index exactly as before.
    """

    accepts_draws = True  # __getitem__ takes sampling.Draw keys

    def __init__(
        self,
        data_root: Path,
        scenes: list[str],
        ht: int = 448,
        wt: int = 448,
        strides: tuple[int, ...] = (1, 2),
        cells: dict[str, float] | None = None,
        seed: int = 0,
        stream: str = "hypersim",
        paste_p: float = 0.15,
        rebuild_mode: str | None = None,
        cameras: Path | None = None,
        exclusions: Path | None = None,
        depth_resize: str = LOADER_DEFAULT,
        mask_resize: str = MASK_RESIZE_DEFAULT,
        pair_exclusions: Path | None = None,
    ) -> None:
        # depth_resize.py: "bilinear" = runs 1-4, "nearest-exact" = current recipe. The
        # trainers always pass it; the default keeps audit scripts on the shipped op.
        self.depth_resize = check_mode(depth_resize)
        self.mask_resize = check_mask_mode(mask_resize)  # nomatch_B resize, depth_resize.py
        self.paste_p = paste_p
        self._scene_m = load_scene_cameras(cameras)
        self._cam_cache: dict[tuple[str, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.rebuild_mode = (
            rebuild_mode  # None = random per call; "relight"|"strip"|"swap" to force
        )
        self.root = Path(data_root)
        self.ht, self.wt = ht, wt
        self.cells = cells or {"native": 2.0, "zero_appearance": 1.0, "crossed": 2.0}
        self.seed, self.stream = int(seed), str(stream)  # item draws: sampling.item_rng
        self.im_ops = get_tuple_transform_ops(resize=(ht, wt), normalize=True)
        self.depth_ops = depth_tuple_ops((ht, wt), depth_resize)
        self.index: list[tuple[str, str, int, int]] = []  # (scene, cam, frame_a, frame_b)
        # configs/training_exclusions.json (ai_039_010, audit 2026-10-11 A1): excluded
        # scenes are indexed only to count what they would have contributed.
        excluded = load_exclusions("hypersim", exclusions)
        removed: list[str] = []
        n_removed = 0
        for scene in scenes:
            sdir = self.root / scene
            if not (sdir / ".downloaded").is_file() and not (sdir / "images").is_dir():
                continue
            for cam_dir in sorted((sdir / "images").glob("scene_cam_*_geometry_hdf5")):
                cam = cam_dir.name.split("scene_")[1].split("_geometry")[0]
                frames = sorted(
                    int(p.name.split(".")[1]) for p in cam_dir.glob("frame.*.depth_meters.hdf5")
                )
                bad = corrupt_keyframes(
                    _h5(sdir / "_detail" / cam / "camera_keyframe_orientations.hdf5")
                )
                fset = set(frames) - bad  # never pair a frame whose pose is not a rotation
                for a in sorted(fset):
                    for s in strides:
                        if a + s in fset:
                            if scene in excluded:
                                n_removed += 1
                            else:
                                self.index.append((scene, cam, a, a + s))
            if scene in excluded:
                removed.append(scene)
        log_removed("hypersim", removed, len(scenes), n_removed, n_removed + len(self.index))
        if pair_exclusions is not None:
            self._drop_listed_pairs(pair_exclusions, [s for s in scenes if s not in excluded])
        if not self.index:
            raise ValueError(f"no pairs found under {data_root} for {len(scenes)} scenes")

    def _drop_listed_pairs(self, path: Path, scenes: list[str]) -> None:
        """Remove the index pairs a pair-exclusions file lists (audit C7, 2026-10-17 18:07),
        keeping the order of the rest, and print one header line: pairs dropped per scene
        and in total, plus the listed pairs of these scenes that the index does not hold (a
        stride this loader does not use, or a stale list). The keyframe-0 guard above drops
        whole frames; this drops single (frame_a -> frame_b) pairs, in that direction."""
        read = set(scenes)
        mine = {k for k in load_pair_exclusions(path) if k[0] in read}
        kept, per_scene = [], {}
        for e in self.index:
            if e in mine:
                per_scene[e[0]] = per_scene.get(e[0], 0) + 1
            else:
                kept.append(e)
        n_drop = sum(per_scene.values())
        detail = ", ".join(f"{s} {n}" for s, n in sorted(per_scene.items())) or "none"
        msg = (
            f"[pair exclusions] hypersim: dropped {n_drop} of {len(self.index)} index pairs "
            f"({detail}) from {Path(path).name}"
        )
        if len(mine) > n_drop:
            msg += f"; {len(mine) - n_drop} listed pairs of these scenes are not in the index"
        print(msg, flush=True)
        self.index = kept

    def __len__(self) -> int:
        return len(self.index)

    def _camera(self, scene: str, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        key = (scene, width, height)
        if key not in self._cam_cache:
            m = self._scene_m.get(scene)
            if m is None:
                warnings.warn(
                    f"{scene}: no entry in the camera table, using the default lens", stacklevel=2
                )
                m = _m_default(width, height)
            self._cam_cache[key] = scene_camera(m, width, height)
        return self._cam_cache[key]

    # -- raw loads --
    def _paths(self, scene: str, cam: str, idx: int):
        sdir = self.root / scene
        final = sdir / "images" / f"scene_{cam}_final_hdf5"
        geom = sdir / "images" / f"scene_{cam}_geometry_hdf5"
        return sdir, final, geom

    def _load_rgb_hdr(self, final: Path, idx: int) -> np.ndarray:
        return np.nan_to_num(_h5(final / f"frame.{idx:04d}.color.hdf5").astype(np.float32))

    def _rebuild(self, final: Path, idx: int, rng: random.Random) -> np.ndarray:
        """Appearance-changed HDR of the same frame: relight gain, albedo strip, or
        texture swap (donor frame's reflectance under this frame's shading). All
        three leave geometry identical; shading still carries the true geometry.
        Mode, gains and donor are drawn from the item's rng."""
        refl = _h5(final / f"frame.{idx:04d}.diffuse_reflectance.hdf5").astype(np.float32)
        mode = self.rebuild_mode or rng.choice(("relight", "strip", "swap"))
        if mode == "strip":
            return np.nan_to_num(refl)  # all shading deleted, geometry identical
        illum = _h5(final / f"frame.{idx:04d}.diffuse_illumination.hdf5").astype(np.float32)
        resid = _h5(final / f"frame.{idx:04d}.residual.hdf5").astype(np.float32)
        if mode == "relight":
            gain = np.array([rng.uniform(*RELIGHT_GAIN_RANGE) for _ in range(3)], dtype=np.float32)
            return np.nan_to_num(refl * (illum * gain) + resid)
        d_scene, d_cam, d_a, _ = self.index[rng.randrange(len(self.index))]
        _, d_final, _ = self._paths(d_scene, d_cam, d_a)
        d_refl = np.nan_to_num(
            _h5(d_final / f"frame.{d_a:04d}.diffuse_reflectance.hdf5").astype(np.float32)
        )
        if d_refl.shape != refl.shape:
            # donor REFLECTANCE (an image layer) to this frame's size; depth is never
            # touched here (it is resized only by self.depth_ops in __getitem__)
            d_refl = (
                torch.nn.functional.interpolate(
                    torch.from_numpy(d_refl).permute(2, 0, 1)[None],
                    size=refl.shape[:2],
                    mode="bilinear",
                    align_corners=False,
                )[0]
                .permute(1, 2, 0)
                .numpy()
            )
        return np.nan_to_num(d_refl * illum + resid)

    def _depth_z(self, geom: Path, idx: int, k: np.ndarray) -> np.ndarray:
        """Planar-Z depth in the frame of the scene's K_eff; invalid geometry = 0.

        Deliberately NOT masking ``semantic == -1`` (the eval adapters do). Until
        2026-10-11 this method zeroed every semantic -1 pixel, copied from the
        adapters' "unlabeled/no-geometry" rule. Measured on 75 train frames of 25
        scenes: 12.6 % of all pixels are semantic -1 with finite, plausible depth
        (median 6.35 m vs 6.07 m for labelled pixels; gate-3 reprojection pass
        rate 0.82 vs 0.88 conditional on landing in B), and every NaN-depth pixel
        is already semantic -1. Zeroing them handed the loss a "no counterpart"
        certainty target on real geometry: mean 15.9 % of a frame in the identity
        cell, up to 91 % of one frame. Non-finite depth is the only no-geometry signal; the four label
        gates handle everything else per pixel. Runs 1-4 trained with the old
        rule. Regression: tests/unit/test_training_pairs.py.
        """
        depth = _h5(geom / f"frame.{idx:04d}.depth_meters.hdf5").astype(np.float32)
        z = _planar_z_eff(depth, k)
        return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    def _pose(self, sdir: Path, cam: str, idx: int, mpu: float, r_eff: np.ndarray) -> np.ndarray:
        det = sdir / "_detail" / cam
        orientations = _h5(det / "camera_keyframe_orientations.hdf5")
        positions = _h5(det / "camera_keyframe_positions.hdf5")
        rt = _world_to_cam_opencv(orientations[idx], positions[idx], mpu)
        r4 = np.eye(4)
        r4[:3, :3] = r_eff  # world -> the rotated frame K_eff projects from
        return r4 @ rt

    def __getitem__(self, key):
        i, epoch, repeat = split_key(key)  # a plain index is pass 0
        scene, cam, a, b = self.index[i]
        rng = item_rng(self.seed, self.stream, i, epoch, repeat)
        cell = rng.choices(list(self.cells), weights=list(self.cells.values()))[0]
        sdir, final, geom = self._paths(scene, cam, a)

        hdr_a = self._load_rgb_hdr(final, a)
        h, w = hdr_a.shape[:2]
        # The scene's real camera (K_eff in romatch's half-integer convention, so the
        # default lens gives cx = W/2, cy = H/2) and the frame rotation its depth and
        # poses are expressed in. Handing romatch the integer-index centre (W-1)/2
        # displaced every motion label by 0.10 px mean at 560; the default lens on a
        # non-default scene by 3.3 px mean (audit 2026-10-11).
        k_eff, r_eff = self._camera(scene, w, h)
        k = torch.tensor(k_eff, dtype=torch.float)
        mpu = _meters_per_asset_unit(sdir)

        if cell == "zero_appearance":
            b = a  # same frame; appearance changes, geometry cannot
            hdr_b = self._rebuild(final, a, rng)
            t_1to2 = torch.eye(4, dtype=torch.float)
        else:
            hdr_b = self._load_rgb_hdr(final, b)
            if cell == "crossed":
                if rng.random() < 0.5:
                    hdr_a = self._rebuild(final, a, rng)
                else:
                    hdr_b = self._rebuild(final, b, rng)
            rt_a = self._pose(sdir, cam, a, mpu, r_eff)
            rt_b = self._pose(sdir, cam, b, mpu, r_eff)
            t_1to2 = torch.tensor(rt_b @ np.linalg.inv(rt_a), dtype=torch.float)

        from PIL import Image

        im_a = Image.fromarray(_tonemap_hdr(hdr_a))
        im_b = Image.fromarray(_tonemap_hdr(hdr_b))

        # unmatchable-region augmentation: paste foreign content into im_B; those
        # pixels have NO counterpart anywhere -> nomatch_B (consumed by the patched
        # RobustLosses to zero the certainty target and drop the regression there).
        nomatch_b = np.zeros((h, w), dtype=np.float32)
        if rng.random() < self.paste_p:
            d_scene, d_cam, d_a, _ = self.index[rng.randrange(len(self.index))]
            _, d_final, _ = self._paths(d_scene, d_cam, d_a)
            donor = Image.fromarray(_tonemap_hdr(self._load_rgb_hdr(d_final, d_a)))
            paste_foreign(rng, im_b, donor, nomatch_b)
        depth_a = torch.from_numpy(self._depth_z(geom, a, k_eff))
        depth_b = depth_a.clone() if b == a else torch.from_numpy(self._depth_z(geom, b, k_eff))

        # resize + normalize exactly like MegadepthScene, rescaling K with the resize
        sx, sy = self.wt / w, self.ht / h
        k1 = k.clone()
        k1[0] *= sx
        k1[1] *= sy
        im_a, im_b = self.im_ops((im_a, im_b))
        depth_a, depth_b = self.depth_ops((depth_a[None, None], depth_b[None, None]))
        nomatch_t = resize_nomatch_mask(nomatch_b, self.ht, self.wt, self.mask_resize)
        return {
            "im_A": im_a,
            "im_B": im_b,
            "im_A_depth": depth_a[0, 0],
            "im_B_depth": depth_b[0, 0],
            "nomatch_B": nomatch_t,
            "K1": k1,
            "K2": k1.clone(),
            "T_1to2": t_1to2,
            "im_A_identifier": f"{scene}_{cam}_{a:04d}_{cell}",
            "im_B_identifier": f"{scene}_{cam}_{b:04d}_{cell}",
        }
