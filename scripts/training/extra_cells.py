"""Extra GeoWarp training cells beyond Hypersim: multilum zero-motion and
homography-as-planar-depth. Same batch contract as hypersim_pairs.py
({im_A, im_B, im_A_depth, im_B_depth, nomatch_B, K1, K2, T_1to2}); these are the
training cells "appearance only, flow = 0" (multilum
real fixed-camera relights) and "crossed" (multilum relight + parametric warp).

The homography trick: a homography is exactly the correspondence field of a plane
seen from two cameras. Instead of adding a flow-supervision path to the training
loop, each homography pair emits plane-consistent depths for both cameras plus the
relative pose, and romatch's standard depth+pose label machinery (get_gt_warp)
reproduces the homography field. Pixel convention throughout: align_corners=False
half-integer centers (array index (i, j) lives at coordinate (j+0.5, i+0.5)),
matching romatch.utils.warp_kpts.

The zero-motion trick: with T_1to2 = identity and equal constant depths, the
depth+pose labels are the identity warp with full covisibility for ANY positive
depth constant, so real relight pairs without GT depth fit the same contract.

DEV-instrument exclusion: the 8 multilum control scenes (runs/multilum_test seed
inputs, tier 3 of the plan) are all 14n_*; the whole 14n building is excluded from
training (analog of the Hypersim eval-volume rule; costs 23 of 985 train scenes).
everett_* is the multilum TEST split and does not exist under train/.

Self-contained for the WSL training env (romatch + torch + numpy + PIL), like
hypersim_pairs.py. Homography math is unit-tested in
tests/unit/test_extra_cells.py in the main venv.
"""

from __future__ import annotations

import functools
import itertools
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812
from hypersim_pairs import _intrinsics
from multilum_drift import shift_px
from PIL import Image
from sampling import item_rng, paste_foreign, split_key
from training_exclusions import load_exclusions, log_removed

DEV_SCENE_PREFIX = "14n_"  # whole building held out, see module docstring
# illumination pairs per scene: 24 drawn slots (runs 1-4, the scouts) or all
MULTILUM_PAIR_MODES = ("slots24", "all")
ZERO_MOTION_DEPTH = 3.0  # arbitrary positive constant; identity warp for any value
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406])  # == romatch TupleNormalize
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225])


def list_train_scenes(root: Path) -> list[str]:
    """Multilum train scene dirs minus the DEV-instrument building."""
    scenes = sorted(p.name for p in Path(root).iterdir() if p.is_dir())
    if any(s.startswith("everett_") for s in scenes):
        raise ValueError(f"everett_* (TEST split) found under {root}")
    return [s for s in scenes if not s.startswith(DEV_SCENE_PREFIX)]


# ---- homography-as-planar-depth math (float64, half-integer pixel centers) ----


def euler_rotation(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    r_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    r_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    r_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return r_z @ r_y @ r_x


def sample_plane_pose(
    rng: random.Random,
    d_range=(2.0, 4.0),
    tilt: float = 0.3,
    rot_deg: float = 4.0,
    trans_frac: float = 0.08,
    mag: float = 1.0,
):
    """Random near-frontoparallel plane (n.X = d in cam-A coords, OpenCV +z fwd)
    and a small relative pose, both scaled by mag (warp magnitude knob)."""
    n = np.array([rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), 1.0])
    n /= np.linalg.norm(n)
    d = rng.uniform(*d_range)
    r = euler_rotation(*(math.radians(rng.uniform(-rot_deg, rot_deg) * mag) for _ in range(3)))
    tdir = np.array([rng.gauss(0.0, 1.0) for _ in range(3)])
    tdir /= max(np.linalg.norm(tdir), 1e-9)
    t = tdir * rng.uniform(0.2, 1.0) * trans_frac * mag * d
    return n, d, r, t


def homography_from_plane(
    k: np.ndarray, r: np.ndarray, t: np.ndarray, n: np.ndarray, d: float
) -> np.ndarray:
    """Pixel homography A->B for plane n.X_A = d and X_B = R X_A + t."""
    return k @ (r + np.outer(t, n) / d) @ np.linalg.inv(k)


def plane_in_cam_b(n: np.ndarray, d: float, r: np.ndarray, t: np.ndarray):
    """The same plane expressed in cam-B coords: n_B.X_B = d_B."""
    n_b = r @ n
    return n_b, d + float(n_b @ t)


def plane_depth(n: np.ndarray, d: float, k: np.ndarray, h: int, w: int):
    """Planar z-depth at half-integer pixel centers; also returns n.ray (>0 = valid)."""
    u = np.arange(w, dtype=np.float64) + 0.5
    v = np.arange(h, dtype=np.float64) + 0.5
    uu, vv = np.meshgrid(u, v)
    rays = np.stack([uu, vv, np.ones_like(uu)], axis=-1) @ np.linalg.inv(k).T
    denom = rays @ n
    return (d / denom).astype(np.float32), denom


def warp_image_by_homography(img: torch.Tensor, h_mat: np.ndarray, src_shift=(0.0, 0.0)):
    """Synthesize the B image: inverse-warp img (3,H,W, any float range) by the
    A->B homography. Returns (warped, valid) where valid marks B pixels whose
    preimage lies inside A (1px safety margin); invalid pixels are zeroed.
    src_shift (px): img's content sits at x + src_shift when it sits at x in A (a
    measured camera drift, multilum_drift.py), so img is read there."""
    _, hh, ww = img.shape
    hinv = np.linalg.inv(h_mat)
    u = np.arange(ww, dtype=np.float64) + 0.5
    v = np.arange(hh, dtype=np.float64) + 0.5
    uu, vv = np.meshgrid(u, v)
    pts = np.stack([uu, vv, np.ones_like(uu)], axis=-1) @ hinv.T
    xa = pts[..., :2] / pts[..., 2:3]
    if src_shift[0] or src_shift[1]:
        xa = xa + np.asarray(src_shift, dtype=np.float64)
    valid = (
        (pts[..., 2] > 0)
        & (xa[..., 0] >= 1.0)
        & (xa[..., 0] <= ww - 1.0)
        & (xa[..., 1] >= 1.0)
        & (xa[..., 1] <= hh - 1.0)
    )
    grid = np.stack([2.0 * xa[..., 0] / ww - 1.0, 2.0 * xa[..., 1] / hh - 1.0], axis=-1)
    warped = F.grid_sample(
        img[None],
        torch.from_numpy(grid).float()[None],
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )[0]
    valid_t = torch.from_numpy(valid.astype(np.float32))
    return warped * valid_t[None], valid_t


# ---- shared helpers ----


def _to_tensor(im: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return (x - IMAGENET_MEAN[:, None, None]) / IMAGENET_STD[:, None, None]


def _k_tensor(wt: int, ht: int) -> torch.Tensor:
    fx, fy, cx, cy = _intrinsics(wt, ht)
    return torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float)


@functools.cache
def illumination_pairs(n: int) -> tuple[tuple[int, int], ...]:
    """The C(n, 2) unordered pairs of n illuminations, itertools.combinations order."""
    return tuple(itertools.combinations(range(n), 2))


class _MultilumBase(torch.utils.data.Dataset):
    """Shared multilum indexing: per-scene illumination file lists, resized loads.
    Every draw of item i comes from ``sampling.item_rng(seed, stream, i)`` (the trainer
    passes the run seed and the cell name); a ``sampling.Draw`` key adds its
    pass (item_key "epoch"). ``drift`` (multilum_drift.load_drift)
    holds the measured camera drift of scenes whose fit validated: such a
    scene is used even when the exclusions list it for drift, with only the
    illuminations that have an offset, and its pairs carry the drift.

    ``pair_mode``: "slots24" (runs 1-4, the scouts) gives every scene
    ``pairs_per_scene`` items whose illumination pair is a draw of the item; "all" gives
    every scene one item per unordered pair of its illuminations (C(25, 2) = 300 for a
    full scene, fewer for a drift scene), scene-major in itertools.combinations order,
    with the direction (which illumination is A) drawn from the item's key."""

    accepts_draws = True  # __getitem__ takes sampling.Draw keys

    def __init__(
        self,
        data_root: Path,
        scenes: list[str] | None = None,
        ht: int = 448,
        wt: int = 448,
        seed: int = 0,
        pairs_per_scene: int = 24,
        exclusions: Path | None = None,
        *,
        stream: str,
        drift: dict | None = None,
        pair_mode: str = "slots24",
    ) -> None:
        if pair_mode not in MULTILUM_PAIR_MODES:
            raise ValueError(f"pair_mode {pair_mode!r} not in {MULTILUM_PAIR_MODES}")
        self.pair_mode = pair_mode
        self.root = Path(data_root)
        self.ht, self.wt = ht, wt
        self.pairs_per_scene = pairs_per_scene
        self.seed, self.stream = int(seed), str(stream)
        scenes = list(scenes) if scenes is not None else list_train_scenes(self.root)
        # configs/training_exclusions.json: the 5 multilum train scenes whose camera
        # drifts >= 2 px across illuminations (audit 2026-10-11, C/G5). Filtered here,
        # not in list_train_scenes, so the trainer's last-30 val split does not shift;
        # both multilum cells (mm_zero, homography) inherit it.
        excluded = load_exclusions("multilum", exclusions)
        self.drift = {s: e for s, e in (drift or {}).items() if s in scenes}
        readmitted = [s for s in scenes if s in excluded and s in self.drift]
        removed = [s for s in scenes if s in excluded and s not in self.drift]
        for s in readmitted:  # never a test slice or any other exclusion
            if excluded[s] != self.drift[s]["replaces"]:
                raise ValueError(
                    f"{s} is excluded for {excluded[s]!r}; its drift label only replaces "
                    f"the exclusion {self.drift[s]['replaces']!r}"
                )
        if pair_mode == "slots24":
            log_removed(
                "multilum",
                removed,
                len(scenes),
                len(removed) * pairs_per_scene,
                len(scenes) * pairs_per_scene,
                unit="samples per epoch",
            )
        if readmitted:
            print(
                f"[multilum drift] {len(readmitted)} excluded scenes used with their measured "
                f"drift as the label: {', '.join(readmitted)}",
                flush=True,
            )
        self.scenes = [s for s in scenes if s not in excluded or s in self.drift]
        self.illums: dict[str, list[str]] = {}
        for s in list(self.scenes):
            files = sorted(p.name for p in (self.root / s).glob("dir_*_mip2.jpg"))
            if s in self.drift:
                files = [f for f in files if f in self.drift[s]["offsets"]]
                size = Image.open(self.root / s / files[0]).size if files else None
                if size is not None and tuple(size) != self.drift[s]["native_wh"]:
                    raise ValueError(
                        f"{s}: frames are {size}, the drift offsets were fitted on "
                        f"{self.drift[s]['native_wh']}"
                    )
            if len(files) >= 2:
                self.illums[s] = files
        self.scenes = [s for s in self.scenes if s in self.illums]
        if not self.scenes:
            raise ValueError(f"no multilum scenes with >=2 illuminations under {data_root}")
        # pair_mode "all": item i of scene k is pair i - offsets[k] of that scene
        self._offsets = np.cumsum(
            [0] + [len(illumination_pairs(len(self.illums[s]))) for s in self.scenes]
        )
        if pair_mode == "all":
            n_removed = sum(
                len(illumination_pairs(len(list((self.root / s).glob("dir_*_mip2.jpg")))))
                for s in removed
            )
            log_removed(
                "multilum",
                removed,
                len(scenes),
                n_removed,
                n_removed + len(self),
                unit="illumination pairs",
            )

    def __len__(self) -> int:
        if self.pair_mode == "all":
            return int(self._offsets[-1])
        return len(self.scenes) * self.pairs_per_scene

    def _all_pairs_item(self, i: int, rng: random.Random) -> tuple[str, int, int]:
        """pair_mode "all": (scene, A, B) of item i, its unordered illumination pair
        with the direction drawn from the item's rng."""
        k = int(np.searchsorted(self._offsets, i, side="right")) - 1
        scene = self.scenes[k]
        a, b = illumination_pairs(len(self.illums[scene]))[i - int(self._offsets[k])]
        return (scene, a, b) if rng.random() < 0.5 else (scene, b, a)

    def _load(self, scene: str, fname: str) -> Image.Image:
        im = Image.open(self.root / scene / fname).convert("RGB")
        return im.resize((self.wt, self.ht), Image.BILINEAR)

    def _shift(self, scene: str, file_a: str, file_b: str) -> tuple[float, float]:
        """Measured drift a -> b on the training grid; (0, 0) without a drift label."""
        if scene not in self.drift:
            return 0.0, 0.0
        return shift_px(self.drift[scene], file_a, file_b, self.ht, self.wt)

    def _paste(self, rng: random.Random, im: Image.Image, nomatch: np.ndarray) -> None:
        """Paste a crop of a random scene's random illumination into im (in place),
        marking it in nomatch."""
        d_scene = self.scenes[rng.randrange(len(self.scenes))]
        d_file = rng.choice(self.illums[d_scene])
        paste_foreign(rng, im, self._load(d_scene, d_file), nomatch)


class MultilumZeroMotion(_MultilumBase):
    """Real fixed-camera relight pairs: two illuminations of the same scene,
    GT = identity (zero motion). Constant depth + identity pose encode this in
    the depth+pose contract exactly (see module docstring)."""

    def __init__(
        self,
        data_root: Path,
        scenes: list[str] | None = None,
        ht: int = 448,
        wt: int = 448,
        seed: int = 0,
        pairs_per_scene: int = 24,
        paste_p: float = 0.15,
        exclusions: Path | None = None,
        stream: str = "mm_zero",
        drift: dict | None = None,
        pair_mode: str = "slots24",
    ) -> None:
        super().__init__(
            data_root,
            scenes,
            ht,
            wt,
            seed,
            pairs_per_scene,
            exclusions,
            stream=stream,
            drift=drift,
            pair_mode=pair_mode,
        )
        self.paste_p = paste_p

    def __getitem__(self, key):
        i, epoch, repeat = split_key(key)  # a plain index is pass 0
        rng = item_rng(self.seed, self.stream, i, epoch, repeat)
        if self.pair_mode == "all":
            scene, ia, ib = self._all_pairs_item(i, rng)
        else:  # slots24: the ordered pair is a draw of the item
            scene = self.scenes[i // self.pairs_per_scene]
            ia, ib = rng.sample(range(len(self.illums[scene])), 2)
        files = self.illums[scene]
        im_a = self._load(scene, files[ia])
        im_b = self._load(scene, files[ib])
        nomatch = np.zeros((self.ht, self.wt), dtype=np.float32)
        if rng.random() < self.paste_p:
            self._paste(rng, im_b, nomatch)
        depth = torch.full((self.ht, self.wt), ZERO_MOTION_DEPTH)
        k = _k_tensor(self.wt, self.ht)
        t_1to2 = torch.eye(4, dtype=torch.float)
        if scene in self.drift:  # measured camera drift instead of zero motion
            dx, dy = self._shift(scene, files[ia], files[ib])
            # the fronto-parallel plane at ZERO_MOTION_DEPTH moved in-plane by t projects
            # to the pure image translation u' = u + fx * tx / z (depth unchanged)
            t_1to2[0, 3] = dx * ZERO_MOTION_DEPTH / float(k[0, 0])
            t_1to2[1, 3] = dy * ZERO_MOTION_DEPTH / float(k[1, 1])
        return {
            "im_A": _normalize(_to_tensor(im_a)),
            "im_B": _normalize(_to_tensor(im_b)),
            "im_A_depth": depth,
            "im_B_depth": depth.clone(),
            "nomatch_B": torch.from_numpy(nomatch),
            "K1": k,
            "K2": k.clone(),
            "T_1to2": t_1to2,
            "im_A_identifier": f"{scene}_{files[ia]}_zero",
            "im_B_identifier": f"{scene}_{files[ib]}_zero",
        }


class HomographyPlanarPairs(_MultilumBase):
    """Parametric-warp cell: im_B is im (same or relit illumination) warped by a
    sampled homography, expressed as planar depths + pose so the standard label
    machinery applies. Border pixels of im_B without a preimage in A are zeroed
    and marked nomatch_B. Warp magnitude is log-uniform over mag_range so the
    1-20 px band (the rho-flow canary) is well covered."""

    def __init__(
        self,
        data_root: Path,
        scenes: list[str] | None = None,
        ht: int = 448,
        wt: int = 448,
        seed: int = 0,
        pairs_per_scene: int = 24,
        relight_p: float = 0.7,
        paste_p: float = 0.15,
        d_range=(2.0, 4.0),
        tilt: float = 0.3,
        rot_deg: float = 4.0,
        trans_frac: float = 0.08,
        mag_range=(0.1, 1.0),
        exclusions: Path | None = None,
        stream: str = "homography",
        drift: dict | None = None,
        pair_mode: str = "slots24",
    ) -> None:
        super().__init__(
            data_root,
            scenes,
            ht,
            wt,
            seed,
            pairs_per_scene,
            exclusions,
            stream=stream,
            drift=drift,
            pair_mode=pair_mode,
        )
        self.relight_p = relight_p
        self.paste_p = paste_p
        self.d_range, self.tilt = d_range, tilt
        self.rot_deg, self.trans_frac = rot_deg, trans_frac
        self.mag_range = mag_range

    def _sample_valid_plane(self, k: np.ndarray, rng: random.Random):
        """Rejection-sample until the plane is safely in front of both cameras."""
        mag = self.mag_range[0] * (self.mag_range[1] / self.mag_range[0]) ** rng.random()
        for _ in range(50):
            n, d, r, t = sample_plane_pose(
                rng, self.d_range, self.tilt, self.rot_deg, self.trans_frac, mag
            )
            depth_a, denom_a = plane_depth(n, d, k, self.ht, self.wt)
            n_b, d_b = plane_in_cam_b(n, d, r, t)
            depth_b, denom_b = plane_depth(n_b, d_b, k, self.ht, self.wt)
            if denom_a.min() > 0.05 and denom_b.min() > 0.05 and d_b > 0.1:
                return n, d, r, t, depth_a, depth_b
        raise RuntimeError("could not sample a valid plane/pose (check parameter ranges)")

    def __getitem__(self, key):
        i, epoch, repeat = split_key(key)  # a plain index is pass 0
        rng = item_rng(self.seed, self.stream, i, epoch, repeat)
        if self.pair_mode == "all":  # B relit by the pair's other illumination, or A itself
            scene, ia, ib = self._all_pairs_item(i, rng)
            if rng.random() >= self.relight_p:
                ib = ia
            files = self.illums[scene]
        else:  # slots24: A's illumination and the relight are draws of the item
            scene = self.scenes[i // self.pairs_per_scene]
            files = self.illums[scene]
            ia = rng.randrange(len(files))
            ib = ia
            if len(files) > 1 and rng.random() < self.relight_p:
                ib = rng.choice([j for j in range(len(files)) if j != ia])
        im_a = self._load(scene, files[ia])
        src_b = im_a if ib == ia else self._load(scene, files[ib])

        k = _k_tensor(self.wt, self.ht)
        n, d, r, t, depth_a, depth_b = self._sample_valid_plane(k.numpy().astype(np.float64), rng)
        h_mat = homography_from_plane(k.numpy().astype(np.float64), r, t, n, d)
        # a relit source of a drifting scene is read where A's content sits in it
        shift = self._shift(scene, files[ia], files[ib]) if ib != ia else (0.0, 0.0)
        im_b_t, valid = warp_image_by_homography(_to_tensor(src_b), h_mat, shift)

        nomatch = (1.0 - valid.numpy()).astype(np.float32)
        if rng.random() < self.paste_p:
            im_b_pil = Image.fromarray(
                (im_b_t.permute(1, 2, 0).numpy() * 255.0 + 0.5).clip(0, 255).astype(np.uint8)
            )
            self._paste(rng, im_b_pil, nomatch)
            im_b_t = _to_tensor(im_b_pil)

        t_1to2 = torch.eye(4, dtype=torch.float)
        t_1to2[:3, :3] = torch.from_numpy(r).float()
        t_1to2[:3, 3] = torch.from_numpy(t).float()
        return {
            "im_A": _normalize(_to_tensor(im_a)),
            "im_B": _normalize(im_b_t),
            "im_A_depth": torch.from_numpy(depth_a),
            "im_B_depth": torch.from_numpy(depth_b),
            "nomatch_B": torch.from_numpy(nomatch),
            "K1": k,
            "K2": k.clone(),
            "T_1to2": t_1to2,
            "im_A_identifier": f"{scene}_{files[ia]}_homog",
            "im_B_identifier": f"{scene}_{files[ib]}_homog",
        }
