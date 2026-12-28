"""BlendedMVS (low-res set) pair dataset in RoMa v1's training batch contract.

Layout (BlendedMVS.zip, CC BY 4.0):
  {root}/{PID}/blended_images/{fid}.jpg (+ {fid}_masked.jpg, unused)
  {root}/{PID}/cams/pair.txt            viewpoint covisibility list per scene
  {root}/{PID}/cams/{fid}_cam.txt       MVSNet convention: 4x4 world-to-cam
                                        extrinsic, 3x3 intrinsic (image pixels),
                                        depth range line
  {root}/{PID}/rendered_depth_maps/{fid}.pfm   float32 depth, PFM bottom-up

Pairs come from pair.txt (top-scoring source views per reference view), poses
and per-view intrinsics from the cam files, depth from the rendered maps. This
is a replay cell: plain matching supervision,
no appearance manipulation and no random draw: an item is a pure function of its
index, so the cell takes no seed. Self-contained for the WSL env like its siblings;
parsers are unit-tested against synthetic fixtures in
tests/unit/test_extra_cells.py's sibling test_blendedmvs_pairs.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from depth_resize import LOADER_DEFAULT, check_mode, depth_tuple_ops
from PIL import Image
from romatch.utils import get_tuple_transform_ops
from sampling import split_key
from training_exclusions import load_exclusions, log_removed


def read_pfm(path: Path) -> np.ndarray:
    """Minimal PFM reader (grayscale 'Pf'); rows are stored bottom-up."""
    with open(path, "rb") as f:
        header = f.readline().decode("ascii").strip()
        if header != "Pf":
            raise ValueError(f"{path}: not a grayscale PFM ({header!r})")
        dims = f.readline().decode("ascii")
        while dims.startswith("#"):
            dims = f.readline().decode("ascii")
        m = re.match(r"^\s*(\d+)\s+(\d+)\s*$", dims)
        if not m:
            raise ValueError(f"{path}: bad PFM dims line {dims!r}")
        w, h = int(m.group(1)), int(m.group(2))
        scale = float(f.readline().decode("ascii").strip())
        endian = "<" if scale < 0 else ">"
        data = np.fromfile(f, endian + "f4", count=w * h)
    return np.flipud(data.reshape(h, w)).astype(np.float32).copy()


def read_depth(path: Path) -> np.ndarray:
    """Rendered depth with every non-finite value mapped to 0 (romatch's "no geometry").

    Until 2026-10-12 the loader called ``np.nan_to_num`` with its defaults, which
    maps +-inf to +-float max (3.4e38 in float32): romatch then saw a valid,
    absurdly distant surface instead of a hole. Same rule as hypersim_pairs.py and
    the ScanNet++ loaders. Regression: tests/unit/test_blendedmvs_pairs.py.
    """
    return np.nan_to_num(read_pfm(path), nan=0.0, posinf=0.0, neginf=0.0)


def read_cam(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """MVSNet cam file -> (4x4 world-to-cam extrinsic, 3x3 intrinsic)."""
    toks = path.read_text().split()
    i_ext = toks.index("extrinsic") + 1
    ext = np.array(toks[i_ext : i_ext + 16], dtype=np.float64).reshape(4, 4)
    i_int = toks.index("intrinsic") + 1
    k = np.array(toks[i_int : i_int + 9], dtype=np.float64).reshape(3, 3)
    return ext, k


def read_pairs(path: Path, top_k: int = 10, min_score: float = 0.0) -> list[tuple[int, int]]:
    """pair.txt -> [(ref_id, src_id), ...] using the top-k scored source views."""
    toks = path.read_text().split()
    n = int(toks[0])
    out = []
    i = 1
    for _ in range(n):
        ref = int(toks[i])
        i += 1
        m = int(toks[i])
        i += 1
        for j in range(m):
            src, score = int(toks[i + 2 * j]), float(toks[i + 2 * j + 1])
            if j < top_k and score > min_score:
                out.append((ref, src))
        i += 2 * m
    return out


class BlendedMVSPairs(torch.utils.data.Dataset):
    accepts_draws = True  # a sampling.Draw key reads its index; nothing to redraw

    def __init__(
        self,
        data_root: Path,
        scenes: list[str] | None = None,
        ht: int = 448,
        wt: int = 448,
        top_k: int = 10,
        min_score: float = 0.0,
        exclusions: Path | None = None,
        depth_resize: str = LOADER_DEFAULT,
    ) -> None:
        self.depth_resize = check_mode(depth_resize)  # see depth_resize.py
        self.root = Path(data_root)
        self.ht, self.wt = ht, wt
        self.im_ops = get_tuple_transform_ops(resize=(ht, wt), normalize=True)
        self.depth_ops = depth_tuple_ops((ht, wt), depth_resize)
        if scenes is None:
            scenes = sorted(
                p.name for p in self.root.iterdir() if (p / "cams" / "pair.txt").is_file()
            )
        # configs/training_exclusions.json: 5bf21799d43923194842c001, photo layer
        # misregistered against its mesh render (audit 2026-10-11, B). Its pair list
        # is read only to count what the exclusion removes.
        excluded = load_exclusions("blendedmvs", exclusions)
        removed: list[str] = []
        n_removed = 0
        self.index: list[tuple[str, int, int]] = []
        for s in scenes:
            pairs = read_pairs(
                self.root / s / "cams" / "pair.txt", top_k=top_k, min_score=min_score
            )
            if s in excluded:
                removed.append(s)
                n_removed += len(pairs)
                continue
            self.index.extend((s, ref, src) for ref, src in pairs)
        log_removed("blendedmvs", removed, len(scenes), n_removed, n_removed + len(self.index))
        if not self.index:
            raise ValueError(f"no BlendedMVS pairs under {data_root}")

    def __len__(self) -> int:
        return len(self.index)

    def _view(self, scene: str, fid: int):
        sdir = self.root / scene
        im = Image.open(sdir / "blended_images" / f"{fid:08d}.jpg").convert("RGB")
        depth = read_depth(sdir / "rendered_depth_maps" / f"{fid:08d}.pfm")
        ext, k = read_cam(sdir / "cams" / f"{fid:08d}_cam.txt")
        return im, depth, ext, k

    def __getitem__(self, key):
        scene, a, b = self.index[split_key(key)[0]]
        im_a, depth_a, ext_a, k_a = self._view(scene, a)
        im_b, depth_b, ext_b, k_b = self._view(scene, b)
        t_1to2 = torch.tensor(ext_b @ np.linalg.inv(ext_a), dtype=torch.float)

        def scale_k(k, im):
            k = torch.tensor(k, dtype=torch.float)
            k[0] *= self.wt / im.width
            k[1] *= self.ht / im.height
            return k

        k1, k2 = scale_k(k_a, im_a), scale_k(k_b, im_b)
        im_a, im_b = self.im_ops((im_a, im_b))
        depth_a = torch.from_numpy(depth_a)  # already finite, holes = 0 (read_depth)
        depth_b = torch.from_numpy(depth_b)
        depth_a, depth_b = self.depth_ops((depth_a[None, None], depth_b[None, None]))
        return {
            "im_A": im_a,
            "im_B": im_b,
            "im_A_depth": depth_a[0, 0],
            "im_B_depth": depth_b[0, 0],
            "K1": k1,
            "K2": k2,
            "T_1to2": t_1to2,
            "im_A_identifier": f"{scene}_{a:08d}_bmvs",
            "im_B_identifier": f"{scene}_{b:08d}_bmvs",
        }
