"""ScanNet++ training cell: real indoor pairs with laser-scan depth.

Emits exactly the sample dict RoMa's loop consumes (same contract as
``hypersim_pairs.HypersimPairs``), so it drops into the cell scheduler in
``train_geowarp.py`` as one more source:

  im_A, im_B, im_A_depth, im_B_depth, nomatch_B, K1, K2, T_1to2, identifiers

Why this cell earns its share. The replay sources are outdoor (MegaDepth) or
object-centric (BlendedMVS), while every axis the metric is graded on is indoor.
The base checkpoint is ``roma_indoor``, whose upstream training data is ScanNet
v1, so indoor real matching is in-domain for the model but was absent from the
fine-tune. ScanNet++ closes that gap with laser-scan geometry rather than SfM
depth, which is a cleaner label than MegaDepth's.

Depth and the pair list come from the cache built by ``scannetpp_prep.py``;
nothing is ray-cast here. Scenes come from the ``train`` key of
``configs/scannetpp_eval_scenes.json`` and never from ``test``, which is a
disjoint set of scenes downloaded solely to stay held out.

Unmatchable augmentation (``paste_p``) mirrors the other cells: a foreign patch
pasted into B has no counterpart anywhere, and the patched RobustLosses zeroes
the certainty target there. Its draws come from ``sampling.item_rng(seed, stream, i)``
(the trainer passes the run seed and the cell name).
"""

from __future__ import annotations

import json
from pathlib import Path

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
from PIL import Image
from romatch.utils import get_tuple_transform_ops
from sampling import item_rng, paste_foreign
from training_exclusions import load_exclusions, log_removed

CACHE_DIR = "_train_cache"


class ScanNetPPPairs(torch.utils.data.Dataset):
    """Real indoor pairs; depth from the cached laser-scan render."""

    def __init__(
        self,
        root: Path,
        *,
        scenes: list[str] | None = None,
        slice_name: str = "train",
        config_path: Path | None = None,
        ht: int = 560,
        wt: int = 560,
        paste_p: float = 0.15,
        seed: int = 0,
        stream: str = "replay_scannetpp",
        normalize: bool = True,
        depth_resize: str = LOADER_DEFAULT,
        mask_resize: str = MASK_RESIZE_DEFAULT,
        exclusions: Path | str | None = None,
    ) -> None:
        self.depth_resize = check_mode(depth_resize)  # see depth_resize.py
        self.mask_resize = check_mask_mode(mask_resize)  # nomatch_B resize, depth_resize.py
        self.root = Path(root)
        # cached indexes store DATA-ROOT-relative paths; derive the root from our
        # own (data_root()/"scannetpp") rather than importing gconbench, which is
        # not installed in the WSL training venv (that env has RoMa only).
        self._data_root = Path(root).parent
        self.ht, self.wt = int(ht), int(wt)
        self.paste_p = float(paste_p)
        self.seed, self.stream = int(seed), str(stream)  # item draws: sampling.item_rng
        if scenes is None:
            cfg_path = config_path or (
                Path(__file__).resolve().parents[2] / "configs" / "scannetpp_eval_scenes.json"
            )
            cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
            if slice_name != "train":
                raise ValueError("this dataset trains; pass slice_name='train'")
            scenes = list(cfg["train"])

        self.scenes: list[dict] = []
        self.index: list[tuple[int, int, int]] = []  # (scene_idx, i, j)
        # configs/training_exclusions.json "scannetpp": the shared split's test slice
        # (scannetpp_test is never in `train`; the list guards explicit scene lists)
        excluded = load_exclusions("scannetpp", exclusions)
        removed = [sid for sid in scenes if sid in excluded]
        n_removed = 0
        for sid in scenes:
            idx_path = self.root / CACHE_DIR / sid / "index.npz"
            if not idx_path.is_file():
                continue
            z = np.load(idx_path, allow_pickle=False)
            pairs = z["pairs"]
            if sid in excluded:
                n_removed += int(pairs.shape[0])
                continue
            if pairs.shape[0] == 0:
                continue
            s = len(self.scenes)
            self.scenes.append(
                {
                    "id": sid,
                    "images": [str(p) for p in z["images"]],
                    "names": [str(n) for n in z["names"]],
                    "poses": z["poses"],
                    "k": z["k"],
                    "depth_dir": self.root / CACHE_DIR / sid / "depth",
                }
            )
            self.index += [(s, int(a), int(b)) for a, b, *_ in pairs]
        log_removed("scannetpp", removed, len(scenes), n_removed, n_removed + len(self.index))
        if not self.index:
            raise RuntimeError(f"no cached ScanNet++ pairs under {self.root / CACHE_DIR}")

        self.im_ops = get_tuple_transform_ops(resize=(self.ht, self.wt), normalize=normalize)
        self.depth_ops = depth_tuple_ops((self.ht, self.wt), self.depth_resize)

    def __len__(self) -> int:
        return len(self.index)

    def _load(self, scene: dict, i: int):
        img = Image.open(self._data_root / scene["images"][i]).convert("RGB")
        depth = np.load(scene["depth_dir"] / f"{Path(scene['names'][i]).stem}.npy").astype(
            np.float32
        )
        # RoMa treats 0 as "no depth"; the cache uses NaN for mesh holes
        depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
        return img, depth

    def __getitem__(self, n: int):
        s, i, j = self.index[n]
        scene = self.scenes[s]
        im_a, depth_a = self._load(scene, i)
        im_b, depth_b = self._load(scene, j)
        h, w = depth_a.shape

        # images are stored at native resolution, depth at cache resolution
        im_a = im_a.resize((w, h), Image.BILINEAR)
        im_b = im_b.resize((w, h), Image.BILINEAR)

        nomatch_b = np.zeros((h, w), dtype=np.float32)
        rng = item_rng(self.seed, self.stream, n)
        if rng.random() < self.paste_p:
            ds, di = self.index[rng.randrange(len(self.index))][:2]
            donor, _ = self._load(self.scenes[ds], di)
            paste_foreign(rng, im_b, donor.resize((w, h), Image.BILINEAR), nomatch_b)

        t_a = torch.tensor(scene["poses"][i], dtype=torch.float)
        t_b = torch.tensor(scene["poses"][j], dtype=torch.float)
        t_1to2 = t_b @ torch.linalg.inv(t_a)

        k = torch.tensor(scene["k"], dtype=torch.float)
        k1 = k.clone()
        k1[0] *= self.wt / w
        k1[1] *= self.ht / h

        im_a, im_b = self.im_ops((im_a, im_b))
        d_a, d_b = self.depth_ops(
            (torch.from_numpy(depth_a)[None, None], torch.from_numpy(depth_b)[None, None])
        )
        nomatch_t = resize_nomatch_mask(nomatch_b, self.ht, self.wt, self.mask_resize)
        return {
            "im_A": im_a,
            "im_B": im_b,
            "im_A_depth": d_a[0, 0],
            "im_B_depth": d_b[0, 0],
            "nomatch_B": nomatch_t,
            "K1": k1,
            "K2": k1.clone(),
            "T_1to2": t_1to2,
            "im_A_identifier": f"{scene['id']}_{scene['names'][i]}",
            "im_B_identifier": f"{scene['id']}_{scene['names'][j]}",
        }
