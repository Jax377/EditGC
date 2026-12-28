"""Sampling by design for the GeoWarp trainers.

Every random draw of a training run is a pure function of WHERE it is made, never of
what was drawn before it:

  an item's augmentation   (run seed, cell name, item index)   item_rng
  a cell's index order     (run seed, cell name, epoch)        CellIndexStream
  the cell of micro-step m (run seed, m)                       schedule_cell

So the same index gives the same item in any construction, DataLoader worker or val
pass; two run seeds share no stream; and a resume at micro-step k fast-forwards every
stream by counting (consumed_batches, CellIndexStream.seek) without loading data, so
the resumed data stream equals the uninterrupted one (check_stream_resume refuses a
checkpoint of another scheme or seed). Each cell's __getitem__(i) builds its own
random.Random from item_rng and passes it to every helper that draws.

Two item keys. "index" (SCHEME, the default) keys
an item on its index alone, so every pass over a cell repeats its items byte for byte.
"epoch" (SCHEME_EPOCH) keys the draw: the index stream yields Draw(index, epoch,
repeat) and pass e of index i draws from (seed, cell, i, e, repeat), where repeat
counts the earlier draws of i within the pass (always 0 for a permutation; MegaDepth's
weighted stream draws with replacement). The first draw of an index in pass 0 keeps
the "index" key, so an epoch-keyed run equals the index-keyed one until a cell wraps
or repeats an index. Val loaders hand out plain indices: val is the "index" item in
both schemes.

Before this (runs 1 to 4 and the early runs) the draws came from one
random.Random per dataset instance: hs_native's two
DataLoader workers drew the same paste sequence, the per-cell seeds seed+0..+4
overlapped across runs, val content redrew on every pass, and a resumed run replayed
the stream from micro-batch 0. Those runs cannot be reproduced by this module.

romatch's MegadepthScene draws its shake and flip from the GLOBAL numpy RNG inside
__getitem__; KeyedGlobalRng seeds the global numpy and python RNGs from the same key
around that call and restores them afterwards.

Self-contained (hashlib, json, random, numpy, torch) for the WSL training env.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import NamedTuple

import numpy as np
import torch

VAL_SEED = 999  # every val cell of every run: val items are the same across runs
# names this module's stream in every checkpoint, one per item key
SCHEME = "keyed-seed-cell-index/2026-10-14"
SCHEME_EPOCH = "keyed-seed-cell-index-epoch/2026-10-17"
SCHEMES = {"index": SCHEME, "epoch": SCHEME_EPOCH}
ITEM_KEYS = tuple(SCHEMES)
MULTILUM_PAIRS_DEFAULT = "slots24"  # what a checkpoint without the key trained with


def _scheme(item_key: str) -> str:
    if item_key not in SCHEMES:
        raise ValueError(f"item_key {item_key!r} not in {ITEM_KEYS}")
    return SCHEMES[item_key]


def sampling_state(
    seed: int, item_key: str = "index", multilum_pairs: str = MULTILUM_PAIRS_DEFAULT
) -> dict:
    """Checkpoint keys that name the data stream a resume continues: the scheme of the
    item key, the run seed, and the multilum pair mode (it sets two cells' items)."""
    return {
        "sampling": _scheme(item_key),
        "sampling_seed": int(seed),
        "sampling_multilum_pairs": str(multilum_pairs),
    }


def check_stream_resume(
    ck: dict, seed: int, item_key: str = "index", multilum_pairs: str = MULTILUM_PAIRS_DEFAULT
) -> None:
    """Refuse a resume whose stream would not continue the checkpoint's: one written
    before keyed sampling (instance-RNG stream, no key), under another scheme (item key),
    with another --seed, or with another multilum pair mode (a checkpoint without that
    key trained with slots24). A refused run is relaunched, never resumed (A5 iii)."""
    scheme = _scheme(item_key)
    got = ck.get("sampling")
    if got is None:
        raise SystemExit(
            "refusing to resume: the checkpoint was written before keyed sampling (per-dataset "
            "instance RNGs); its data stream cannot be continued. Relaunch the run."
        )
    if got != scheme:
        raise SystemExit(
            f"refusing to resume: checkpoint sampling scheme {got!r}, this launch {scheme!r}"
        )
    if ck.get("sampling_seed") != int(seed):
        raise SystemExit(
            f"refusing to resume: the checkpoint's stream is keyed on seed "
            f"{ck.get('sampling_seed')}, this launch on seed {seed}"
        )
    old_pairs = ck.get("sampling_multilum_pairs", MULTILUM_PAIRS_DEFAULT)
    if old_pairs != multilum_pairs:
        raise SystemExit(
            f"refusing to resume: the checkpoint trained with multilum pairs {old_pairs!r}, "
            f"this launch {multilum_pairs!r}"
        )


def stream_seed(seed: int, *keys: str | int) -> int:
    """64-bit seed from sha256 over the json list [seed, *keys]: a different key in any
    position gives an unrelated seed (no seed+k arithmetic that can collide)."""
    parts = [int(seed), *(k if isinstance(k, str) else int(k) for k in keys)]
    digest = hashlib.sha256(json.dumps(parts).encode()).digest()
    return int.from_bytes(digest[:8], "big")


class Draw(NamedTuple):
    """One draw of a cell's index stream under item_key "epoch": item `index` in pass
    `epoch` of the stream, after `repeat` earlier draws of that index in the pass
    (always 0 for a permutation). A cell's __getitem__ takes it in place of the index
    and draws from item_rng(seed, stream, *split_key(key))."""

    index: int
    epoch: int
    repeat: int = 0


def split_key(key) -> tuple[int, int, int]:
    """(index, epoch, repeat) of a __getitem__ key: a Draw, or a plain index (the
    "index" item key and every val loader), which is pass 0."""
    if isinstance(key, Draw):
        return int(key.index), int(key.epoch), int(key.repeat)
    return int(key), 0, 0


def item_seed(seed: int, stream: str, index: int, epoch: int = 0, repeat: int = 0) -> int:
    """The key of item `index` of the cell `stream` in pass `epoch` (its `repeat`-th
    repeat there): item_rng and KeyedGlobalRng both draw from it. Pass 0, repeat 0 is
    the original sampling key (seed, "item", stream, index); every other draw appends (epoch,
    repeat), a longer json list, so it collides with no other key."""
    if epoch == 0 and repeat == 0:
        return stream_seed(seed, "item", stream, index)
    return stream_seed(seed, "item", stream, index, epoch, repeat)


def item_rng(seed: int, stream: str, index: int, epoch: int = 0, repeat: int = 0) -> random.Random:
    """The only RNG item `index` of the cell `stream` may draw from (in pass `epoch`)."""
    return random.Random(item_seed(seed, stream, index, epoch, repeat))


def paste_foreign(rng: random.Random, im, donor, nomatch: np.ndarray) -> tuple[int, ...]:
    """Paste a random crop of the PIL image `donor` into the PIL image `im` (in place)
    and mark it in `nomatch` (H x W of `im`): those pixels of B have no counterpart
    anywhere (the patched RobustLosses zeroes the certainty target there). The box is
    1/6 to 1/3 of `im` per side, from anywhere in `donor`, to anywhere in `im`.
    Returns (pw, ph, sx0, sy0, tx0, ty0)."""
    w, h = im.size
    pw = rng.randint(w // 6, w // 3)
    ph = rng.randint(h // 6, h // 3)
    sx0 = rng.randint(0, donor.width - pw)
    sy0 = rng.randint(0, donor.height - ph)
    tx0 = rng.randint(0, w - pw)
    ty0 = rng.randint(0, h - ph)
    im.paste(donor.crop((sx0, sy0, sx0 + pw, sy0 + ph)), (tx0, ty0))
    nomatch[ty0 : ty0 + ph, tx0 : tx0 + pw] = 1.0
    return pw, ph, sx0, sy0, tx0, ty0


class KeyedGlobalRng(torch.utils.data.Dataset):
    """A dataset whose __getitem__ draws from the GLOBAL numpy and python RNGs, keyed:
    item i (or a Draw of it) runs with both seeded from its item_seed, and both states
    are restored afterwards, so nothing else in the process sees the reseed. For
    romatch's MegadepthScene (shake and flip read np.random), which the clone keeps
    unedited."""

    accepts_draws = True  # __getitem__ takes Draw keys (item_key "epoch")

    def __init__(self, dataset, *, seed: int, stream: str) -> None:
        self.dataset = dataset
        self.seed, self.stream = int(seed), str(stream)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, key):
        i, epoch, repeat = split_key(key)
        s = item_seed(self.seed, self.stream, i, epoch, repeat)
        np_state, py_state = np.random.get_state(), random.getstate()
        np.random.seed([s >> 32, s & 0xFFFFFFFF])
        random.seed(s)
        try:
            return self.dataset[i]
        finally:
            np.random.set_state(np_state)
            random.setstate(py_state)


def repeats(indices) -> np.ndarray:
    """For every position, how many earlier positions hold the same index."""
    idx = np.asarray(indices)
    order = np.argsort(idx, kind="stable")
    ranks = np.arange(len(idx))
    first = np.r_[True, idx[order][1:] != idx[order][:-1]]
    out = np.empty(len(idx), dtype=np.int64)
    out[order] = ranks - np.maximum.accumulate(np.where(first, ranks, 0))
    return out


class CellIndexStream(torch.utils.data.Sampler):
    """The endless index stream of one cell. Epoch e is a permutation of range(n), or,
    with ``weights``, n draws with replacement in proportion to them (romatch's
    MegaDepth scene weights, as WeightedRandomSampler drew them), both from a generator
    seeded by (seed, stream, e). ``seek(k)`` before iterating starts the stream at
    position k without touching the data; batches are consecutive runs of it, so
    straddling an epoch boundary is fine. ``item_key`` "index" yields the indices;
    "epoch" yields the same indices as Draw(index, epoch, repeat), so the
    key of every draw is a function of its position and a resume stays exact."""

    def __init__(
        self, n: int, *, seed: int, stream: str, weights=None, item_key: str = "index"
    ) -> None:
        if n <= 0:
            raise ValueError(f"{stream}: empty cell")
        _scheme(item_key)
        self.item_key = item_key
        self.n, self.seed, self.stream, self.start = int(n), int(seed), str(stream), 0
        self.p = None
        if weights is not None:
            w = np.asarray(torch.as_tensor(weights, dtype=torch.double), dtype=np.float64)
            if w.shape != (self.n,) or (w < 0).any() or w.sum() <= 0:
                raise ValueError(f"{stream}: {w.shape[0]} weights for {self.n} items")
            self.p = w / w.sum()

    def seek(self, start: int) -> None:
        self.start = int(start)

    def epoch(self, e: int) -> np.ndarray:
        g = np.random.default_rng(stream_seed(self.seed, "order", self.stream, e))
        if self.p is None:
            return g.permutation(self.n)
        return g.choice(self.n, size=self.n, replace=True, p=self.p)

    def __iter__(self):
        e, pos = divmod(self.start, self.n)
        while True:
            idx = self.epoch(e)
            if self.item_key == "index":
                for i in idx[pos:]:
                    yield int(i)
            else:
                rep = np.zeros(self.n, dtype=np.int64) if self.p is None else repeats(idx)
                for i, r in zip(idx[pos:], rep[pos:], strict=True):
                    yield Draw(int(i), e, int(r))
            e, pos = e + 1, 0


def schedule_cell(seed: int, names: list[str], weights: list[float], step: int) -> str:
    """The cell of micro-step `step`, drawn in proportion to `weights` from
    (seed, "schedule", step): a pure function, no state carried between steps."""
    return random.Random(stream_seed(seed, "schedule", step)).choices(names, weights)[0]


def consumed_batches(seed: int, names: list[str], weights: list[float], start: int) -> dict:
    """{cell: micro-batches it served before micro-step `start`}: how far a resume at
    `start` must advance each cell's index stream (in batches)."""
    done = dict.fromkeys(names, 0)
    for m in range(start):
        done[schedule_cell(seed, names, weights, m)] += 1
    return done
