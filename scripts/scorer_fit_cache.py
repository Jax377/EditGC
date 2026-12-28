"""Precompute the readout's homography fits of one matcher tag (CPU, all cores).

The scorer's readout fits one homography per direction to the matcher's confident field
(gconbench.scorer.readout.fit_direction). The fit depends on the maps only, not on a
head, and it is the slow part of an evaluation (seconds per direction on one core,
inside a single process). This script computes it once per pair for the DEV held-out
caches and the tripod dump of a matcher tag and writes, under the runs root,
``scorer/fit_cache/<tag>.jsonl`` (one line per pair) and ``<tag>.meta.json``.

Per pair and direction the line holds

* ``fp``: a fingerprint of the two maps the fit was computed from;
* ``h``: the fitted homography (null if none fits), exactly as fit_direction returns it;
* what the check of the all-points start did:
  ``median_all`` the all-points result's median residual, ``replaced`` whether a tile
  start replaced it, ``w_all`` and ``w`` the whole-picture move before and after,
  ``explained_changed`` the number of cells whose "explained by the whole-picture move"
  status differs between the two;
* ``fit_only_pct``: the fit-only reading of this direction (verification finding A5).
  It applies the target rule to the matcher's own maps, with no network: the percent of
  the frame whose confident displacement lies at least 0.25 ref-px from the fitted
  homography, plus the cells with no confident counterpart that the homography does
  not carry out of the frame. The pair's ``fit_only_area_pct`` is the larger direction,
  as the SYM arm combines the local area.

``FitCache`` serves the stored fits to an evaluation in place of fit_direction. A pair
that is not in the cache is fitted as usual, so a result never depends on the cache
being complete, and every ``verify_every``-th hit is recomputed and must be equal bit
for bit.

Usage (main venv, CPU only):
  python scripts/scorer_fit_cache.py --tag v2raw640 --dump-tag romav2_201_raw640
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from gconbench.scorer import homography
from gconbench.scorer import readout as readout_mod
from gconbench.scorer.builder.targets import CUT_REFPX
from gconbench.scorer.cache import read_entry, read_index
from gconbench.scorer.grid import REFPX, cell_centers, in_frame
from gconbench.scorer.maps import load_dump
from gconbench.scorer.paths import runs_path
from gconbench.scorer.readout import CERT_THRESH

# multilum first: its endpoints (tripod false alarms, hit rate at the tripod rate) are read first
HELDOUT = (
    "dev_heldout_multilum",
    "dev_heldout_mask_multilum",
    "dev_heldout",
    "dev_heldout_displace",
    "dev_heldout_mask",
)
DIRECTIONS = ("ab", "ba")
# The real fit, bound once: a cache installed later in this process (FitCache.install) must
# never answer the builder of a cache or the check of another cache.
_REAL_FIT = readout_mod.fit_direction


def fingerprint(disp: np.ndarray, cert: np.ndarray) -> str:
    """Identity of one direction's maps (float32 values and shape)."""
    d = np.ascontiguousarray(disp, dtype=np.float32)
    c = np.ascontiguousarray(cert, dtype=np.float32)
    h = hashlib.blake2b(digest_size=16)
    h.update(str(d.shape).encode())
    h.update(d.tobytes())
    h.update(c.tobytes())
    return h.hexdigest()


def fit_only_area(disp: np.ndarray, cert: np.ndarray, h: np.ndarray | None) -> float:
    """Percent of the frame the target rule marks on the matcher's own maps (see the
    module docstring). Without a fit every cell without a confident counterpart counts
    and no confident cell does."""
    conf = cert > CERT_THRESH
    if h is None:
        return float((~conf).mean() * 100.0)
    grid = cell_centers(cert.shape[0])
    pred = homography.apply_homography(h, grid)
    resid = np.linalg.norm(grid + disp.astype(np.float64) - pred, axis=-1) * REFPX
    explained = ~in_frame(pred) & ~conf
    return float(((conf & (resid >= CUT_REFPX)) | (~conf & ~explained)).mean() * 100.0)


def _move(h: np.ndarray | None, grid: np.ndarray) -> float | None:
    if h is None:
        return None
    return float(
        np.linalg.norm(homography.apply_homography(h, grid) - grid, axis=-1).mean() * REFPX
    )


def _explained(h: np.ndarray | None, grid: np.ndarray, conf: np.ndarray) -> np.ndarray:
    if h is None:
        return np.zeros(conf.shape, dtype=bool)
    return ~in_frame(homography.apply_homography(h, grid)) & ~conf


def fit_record(disp: np.ndarray, cert: np.ndarray) -> dict:
    """One direction: the readout's fit and what the check of the all-points start did."""
    grid = cell_centers(cert.shape[0])
    conf = cert > CERT_THRESH
    src = grid[conf]
    dst = src + disp[conf].astype(np.float64)
    h = _REAL_FIT(disp, cert)
    rec = {
        "fp": fingerprint(disp, cert),
        "n_conf": int(conf.sum()),
        "h": None if h is None else [float(v) for v in h.ravel()],
        "median_all": None,
        "replaced": False,
        "w_all": None,
        "w": _move(h, grid),
        "explained_changed": 0,
        "fit_only_pct": fit_only_area(disp, cert, h),
    }
    if h is None:
        return rec
    # the all-points start alone (fit version 1); src and dst are finite by construction
    h_all = homography._refit(src, dst, np.ones(len(src), dtype=bool), 0.25)
    rec["median_all"] = homography._median_residual(h_all, src, dst)
    rec["w_all"] = _move(h_all, grid)
    if not np.array_equal(h, h_all):
        rec["replaced"] = True
        rec["median"] = homography._median_residual(h, src, dst)
        rec["h_all"] = [float(v) for v in h_all.ravel()]
        rec["explained_changed"] = int(
            (_explained(h, grid, conf) ^ _explained(h_all, grid, conf)).sum()
        )
        rec["fit_only_all_pct"] = fit_only_area(disp, cert, h_all)
    return rec


def pair_record(maps: dict[str, np.ndarray]) -> dict:
    out = {d: fit_record(maps[f"disp_{d}"], maps[f"cert_{d}"]) for d in DIRECTIONS}
    out["fit_only_area_pct"] = max(out[d]["fit_only_pct"] for d in DIRECTIONS)
    return out


class FitCache:
    """Stored fits, looked up by the fingerprint of the maps they were computed from."""

    def __init__(self, path: Path, verify_every: int = 200) -> None:
        meta = json.loads(Path(str(path).replace(".jsonl", ".meta.json")).read_text("utf-8"))
        if meta["fit_version"] != homography.FIT_VERSION:
            raise SystemExit(
                f"{path} holds fits of version {meta['fit_version']}, the code is at "
                f"{homography.FIT_VERSION}"
            )
        self.fits: dict[str, np.ndarray | None] = {}
        raw = Path(path).read_text(encoding="utf-8")
        lines = raw.splitlines(keepends=True)
        if lines and not lines[-1].endswith(chr(10)):
            lines = lines[:-1]  # a line the builder is still writing
        for line in lines:
            if not line.strip():
                continue
            row = json.loads(line)
            if "error" in row:
                continue
            for d in DIRECTIONS:
                h = row[d]["h"]
                self.fits[row[d]["fp"]] = None if h is None else np.array(h).reshape(3, 3)
        self.verify_every = verify_every
        self.hits = self.misses = self.verified = 0
        self._fit = _REAL_FIT

    def fit_direction(self, disp: np.ndarray, cert: np.ndarray) -> np.ndarray | None:
        fp = fingerprint(disp, cert)
        if fp not in self.fits:
            self.misses += 1
            return self._fit(disp, cert)
        self.hits += 1
        h = self.fits[fp]
        if self.verify_every and (self.hits - 1) % self.verify_every == 0:
            fresh = self._fit(disp, cert)
            same = (h is None and fresh is None) or (
                h is not None and fresh is not None and np.array_equal(h, fresh)
            )
            if not same:
                raise RuntimeError(f"the fit cache disagrees with the fit for maps {fp}")
            self.verified += 1
        return h

    def install(self) -> None:
        """Let gconbench.scorer.readout read its fits from this cache."""
        readout_mod.fit_direction = self.fit_direction

    def summary(self) -> str:
        return f"fit cache: {self.hits} hits ({self.verified} recomputed and equal), {self.misses} misses"


def _one(job: tuple[str, str, str, dict]) -> dict:
    kind, where, stem, rec = job
    t0 = time.time()
    try:
        maps = (
            read_entry(Path(where), stem)
            if kind == "heldout"
            else load_dump(Path(where) / f"{stem}.npz")
        )
        out = pair_record(maps)
    except Exception as exc:  # reported in the row, never swallowed
        out = {"error": f"{type(exc).__name__}: {exc}"}
    out.update(kind=kind, stem=stem, secs=time.time() - t0, **rec)
    return out


def jobs_of(tag: str, dump_tag: str) -> list[tuple[str, str, str, dict]]:
    """Tripods first, then every held-out pair once (a stem shared by two caches is one pair)."""
    dump = runs_path(f"scorer/tripod_dumps/{dump_tag}")
    jobs = [("tripod", str(dump), f.stem, {"recipe": "tripod"}) for f in sorted(dump.glob("*.npz"))]
    seen: set[str] = set()
    for c in HELDOUT:
        cache = runs_path(f"scorer/cache/{c}_{tag}")
        for r in read_index(cache):
            if r["stem"] in seen:
                continue
            seen.add(r["stem"])
            m, p = r.get("meta", {}), r.get("params", {})
            rec = {
                "cache": cache.name,
                "recipe": r["recipe"],
                "dataset": r["dataset"],
                "scene": r["scene"],
                "area": m.get("area_frac", m.get("area", p.get("area"))),
                "shift_refpx": m.get("shift_refpx"),
            }
            jobs.append(("heldout", str(cache), r["stem"], rec))
    return jobs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tag", required=True, help="cache name suffix, e.g. v2raw640")
    ap.add_argument(
        "--dump-tag", required=True, help="tripod dump directory name (the matcher tag)"
    )
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, help="first N pairs only (smoke)")
    a = ap.parse_args(argv)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        raise SystemExit("CPU only: set CUDA_VISIBLE_DEVICES=-1")
    out_dir = runs_path("scorer/fit_cache")
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{a.tag}.jsonl"
    meta_path = out_dir / f"{a.tag}.meta.json"
    meta = {
        "fit_version": homography.FIT_VERSION,
        "tag": a.tag,
        "dump_tag": a.dump_tag,
        "cert_thresh": float(CERT_THRESH),
        "cut_refpx": CUT_REFPX,
    }
    if meta_path.is_file() and json.loads(meta_path.read_text("utf-8")) != meta:
        raise SystemExit(f"{meta_path} was written with other settings; remove both files first")
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8", newline="\n")
    jobs = jobs_of(a.tag, a.dump_tag)[: a.limit]
    done: set[str] = set()
    if dst.is_file():
        lines = dst.read_text(encoding="utf-8").splitlines(keepends=True)
        if lines and not lines[-1].endswith(chr(10)):  # a killed writer's half line
            lines = lines[:-1]
            dst.write_text("".join(lines), encoding="utf-8", newline="")
        done = {json.loads(line)["stem"] for line in lines if line.strip()}
    todo = [j for j in jobs if j[2] not in done]
    print(f"[fit-cache] {a.tag}: {len(jobs)} pairs, todo {len(todo)}", flush=True)
    t0 = time.time()
    bad = 0
    with Pool(a.workers) as pool, dst.open("a", encoding="utf-8", newline="\n") as fh:
        for n, row in enumerate(pool.imap_unordered(_one, todo, chunksize=2), 1):
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            bad += "error" in row
            if n % 500 == 0 or n == len(todo):
                print(
                    f"[fit-cache] {n}/{len(todo)} {(time.time() - t0) / n:.2f} s/pair, errors {bad}",
                    flush=True,
                )
    print(f"[fit-cache] done {dst}: errors {bad}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
