"""Matcher output -> the per-direction maps the scorer reads.

Layout (identical to scripts/geowarp_sens_common.py::maps_from_match, so the DEV map
dumps under runs/geowarp/sens/dump_{tag}/ read directly; parity pinned by
tests/unit/test_scorer_readout.py):

* ``disp_ab`` (G, G, 2) matched-B minus A-grid, normalized units, on A's grid
* ``cert_ab`` (G, G)    certainty of the A->B half
* ``disp_ba`` (G, G, 2) matched-A minus B-grid, on B's grid (the right half of the
                        warp is laid out (matched-A, B-grid))
* ``cert_ba`` (G, G)    certainty of the B->A half

The matcher of a tag is loaded by :func:`load_matcher` only, which reuses the shipped
metric wrapper's own setup (``roma_warp_consistency._ensure_model``: RoMa v1 indoor,
coarse 560 warp, ``upsample_preds=False``). The map cache and the scorer metric both go
through it, so a head is never trained on maps from one setup and scored on another.
A pair is matched like the wrappers do: one ``model.match`` on two PIL images under
``no_grad``.

RoMa v2 tags: the matcher is a
:class:`gconbench.scorer.v2_maps.V2MapProducer`, a worker process in the romav2 venv that
runs v2 at 640 and pools its maps to the 560 grid exactly as scripts/geowarp_sens_v2.py
does; it answers ``match`` with the same (warp, cert) layout, so everything below
(``match_maps``, the dump format, the cache, the head) is unchanged. Two kinds of tag:

* :data:`V2_RAW_TAG`, untrained 2.0.1 (base weights sha256-pinned), one fixed tag;
* :func:`register_v2_finetune`, one tag per fine-tune checkpoint, built from the sha256 of
  its ``model`` weights, the run id and the step, so a cache or head can never be
  attributed to another checkpoint. The tag is the only link: caches record it per pair,
  heads store it, and :func:`check_matcher` refuses every mix.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAP_KEYS = ("disp_ab", "cert_ab", "disp_ba", "cert_ba")


def _roma_v1_raw(device: str):
    from gconbench.metrics.roma_warp import RoMaWarpConsistency

    return RoMaWarpConsistency(device=device)._ensure_model()


# ----------------------------------------------------------------------------- RoMa v2 tags
V2_RES = 640  # the scorer's v2 operating resolution; maps are pooled to GRID
V2_RAW_TAG = "romav2_201_raw640"
# sha256 of romav2.0.1.pt; pinned against scripts/training/geowarp_v2_lib.ROMAV2_SHA256 in
# tests/unit/test_scorer_v2_maps.py
ROMAV2_BASE_SHA256 = "1557dec0d21b62366465f7ff4d5fdf228cc695d0582e196ad2b80e05230828b7"
ROMAV2_BASE_TAG = "romav2_2.0.1"
_V2_FT_PREFIX = "romav2_201_ft_"


@dataclass(frozen=True)
class V2TagInfo:
    """What a v2 matcher tag stands for. ``weights_sha256`` is the state-dict hash of the
    ``model`` weights of a fine-tune checkpoint (None for the raw tag, whose weights are
    the file ``ROMAV2_BASE_SHA256``)."""

    tag: str
    kind: str  # "raw" | "finetune"
    res: int
    checkpoint: str | None = None
    weights_sha256: str | None = None
    run_id: str | None = None
    step: int | None = None
    model_kind: str | None = None

    def as_record(self) -> dict:
        """The attribution stored next to the tag in every cache record."""
        return {
            "kind": self.kind,
            "res": self.res,
            "base_sha256": ROMAV2_BASE_SHA256,
            "weights_sha256": self.weights_sha256,
            "run_id": self.run_id,
            "step": self.step,
            "model_kind": self.model_kind,
        }


def state_dict_sha256(state_dict) -> str:
    """sha256 over the tensors of a state dict (sorted keys; name, dtype, shape, raw bytes).
    Same bytes as scripts/training/geowarp_v2_lib.state_dict_sha256 (pinned by a test), so
    the hash in a tag equals the hash the probe sidecars carry."""
    import torch

    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(f"{k}|{t.dtype}|{tuple(t.shape)}\n".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def v2_finetune_tag(weights_sha256: str, run_id: str, step: int, res: int = V2_RES) -> str:
    """The tag of a fine-tune checkpoint: weights hash (16 hex), run and step in the name."""
    if len(weights_sha256) != 64 or any(c not in "0123456789abcdef" for c in weights_sha256):
        raise ValueError(f"weights_sha256 must be 64 lowercase hex chars, got {weights_sha256!r}")
    if not run_id or step is None or int(step) < 0:
        raise ValueError(f"a fine-tune tag needs the run id and the step, got {run_id!r}, {step!r}")
    run = re.sub(r"[^A-Za-z0-9._-]", "-", str(run_id))
    return f"{_V2_FT_PREFIX}{run}_s{int(step):06d}_{weights_sha256[:16]}_r{int(res)}"


V2_INFO: dict[str, V2TagInfo] = {
    V2_RAW_TAG: V2TagInfo(V2_RAW_TAG, "raw", V2_RES, weights_sha256=None, model_kind="base")
}


def _roma_v2_loader(tag: str):
    def load(device: str):
        from gconbench.scorer.v2_maps import V2MapProducer

        return V2MapProducer(V2_INFO[tag], device)

    return load


def register_v2_finetune(checkpoint: str | Path) -> str:
    """Hash the ``model`` weights of a fine-tune checkpoint, register its tag in
    :data:`MATCHERS` and return it. CPU only (torch.load with weights_only). Refuses a
    checkpoint of another base, and one without run id or step (it could not be attributed).
    Idempotent: the weights hash is in the tag, so one tag is one set of weights."""
    import torch

    path = Path(checkpoint)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("base") != ROMAV2_BASE_TAG or ck.get("base_sha256") != ROMAV2_BASE_SHA256:
        raise ValueError(
            f"{path}: base {ck.get('base')!r} / sha256 is not RoMa v2 2.0.1 ({ROMAV2_BASE_TAG})"
        )
    step = ck.get("steps", ck.get("step"))
    run_id = ck.get("run_id")
    if "model" not in ck or run_id is None or step is None:
        raise ValueError(f"{path}: needs model, run_id and steps to be attributed")
    sha = state_dict_sha256(ck["model"])
    tag = v2_finetune_tag(sha, run_id, int(step))
    V2_INFO[tag] = V2TagInfo(
        tag,
        "finetune",
        V2_RES,
        checkpoint=str(path),
        weights_sha256=sha,
        run_id=str(run_id),
        step=int(step),
        model_kind=str(ck.get("model_kind", "raw")),
    )
    MATCHERS[tag] = _roma_v2_loader(tag)
    return tag


def v2_info(tag: str) -> V2TagInfo | None:
    """The v2 description of ``tag`` (None for a v1 tag)."""
    return V2_INFO.get(tag)


def check_matcher(expected: str, found, what: str) -> None:
    """Refuse a mix: ``found`` (a tag, or an iterable of tags, e.g. the records of a cache)
    must be exactly ``expected``. A head, a cache and the maps scored with them share one
    tag or none of this runs."""
    tags = {found} if isinstance(found, str) or found is None else set(found)
    if tags != {expected}:
        raise ValueError(
            f"{what}: matcher {sorted(map(str, tags))} != {expected!r}; a cache or head built "
            "on one matcher tag is never evaluated on another tag's maps"
        )


def claim_dump_dir(dump: Path, tag: str) -> dict:
    """Bind a directory of per-pair map dumps to ``tag`` (``dump_meta.json``); a directory
    claimed by another tag is refused. Returns the meta (``median_norm`` per pair id)."""
    dump = Path(dump)
    meta_path = dump / "dump_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        check_matcher(tag, meta.get("matcher"), f"map dump {dump}")
        return meta
    dump.mkdir(parents=True, exist_ok=True)
    meta = {"matcher": tag, "median_norm": {}}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    return meta


def save_dump_meta(dump: Path, meta: dict) -> None:
    Path(dump, "dump_meta.json").write_text(json.dumps(meta), encoding="utf-8")


# Matcher tag -> loader. One scorer head per tag;
# fine-tuned v1 tags join here when their heads are trained, fine-tuned v2 tags through
# register_v2_finetune.
MATCHERS = {"romav1_raw": _roma_v1_raw, V2_RAW_TAG: _roma_v2_loader(V2_RAW_TAG)}


def load_matcher(tag: str, device: str):
    """The frozen matcher of ``tag``, set up exactly as the metric that reads it."""
    if tag not in MATCHERS:
        raise KeyError(f"unknown matcher tag {tag!r}; known: {sorted(MATCHERS)}")
    return MATCHERS[tag](device)


def maps_from_match(warp, cert) -> dict[str, np.ndarray]:
    """Per-pixel maps as float32 numpy from a symmetric warp (1,H,2W,4) and certainty (1,H,2W)."""
    w = warp.shape[2] // 2
    ab = warp[0, :, :w, :]
    ba = warp[0, :, w:, :]
    return {
        "disp_ab": (ab[..., 2:] - ab[..., :2]).float().cpu().numpy(),
        "cert_ab": cert[0, :, :w].float().cpu().numpy(),
        "disp_ba": (ba[..., :2] - ba[..., 2:]).float().cpu().numpy(),
        "cert_ba": cert[0, :, w:].float().cpu().numpy(),
    }


def match_maps(
    model, image_a: np.ndarray, image_b: np.ndarray, device: str
) -> dict[str, np.ndarray]:
    """The maps of one pair of uint8 RGB arrays (the instrument path)."""
    import torch
    from PIL import Image

    with torch.no_grad():
        warp, cert = model.match(Image.fromarray(image_a), Image.fromarray(image_b), device=device)
    return maps_from_match(warp, cert)


def write_dump(path: Path, maps: dict[str, np.ndarray]) -> None:
    """One per-pair map dump: npz with the four MAP_KEYS as float32 (the layout of
    runs/geowarp/sens/dump_*/{pair_id}.npz, scripts/geowarp_sens_common.save_maps)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **{k: np.asarray(maps[k], dtype=np.float32) for k in MAP_KEYS})


def load_dump(path: Path) -> dict[str, np.ndarray]:
    """A per-pair map dump (npz with the four MAP_KEYS) as float32."""
    with np.load(path) as z:
        return {k: np.asarray(z[k], dtype=np.float32) for k in MAP_KEYS}
