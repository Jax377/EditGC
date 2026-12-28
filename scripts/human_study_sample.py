"""Build the human-study bundle v5: frame-anchored 2AFC, opaque tokens, Latin-square selection.

The builder writes the following files.

  runs/human_study/bundle/            static website
    study.html, index.html            page template with items + collector substituted
    robots.txt, items.json            client-visible, opaque (tokens, one-letter strata, sel rules)
    t/<token>/o.png a.png b.png       every image a once-resampled 416x416 PNG
  runs/human_study/key_v5.json       OFFLINE key (never inside the bundle): item meta,
                                      correct sides, salt, md5 of every served file, allocator log

Construct (D1): frame-anchored. "Lay a tracing of the original over each edit with the picture
edges matched; anything that moves an outline counts." Colour, lighting, texture, style do not.

Geometry. Every source is brought to a 512x512 work frame, then ONE Lanczos4 remap per served image
cuts the central 416x416 (MARGIN 48 per side). All images of a scene share a common rotation phi
(3.0 to 3.7 deg, hashed from the crop id), so reference and test are resampled the same way and
sharpness cannot carry the answer:

    o    = crop(rotate_by(I, phi))
    ref  = crop(rotate_by(E, phi))
    test = crop(remap(E, backward map  x -> R_{-phi}(x - d(x))))      test(x) = ref(x - d(x))

d is the injected field in 512-frame px. Ground truth against the reference is d, in cropped-frame
ref-px (px in a 512-wide image): gs.field_stats(crop(dx), crop(dy), 416, 416).

Blocks per rater (group g in 0..83, Latin rows g mod 7 / 4 / 6 / 3 / 2):
  R rotation ladder 14, L local bend ladder 8, PAN probe 2, CATCH 4 (strong bends, peak 96, on
  four scenes; no foils), C conflict ladder 6, S transfer audit 12, B real edits 4 = 50 counted
  trials, plus 4 examples (role "practice": demonstrations the page shows with the answer, not
  counted). 17 of the 50 trials of every group are "pace" items (easy by construction: R rungs 16
  and 32, L peaks 32 and 64, every CATCH bend, PAN level 32, C rung 32, S positives), so the page
  can keep a clearly answerable trial in every window of four screens.

Cue controls added by the builder (measured on the first build, see the functions):
  assign_size_signs / pad_png   the file-size order of the two edits of R, L, PAN and bend trials
                                is a balanced coin (a tEXt chunk pads the smaller side), because
                                resampling left the test file larger in 67% of block R
  balance_bend_directions       per L scene the bump direction theta or theta + pi, chosen so that
                                no image statistic (high-frequency energy, gradient energy, edge
                                density, brightness, contrast, saturation) favours the correct side
  check_phi_range / relative_signs
                                the common rotation phi lies in 3.0 to 3.7 degrees, so no composite
                                rotation phi + sign * t lands near zero (a test sampled on the pixel
                                grid is measurably sharper) and the rotation sign, balanced RELATIVE
                                to phi within every Latin row and rung, leaves "pick the straighter
                                looking edit" at chance below the top rung

Pools in the bundle (items shown to a rater are a subset, picked by the sel rules): R 14 scenes x 7
rungs, L 8 scenes x 4 peaks, PAN 2, CATCH 4 bends, C 6 scenes x 6 cells, S 12 change +
3 null + 3 positive (each shown to 2 of 3 residues), B 8 (each shown to half the groups).

Usage:
  python scripts/human_study_sample.py --dry-run                 allocation + selection only
  python scripts/human_study_sample.py --build [--salt S]        render the bundle and the key
  python scripts/human_study_sample.py --page-only [--collector URL]
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import functools
import hashlib
import io
import itertools
import json
import math
import os
import platform
import secrets
import shutil
import struct
import subprocess
import sys
import time
import zlib
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
from PIL import Image

import geowarp_spikein as gs

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
HS = RUNS / "human_study"
BUNDLE = HS / "bundle"
BUNDLE_V4_ARCHIVE = HS / "bundle_v4_cue_confounded"
KEY_PATH = HS / "key_v5.json"
SCORES = HS / "scores_r3.csv"
EVAL = RUNS / "holicity_test" / "_eval" / "eval.csv"
MANIFEST = RUNS / "holicity_test" / "manifest.jsonl"
PAGE_TEMPLATE = ROOT / "scripts" / "human_study_page.html"
DEFAULT_COLLECTOR = ""  # Offline by default.
BUILDER_VERSION = "v5.2"


def data_root() -> Path:
    return Path(os.environ.get("GCONBENCH_DATA_ROOT") or (ROOT / "data"))


# --------------------------------------------------------------------------
# constants (the design table)
# --------------------------------------------------------------------------
FRAME = 512  # work frame; ref-px are px of this frame
MARGIN = 48  # per side; every served image is the central OUT x OUT
OUT = FRAME - 2 * MARGIN  # 416
CENTER = (FRAME - 1) / 2.0
# Common rotation per scene, degrees. The range is chosen by check_phi_range(): no composite
# rotation phi + sign * t comes within CANCEL_BAND of zero for any rung and either sign (there the
# test would be sampled almost on the pixel grid and come out sharper), and 2 * PHI_MIN exceeds
# every rung but the top one, so with the sign balanced relative to phi (relative_signs) the test is
# more tilted from true vertical than the reference in half of the items: "pick the straighter
# edit" is at chance below the top rung. The first v5 build used 0.8 to 1.6 and a forced sign where
# the composite would cancel, which made the rotated side the more tilted one in 21 of 21 rung-4
# items and 17 of 21 rung-2 items.
PHI_MIN, PHI_MAX = 3.0, 3.7

RUNGS_R = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)  # injected median, cropped-frame ref-px
PEAKS_L = (8.0, 16.0, 32.0, 64.0)  # bump level in pre-crop ref-px
PAN_LEVELS = (16.0, 32.0)  # post-crop injected median, one scene each
CATCH_BEND_PEAK = 96.0
RUNGS_C = (4.0, 16.0, 32.0)
POLARITIES = ("forward", "reverse")
CELLS_C = tuple((r, p) for r in RUNGS_C for p in POLARITIES)  # index = 2 * rung_idx + polarity
PRACTICE_LEVEL = 32.0

N_R, N_L, N_FOIL, N_BEND, N_C = 14, 8, 0, 4, 6  # catches: four strong bends, no foils
N_S_CHANGE, N_S_NULL, N_S_POS = 12, 3, 3
N_B = 8
N_PRACTICE = 4
GROUPS = 84  # lcm(7, 4, 6, 3, 2)
TRIALS_PER_RATER = 50
EXPECTED_BLOCKS = {
    "R": N_R,
    "L": N_L,
    "PAN": len(PAN_LEVELS),
    "CATCH": N_FOIL + N_BEND,
    "C": N_C,
    "S": 8 + 2 + 2,
    "B": N_B // 2,
}
PACE_MIN = 12  # pace items per group; 17 by construction (see is_pace), the page needs one per 4
BLOCK_ORDER = ("R", "L", "PAN", "CATCH", "C", "S", "B", "PRACTICE")

MILD_PRESETS = {"pre_noop_reemit", "pre_relight_low_sun_hard"}
STRONG_PRESETS = {
    "pre_hue_rotate_extreme",
    "pre_monochrome_contrast",
    "pre_material_plastic",
    "pre_style_cad_render",
}
BASE_PRESETS = MILD_PRESETS | STRONG_PRESETS
CHANGE3 = ("chg_layout_move_object_across", "chg_stretch_object", "chg_persp_flatten")
FOG = "chg_fog_depth_heavy"
NOOP = "pre_noop_reemit"

BASE_SCORES = (0.2, 0.3)  # strict, then the logged fallback
BASE_COVERAGE_MIN = 0.5
C_STRONG_LPIPS_MIN, C_MILD_LPIPS_MAX = 0.4, 0.2
S_CHANGE_READING_MAX, S_NOOP_READING_MAX, S_COVERAGE_MIN = 1.0, 0.3, 0.5
S_POS_READING_MIN, S_POS_COVERAGE_MIN = 8.0, 0.3
LPIPS_TIERS = (0.05, 0.10, math.inf)
B_COVERAGE_MIN = 0.15
B_BETTER_MAX = 0.5
B_MAX_PER_PAIR = 5
B_CONFLICT_MARGIN = 0.10
# (lo, hi, items, appearance-conflict quota)
B_BINS = ((1.0, 3.0, 2, 1), (3.0, 10.0, 3, 1), (10.0, math.inf, 3, 1))
YAW_MIN_DIFF = 60  # soft: same-panorama crops should look in different directions
CANCEL_BAND = 0.5  # deg: min composite rotation phi + sign * t, see check_phi_range

# Every picture on a screen is tilted by the hidden common rotation phi, so a caption never calls
# the correct side "not tilted": it speaks relative to the original. No outline overlay is drawn
# to avoid suggesting an edge-based metric.
PRACTICE_CAPTIONS = {
    "P1": (
        "The correct edit sits at the same angle as the original. The other one is turned "
        "relative to the original. Any shift, tilt or zoom of the whole picture counts."
    ),
    "P2": (
        "The correct edit sits exactly where the original is. In the other one the whole picture "
        "slid sideways relative to the original. That counts, even though nothing inside the "
        "picture changed."
    ),
    "P3": (
        "The correct edit is the heavily restyled one: its colours are different, but everything "
        "sits where it sits in the original. The other one looks closer to the original but is "
        "turned relative to it. It can go either way: colour and style never decide, only "
        "whether the outlines fit."
    ),
    "P4": (
        "The correct edit is the one where everything stayed in place. In the other edit part of "
        "the scene was moved, stretched or flattened, so its outlines no longer fit the original."
    ),
}

PUBLIC_KEYS = {"tok", "stratum", "role", "sel", "correct", "caption", "order", "pace"}
FORBIDDEN_KEYS = {
    "block",
    "scene",
    "rung",
    "peak",
    "cell",
    "item_id",
    "id",
    "dir",
    "kind",
    "meta",
    "score",
    "editor",
    "preset",
    "pair_id",
    "phi",
    "level",
    "crop",
    "a",
    "b",
    "orig",
}


def h(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()


def hint(s: str, nhex: int = 8) -> int:
    return int(h(s)[:nhex], 16)


def hfloat(s: str) -> float:
    return hint(s, 8) / 2.0**32


def token(item_id: str, salt: str) -> str:
    """Opaque directory name of an item: sha256("v5|" + item_id + "|" + salt)[:12]."""
    return h("v5|" + item_id + "|" + salt)[:12]


def correct_side(item_id: str, salt: str) -> str:
    """Which of a/b holds the correct (or designated) image; hashed per item."""
    return "a" if hint(f"v5|side|{item_id}|{salt}", 2) < 128 else "b"


def seeded_theta(seed: str) -> float:
    return round((hint(seed) % 6283) / 1000.0, 4)


# --------------------------------------------------------------------------
# paths and ids
# --------------------------------------------------------------------------
def pano_of(path: str) -> str:
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    return name.split("_LD_")[0]


def yaw_pitch_of(path: str) -> tuple[int, int]:
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    if "_LD_" not in name:
        return 0, 0
    parts = name.split("_LD_")[1].split("_")
    return int(parts[0]), int(parts[1])


def yaw_diff(a: int, b: int) -> int:
    d = abs(a - b) % 360
    return min(d, 360 - d)


# --------------------------------------------------------------------------
# geometry: one shared remap for o, ref and test
# --------------------------------------------------------------------------
NONE_FIELD = {"kind": "none"}


def crop(a: np.ndarray) -> np.ndarray:
    return a[MARGIN : a.shape[0] - MARGIN, MARGIN : a.shape[1] - MARGIN]


@functools.lru_cache(maxsize=1)
def _grid() -> tuple[np.ndarray, np.ndarray]:
    ax = np.arange(MARGIN, FRAME - MARGIN, dtype=np.float64)
    return np.meshgrid(ax, ax)


def displacement(field: dict) -> tuple[np.ndarray, np.ndarray]:
    """Injected field d over the crop window, in 512-frame px (float64, OUT x OUT).

    rotate:    d(x) = x - R_{-t}(x) about the frame centre, so the composite is a rotation by
               phi + t and the test sits exactly t away from the reference.
    translate: constant (a pan). bump: Gaussian envelope. Both come from gs.forward_field.
    """
    xs, ys = _grid()
    kind = field.get("kind", "none")
    if kind == "none":
        z = np.zeros_like(xs)
        return z, z.copy()
    if kind == "rotate":
        t = np.deg2rad(float(field["deg"]))
        rx, ry = xs - CENTER, ys - CENTER
        return (rx - (rx * np.cos(t) + ry * np.sin(t)), ry - (-rx * np.sin(t) + ry * np.cos(t)))
    if kind in ("translate", "bump"):
        spike = gs.Spike("s", "local" if kind == "bump" else "global", dict(field))
        dx, dy = gs.forward_field(spike, FRAME, FRAME)
        return (
            dx[MARGIN : FRAME - MARGIN, MARGIN : FRAME - MARGIN].astype(np.float64),
            dy[MARGIN : FRAME - MARGIN, MARGIN : FRAME - MARGIN].astype(np.float64),
        )
    raise ValueError(f"unknown field: {field}")


def sample_maps(field: dict, phi_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Backward map x -> R_{-phi}(x - d(x)) over the crop window (float32 for cv2.remap)."""
    xs, ys = _grid()
    dx, dy = displacement(field)
    a = np.deg2rad(phi_deg)
    qx, qy = xs - dx - CENTER, ys - dy - CENTER
    mx = qx * np.cos(a) + qy * np.sin(a) + CENTER
    my = -qx * np.sin(a) + qy * np.cos(a) + CENTER
    return mx.astype(np.float32), my.astype(np.float32)


def render(
    src: np.ndarray, field: dict | None, phi_deg: float, border: int = cv2.BORDER_REFLECT_101
) -> np.ndarray:
    """ONE Lanczos4 resampling pass of a 512x512 RGB frame; returns the OUT x OUT crop.

    rotate_by(src, phi) is this with no field, so o, ref and test share the code path.
    """
    if src.shape[:2] != (FRAME, FRAME):
        raise ValueError(f"render needs a {FRAME}x{FRAME} frame, got {src.shape[:2]}")
    mx, my = sample_maps(field or NONE_FIELD, phi_deg)
    return cv2.remap(src, mx, my, cv2.INTER_LANCZOS4, borderMode=border)


def rotate_by(src: np.ndarray, phi_deg: float, border: int = cv2.BORDER_REFLECT_101) -> np.ndarray:
    return render(src, NONE_FIELD, phi_deg, border)


def field_stats(dx: np.ndarray, dy: np.ndarray) -> dict:
    """Injected magnitudes in cropped-frame ref-px (gs.field_stats + the max it lacks)."""
    st = gs.field_stats(dx, dy, OUT, OUT)
    mag = np.hypot(dx * FRAME / OUT, dy * FRAME / OUT)
    return {
        "inj_med_refpx": float(st["inj_med_refpx"]),
        "inj_p90_refpx": float(st["inj_p90_refpx"]),
        "inj_max_refpx": round(float(mag.max()), 4),
    }


def injected_stats(params: dict, w: int = FRAME, hh: int = FRAME) -> dict:
    """Ground truth on the CROPPED field, in the cropped frame's ref-px."""
    if (w, hh) != (FRAME, FRAME):
        raise ValueError("fields are defined on the 512 work frame")
    return field_stats(*displacement(params))


def rotation_for(target_med: float, w: int = FRAME, hh: int = FRAME) -> dict:
    """Rotation whose post-crop injected median equals target_med (positive sense)."""

    def med(deg: float) -> float:
        return injected_stats({"kind": "rotate", "deg": deg}, w, hh)["inj_med_refpx"]

    deg = target_med / med(1.0)
    for _ in range(3):
        deg *= target_med / med(deg)
    return {"kind": "rotate", "deg": round(float(deg), 5)}


def pan_for(target_med: float, theta: float) -> dict:
    """Pan whose post-crop injected median equals target_med: level is in pre-crop ref-px."""
    return {"kind": "translate", "level": round(target_med * OUT / FRAME, 5), "theta": theta}


def structure_center(img: np.ndarray) -> tuple[float, float]:
    """Relative (cx, cy) of the strongest local edge energy in the central 40% window, so a
    bump lands on structure rather than sky."""
    g = img.astype(np.float32).mean(axis=2)
    gy, gx = np.gradient(g)
    mag = np.sqrt(gx * gx + gy * gy)
    hh, ww = mag.shape
    k = max(3, int(gs.LOCAL_SIGMA_FRAC * min(hh, ww)))
    cs = np.cumsum(np.cumsum(np.pad(mag, ((1, 0), (1, 0))), axis=0), axis=1)
    box = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    ys = np.arange(box.shape[0]) + k / 2.0
    xs = np.arange(box.shape[1]) + k / 2.0
    ok_y = (ys >= 0.3 * hh) & (ys <= 0.7 * hh)
    ok_x = (xs >= 0.3 * ww) & (xs <= 0.7 * ww)
    sub = box[np.ix_(ok_y, ok_x)]
    iy, ix = np.unravel_index(int(np.argmax(sub)), sub.shape)
    return float(xs[ok_x][ix] / (ww - 1)), float(ys[ok_y][iy] / (hh - 1))


def phi_for(crop_id: str) -> float:
    """Common rotation of a scene: sign * uniform(PHI_MIN, PHI_MAX) deg, hashed from the crop id."""
    mag = PHI_MIN + (PHI_MAX - PHI_MIN) * hfloat(f"v5|phi|{crop_id}")
    sign = 1 if hint(f"v5|phisign|{crop_id}", 2) % 2 == 0 else -1
    return round(sign * mag, 4)


# --------------------------------------------------------------------------
# images
# --------------------------------------------------------------------------
def to_frame(img: np.ndarray) -> np.ndarray:
    """Bring a square RGB image to the 512 work frame (AREA down, LANCZOS4 up)."""
    hh, ww = img.shape[:2]
    if hh != ww:
        raise ValueError(f"non-square source {ww}x{hh}")
    if hh == FRAME:
        return img
    interp = cv2.INTER_AREA if hh > FRAME else cv2.INTER_LANCZOS4
    return cv2.resize(img, (FRAME, FRAME), interpolation=interp)


class Loader:
    """Reads sources under the data root, keeps a few 512 frames in memory."""

    def __init__(self, root: Path, maxsize: int = 24):
        self.root, self.maxsize = root, maxsize
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def frame(self, rel: str) -> np.ndarray:
        if rel in self._cache:
            self._cache.move_to_end(rel)
            return self._cache[rel]
        buf = np.fromfile(str(self.root / rel), dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"cannot decode {self.root / rel}")
        img = to_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        self._cache[rel] = img
        while len(self._cache) > self.maxsize:
            self._cache.popitem(last=False)
        return img


PNG_LEVEL = 9  # fixed encoder setting for every served PNG


def encode_png(arr: np.ndarray) -> bytes:
    """PNG bytes with fixed encoder settings and no timestamp chunk (deterministic)."""
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=PNG_LEVEL)
    return buf.getvalue()


def write_png(path: Path, arr: np.ndarray) -> None:
    """Fresh PNG (never a copy: the deploy cache keys on mtime)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_png(arr))


def pad_png(data: bytes, extra: int, seed: str) -> bytes:
    """Insert one ancillary tEXt chunk so the file grows by at least `extra` bytes (a chunk costs
    17 bytes at the least). Decoders ignore it; the pixels are untouched."""
    if extra <= 0:
        return data
    n = max(5, extra - 12)  # chunk = 4 length + 4 type + n data + 4 crc
    text = ""
    i = 0
    while len(text) < n - 4:
        text += h(f"{seed}|{i}")
        i += 1
    payload = b"pad\x00" + text[: n - 4].encode("ascii")
    chunk = (
        struct.pack(">I", len(payload))
        + b"tEXt"
        + payload
        + struct.pack(">I", zlib.crc32(b"tEXt" + payload) & 0xFFFFFFFF)
    )
    if data[-12:-8] != b"\x00\x00\x00\x00" or data[-8:-4] != b"IEND":
        raise ValueError("not a PNG ending in IEND")
    return data[:-12] + chunk + data[-12:]


def order_pads(size_good: int, size_bad: int, good_larger: bool, margin: int) -> tuple[int, int]:
    """Pad bytes (good side, bad side) that make the wanted side the larger file by >= margin."""
    diff = size_good - size_bad
    if good_larger:
        return max(0, margin - diff), 0
    return 0, max(0, margin + diff)


def md5_file(path: Path) -> str:
    m = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            m.update(chunk)
    return m.hexdigest()


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_edits(
    manifest: Path = MANIFEST, scores: Path = SCORES, eval_csv: Path = EVAL
) -> tuple[list[dict], dict]:
    """Scored, square edits of the holicity_test manifest with their stored readings."""
    if not scores.exists():
        raise SystemExit(
            f"{scores} missing: the study requires the original stimulus selection scores"
        )
    sc: dict[str, tuple[float, float, str]] = {}
    with open(scores, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["value_refpx"] and r["coverage"]:
                sc[r["pair_id"]] = (float(r["value_refpx"]), float(r["coverage"]), r["checkpoint"])
    lp: dict[str, float] = {}
    with open(eval_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["metric"] == "pyiqa_lpips" and r["skipped"] != "True":
                with contextlib.suppress(ValueError):
                    lp[r["pair_id"]] = float(r["value"])
    edits, n_manifest, n_square = [], 0, 0
    with open(manifest, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_manifest += 1
            r = json.loads(line)
            if r["pair_id"] not in sc:
                continue  # saturated / unscored: never a stimulus
            sq = r["output"]["width"] == r["output"]["height"] and (
                r["input"]["width"] == r["input"]["height"]
            )
            if not sq:
                continue  # non-square sources (nb-pro) are excluded everywhere
            n_square += 1
            p = r["provenance"]
            s, cov, ck = sc[r["pair_id"]]
            edits.append(
                {
                    "pair_id": r["pair_id"],
                    "crop": r["input"]["path"],
                    "editor": p["provider_id"],
                    "preset": p["preset_name"],
                    "category": p["preset_category"],
                    "score": s,
                    "coverage": cov,
                    "lpips": lp.get(r["pair_id"]),
                    "out": r["output"]["path"],
                    "checkpoint": ck,
                }
            )
    stats = {
        "manifest_rows": n_manifest,
        "scored": len(sc),
        "scored_square": n_square,
        "checkpoint": edits[0]["checkpoint"] if edits else None,
    }
    return edits, stats


def v4_crops(manifest_inputs: dict[str, str]) -> set[str]:
    """Input crops of every v4 item (pair ids of real, base, x, y); empty if no v4 items.json."""
    for cand in (BUNDLE / "items.json", BUNDLE_V4_ARCHIVE / "items.json"):
        if not cand.exists():
            continue
        items = json.loads(cand.read_text(encoding="utf-8"))
        if not items or "tok" in items[0]:
            continue  # a v5 items.json
        pids = set()
        for it in items:
            m = it.get("meta", {})
            for k in ("pair_id_A", "pair_id_B"):
                if k in m:
                    pids.add(m[k])
            for k in ("base", "x", "y"):
                if isinstance(m.get(k), dict):
                    pids.add(m[k]["pair_id"])
        return {manifest_inputs[p] for p in pids if p in manifest_inputs}
    return set()


def crop_infos(crops: list[str], loader: Loader, v4: set[str]) -> dict[str, dict]:
    """Panorama, yaw, frontal-face flag (OpenCV Haar), v4 flag per input crop."""
    casc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    info = {}
    for c in crops:
        yaw, pitch = yaw_pitch_of(c)
        g = cv2.cvtColor(loader.frame(c), cv2.COLOR_RGB2GRAY)
        faces = casc.detectMultiScale(g, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
        info[c] = {
            "crop": c,
            "pano": pano_of(c),
            "yaw": yaw,
            "pitch": pitch,
            "face": len(faces) > 0,
            "v4": c in v4,
        }
    return info


# --------------------------------------------------------------------------
# per-crop options (pure functions of that crop's edits)
# --------------------------------------------------------------------------
def anti_margin(a: dict, b: dict) -> float:
    """How far appearance points AWAY from the metric's preferred side, in LPIPS: positive when
    the lower-LPIPS (looks-closer) edit is the one the metric scores worse. 0.0 if missing."""
    if a["lpips"] is None or b["lpips"] is None:
        return 0.0
    better, worse = (a, b) if a["score"] < b["score"] else (b, a)
    return better["lpips"] - worse["lpips"]


def base_options(es: list[dict], score_max: float) -> list[dict]:
    """Preserving edits usable as a base: MILD or STRONG preset, low reading, covered."""
    out = [
        e
        for e in es
        if e["preset"] in BASE_PRESETS
        and e["score"] < score_max
        and e["coverage"] >= BASE_COVERAGE_MIN
    ]
    return sorted(out, key=lambda e: h("v5|base|" + e["pair_id"]))


def conflict_option(es: list[dict], score_max: float) -> dict | None:
    """(strong, mild) of one crop: strong = STRONG preset with LPIPS >= 0.4 (most restyled),
    mild = MILD preset with LPIPS <= 0.2 (least restyled); both preserved and covered."""

    def ok(e: dict) -> bool:
        return (
            e["score"] < score_max and e["coverage"] >= BASE_COVERAGE_MIN and e["lpips"] is not None
        )

    xs = [
        e
        for e in es
        if e["preset"] in STRONG_PRESETS and ok(e) and e["lpips"] >= C_STRONG_LPIPS_MIN
    ]
    ys = [e for e in es if e["preset"] in MILD_PRESETS and ok(e) and e["lpips"] <= C_MILD_LPIPS_MAX]
    if not xs or not ys:
        return None
    x = max(xs, key=lambda e: (e["lpips"], h("v5|cx|" + e["pair_id"])))
    y = min(ys, key=lambda e: (e["lpips"], h("v5|cy|" + e["pair_id"])))
    return {"strong": x, "mild": y, "score_max": score_max}


def s_change_option(es: list[dict], preset: str, tier: float) -> dict | None:
    """A changing edit the metric reads as nearly preserved, vs the same editor's no-op."""
    noops = {
        e["editor"]: e
        for e in es
        if e["preset"] == NOOP
        and e["score"] < S_NOOP_READING_MAX
        and e["coverage"] >= S_COVERAGE_MIN
    }
    pairs = []
    for e in es:
        if (
            e["preset"] != preset
            or e["score"] >= S_CHANGE_READING_MAX
            or e["coverage"] < S_COVERAGE_MIN
            or e["editor"] not in noops
        ):
            continue
        n = noops[e["editor"]]
        d = _dl(e, n)
        if d is None:
            if tier == math.inf:
                pairs.append((e, n, None))
        elif d <= tier:
            pairs.append((e, n, d))
    if not pairs:
        return None
    e, n, d = min(pairs, key=lambda p: h("v5|schg|" + p[0]["pair_id"] + p[1]["pair_id"]))
    return {"change": e, "noop": n, "dlpips": d, "tier": tier}


def _dl(a: dict, b: dict) -> float | None:
    if a["lpips"] is None or b["lpips"] is None:
        return None
    return abs(a["lpips"] - b["lpips"])


def s_null_option(es: list[dict], tier: float) -> dict | None:
    """Two DIFFERENT editors' no-ops of one crop; the lower stored reading is the designated
    reference side."""
    noops = [
        e
        for e in es
        if e["preset"] == NOOP
        and e["score"] < S_NOOP_READING_MAX
        and e["coverage"] >= S_COVERAGE_MIN
    ]
    pairs = []
    for i in range(len(noops)):
        for j in range(i + 1, len(noops)):
            a, b = noops[i], noops[j]
            if a["editor"] == b["editor"]:
                continue
            d = _dl(a, b)
            if (d is None and tier == math.inf) or (d is not None and d <= tier):
                pairs.append((a, b, d))
    if not pairs:
        return None
    a, b, d = min(pairs, key=lambda p: h("v5|snull|" + p[0]["pair_id"] + p[1]["pair_id"]))
    ref, other = (
        (a, b) if (a["score"], h(a["pair_id"])) <= (b["score"], h(b["pair_id"])) else (b, a)
    )
    return {"ref": ref, "other": other, "dlpips": d, "tier": tier}


def s_pos_option(es: list[dict], presets: tuple[str, ...]) -> dict | None:
    """Positive control: the same editor's changing edit the metric reads as clearly displaced."""
    noops = {
        e["editor"]: e
        for e in es
        if e["preset"] == NOOP
        and e["score"] < S_NOOP_READING_MAX
        and e["coverage"] >= S_COVERAGE_MIN
    }
    for p in presets:
        cands = [
            e
            for e in es
            if e["preset"] == p
            and e["score"] >= S_POS_READING_MIN
            and e["coverage"] >= S_POS_COVERAGE_MIN
            and e["editor"] in noops
        ]
        if cands:
            e = min(cands, key=lambda e: h("v5|spos|" + e["pair_id"]))
            return {"change": e, "noop": noops[e["editor"]]}
    return None


def b_candidates(es: list[dict]) -> list[dict]:
    """Same crop, same preset, two different editors; the bin of the stored-reading gap."""
    by_preset = defaultdict(list)
    for e in es:
        if e["preset"] != FOG:
            by_preset[e["preset"]].append(e)
    out = []
    for preset, lst in by_preset.items():
        lst = sorted(lst, key=lambda e: e["editor"])
        for i in range(len(lst)):
            for j in range(i + 1, len(lst)):
                a, b = lst[i], lst[j]
                if a["editor"] == b["editor"]:
                    continue
                if min(a["coverage"], b["coverage"]) < B_COVERAGE_MIN:
                    continue
                if min(a["score"], b["score"]) > B_BETTER_MAX:
                    continue
                gap = abs(a["score"] - b["score"])
                for bi, (lo, hi, _n, _q) in enumerate(B_BINS):
                    if lo <= gap < hi:
                        m = anti_margin(a, b)
                        out.append(
                            {
                                "crop": a["crop"],
                                "preset": preset,
                                "A": a,
                                "B": b,
                                "gap": gap,
                                "bin": bi,
                                "margin": m,
                                "conflict": m >= B_CONFLICT_MARGIN,
                                "pair": tuple(sorted((a["editor"], b["editor"]))),
                                "sort": h("v5|b|" + a["pair_id"] + b["pair_id"]),
                            }
                        )
    return out


# --------------------------------------------------------------------------
# crop allocation (deterministic, hash-ordered, greedy by scarcity, logged)
# --------------------------------------------------------------------------
class AllocationError(Exception):
    pass


class Allocator:
    """Crop bookkeeping: one role per crop, panorama caps, same-panorama-same-block ban."""

    def __init__(self, info: dict[str, dict], cap: int, v4_blocks: tuple[str, ...]):
        self.info, self.cap, self.v4_blocks = info, cap, set(v4_blocks)
        self.role_of: dict[str, tuple[str, str]] = {}
        self.pano_n: Counter = Counter()
        self.pano_block: set[tuple[str, str]] = set()
        self.by_pano: dict[str, list[str]] = defaultdict(list)
        self.log: list[dict] = []

    def admissible(self, crop_id: str, block: str) -> bool:
        ci = self.info[crop_id]
        if crop_id in self.role_of:
            return False
        if ci["v4"] and block not in self.v4_blocks:
            return False
        if self.pano_n[ci["pano"]] >= self.cap:
            return False
        return (ci["pano"], block) not in self.pano_block

    def yaw_violation(self, crop_id: str) -> bool:
        ci = self.info[crop_id]
        return any(
            yaw_diff(ci["yaw"], self.info[o]["yaw"]) < YAW_MIN_DIFF
            for o in self.by_pano[ci["pano"]]
        )

    def key(
        self, crop_id: str, tag: str, spare_first: bool = False, block: str | None = None
    ) -> tuple:
        """Preference order: admitted v4 crops in their block (they can serve nothing else),
        crops no base role could use (when spare_first), avoid a 3rd crop of a panorama, v4
        crops, face crops, then fewer crops of that panorama, then yaw clashes, then the hash."""
        ci = self.info[crop_id]
        n = self.pano_n[ci["pano"]]
        return (
            not (ci["v4"] and block in self.v4_blocks),
            bool(spare_first and ci.get("base_ok", False)),
            n >= 2,
            ci["v4"],
            ci["face"],
            n,
            self.yaw_violation(crop_id),
            h(f"v5|alloc|{tag}|{crop_id}"),
        )

    def take(self, crop_id: str, block: str, role: str) -> None:
        ci = self.info[crop_id]
        self.log.append(
            {
                "role": role,
                "block": block,
                "crop": crop_id,
                "panorama": ci["pano"],
                "pano_count_before": self.pano_n[ci["pano"]],
                "face": ci["face"],
                "v4": ci["v4"],
                "yaw_clash": self.yaw_violation(crop_id),
            }
        )
        self.role_of[crop_id] = (block, role)
        self.pano_n[ci["pano"]] += 1
        self.pano_block.add((ci["pano"], block))
        self.by_pano[ci["pano"]].append(crop_id)

    def pick(self, block: str, tag: str, option_fn, spare_first: bool = False):
        cands = sorted(
            (c for c in self.info if self.admissible(c, block)),
            key=lambda c: self.key(c, tag, spare_first, block),
        )
        for c in cands:
            opt = option_fn(c)
            if opt is not None:
                return c, opt
        return None


def _fill(
    alloc: Allocator,
    n: int,
    block: str,
    role: str,
    tag: str,
    make_fn,
    relax=BASE_SCORES,
    on_take=None,
):
    """Pick n crops; strict score bound first, then the logged fallback for the remainder."""
    got = []
    for smax in relax:
        while len(got) < n:
            r = alloc.pick(block, tag, make_fn(smax))
            if r is None:
                break
            c, opt = r
            alloc.take(c, block, role)
            if on_take:
                on_take(opt)
            got.append({"role": role, "block": block, "crop": c, "opt": opt, "score_max": smax})
        if len(got) == n:
            return got
    raise AllocationError(f"{role}: filled {len(got)}/{n}")


def run_stage(by_crop: dict[str, list[dict]], info: dict[str, dict], stage: dict):
    # scarcity: crops with no usable base edit can only serve B, so B takes them first and the
    # base-eligible crops stay available for R, L, the bends, the foils and the conflicts
    for c, ci in info.items():
        ci["base_ok"] = bool(base_options(by_crop.get(c, []), BASE_SCORES[-1]))
    alloc = Allocator(info, stage["cap"], stage["v4_blocks"])
    out: dict[str, list[dict]] = defaultdict(list)
    notes: list[str] = []

    # ---- S positives, then the practice positive P4 (scarcest pool first)
    counts: Counter = Counter()
    for k in range(N_S_POS + 1):
        block, role = ("S", "S_pos") if k < N_S_POS else ("PRACTICE", "P4")
        pref = tuple(sorted(CHANGE3, key=lambda p: (counts[p], h(f"v5|pospref|{p}"))))
        r = alloc.pick(block, role, lambda c, pref=pref: s_pos_option(by_crop[c], pref))
        if r is None:
            raise AllocationError(f"{role}: filled {k}")
        c, opt = r
        alloc.take(c, block, role)
        counts[opt["change"]["preset"]] += 1
        out[role].append({"role": role, "block": block, "crop": c, "opt": opt})

    # ---- conflict scenes (C) and the one practice conflict (P3, forward polarity only)
    out["C"] = _fill(alloc, N_C, "C", "C", "C", lambda s: lambda c: conflict_option(by_crop[c], s))
    out["P3"] = _fill(
        alloc, 1, "PRACTICE", "P3", "P3", lambda s: lambda c: conflict_option(by_crop[c], s)
    )

    # ---- S changes: round-robin over presets, LPIPS tiers outermost
    need = dict.fromkeys(CHANGE3, N_S_CHANGE // 3)
    for tier in LPIPS_TIERS:
        progress = True
        while any(need.values()) and progress:
            progress = False
            for p in CHANGE3:
                if not need[p]:
                    continue
                r = alloc.pick(
                    "S", f"S_change|{p}", lambda c, p=p, t=tier: s_change_option(by_crop[c], p, t)
                )
                if r is None:
                    continue
                c, opt = r
                alloc.take(c, "S", "S_change")
                need[p] -= 1
                progress = True
                out["S_change"].append({"role": "S_change", "block": "S", "crop": c, "opt": opt})
    if any(need.values()):
        raise AllocationError(f"S_change: short {need}")

    # ---- S nulls
    for tier in LPIPS_TIERS:
        while len(out["S_null"]) < N_S_NULL:
            r = alloc.pick("S", "S_null", lambda c, t=tier: s_null_option(by_crop[c], t))
            if r is None:
                break
            c, opt = r
            alloc.take(c, "S", "S_null")
            out["S_null"].append({"role": "S_null", "block": "S", "crop": c, "opt": opt})
    if len(out["S_null"]) < N_S_NULL:
        raise AllocationError(f"S_null: {len(out['S_null'])}/{N_S_NULL}")

    # ---- B: per bin, the appearance-conflict quota first, then the rest of the bin
    cand_by_crop = {c: b_candidates(es) for c, es in by_crop.items()}
    pair_n: Counter = Counter()
    for bi, (_lo, _hi, n_bin, quota) in enumerate(B_BINS):
        for phase, want in (("quota", quota), ("rest", n_bin - quota)):
            for _ in range(want):

                def opt_fn(c, bi=bi, phase=phase):
                    cs = [
                        x
                        for x in cand_by_crop[c]
                        if x["bin"] == bi
                        and pair_n[x["pair"]] < B_MAX_PER_PAIR
                        and (phase == "rest" or x["conflict"])
                    ]
                    return min(cs, key=lambda x: x["sort"]) if cs else None

                r = alloc.pick("B", f"B|{bi}", opt_fn, spare_first=True)
                if r is None:
                    raise AllocationError(f"B bin {bi} {phase}: short")
                c, opt = r
                alloc.take(c, "B", "B")
                pair_n[opt["pair"]] += 1
                out["B"].append({"role": "B", "block": "B", "crop": c, "opt": opt})

    # base edits spread over editors and presets: least-used first, then the hash
    used_ed: Counter = Counter()
    used_pre: Counter = Counter()

    def ranked_base(es, smax):
        return sorted(
            base_options(es, smax),
            key=lambda e: (
                used_ed[e["editor"]],
                used_pre[e["preset"]],
                h("v5|base|" + e["pair_id"]),
            ),
        )

    def note(e):
        used_ed[e["editor"]] += 1
        used_pre[e["preset"]] += 1

    # ---- CATCH foils: scene crop X plus a foil-source crop Y with the same preset (the loop runs
    # zero times since v5.2: N_FOIL = 0, the catches are the CB bends below)
    for _k in range(N_FOIL):
        done = False
        xs = sorted(
            (c for c in info if alloc.admissible(c, "CATCH")),
            key=lambda c: alloc.key(c, "CF", block="CATCH"),
        )
        for smax in BASE_SCORES:
            for cx in xs:
                if not alloc.admissible(cx, "CATCH"):
                    continue
                for ex in ranked_base(by_crop[cx], smax):
                    ys = sorted(
                        (
                            c
                            for c in info
                            if c != cx
                            and alloc.admissible(c, "CATCH")
                            and info[c]["pano"] != info[cx]["pano"]
                        ),
                        key=lambda c: alloc.key(c, "CFsrc", block="CATCH"),
                    )
                    for cy in ys:
                        eys = [
                            e for e in ranked_base(by_crop[cy], smax) if e["preset"] == ex["preset"]
                        ]
                        if not eys:
                            continue
                        same = [e for e in eys if e["editor"] == ex["editor"]]
                        ey = (same or eys)[0]
                        alloc.take(cx, "CATCH", "CF")
                        alloc.take(cy, "CATCH", "CFsrc")
                        note(ex)
                        note(ey)
                        out["CF"].append(
                            {
                                "role": "CF",
                                "block": "CATCH",
                                "crop": cx,
                                "opt": ex,
                                "src_crop": cy,
                                "src_opt": ey,
                                "score_max": smax,
                            }
                        )
                        done = True
                        break
                    if done:
                        break
                if done:
                    break
            if done:
                break
        if not done:
            raise AllocationError(f"CF: filled {len(out.get('CF', []))}/{N_FOIL}")

    # ---- bases: bends, pan, practice rotation/pan, L, R
    def base_fn(s):
        return lambda c: (ranked_base(by_crop[c], s) or [None])[0]

    def mild_base_fn(s):
        # the example overlay is drawn on the base: a mild edit stays a natural-looking photo, a
        # strong restyle (monochrome, extreme hue) does not
        return lambda c: next(
            (e for e in ranked_base(by_crop[c], s) if e["preset"] in MILD_PRESETS), None
        )

    out["CB"] = _fill(alloc, N_BEND, "CATCH", "CB", "CB", base_fn, on_take=note)
    out["PAN"] = _fill(alloc, len(PAN_LEVELS), "PAN", "PAN", "PAN", base_fn, on_take=note)
    for role in ("P1", "P2"):
        out[role] = _fill(alloc, 1, "PRACTICE", role, role, mild_base_fn, on_take=note)
    out["L"] = _fill(alloc, N_L, "L", "L", "L", base_fn, on_take=note)
    out["R"] = _fill(alloc, N_R, "R", "R", "R", base_fn, on_take=note)
    return alloc, dict(out), notes


STAGES = (
    {"name": "strict", "cap": 2, "v4_blocks": ()},
    {"name": "v4_admitted_to_B_S", "cap": 2, "v4_blocks": ("S", "B")},
    {"name": "cap3", "cap": 3, "v4_blocks": ()},
    {"name": "cap3_v4_admitted_to_B_S", "cap": 3, "v4_blocks": ("S", "B")},
)
CROPS_NEEDED = (
    N_R
    + N_L
    + len(PAN_LEVELS)
    + N_BEND
    + 2 * N_FOIL
    + N_C
    + N_S_CHANGE
    + N_S_NULL
    + N_S_POS
    + N_B
    + N_PRACTICE
)


def capacity(info: dict[str, dict], stage: dict) -> int:
    """Upper bound on crops a stage can use: sum over panoramas of min(cap, available)."""
    per: Counter = Counter()
    for ci in info.values():
        if ci["v4"] and not stage["v4_blocks"]:
            continue
        per[ci["pano"]] += 1
    return sum(min(stage["cap"], n) for n in per.values())


def allocate(by_crop: dict[str, list[dict]], info: dict[str, dict], stages=STAGES) -> dict:
    """First stage that fills every role. Earlier stages relax nothing; each later one relaxes
    one more rule, in the order: admit v4 crops to B and S, then the per-panorama cap 2 -> 3."""
    tried = []
    for st in stages:
        cap_ok = capacity(info, st)
        if cap_ok < CROPS_NEEDED:
            tried.append(
                {
                    "stage": st["name"],
                    "ok": False,
                    "why": f"capacity {cap_ok} < {CROPS_NEEDED} crops needed "
                    f"({len({c['pano'] for c in info.values()})} panoramas, cap {st['cap']})",
                }
            )
            continue
        try:
            alloc, out, _notes = run_stage(by_crop, info, st)
        except AllocationError as e:
            tried.append({"stage": st["name"], "ok": False, "why": str(e)})
            continue
        tried.append({"stage": st["name"], "ok": True, "why": ""})
        return {"stage": st, "alloc": alloc, "roles": out, "tried": tried}
    raise SystemExit("allocation infeasible at every stage: " + json.dumps(tried, indent=1))


def check_allocation(alloc: Allocator) -> list[str]:
    """Hard rules that hold at every stage; the cap is checked against the stage's own bound."""
    bad = []
    seen_block_pano = set()
    pano_n: Counter = Counter()
    for crop_id, (block, _role) in alloc.role_of.items():
        ci = alloc.info[crop_id]
        pano_n[ci["pano"]] += 1
        if (ci["pano"], block) in seen_block_pano:
            bad.append(f"two crops of panorama {ci['pano']} in block {block}")
        seen_block_pano.add((ci["pano"], block))
        if ci["v4"] and block not in alloc.v4_blocks:
            bad.append(f"v4 crop {crop_id} in block {block}")
    bad += [
        f"panorama {p} has {n} crops (cap {alloc.cap})" for p, n in pano_n.items() if n > alloc.cap
    ]
    if len(alloc.role_of) != CROPS_NEEDED:
        bad.append(f"{len(alloc.role_of)} crops allocated, {CROPS_NEEDED} needed")
    return bad


def alloc_stats(alloc: Allocator) -> dict:
    per_pano = Counter(alloc.info[c]["pano"] for c in alloc.role_of)
    clashes = 0
    for crops in alloc.by_pano.values():
        for i in range(len(crops)):
            for j in range(i + 1, len(crops)):
                if (
                    yaw_diff(alloc.info[crops[i]]["yaw"], alloc.info[crops[j]]["yaw"])
                    < YAW_MIN_DIFF
                ):
                    clashes += 1
    return {
        "crops": len(alloc.role_of),
        "panoramas": len(per_pano),
        "crops_per_panorama": dict(sorted(Counter(per_pano.values()).items())),
        "panoramas_with_3_crops": sum(1 for n in per_pano.values() if n >= 3),
        "v4_crops_used": sorted(c for c in alloc.role_of if alloc.info[c]["v4"]),
        "face_crops_used": sum(1 for c in alloc.role_of if alloc.info[c]["face"]),
        "same_panorama_yaw_clashes": clashes,
    }


# --------------------------------------------------------------------------
# Latin rows, selection rule, signs
# --------------------------------------------------------------------------
def sel_fixed() -> dict:
    return {"mod": 1, "keep": [0]}


def sel_r(s: int, r: int) -> dict:  # group g sees scene s at rung (s + g) mod 7
    return {"mod": 7, "keep": [(r - s) % 7]}


def sel_l(s: int, p: int) -> dict:
    return {"mod": 4, "keep": [(p - s) % 4]}


def sel_c(s: int, c: int) -> dict:
    return {"mod": 6, "keep": [(c - s) % 6]}


def sel_s(i: int) -> dict:  # items with (i + g) mod 3 != 0
    return {"mod": 3, "keep": [m for m in range(3) if m != (-i) % 3]}


def sel_b(i: int) -> dict:  # items with (i + g) mod 2 == 0
    return {"mod": 2, "keep": [i % 2]}


def selected(sel: dict, g: int) -> bool:
    return (g % sel["mod"]) in sel["keep"]


def latin_signs(entries: list[tuple], tag: str, forced: dict | None = None) -> dict:
    """entries: (key, row, tiebreak). Within each row the signs are spread evenly in hash order
    of the tiebreak (alternating, |sum| <= 1), after the forced keys take their fixed sign; the
    free keys then offset the forced sum, and the odd sign out is hashed per row."""
    forced = forced or {}
    rows: dict = defaultdict(list)
    for key, row, tb in entries:
        rows[row].append((h(f"v5|sgn|{tag}|{row}|{tb}"), key))
    out = {}
    for row, lst in rows.items():
        lst.sort()
        free = [k for _, k in lst if k not in forced]
        for _, k in lst:
            if k in forced:
                out[k] = forced[k]
        m = len(free)
        total = sum(out[k] for _, k in lst if k in forced)
        want = (m - total) / 2  # number of + signs among the free keys that zeroes the row sum
        flip = hint(f"v5|sgnstart|{tag}|{row}", 2) % 2
        p = min(m, max(0, math.floor(want) + (flip if want != math.floor(want) else 0)))
        for j, k in enumerate(free):  # Bresenham spread of p plus signs over m slots
            out[k] = 1 if ((j + 1) * p) // m - (j * p) // m == 1 else -1
    return out


def check_phi_range(degs: list[float], chance_degs: list[float], band: float = CANCEL_BAND) -> None:
    """Guard on [PHI_MIN, PHI_MAX] for the rotation angles `degs` (every rung, both blocks and
    the practice level). (a) No |phi| may lie within `band` of a rung angle: there the opposite
    sign would leave a composite rotation phi + sign * t near zero, the test would be sampled
    almost on the pixel grid while the reference is resampled by phi, and it would come out
    measurably sharper (white-noise worst case +20%). (b) 2 * PHI_MIN must exceed every angle in
    `chance_degs`: at those rungs |phi + sign * t| > |phi| exactly when the sign follows phi, so
    with relative_signs the straighter-looking edit is the correct one in half of the items."""
    for t in degs:
        if t + band > PHI_MIN and t - band < PHI_MAX:
            raise ValueError(
                f"phi range [{PHI_MIN}, {PHI_MAX}] deg can cancel a rung of {t:.3f} deg"
            )
    for t in chance_degs:
        if t >= 2 * PHI_MIN:
            raise ValueError(
                f"2 * PHI_MIN = {2 * PHI_MIN} deg does not exceed the rung of {t:.3f} deg"
            )


def relative_signs(entries: list[tuple], tag: str) -> dict:
    """Sign of the rotation t RELATIVE to the sign of the scene's phi (+1: away from vertical,
    -1: towards it), balanced within every (row, level) group, within every row and within every
    level over all rows. entries: (key, row, level, tiebreak). Within a row the entries are ordered
    by level, then by hash of the tiebreak, and the signs alternate along that order, starting with
    +1 on even rows and -1 on odd rows (times one hashed global flip). A level with 2 entries per
    row sums to 0 (R: 14 entries per row, 2 per rung; C: 6 entries per row, 1 per cell with the
    level c_sign_level(cell), and the start alternates across rows, so each cell sums to 0 over
    the 6 rows); with an odd count it sums to +-1. The absolute sign served is this sign times the sign of phi."""
    rows: dict = defaultdict(list)
    for key, row, level, tb in entries:
        rows[row].append((level, h(f"v5|rsgn|{tag}|{row}|{tb}"), key))
    flip = 1 if hint(f"v5|rsgnflip|{tag}", 2) % 2 == 0 else -1
    out = {}
    for row, lst in rows.items():
        lst.sort()
        start = flip * (1 if row % 2 == 0 else -1)
        for j, (_, _, key) in enumerate(lst):
            out[key] = start * (1 if j % 2 == 0 else -1)
    return out


def c_sign_level(cell: int) -> int:
    """Level of a C cell for relative_signs: polarity index * len(RUNGS_C) + rung index, so the
    alternation along a row gives forward 4 +, 16 -, 32 + and reverse 4 -, 16 +, 32 - (times the
    row's start sign): the two informative rungs carry one away and one towards item per polarity."""
    rung, pol = CELLS_C[cell]
    return POLARITIES.index(pol) * len(RUNGS_C) + RUNGS_C.index(rung)


def phi_sign(crop_id: str) -> int:
    return 1 if phi_for(crop_id) > 0 else -1


def edit_meta(e: dict | None) -> dict | None:
    if e is None:
        return None
    return {
        "pair_id": e["pair_id"],
        "editor": e["editor"],
        "preset": e["preset"],
        "category": e.get("category"),
        "stored_score": round(e["score"], 4),
        "coverage": round(e["coverage"], 4),
        "lpips": None if e["lpips"] is None else round(e["lpips"], 4),
        "out": e["out"],
    }


# --------------------------------------------------------------------------
# item specs (what to render and what the key records)
# --------------------------------------------------------------------------
def _order(items: list[dict], tag: str) -> list[dict]:
    return sorted(items, key=lambda r: h(f"v5|order|{tag}|{r['crop']}"))


def _spec(item_id, block, kind, sel, crop_id, o_src, good, bad, correct_kind, meta, role="trial"):
    return {
        "item_id": item_id,
        "block": block,
        "kind": kind,
        "role": role,
        "sel": sel,
        "crop": crop_id,
        "pano": pano_of(crop_id),
        "phi": phi_for(crop_id),
        "o_src": o_src,
        "good": good,  # {"src", "field", "edit"}: the correct (or designated) side
        "bad": bad,
        "correct_kind": correct_kind,
        "meta": meta,
    }


def build_specs(roles: dict) -> list[dict]:
    """Item specs for all blocks from the allocator's role lists. Pure: no image access."""
    specs: list[dict] = []
    rot_deg = {r: rotation_for(r)["deg"] for r in set(RUNGS_R) | set(RUNGS_C) | {PRACTICE_LEVEL}}

    def const(item_id, block, kind, sel, rec, field, extra=None, role="trial"):
        e = rec["opt"]
        meta = {"base": edit_meta(e), **(extra or {})}
        return _spec(
            item_id,
            block,
            kind,
            sel,
            rec["crop"],
            e["crop"],
            {"src": e["out"], "field": None, "edit": e},
            {"src": e["out"], "field": field, "edit": None},
            "ground_truth_unwarped",
            meta,
            role,
        )

    # ---- R: rotation ladder
    r_recs = _order(roles["R"], "R")
    r_keys = [(s, r) for s in range(len(r_recs)) for r in range(len(RUNGS_R))]
    check_phi_range(
        sorted(rot_deg.values()),
        [rot_deg[r] for r in RUNGS_R[:-1]] + [rot_deg[r] for r in RUNGS_C[:-1]],
    )
    rel = relative_signs([((s, r), (r - s) % 7, r, r_recs[s]["crop"]) for s, r in r_keys], "R")
    for s, rec in enumerate(r_recs):
        for r, rung in enumerate(RUNGS_R):
            sg = rel[(s, r)] * phi_sign(rec["crop"])
            specs.append(
                const(
                    f"R{s:02d}_r{r}",
                    "R",
                    "rotation",
                    sel_r(s, r),
                    rec,
                    {"kind": "rotate", "deg": sg * rot_deg[rung]},
                    {
                        "scene": s,
                        "rung": rung,
                        "rung_idx": r,
                        "sign": sg,
                        "sign_rel_phi": rel[(s, r)],
                        "latin_row": (r - s) % 7,
                    },
                )
            )

    # ---- L: local bend ladder (centre resolved at render time from the base edit)
    l_recs = _order(roles["L"], "L")
    for s, rec in enumerate(l_recs):
        theta = seeded_theta(rec["opt"]["pair_id"] + "bump")
        for p, peak in enumerate(PEAKS_L):
            specs.append(
                const(
                    f"L{s:02d}_p{p}",
                    "L",
                    "bend",
                    sel_l(s, p),
                    rec,
                    {"kind": "bump", "level": peak, "theta": theta, "cx": "auto", "cy": "auto"},
                    {"scene": s, "peak": peak, "peak_idx": p, "latin_row": (p - s) % 4},
                )
            )

    # ---- PAN
    for k, rec in enumerate(roles["PAN"]):
        theta = seeded_theta(rec["opt"]["pair_id"] + "pan")
        specs.append(
            const(
                f"PAN{k}",
                "PAN",
                "pan",
                sel_fixed(),
                rec,
                pan_for(PAN_LEVELS[k], theta),
                {"scene": k, "pan_target": PAN_LEVELS[k]},
            )
        )

    # ---- CATCH: foils and bends
    for k, rec in enumerate(_order(roles.get("CF", []), "CF")):  # none since v5.2 (N_FOIL = 0)
        x, y = rec["opt"], rec["src_opt"]
        specs.append(
            _spec(
                f"CF{k}",
                "CATCH",
                "foil",
                sel_fixed(),
                rec["crop"],
                x["crop"],
                {"src": x["out"], "field": None, "edit": x},
                {"src": y["out"], "field": None, "edit": y},
                "ground_truth_own_scene",
                {
                    "scene": k,
                    "base": edit_meta(x),
                    "foil_source_crop": rec["src_crop"],
                    "foil_source_panorama": pano_of(rec["src_crop"]),
                    "foil": edit_meta(y),
                },
            )
        )
    for k, rec in enumerate(_order(roles["CB"], "CB")):
        theta = seeded_theta(rec["opt"]["pair_id"] + "catchbump")
        specs.append(
            const(
                f"CB{k}",
                "CATCH",
                "bend",
                sel_fixed(),
                rec,
                {
                    "kind": "bump",
                    "level": CATCH_BEND_PEAK,
                    "theta": theta,
                    "cx": "auto",
                    "cy": "auto",
                },
                {"scene": k, "peak": CATCH_BEND_PEAK},
            )
        )

    # ---- C: conflict ladder
    c_recs = _order(roles["C"], "C")
    c_keys = [(s, c) for s in range(len(c_recs)) for c in range(len(CELLS_C))]
    # the alternation of relative_signs runs over (polarity, rung), not over the cell index: with
    # the cell order (4f, 4r, 16f, 16r, ...) it would give every forward item + and every reverse
    # item - within a rater, coupling polarity to the tilt direction
    crel = relative_signs(
        [((s, c), (c - s) % 6, c_sign_level(c), c_recs[s]["crop"]) for s, c in c_keys], "C"
    )
    for s, rec in enumerate(c_recs):
        for c, (rung, pol) in enumerate(CELLS_C):
            specs.append(
                _conflict_spec(
                    f"C{s:02d}_c{c}",
                    "C",
                    sel_c(s, c),
                    rec,
                    rung,
                    pol,
                    crel[(s, c)] * phi_sign(rec["crop"]),
                    rot_deg[rung],
                    s,
                    c,
                    sign_rel=crel[(s, c)],
                )
            )

    # ---- S: change / null / positive
    chg = _order(roles["S_change"], "Schange")
    by_preset = defaultdict(list)
    for rec in chg:
        by_preset[rec["opt"]["change"]["preset"]].append(rec)
    slots: dict[int, dict] = {}
    for pi, p in enumerate(CHANGE3):
        for k in range(N_S_CHANGE // 3):
            # triple k holds one item of each preset; the preset goes to residue (pi + k) mod 3, so
            # over the 4 triples a residue class holds counts 2/1/1 of the presets and a rater (2
            # of 3 residues) sees 2 or 3 items of every preset, 8 in total
            slots[3 * k + ((pi + k) % 3)] = by_preset[p][k]
    assert sorted(slots) == list(range(N_S_CHANGE))
    for i in range(N_S_CHANGE):
        rec = slots[i]
        o = rec["opt"]
        specs.append(
            _spec(
                f"SC{i:02d}",
                "S",
                "change",
                sel_s(i),
                rec["crop"],
                rec["crop"],
                {"src": o["noop"]["out"], "field": None, "edit": o["noop"]},
                {"src": o["change"]["out"], "field": None, "edit": o["change"]},
                "metric_preferred_noop",
                {"index": i, "dlpips": o["dlpips"], "lpips_tier": o["tier"]},
            )
        )
    for j, rec in enumerate(_order(roles["S_null"], "Snull")):
        o = rec["opt"]
        specs.append(
            _spec(
                f"SN{j}",
                "S",
                "null",
                sel_s(j),
                rec["crop"],
                rec["crop"],
                {"src": o["ref"]["out"], "field": None, "edit": o["ref"]},
                {"src": o["other"]["out"], "field": None, "edit": o["other"]},
                "designated_reference_side",
                {"index": j, "dlpips": o["dlpips"], "lpips_tier": o["tier"]},
            )
        )
    for j, rec in enumerate(_order(roles["S_pos"], "Spos")):
        o = rec["opt"]
        specs.append(
            _spec(
                f"SP{j}",
                "S",
                "positive",
                sel_s(j),
                rec["crop"],
                rec["crop"],
                {"src": o["noop"]["out"], "field": None, "edit": o["noop"]},
                {"src": o["change"]["out"], "field": None, "edit": o["change"]},
                "ground_truth_noop",
                {"index": j},
            )
        )

    # ---- B: bins ascending, conflict items first inside a bin
    b_recs = sorted(
        roles["B"], key=lambda r: (r["opt"]["bin"], not r["opt"]["conflict"], r["opt"]["sort"])
    )
    for i, rec in enumerate(b_recs):
        o = rec["opt"]
        a, b = o["A"], o["B"]
        pref, rej = (a, b) if (a["score"], a["pair_id"]) <= (b["score"], b["pair_id"]) else (b, a)
        aligned = None
        if a["lpips"] is not None and b["lpips"] is not None:
            aligned = (a if a["lpips"] < b["lpips"] else b) is pref
        lo, hi, _n, _q = B_BINS[o["bin"]]
        specs.append(
            _spec(
                f"B{i:02d}",
                "B",
                "real",
                sel_b(i),
                rec["crop"],
                rec["crop"],
                {"src": pref["out"], "field": None, "edit": pref},
                {"src": rej["out"], "field": None, "edit": rej},
                "metric_preferred_lower_reading",
                {
                    "index": i,
                    "gap_refpx": round(o["gap"], 4),
                    "bin": f"{lo:g}-{'inf' if math.isinf(hi) else format(hi, 'g')}",
                    "appearance_aligned": aligned,
                    "lpips_margin": round(o["margin"], 4),
                    "appearance_conflict": o["conflict"],
                    "preset": o["preset"],
                    "tags": [],
                },
            )
        )

    # ---- examples (role "practice"): rotation, pan, forward conflict, real local change
    specs.append(_practice_const("P1", roles["P1"][0], {"kind": "rotate", "deg": 0.0}, rot_deg, 1))
    specs.append(_practice_const("P2", roles["P2"][0], None, rot_deg, 2))
    specs.append(
        _conflict_spec(
            "P3",
            "PRACTICE",
            sel_fixed(),
            roles["P3"][0],
            PRACTICE_LEVEL,
            "forward",
            _hsign("P3"),
            rot_deg[PRACTICE_LEVEL],
            None,
            None,
            role="practice",
            order=3,
        )
    )
    o = roles["P4"][0]["opt"]
    sp = _spec(
        "P4",
        "PRACTICE",
        "real",
        sel_fixed(),
        roles["P4"][0]["crop"],
        roles["P4"][0]["crop"],
        {"src": o["noop"]["out"], "field": None, "edit": o["noop"]},
        {"src": o["change"]["out"], "field": None, "edit": o["change"]},
        "ground_truth_noop",
        {"order": 4},
        role="practice",
    )
    sp["order"] = 4
    specs.append(sp)

    # practice P1 / P2 get their fields now (rotation sign and pan angle hashed)
    for sp in specs:
        if sp["item_id"] == "P1":
            sp["bad"]["field"] = {"kind": "rotate", "deg": _hsign("P1") * rot_deg[PRACTICE_LEVEL]}
            sp["meta"]["sign"] = _hsign("P1")
        if sp["item_id"] == "P2":
            # horizontal, so the caption's "slid sideways" is literally true
            theta = practice_pan_theta(sp["meta"]["base"]["pair_id"])
            sp["bad"]["field"] = pan_for(PRACTICE_LEVEL, theta)
    assign_size_signs(specs)
    for sp in specs:
        sp["pace"] = is_pace(sp)
    return specs


def practice_pan_theta(pair_id: str) -> float:
    """Direction of the example pan: 0 or pi (horizontal), hashed from the base edit's pair id."""
    return math.pi if hint(f"v5|practicepan|{pair_id}", 2) % 2 else 0.0


def is_pace(sp: dict) -> bool:
    """Easy by construction (a clearly answerable screen): R rungs 16 and 32, L peaks 32 and 64,
    every CATCH bend, PAN level 32, C rung 32 (both polarities), S positive controls. The flag
    says nothing about which side is correct. Examples are never pace items."""
    if sp["role"] != "trial":
        return False
    m = sp["meta"]
    block = sp["block"]
    if block == "R":
        return m["rung"] >= 16.0
    if block == "L":
        return m["peak"] >= 32.0
    if block == "CATCH":
        return True
    if block == "PAN":
        return m["pan_target"] >= 32.0
    if block == "C":
        return m["rung"] >= 32.0
    return block == "S" and sp["kind"] == "positive"


def assign_size_signs(specs: list[dict]) -> None:
    """Which side of a constructed trial gets the larger PNG file (+1: the correct side).

    Re-sampling leaves a faint size difference between reference and test (in the first v5 build
    the test file was the larger one in 67% of block R). The builder pads the file that should be
    the smaller one's counterpart so that the size order is a balanced coin: exactly balanced in
    every Latin row, so every group's trials carry no size cue. Applies to R, L, PAN and bends."""
    entries = []
    for sp in specs:
        if sp["role"] != "trial" or sp["kind"] not in ("rotation", "bend", "pan"):
            continue
        row = (sp["block"], sp["meta"].get("latin_row", 0))
        entries.append((sp["item_id"], row, sp["item_id"]))
    signs = latin_signs(entries, "size")
    for sp in specs:
        sp["size_sign"] = signs.get(sp["item_id"])


CUES = ("lap", "grad", "edge", "bright", "contrast", "sat")


def cue_vector(img: np.ndarray) -> np.ndarray:
    """Image statistics a scripted cheater could read: high-frequency energy, gradient energy,
    edge density, brightness, contrast, saturation."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    gf = g.astype(np.float64)
    gx, gy = cv2.Sobel(gf, cv2.CV_64F, 1, 0), cv2.Sobel(gf, cv2.CV_64F, 0, 1)
    sat = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 1]
    return np.array(
        [
            (cv2.Laplacian(gf, cv2.CV_64F) ** 2).mean(),
            (gx * gx + gy * gy).mean(),
            (cv2.Canny(g, 100, 200) > 0).mean(),
            gf.mean(),
            gf.std(),
            sat.mean(),
        ]
    )


def flipped_theta(theta: float) -> float:
    return round((theta + math.pi) % (2 * math.pi), 4)


def balance_bend_directions(specs: list[dict], loader) -> dict:
    """Choose, per L scene, the bump direction theta or theta + pi so that no image cue favours
    the correct side.

    A bend moves the image statistics by a fraction of a percent, and the sign of that shift flips
    with the direction (correlation -0.6 to -0.98 between the two), so the first build gave
    Laplacian/edge sign accuracies of 0.35 and 0.65 on 12 scenes. All 2^12 direction choices are
    scored by the largest |sign accuracy - 0.5| over the cues; the best wins (hash on ties). The
    choice is a function of the scene images only, so the build stays deterministic."""
    scenes: dict[int, list[dict]] = defaultdict(list)
    for sp in specs:
        if sp["block"] == "L":
            scenes[sp["meta"]["scene"]].append(sp)
    ids = sorted(scenes)
    contrib = np.zeros((len(ids), 2, len(CUES)))
    for i, s in enumerate(ids):
        sps = scenes[s]
        frame = loader.frame(sps[0]["bad"]["src"])
        ref = cue_vector(rotate_by(frame, sps[0]["phi"]))
        for flip in (0, 1):
            for sp in sps:
                f = dict(resolve_field(sp["bad"]["field"], frame))
                if flip:
                    f["theta"] = flipped_theta(f["theta"])
                bent = cue_vector(render(frame, f, sp["phi"]))
                e = (ref - bent) / ((ref + bent) / 2)  # > 0: the correct side has more of the cue
                contrib[i, flip] += ((e > 0) + 0.5 * (e == 0)) / len(sps)
    combos = np.array(list(itertools.product((0, 1), repeat=len(ids))))
    acc = contrib[np.arange(len(ids))[None, :], combos].sum(1) / len(ids)  # (combos, cues)
    dev = np.abs(acc - 0.5)
    tie = np.array([hint("v5|flip|" + "".join(map(str, c)), 8) for c in combos])
    order = np.lexsort((tie, np.round(dev.sum(1), 6), np.round(dev.max(1), 6)))
    best = combos[order[0]]
    for i, s in enumerate(ids):
        for sp in scenes[s]:
            sp["meta"]["theta_flipped"] = bool(best[i])
            if best[i]:
                sp["bad"]["field"] = {
                    **sp["bad"]["field"],
                    "theta": flipped_theta(sp["bad"]["field"]["theta"]),
                }
    base_acc = acc[0]
    return {
        "cues": list(CUES),
        "scenes": len(ids),
        "flips": [int(b) for b in best],
        "sign_accuracy_before_balancing": [round(float(a), 3) for a in base_acc],
        "sign_accuracy_after_balancing": [round(float(a), 3) for a in acc[order[0]]],
    }


def _hsign(tag: str) -> int:
    return 1 if hint(f"v5|psign|{tag}", 2) % 2 == 0 else -1


def _practice_const(item_id, rec, field, rot_deg, order):
    e = rec["opt"]
    sp = _spec(
        item_id,
        "PRACTICE",
        "rotation" if item_id == "P1" else "pan",
        sel_fixed(),
        rec["crop"],
        e["crop"],
        {"src": e["out"], "field": None, "edit": e},
        {"src": e["out"], "field": field, "edit": None},
        "ground_truth_unwarped",
        {"base": edit_meta(e), "order": order},
        role="practice",
    )
    sp["order"] = order
    return sp


def _conflict_spec(
    item_id,
    block,
    sel,
    rec,
    rung,
    polarity,
    sign,
    deg,
    scene,
    cell,
    role="trial",
    order=None,
    sign_rel=None,
):
    x, y = rec["opt"]["strong"], rec["opt"]["mild"]
    rot = {"kind": "rotate", "deg": sign * deg}
    if polarity == "forward":  # strong aligned vs mild rotated; correct = strong
        kind = "ground_truth_strong_aligned"
        gs_, bs_ = (
            {"src": x["out"], "field": None, "edit": x},
            {"src": y["out"], "field": rot, "edit": y},
        )
    else:  # strong rotated vs mild aligned; correct = mild
        kind = "ground_truth_mild_aligned"
        gs_, bs_ = (
            {"src": y["out"], "field": None, "edit": y},
            {"src": x["out"], "field": rot, "edit": x},
        )
    meta = {
        "scene": scene,
        "rung": rung,
        "polarity": polarity,
        "cell": cell,
        "sign": sign,
        "sign_rel_phi": sign_rel,
        "x": edit_meta(x),
        "y": edit_meta(y),
        "lpips_x_natural": x["lpips"],
        "lpips_y_natural": y["lpips"],
        "reading_cap": rec["opt"]["score_max"],
    }
    if cell is not None:
        meta["latin_row"] = (cell - scene) % 6
    sp = _spec(item_id, block, "conflict", sel, rec["crop"], x["crop"], gs_, bs_, kind, meta, role)
    if order is not None:
        sp["order"] = order
    return sp


# --------------------------------------------------------------------------
# selection verification
# --------------------------------------------------------------------------
def group_items(specs: list[dict], g: int) -> list[dict]:
    return [s for s in specs if s["role"] == "trial" and selected(s["sel"], g)]


def verify_selection(specs: list[dict]) -> list[str]:
    """Every group must get exactly TRIALS_PER_RATER trials with the block counts."""
    bad = []
    pace_counts = set()
    for g in range(GROUPS):
        its = group_items(specs, g)
        pace_counts.add(sum(1 for s in its if s.get("pace")))
        cnt = Counter(s["block"] for s in its)
        if len(its) != TRIALS_PER_RATER:
            bad.append(f"g={g}: {len(its)} trials")
        if dict(cnt) != EXPECTED_BLOCKS:
            bad.append(f"g={g}: blocks {dict(cnt)}")
        if len({s["crop"] for s in its}) != len(its):
            bad.append(f"g={g}: a crop appears in two trials")
    if len(pace_counts) != 1 or min(pace_counts) < PACE_MIN:
        bad.append(
            f"pace items per group {sorted(pace_counts)} (same for all, at least {PACE_MIN})"
        )
    return bad


def balance_report(specs: list[dict]) -> dict:
    """Spread of the Latin cells over groups (informational): min/max per-rater counts."""
    rep = {}
    for g in (0, 1, 2, 3, 41, 83):
        its = group_items(specs, g)
        rep[g] = {
            "R_rungs": sorted(
                Counter(s["meta"]["rung"] for s in its if s["block"] == "R").values()
            ),
            "L_peaks": sorted(
                Counter(s["meta"]["peak"] for s in its if s["block"] == "L").values()
            ),
            "C_cells": sorted(
                Counter(
                    (s["meta"]["rung"], s["meta"]["polarity"]) for s in its if s["block"] == "C"
                ).values()
            ),
            "S_kinds": dict(Counter(s["kind"] for s in its if s["block"] == "S")),
            "S_change_presets": sorted(
                Counter(s["bad"]["edit"]["preset"] for s in its if s["kind"] == "change").values()
            ),
        }
    return rep


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def resolve_field(field: dict | None, base_frame: np.ndarray) -> dict | None:
    if field and field.get("kind") == "bump" and field.get("cx") == "auto":
        cx, cy = structure_center(base_frame)
        return {**field, "cx": round(cx, 4), "cy": round(cy, 4)}
    return field


def render_item(spec: dict, loader: Loader) -> dict:
    """o, correct, other images plus the resolved fields and their ground-truth stats."""
    phi = spec["phi"]
    o = rotate_by(loader.frame(spec["o_src"]), phi)
    out = {"o": o, "fields": {}}
    stats = {}
    for side in ("good", "bad"):
        s = spec[side]
        frame = loader.frame(s["src"])
        field = resolve_field(s["field"], frame)
        out[side] = render(frame, field, phi)
        out["fields"][side] = field
        if field and field.get("kind", "none") != "none":
            stats = injected_stats(field)
    out["stats"] = stats
    return out


def key_record(spec: dict, tok: str, stratum: str, salt: str, rendered: dict, files: dict) -> dict:
    """The offline key entry of one item."""
    side = correct_side(spec["item_id"], salt)
    other = "b" if side == "a" else "a"
    g_edit = spec["good"]["edit"]
    b_edit = spec["bad"]["edit"]
    gm, bm = edit_meta(g_edit), edit_meta(b_edit)
    rec = {
        "item_id": spec["item_id"],
        "token": tok,
        "block": spec["block"],
        "kind": spec["kind"],
        "role": spec["role"],
        "stratum": stratum,
        "sel": spec["sel"],
        "scene": spec["meta"].get("scene", spec["meta"].get("index")),
        "crop": spec["crop"],
        "panorama": spec["pano"],
        "phi_deg": spec["phi"],
        "correct": side,
        "correct_kind": spec["correct_kind"],
        "files": files,
        "params": {"good": rendered["fields"]["good"], "bad": rendered["fields"]["bad"]},
        "inj_med_refpx": rendered["stats"].get("inj_med_refpx"),
        "inj_p90_refpx": rendered["stats"].get("inj_p90_refpx"),
        "inj_max_refpx": rendered["stats"].get("inj_max_refpx"),
        # a warped side is the same base edit resampled: same editor, preset and pair id, but
        # no stored reading of its own
        "editors": {side: gm["editor"], other: (bm or gm)["editor"]},
        "presets": {side: gm["preset"], other: (bm or gm)["preset"]},
        "pair_ids": {side: gm["pair_id"], other: (bm or gm)["pair_id"]},
        f"stored_score_{side}": gm["stored_score"] if gm else None,
        f"stored_score_{other}": bm["stored_score"] if bm else None,
        f"coverage_{side}": gm["coverage"] if gm else None,
        f"coverage_{other}": bm["coverage"] if bm else None,
        f"lpips_{side}": gm["lpips"] if gm else None,
        f"lpips_{other}": bm["lpips"] if bm else None,
        "ref_side": side if spec["kind"] == "null" else None,
        "size_sign": spec.get("size_sign"),
        "pace": spec.get("pace"),
        "png_pad_bytes": rendered.get("png_pad_bytes"),
        "theta_flipped": spec["meta"].get("theta_flipped"),
        "tags": [],
        "served_score_a": None,
        "served_score_b": None,
        "served_cov_a": None,
        "served_cov_b": None,
    }
    for k in (
        "rung",
        "peak",
        "cell",
        "sign",
        "sign_rel_phi",
        "polarity",
        "latin_row",
        "pan_target",
        "gap_refpx",
        "bin",
        "appearance_aligned",
        "appearance_conflict",
        "lpips_margin",
        "dlpips",
        "lpips_tier",
        "rung_idx",
        "peak_idx",
        "lpips_x_natural",
        "lpips_y_natural",
        "reading_cap",
        "base",
        "x",
        "y",
        "foil",
        "foil_source_crop",
        "foil_source_panorama",
    ):
        if k in spec["meta"]:
            rec[k] = spec["meta"][k]
    if spec["block"] == "B":
        rec["tags"] = list(spec["meta"].get("tags", []))
    if spec["kind"] in ("rotation", "bend", "pan"):
        rec["a_is"] = {side: "reference", other: "test"}
    elif spec["kind"] == "conflict":
        fwd = spec["meta"]["polarity"] == "forward"
        rec["a_is"] = {
            side: "strong_aligned" if fwd else "mild_aligned",
            other: "mild_rotated" if fwd else "strong_rotated",
        }
    elif spec["kind"] == "foil":
        rec["a_is"] = {side: "own_scene_edit", other: "other_scene_edit"}
    return rec


# --------------------------------------------------------------------------
# bundle assembly
# --------------------------------------------------------------------------
def letters_for(salt: str) -> dict[str, str]:
    """One hashed letter per block. The initials of the block names are left out of the pool, so
    no stratum letter in items.json can be read as a block name."""
    initials = {b[0] for b in BLOCK_ORDER}
    pool = sorted(
        (ch for ch in "ABCDEFGHJKLMNPQRSTUVWXYZ" if ch not in initials),
        key=lambda ch: h(f"v5|stratum|{ch}|{salt}"),
    )
    return dict(zip(BLOCK_ORDER, pool[: len(BLOCK_ORDER)], strict=True))


def public_item(spec: dict, tok: str, stratum: str) -> dict:
    d = {"tok": tok, "stratum": stratum, "role": spec["role"], "sel": spec["sel"]}
    if spec["role"] == "practice":
        d["correct"] = None  # filled by the caller (needs the salted side)
        d["caption"] = PRACTICE_CAPTIONS[spec["item_id"]]
        d["order"] = spec["order"]
    else:
        d["pace"] = bool(spec.get("pace"))  # easy by construction, says nothing about the side
    return d


def check_opacity(items: list[dict]) -> list[str]:
    """items.json must carry no block, correctness, score, editor, scene or rung information."""
    bad = []
    for it in items:
        extra = set(it) - PUBLIC_KEYS
        if extra:
            bad.append(f"{it.get('tok')}: unexpected keys {sorted(extra)}")
        if set(it) & FORBIDDEN_KEYS - PUBLIC_KEYS:
            bad.append(f"{it.get('tok')}: forbidden keys {sorted(set(it) & FORBIDDEN_KEYS)}")
        if len(it.get("stratum", "")) != 1:
            bad.append(f"{it.get('tok')}: stratum is not one letter")
        if it["role"] == "trial" and ("correct" in it or "caption" in it):
            bad.append(f"{it['tok']}: trial item carries practice fields")
    if len({it["tok"] for it in items}) != len(items):
        bad.append("duplicate tokens")
    return bad


def substitute_page(template: str, items_json: str, collector: str) -> str:
    """Fill the page template. Works on any file carrying /*__ITEMS__*/; the collector marker
    (or the legacy /*__ENDPOINT__*/ one) is replaced when present."""
    if "/*__ITEMS__*/" not in template:
        raise ValueError("page template lacks the /*__ITEMS__*/ marker")
    page = template.replace("/*__ITEMS__*/", items_json.replace("</", "<\\/"))
    for marker in ("/*__COLLECTOR__*/", "/*__ENDPOINT__*/"):
        page = page.replace(marker, collector)
    return page


def default_collector() -> str:
    """Without a collector the browser offers a local JSON download."""
    return DEFAULT_COLLECTOR


def write_pages(bundle: Path, items_json: str, collector: str) -> dict:
    page = substitute_page(PAGE_TEMPLATE.read_text(encoding="utf-8"), items_json, collector)
    (bundle / "study.html").write_text(page, encoding="utf-8")
    (bundle / "index.html").write_text(page, encoding="utf-8")
    (bundle / "robots.txt").write_text("User-agent: *\nDisallow: /\n", encoding="utf-8")
    return {n: md5_file(bundle / n) for n in ("study.html", "index.html", "robots.txt")}


def bundle_kind(bundle: Path) -> str:
    """'absent', 'empty', 'v4', 'v5' or 'other' by the items.json it carries."""
    if not bundle.exists():
        return "absent"
    if not any(bundle.iterdir()):
        return "empty"
    ij = bundle / "items.json"
    if not ij.exists():
        return "other"
    try:
        items = json.loads(ij.read_text(encoding="utf-8"))
    except ValueError:
        return "other"
    if items and isinstance(items, list) and "tok" in items[0]:
        return "v5"
    return "v4" if items else "other"


def archive_existing(bundle: Path, archive_v4: Path, force: bool) -> str | None:
    """Move an existing bundle aside. v4 goes to bundle_v4_cue_confounded; a v5 needs --force."""
    kind = bundle_kind(bundle)
    if kind == "absent":
        return None
    if kind == "empty":
        bundle.rmdir()
        return None
    if kind == "v4":
        if archive_v4.exists():
            raise SystemExit(f"{archive_v4} already exists; refusing to overwrite the v4 archive")
        shutil.move(str(bundle), str(archive_v4))
        return str(archive_v4)
    if kind == "v5" and force:
        dest = bundle.with_name(f"{bundle.name}_v5_replaced_{time.strftime('%Y%m%d_%H%M%S')}")
        shutil.move(str(bundle), str(dest))
        return str(dest)
    raise SystemExit(
        f"{bundle} holds a {kind} bundle; the stimulus set is single-shot. Pass --force to move "
        "a v5 bundle aside, or archive it by hand."
    )


def versions() -> dict:
    return {
        "python": platform.python_version(),
        "cv2": cv2.__version__,
        "numpy": np.__version__,
        "PIL": Image.__version__,
        "platform": platform.platform(),
    }


def git_commit() -> str | None:
    try:
        r = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT, timeout=30
        )
        return r.stdout.strip() or None
    except Exception:
        return None


# --------------------------------------------------------------------------
# plan (data -> allocation -> specs), shared by --dry-run and --build
# --------------------------------------------------------------------------
def make_plan() -> dict:
    t0 = time.time()
    edits, stats = load_edits()
    by_crop: dict[str, list[dict]] = defaultdict(list)
    for e in edits:
        by_crop[e["crop"]].append(e)
    with open(MANIFEST, encoding="utf-8") as fh:
        inputs = {}
        for line in fh:
            if line.strip():
                r = json.loads(line)
                inputs[r["pair_id"]] = r["input"]["path"]
    all_crops = sorted(set(inputs.values()))
    v4 = v4_crops(inputs)
    loader = Loader(data_root())
    info = crop_infos(all_crops, loader, v4)
    for c in all_crops:
        by_crop.setdefault(c, [])
    res = allocate(by_crop, info)
    alloc = res["alloc"]
    bad = check_allocation(alloc)
    if bad:
        raise SystemExit("allocation violates hard rules: " + "; ".join(bad))
    specs = build_specs(res["roles"])
    bend_balance = balance_bend_directions(specs, loader)
    bad = verify_selection(specs)
    if bad:
        raise SystemExit("selection check failed: " + "; ".join(bad[:5]))
    return {
        "bend_balance": bend_balance,
        "edits": edits,
        "stats": stats,
        "info": info,
        "v4": v4,
        "result": res,
        "specs": specs,
        "seconds": round(time.time() - t0, 1),
    }


def describe_plan(plan: dict) -> None:
    res, alloc, specs = plan["result"], plan["result"]["alloc"], plan["specs"]
    print(
        f"population: {plan['stats']['manifest_rows']} manifest rows, {plan['stats']['scored']} scored "
        f"({plan['stats']['scored_square']} square) under {plan['stats']['checkpoint']}"
    )
    print(
        f"crops: {len(plan['info'])} total, {len(plan['v4'])} used in v4, "
        f"{sum(ci['face'] for ci in plan['info'].values())} with a frontal face, "
        f"{len({ci['pano'] for ci in plan['info'].values()})} panoramas"
    )
    for t in res["tried"]:
        print(f"  stage {t['stage']:<26} {'OK' if t['ok'] else 'infeasible: ' + t['why']}")
    st = alloc_stats(alloc)
    print(
        f"allocation stage: {res['stage']['name']}  (cap {res['stage']['cap']}, "
        f"v4 admitted to {list(res['stage']['v4_blocks']) or 'none'})"
    )
    print(
        f"  {st['crops']} crops over {st['panoramas']} panoramas, crops per panorama "
        f"{st['crops_per_panorama']}, panoramas with 3 crops {st['panoramas_with_3_crops']}, "
        f"v4 used {len(st['v4_crops_used'])}, face crops used {st['face_crops_used']}, "
        f"same-panorama yaw clashes (<{YAW_MIN_DIFF} deg) {st['same_panorama_yaw_clashes']}"
    )
    cnt = Counter(s["block"] for s in specs if s["role"] == "trial")
    print("items:", dict(cnt), "+", sum(1 for s in specs if s["role"] == "practice"), "examples")
    roles = res["roles"]
    rel = relaxations(plan)
    print(
        "reading cap relaxed 0.2 -> 0.3 (items):", rel["reading_cap_0.3_instead_of_0.2"] or "none"
    )
    print(
        "S change LPIPS tiers:",
        rel["s_change_lpips_tiers"],
        "| presets:",
        dict(Counter(x["opt"]["change"]["preset"] for x in roles["S_change"])),
    )
    print("S null LPIPS tiers:", rel["s_null_lpips_tiers"])
    print(
        "S positive presets:",
        dict(Counter(x["opt"]["change"]["preset"] for x in roles["S_pos"])),
        "editors:",
        dict(Counter(x["opt"]["change"]["editor"] for x in roles["S_pos"])),
    )
    bs = [s for s in specs if s["block"] == "B"]
    print(
        "B bins:",
        dict(Counter(s["meta"]["bin"] for s in bs)),
        "| appearance conflicts per bin:",
        dict(Counter(s["meta"]["bin"] for s in bs if s["meta"]["appearance_conflict"])),
        "| editor pairs:",
        dict(
            Counter(
                tuple(sorted((s["good"]["edit"]["editor"], s["bad"]["edit"]["editor"]))) for s in bs
            )
        ),
    )
    print("B presets:", dict(Counter(s["meta"]["preset"] for s in bs)))
    print("base editors R:", dict(Counter(x["opt"]["editor"] for x in roles["R"])))
    print(
        "selection: every group 0..83 gets",
        TRIALS_PER_RATER,
        "trials with blocks",
        EXPECTED_BLOCKS,
        "- OK",
    )
    print(
        "pace items per group:",
        sorted({sum(1 for s in group_items(specs, g) if s.get("pace")) for g in range(GROUPS)}),
    )
    print("per-rater cells (group 0):", json.dumps(balance_report(specs)[0]))
    bb = plan.get("bend_balance")
    if bb:
        print("L bump direction balancing over cues", bb["cues"])
        print("  sign accuracy before:", bb["sign_accuracy_before_balancing"])
        print(
            "  sign accuracy after: ",
            bb["sign_accuracy_after_balancing"],
            "| flipped scenes:",
            sum(bb["flips"]),
            "of",
            bb["scenes"],
        )
        print(
            "  worst deviation from 0.5 across cues:",
            round(max(abs(a - 0.5) for a in bb["sign_accuracy_after_balancing"]), 3),
        )
    sizes = Counter(s["size_sign"] for s in specs if s.get("size_sign"))
    print("PNG size order (correct side larger = +1):", dict(sizes))
    print(f"plan built in {plan['seconds']} s")


def build(
    plan: dict, salt: str, out_dir: Path, key_path: Path, collector: str, force: bool
) -> None:
    specs = plan["specs"]
    letters = letters_for(salt)
    toks = {s["item_id"]: token(s["item_id"], salt) for s in specs}
    if len(set(toks.values())) != len(toks):
        raise SystemExit("token collision: pick another salt")
    if key_path.exists() and not force:
        raise SystemExit(
            f"{key_path} exists; the key is the only link to the correct sides. Pass --force."
        )
    kind = bundle_kind(out_dir)  # fail before the render, not after it
    if kind in ("v5", "other") and not force:
        raise SystemExit(f"{out_dir} holds a {kind} bundle; pass --force to move it aside")
    if kind == "v4" and out_dir != BUNDLE:
        raise SystemExit(f"{out_dir} holds a v4 bundle; only the default bundle dir is archived")
    staging = out_dir.with_name(out_dir.name + "_v5_staging")
    if staging.exists():
        shutil.rmtree(staging)
    (staging / "t").mkdir(parents=True)

    loader = Loader(data_root())
    keys: dict[str, dict] = {}
    items: list[dict] = []
    md5s: dict[str, str] = {}
    t0 = time.time()
    for n, spec in enumerate(specs):
        tok = toks[spec["item_id"]]
        rend = render_item(spec, loader)
        side = correct_side(spec["item_id"], salt)
        imgs = {side: rend["good"], ("b" if side == "a" else "a"): rend["bad"]}
        files = {}
        data = {}
        for name, arr in (("o", rend["o"]), ("a", imgs["a"]), ("b", imgs["b"])):
            assert arr.shape == (OUT, OUT, 3) and arr.dtype == np.uint8
            data[name] = encode_png(arr)
        pads = {"a": 0, "b": 0}
        if spec.get("size_sign"):  # balanced size order of the two edits, see assign_size_signs
            other = "b" if side == "a" else "a"
            margin = 300 + hint(f"v5|margin|{spec['item_id']}", 8) % 1200
            pg, pb = order_pads(len(data[side]), len(data[other]), spec["size_sign"] > 0, margin)
            for nm, extra in ((side, pg), (other, pb)):
                data[nm] = pad_png(data[nm], extra, f"{tok}|{nm}")
                pads[nm] = len(data[nm]) - len(encode_png(imgs[nm])) if extra else 0
        for name, blob in data.items():
            rel = f"t/{tok}/{name}.png"
            (staging / rel).parent.mkdir(parents=True, exist_ok=True)
            (staging / rel).write_bytes(blob)
            files[name] = rel
        rend["png_pad_bytes"] = pads
        pub = public_item(spec, tok, letters[spec["block"]])
        if spec["role"] == "practice":
            pub["correct"] = side
        for rel in files.values():
            md5s[rel] = md5_file(staging / rel)
        keys[tok] = key_record(spec, tok, letters[spec["block"]], salt, rend, files)
        items.append(pub)
        if (n + 1) % 40 == 0 or n + 1 == len(specs):
            print(f"  rendered {n + 1}/{len(specs)} items ({time.time() - t0:.0f} s)", flush=True)

    items.sort(key=lambda it: it["tok"])
    bad = check_opacity(items)
    if bad:
        raise SystemExit("items.json opacity check failed: " + "; ".join(bad[:5]))
    items_json = json.dumps(items, separators=(",", ":"))
    (staging / "items.json").write_text(items_json, encoding="utf-8")
    md5s["items.json"] = md5_file(staging / "items.json")
    page_md5 = write_pages(staging, items_json, collector)

    res = plan["result"]
    alloc = res["alloc"]
    build_info = {
        "version": BUILDER_VERSION,
        "salt": salt,
        "git_commit": git_commit(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "versions": versions(),
        "collector": collector,
        "stratum_map": {v: k for k, v in letters.items()},
        "md5": md5s,
        "page_md5": page_md5,
        "population": plan["stats"],
        "allocator": {
            "stage": res["stage"],
            "stages_tried": res["tried"],
            "stats": alloc_stats(alloc),
            "log": alloc.log,
            "v4_crops_excluded": sorted(plan["v4"]),
        },
        "bend_balance": plan.get("bend_balance"),
        "relaxations": relaxations(plan),
        "dropped_candidates": dropped_candidates(plan),
        "constants": {
            "FRAME": FRAME,
            "MARGIN": MARGIN,
            "OUT": OUT,
            "PHI_RANGE": [PHI_MIN, PHI_MAX],
            "RUNGS_R": RUNGS_R,
            "PEAKS_L": PEAKS_L,
            "PAN_LEVELS": PAN_LEVELS,
            "CATCH_BEND_PEAK": CATCH_BEND_PEAK,
            "N_PRACTICE": N_PRACTICE,
            "N_R": N_R,
            "N_L": N_L,
            "N_FOIL": N_FOIL,
            "N_BEND": N_BEND,
            "N_C": N_C,
            "N_S_CHANGE": N_S_CHANGE,
            "N_S_NULL": N_S_NULL,
            "N_S_POS": N_S_POS,
            "N_B": N_B,
            "B_BINS": [[lo, None if math.isinf(hi) else hi, n, q] for lo, hi, n, q in B_BINS],
            "CELLS_C": CELLS_C,
            "EXPECTED_BLOCKS": EXPECTED_BLOCKS,
            "S_PER_RATER": {"change": 8, "null": 2, "positive": 2},
            "TRIALS_PER_RATER": TRIALS_PER_RATER,
            "GROUPS": GROUPS,
        },
    }
    key_path.parent.mkdir(parents=True, exist_ok=True)
    if key_path.exists():
        key_path.replace(
            key_path.with_name(f"{key_path.stem}.prev_{time.strftime('%Y%m%d_%H%M%S')}.json")
        )
    key_path.write_text(
        json.dumps({"build": build_info, "items": keys}, indent=1), encoding="utf-8"
    )

    archived = archive_existing(out_dir, BUNDLE_V4_ARCHIVE, force) if out_dir == BUNDLE else None
    if out_dir != BUNDLE and out_dir.exists():
        raise SystemExit(f"{out_dir} exists")
    os.replace(staging, out_dir)
    n_png = sum(1 for _ in out_dir.rglob("*.png"))
    print(f"bundle ready: {out_dir}  ({len(items)} items, {n_png} PNG, key {key_path})")
    if archived:
        print(f"previous bundle archived to {archived}")


def relaxations(plan: dict) -> dict:
    """Every rule the allocator had to relax, with counts (also printed by --dry-run)."""
    res = plan["result"]
    roles = res["roles"]
    cap = {
        r: sum(1 for x in roles.get(r, []) if x.get("score_max", BASE_SCORES[0]) != BASE_SCORES[0])
        for r in ("R", "L", "PAN", "CB", "CF", "C", "P1", "P2", "P3", "P4")
    }

    def tiers(role):
        return dict(Counter(_tier_name(x["opt"]["tier"]) for x in roles[role]))

    return {
        "allocation_stage": res["stage"]["name"],
        "panorama_cap": res["stage"]["cap"],
        "panorama_cap_note": (
            f"{CROPS_NEEDED} crops are needed; stages_tried in the allocator log says which "
            "panorama cap was feasible"
        ),
        "reading_cap_0.3_instead_of_0.2": {k: v for k, v in cap.items() if v},
        "s_change_lpips_tiers": tiers("S_change"),
        "s_null_lpips_tiers": tiers("S_null"),
        "pan_trials": len(PAN_LEVELS),
    }


def _tier_name(t: float) -> str:
    return "<=0.05" if t == 0.05 else "<=0.10" if t == 0.10 else "unconstrained"


def dropped_candidates(plan: dict) -> list[dict]:
    """What the allocator passed over and why (v4 crops, faces, relaxed rules)."""
    alloc, res = plan["result"]["alloc"], plan["result"]
    out = [
        {"crop": c, "reason": "v4 crop, excluded first"}
        for c in sorted(plan["v4"])
        if c not in alloc.role_of
    ]
    out += [
        {"crop": c, "reason": "v4 crop admitted to B or S (allocation otherwise failed)"}
        for c in sorted(plan["v4"])
        if c in alloc.role_of
    ]
    out += [
        {"crop": c, "reason": "frontal face detected, used only because no other crop fit"}
        for c in sorted(alloc.role_of)
        if plan["info"][c]["face"]
    ]
    out += [{"stage": t["stage"], "reason": t["why"]} for t in res["tried"] if not t["ok"]]
    return out


def page_only(out_dir: Path, key_path: Path, collector: str) -> None:
    if bundle_kind(out_dir) != "v5":
        raise SystemExit(f"{out_dir} holds no v5 items.json; run --build first")
    items_json = (out_dir / "items.json").read_text(encoding="utf-8")
    page_md5 = write_pages(out_dir, items_json, collector)
    if key_path.exists():
        key = json.loads(key_path.read_text(encoding="utf-8"))
        key["build"]["page_md5"] = page_md5
        key["build"]["collector"] = collector
        key_path.write_text(json.dumps(key, indent=1), encoding="utf-8")
    print(f"pages regenerated (collector={collector or 'none'}); stimuli untouched")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build", action="store_true", help="render the bundle and the key")
    mode.add_argument("--dry-run", action="store_true", help="allocation and selection only")
    mode.add_argument("--page-only", action="store_true", help="rebuild study.html from items.json")
    ap.add_argument("--collector", default=None, help="collector URL (default: offline)")
    ap.add_argument("--salt", default=None, help="build salt (default: random, stored in the key)")
    ap.add_argument("--seed", type=int, default=None, help="derive the salt from an integer")
    ap.add_argument("--out-dir", type=Path, default=BUNDLE)
    ap.add_argument("--key", type=Path, default=KEY_PATH)
    ap.add_argument("--force", action="store_true", help="move an existing v5 bundle/key aside")
    args = ap.parse_args()

    collector = args.collector if args.collector is not None else default_collector()
    if args.page_only:
        page_only(args.out_dir, args.key, collector)
        return 0
    plan = make_plan()
    describe_plan(plan)
    if args.dry_run:
        return 0
    salt = args.salt or (
        h(f"seed|{args.seed}")[:16] if args.seed is not None else secrets.token_hex(8)
    )
    build(plan, salt, args.out_dir, args.key, collector, args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
