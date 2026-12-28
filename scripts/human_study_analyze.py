"""Pre-registered analysis for the human study v5.

The design used 50 counted comparisons and 4 examples per rater.
The analysis was written and tested before data collection.

Construct (D1, frame-anchored): raters lay a tracing of the original over each
edit with the picture edges matched; anything that moves an outline counts
(a shift, tilt or zoom of the whole picture included); colour, lighting,
texture, style and realism do not.

Headline (D2, inverted): the human detection thresholds
  t_R  global rotation, 75% point of a psychometric fit on the R ladder,
  t_L  local bend, same fit on the L ladder,
each with a crossed (rater and scene) percentile bootstrap CI, plus
S(t) = share of the real edits (holicity_test, 9,630) whose metric reading is
below t, stratified. ONE pass/fail: the transfer audit on block S (real
changing edits whose reading is below 1 ref-px, against the same editor's
no-op). Blocks B (real edit pairs) and C (conflict ladder) are descriptive.

Inputs
  --responses  directory of response JSON files (the page payloads; the
               collector's `fetch` writes runs/human_study/responses/<pid>.json)
  --key        runs/human_study/key_v5.json (offline; token -> item truth)
  --scores     runs/human_study/scores_r3.csv (pair_id,value_refpx,coverage,...).
               NOT read unless the argument is given (see "Safe defaults").
  --manifest   runs/holicity_test/manifest.jsonl
Outputs: runs/human_study/report_v5.txt and report_v5.json.

Safe defaults (2026-11-16; the numbers of the analysis are unchanged, shown by
tests/unit/test_human_study_analyze.py on hashes taken before the change)
  The scores are readings of the metric on test edits. Until the blind hand audit is
  labelled, nothing derived from them may reach a terminal or a report by accident.
  * Without --scores no score file is read: the run gives the thresholds, the audit
    and blocks B and C, no S(t). The registered full analysis passes
    --scores runs/human_study/scores_r3.csv explicitly.
  * The editor win rates (a ranking of editors by the metric) are printed and written
    only with --show-editor-win-rates; the same flag keeps the per-pair gap of block B
    (the difference of the two readings of a real pair, taken from the key) in the
    json. The agreement of the editor-order baseline with the metric, the per-bin
    agreement and the AUC of block B, registered numbers, are always reported.
    What still depends on readings without any flag: which real pairs are in blocks S
    and B and their gap bins (fixed in the key when the study was built).
  * A --scores or --manifest file that does not exist stops the run.
  * A synthetic run (--demo, or no key file) never writes into runs/human_study and
    never reads a score file from there.
  * An existing report_v5.* is not overwritten without --overwrite.
Population of S(t) (2026-11-16)
  The registered population is the 9,630 edits of holicity_test that existed when the
  study was built. The score file lists exactly these
  edits, the unscored ones with an empty value. The manifest has grown since (more
  edits of one editor were generated on 2026-11-16), so S(t) is computed on the
  manifest rows that have a row in the score file (--population scores, the default;
  --population manifest takes every manifest row, as before). With the study's own
  score file the population must hold REGISTERED_EDITS edits or the run stops;
  --expect-edits N checks any other table.

Pre-registered rules
  Load: pids starting smoke_, selftest_ are skipped, pilot_ unless
    --include-pilot; payload version must start with "v5"; the first file per
    pid wins.
  Exclusions: >= 2 of 4 catch misses (a random clicker passes with probability
    5/16 = 31%; a rater with a 5% lapse rate passes with 98.6%); median RT < 1.2 s;
    >= 85% of choices on one side. Everything is reported for the analysable raters
    AND for all completers.
  Design check (when the key is given): a payload is skipped (log category
    "wrong_design") when its version differs from the key's build version, when
    any result token is not in the key ("unknown build"), or when its counted
    trial count differs from the design total in the key. Tokens of an earlier
    build therefore cannot be scored against a later key, and the v5.0 and v5.1
    pilot payloads (85 trials) never enter a v5.2 analysis, also under --include-pilot.
  Cohort size: the recommended cohort is 18 to 20 raters (each rater answers
    2 null items, so the null precondition band NULL_BAND rests on 2 judgments
    per rater).
  Payload tolerance (v5.2 page): no comprehension questions, no pause, the end
    block is the cv_background answer only, the examples carry no choice (they are
    demonstrations, so practice accuracy is "not applicable"). Older payloads that
    carry those fields still load.
  Psychometric fit (R and L separately): P(correct | x) = 0.5 + (0.5 - lam) *
    logistic((ln x - ln t) / s + q), q = logit(0.25 / (0.5 - lam)) so that t is
    the 75% point for every lam; lam on [0, 0.06] step 0.01, ln t on 400 grid
    points over [ln 0.05, ln 128], s on 60 points over [0.05, 3]; grid MLE.
  Edge wording (t_R): below the lowest rung -> S quoted at the lowest rung as
    an UPPER bound on the share below detection; reached -> S at t and at both
    CI ends; above the top rung -> "at least S(top rung)".
  Second threshold column (decided 2026-11-28, not part of the registration): the same
    quote with every threshold position divided by 1.231 = 512/416 (S_at_t_R_pan),
    because t_R is in ref-px of the shown 416 crop and D in ref-px of the full 512
    frame; the registered S(t_R) stays the main number.
  Audit S: PASS iff the upper 95% bound of the pooled rate of choosing the
    no-op side on CHANGE items is < 0.75 AND the null precondition holds
    (pooled rate of choosing the designated reference side on NULL items in
    NULL_BAND with the CI containing 0.5) AND the positive-control
    precondition holds (pooled accuracy >= 0.80, lower CI > 0.65). Otherwise
    NOT EVALUABLE (reason) or FAIL.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "runs" / "human_study"
DEFAULT_RESPONSES = STUDY / "responses"
DEFAULT_KEY = STUDY / "key_v5.json"
DEFAULT_SCORES = STUDY / "scores_r3.csv"
DEFAULT_MANIFEST = ROOT / "runs" / "holicity_test" / "manifest.jsonl"
# the pre-registered population of S(t): "all 9,630 generated edits"
REGISTERED_EDITS = 9630

PAGE_VERSION_PREFIX = "v5"
SKIP_PREFIXES = ("smoke_", "selftest_")
PILOT_PREFIX = "pilot_"

BLOCKS = ("R", "L", "PAN", "CATCH", "C", "S", "B")
RUNGS_R = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
PEAKS_L = (8.0, 16.0, 32.0, 64.0)
RUNGS_C = (4.0, 16.0, 32.0)
BLOCK_COUNTS = {"R": 14, "L": 8, "PAN": 2, "CATCH": 4, "C": 6, "S": 12, "B": 4}
N_GROUPS = 84

# exclusions (of 4 catches: a random clicker passes with probability 5/16 = 31%, a rater with a
# 5% lapse rate passes with 98.6%)
CATCH_MISS_EXCLUDE = 2
RT_MEDIAN_MIN_S = 1.2
SAME_SIDE_MAX = 0.85

# psychometric grid (pre-registered)
FIT_LAM = np.round(np.arange(0.0, 0.0601, 0.01), 2)
FIT_LOGT = np.linspace(np.log(0.05), np.log(128.0), 400)
FIT_S = np.linspace(0.05, 3.0, 60)
NL, NT, NS = len(FIT_LAM), len(FIT_LOGT), len(FIT_S)
BIN_LN_INJECTED = 0.05  # x levels within 5% are one design level
BIN_LN_SERVED = 0.12

BOOT_N = 2000
BOOT_SEED = 0

# audit
AUDIT_UPPER = 0.75
# Null precondition band for the designated-side rate on NULL items. Design v5.2 shows 2 of the
# 3 null items to every rater, so a cohort of 12 raters gives only 24 null judgments. The
# earlier bands were too narrow for that: [0.40, 0.60] failed by chance in 20 to 28% of simulated
# cohorts with nothing visible (v5.0), and [0.30, 0.70] would fail by chance about 6.4% of the
# time at 24 judgments. [0.25, 0.75] is 2.4 standard errors wide at 24 judgments: with nothing
# visible the exact binomial probability of landing outside the band is 0.7% (about 1%), and
# 0.12% (under 0.5%) at 36 judgments (18 raters). The crossed CI must still contain 0.5, which
# keeps the band from admitting a cohort whose null rate is reliably off centre. The recommended
# cohort is 18 to 20 raters.
NULL_BAND = (0.25, 0.75)
POS_ACC_MIN = 0.80
POS_LOWER_MIN = 0.65
CLEAR_MAJORITY = 0.75

# S(t)
GATES = (0.15, 0.5)
FIXED_T = (0.5, 1.0, 2.0, 4.0, 8.0)
STRATA = ("preserving", "changing_nofog", "fog", "all")
FOG_PRESET = "chg_fog_depth_heavy"
# Second threshold column (decided 2026-11-28, option (a) of the unit question): t_R is fitted
# in ref-px of the shown 416 crop (inj_med_refpx = median true |d| over the crop x 512/416),
# D of an edit is read in ref-px of the full 512 frame. For a rotation the two units agree;
# for a uniform shift (pan) the crop unit is 512/416 = 1.231 times the full-frame unit. The
# registered S(t_R) stays the main number; S(t_R / 1.231) is reported beside it with the same
# strata, gates and denominators. No other analysis uses this factor.
PAN_CROP_TO_FULL = 512.0 / 416.0

B_BINS = ("[1,3)", "[3,10)", "[10,inf)")
CATCH_LABELS = {"bend": "bends", "foil": "foils"}
EXPECTED_COMPREHENSION = ("no", "yes", "yes")

TAG_CLASSES = {
    "coverage-channel": ("cover", "abstain", "confiden"),
    "camera-motion": ("camera", "motion", "pan", "dolly", "shift", "zoom", "tilt", "frame"),
    "appearance-conflict": ("appear", "conflict", "style", "colour", "color", "light", "texture"),
}


# --------------------------------------------------------------------------
# small statistics
# --------------------------------------------------------------------------
def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - hw), min(1.0, c + hw))


def _ranks(xs) -> list[float]:
    xs = list(xs)
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks, i = [0.0] * len(xs), 0
    while i < len(order):
        j = i
        while j < len(order) and xs[order[j]] == xs[order[i]]:
            j += 1
        for k in range(i, j):
            ranks[order[k]] = (i + 1 + j) / 2.0
        i = j
    return ranks


def spearman(x, y) -> float:
    x, y = list(x), list(y)
    if len(x) != len(y) or len(x) < 3:
        return float("nan")
    rx, ry = _ranks(x), _ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    dx = math.sqrt(sum((a - mx) ** 2 for a in rx))
    dy = math.sqrt(sum((b - my) ** 2 for b in ry))
    if dx == 0 or dy == 0:
        return float("nan")
    return num / (dx * dy)


def auc(pos, neg) -> float:
    pos, neg = list(pos), list(neg)
    if not pos or not neg:
        return float("nan")
    allv = sorted([(x, 1) for x in pos] + [(x, 0) for x in neg])
    ranks, i = [0.0] * len(allv), 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        for k in range(i, j):
            ranks[k] = (i + 1 + j) / 2.0
        i = j
    r_pos = sum(ranks[k] for k in range(len(allv)) if allv[k][1] == 1)
    return (r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def logit(p):
    p = np.asarray(p, float)
    return np.log(p / (1.0 - p))


def pct_ci(draws, lo: float = 2.5, hi: float = 97.5) -> tuple[float, float]:
    """Percentile interval; +inf draws (censored fits) are allowed and sort last."""
    d = np.asarray(draws, float)
    d = np.sort(d[~np.isnan(d)])
    if d.size == 0:
        return (float("nan"), float("nan"))
    i_lo = math.floor(lo / 100.0 * (d.size - 1))
    i_hi = math.ceil(hi / 100.0 * (d.size - 1))
    return float(d[i_lo]), float(d[i_hi])


def resample_counts(n: int, rng, strata: list[np.ndarray] | None = None) -> np.ndarray:
    """Bootstrap multiplicities of n units, optionally resampled within strata."""
    if n == 0:
        return np.zeros(0, int)
    if strata is None:
        return np.bincount(rng.integers(0, n, n), minlength=n)
    counts = np.zeros(n, int)
    for idx in strata:
        if len(idx) == 0:
            continue
        pick = idx[rng.integers(0, len(idx), len(idx))]
        counts += np.bincount(pick, minlength=n)
    return counts


def strata_lists(labels) -> list[np.ndarray]:
    labels = np.asarray(labels)
    return [np.flatnonzero(labels == u) for u in np.unique(labels)]


def boot_rates(
    rater_idx,
    unit_idx,
    y,
    grp,
    n_rater: int,
    n_unit: int,
    n_grp: int,
    n_boot: int,
    rng,
    mode: str = "crossed",
    unit_strata: list[np.ndarray] | None = None,
) -> np.ndarray:
    """(n_boot, n_grp) weighted mean of y per group under a rater x unit bootstrap.

    mode: crossed (raters and units), rater (units fixed), unit (raters fixed).
    Units are resampled within unit_strata when given. NaN where a group has no
    weight in a draw.
    """
    rater_idx = np.asarray(rater_idx, int)
    unit_idx = np.asarray(unit_idx, int)
    y = np.asarray(y, float)
    grp = np.asarray(grp, int)
    out = np.full((n_boot, n_grp), np.nan)
    ones_r, ones_u = np.ones(n_rater, int), np.ones(n_unit, int)
    for b in range(n_boot):
        wr = resample_counts(n_rater, rng) if mode in ("crossed", "rater") else ones_r
        wu = resample_counts(n_unit, rng, unit_strata) if mode in ("crossed", "unit") else ones_u
        w = wr[rater_idx] * wu[unit_idx]
        den = np.bincount(grp, weights=w, minlength=n_grp)
        num = np.bincount(grp, weights=w * y, minlength=n_grp)
        ok = den > 0
        out[b, ok] = num[ok] / den[ok]
    return out


def point_rates(grp, y, n_grp: int) -> tuple[np.ndarray, np.ndarray]:
    grp = np.asarray(grp, int)
    y = np.asarray(y, float)
    n = np.bincount(grp, minlength=n_grp).astype(float)
    k = np.bincount(grp, weights=y, minlength=n_grp)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, k / n, np.nan), n


# --------------------------------------------------------------------------
# key access (every key field the analyzer reads goes through here)
# --------------------------------------------------------------------------
def _first(it: dict, *names, default=None):
    for n in names:
        if n in it and it[n] is not None:
            return it[n]
    return default


def norm_block(v) -> str:
    s = str(v or "").strip().upper()
    if s.startswith("PAN"):
        return "PAN"
    if s.startswith("CATCH"):
        return "CATCH"
    if s.startswith("S"):
        return "S"
    return s


def block_of(it: dict) -> str:
    return norm_block(it.get("block"))


def is_practice(it: dict) -> bool:
    return str(it.get("role", "trial")).lower() == "practice"


def correct_of(it: dict) -> str | None:
    c = it.get("correct")
    return str(c).lower() if c is not None else None


def other_side(s: str) -> str:
    return "b" if s == "a" else "a"


def scene_of(it: dict) -> str:
    return str(_first(it, "scene", "crop", "item_id", default=""))


def _num(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def inj_of(it: dict) -> float | None:
    return _num(it.get("inj_med_refpx"))


def _kind_field(it: dict) -> str:
    return str(_first(it, "kind", "subtype", "s_kind", "type", default="")).lower()


def s_kind(it: dict) -> str | None:
    """change / null / positive: the key's kind field first, then the item id."""
    k = _kind_field(it)
    for name in ("null", "positive", "change"):
        if name in k:
            return name
    iid = str(it.get("item_id", ""))
    for prefix, name in (("SN", "null"), ("SP", "positive"), ("SC", "change")):
        if iid.startswith(prefix):
            return name
    low = iid.lower()
    for sub, name in (("null", "null"), ("pos", "positive"), ("change", "change")):
        if sub in low:
            return name
    return None


def catch_kind(it: dict) -> str | None:
    k = _kind_field(it)
    for name in ("foil", "bend"):
        if name in k:
            return name
    iid = str(it.get("item_id", "")).lower()
    if iid.startswith(("cf", "catch_foil")):
        return "foil"
    if iid.startswith(("cb", "catch_bend")):
        return "bend"
    return None


def _nearest(v: float, choices) -> float:
    return min(choices, key=lambda c: abs(math.log(c) - math.log(max(v, 1e-9))))


def rung_of(it: dict, choices=RUNGS_R) -> float | None:
    v = _num(_first(it, "rung"))
    if v is None:
        m = re.search(r"(\d+(?:\.\d+)?)", str(it.get("cell", "")))
        v = float(m.group(1)) if m else inj_of(it)
    return _nearest(v, choices) if v is not None else None


def peak_of(it: dict) -> float | None:
    v = _num(_first(it, "peak"))
    if v is None and isinstance(it.get("params"), dict):
        v = _num(it["params"].get("level"))
    return _nearest(v, PEAKS_L) if v is not None else None


def polarity_of(it: dict) -> str | None:
    txt = (
        f"{_first(it, 'polarity', default='')} {it.get('cell', '')} {it.get('item_id', '')}".lower()
    )
    if "rev" in txt:
        return "reverse"
    if "fwd" in txt or "forward" in txt:
        return "forward"
    return None


def pair_val(it: dict, base: str):
    """(value_a, value_b) of a per-side field: base_a/base_b, or base as a list or dict."""
    if f"{base}_a" in it or f"{base}_b" in it:
        return it.get(f"{base}_a"), it.get(f"{base}_b")
    v = it.get(base)
    if isinstance(v, dict):
        return v.get("a"), v.get("b")
    if isinstance(v, (list, tuple)) and len(v) == 2:
        return v[0], v[1]
    return None, None


def stored(it: dict, name: str) -> tuple[float | None, float | None]:
    a, b = pair_val(it, name)
    return _num(a), _num(b)


def metric_pref(it: dict) -> str | None:
    """Block B side the metric prefers: the lower stored reading."""
    sa, sb = stored(it, "stored_score")
    if sa is not None and sb is not None:
        return "a" if sa <= sb else "b"
    return correct_of(it)


def null_ref_side(it: dict) -> str | None:
    r = it.get("ref_side")
    if r is not None:
        return str(r).lower()
    return metric_pref(it)


def lpips_closer(it: dict) -> str | None:
    la, lb = stored(it, "lpips")
    if la is None or lb is None:
        return None
    return "a" if la <= lb else "b"


def sharper_side(it: dict) -> str | None:
    """Side with the higher Laplacian energy (a cue baseline, not a hypothesis about raters)."""
    la, lb = stored(it, "sharp")
    if la is None or lb is None or la == lb:
        return None
    return "a" if la > lb else "b"


def laplacian_energy(path) -> float | None:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    lap = cv2.Laplacian(img.astype(np.float64), cv2.CV_64F)
    return float((lap**2).mean())


def attach_sharpness(key: dict, bundle_dir) -> int:
    """Fill sharp_a/sharp_b on S and B items from the served PNGs (in memory, key file untouched).

    Block B's metric-preferred side is the sharper one in most items (512-native editors are
    softer than area-downsampled 1024 and 1408 outputs), so B needs this baseline next to
    the LPIPS and editor-order ones.
    """
    bundle_dir = Path(bundle_dir)
    n = 0
    for tok, it in (key.get("items") or {}).items():
        if norm_block(it.get("block")) not in ("B", "S") or it.get("sharp_a") is not None:
            continue
        files = it.get("files") or {}
        va = laplacian_energy(bundle_dir / files.get("a", f"t/{tok}/a.png"))
        vb = laplacian_energy(bundle_dir / files.get("b", f"t/{tok}/b.png"))
        if va is not None and vb is not None:
            it["sharp_a"], it["sharp_b"] = va, vb
            n += 1
    return n


def served_wrong_reading(it: dict) -> float | None:
    """Served reading of the displaced (non-correct) side of a constructed trial."""
    c = correct_of(it)
    if c not in ("a", "b"):
        return None
    return _num(it.get(f"served_score_{other_side(c)}"))


def b_bin(gap: float) -> str:
    if gap < 1.0:
        return "[0,1)"
    if gap < 3.0:
        return "[1,3)"
    if gap < 10.0:
        return "[3,10)"
    return "[10,inf)"


def b_conflict(it: dict) -> bool | None:
    """True for an appearance-conflict item: the LPIPS-closer side is the metric-rejected side.

    The key's appearance_conflict flag (the quota flag, margin >= 0.10) wins; else
    appearance_aligned; else LPIPS against the stored readings.
    """
    flag = it.get("appearance_conflict")
    if flag is not None:
        return bool(flag)
    aligned = it.get("appearance_aligned")
    if aligned is not None:
        return not bool(aligned)
    lc, mp = lpips_closer(it), metric_pref(it)
    if lc is None or mp is None:
        return None
    return lc != mp


def outcome(it: dict, chose: str) -> int | None:
    """1 = correct / agrees with the metric / chose the designated reference side."""
    blk = block_of(it)
    if blk == "B":
        mp = metric_pref(it)
        return None if mp is None else int(chose == mp)
    if blk == "S" and s_kind(it) == "null":
        rs = null_ref_side(it)
        return None if rs is None else int(chose == rs)
    c = correct_of(it)
    return None if c is None else int(chose == c)


# --------------------------------------------------------------------------
# io
# --------------------------------------------------------------------------
def load_key(path) -> dict:
    key = json.loads(Path(path).read_text(encoding="utf-8"))
    if "items" not in key:
        raise ValueError(f"{path}: not a v5 key (no 'items')")
    n_open = (key.get("build") or {}).get("b_items_without_d")
    if n_open:
        # For a key with updated readings, metric_pref would fall back to the
        # side preferred by the earlier model.
        raise SystemExit(
            f"{path}: {n_open} Block B item(s) have a side without D under the key's stored "
            "checkpoint, so they have no metric-preferred side. They must be left out of Block B "
            "first"
        )
    return key


def _blocks_from_key(key: dict | None) -> dict:
    """Counted trials per block in the key's design (build constants, else the module literals)."""
    exp = (((key or {}).get("build") or {}).get("constants") or {}).get("EXPECTED_BLOCKS")
    return {norm_block(k): int(v) for k, v in exp.items()} if exp else dict(BLOCK_COUNTS)


def design_counts(key: dict | None) -> dict:
    """Per-rater design read from the key: build constants first, then the Latin rule applied to
    the key's items (group 0); the module literals are only the fallback.

    Returns blocks (counted trials per block), total, n_catch, the per-rater S composition
    (s_change, s_null, s_pos) and the size of the S change pool.
    """
    key = key or {}
    const = (key.get("build") or {}).get("constants") or {}
    blocks = _blocks_from_key(key)
    n_catch = blocks.get("CATCH", BLOCK_COUNTS["CATCH"])
    if "N_FOIL" in const and "N_BEND" in const:
        n_catch = int(const["N_FOIL"]) + int(const["N_BEND"])
    items = key.get("items") or {}
    pool_kinds = Counter(
        s_kind(it) for it in items.values() if block_of(it) == "S" and not is_practice(it)
    )
    out = {"s_change": 8, "s_null": 2, "s_pos": 2, "s_change_pool": 12}
    if pool_kinds:
        seen = Counter(s_kind(items[t]) for t in trials_for_group(items, 0))
        out = {
            "s_change": seen.get("change", 0),
            "s_null": seen.get("null", 0),
            "s_pos": seen.get("positive", 0),
            "s_change_pool": pool_kinds.get("change", 0),
        }
    return {"blocks": blocks, "total": sum(blocks.values()), "n_catch": n_catch, **out}


def design_problem(payload: dict, key: dict) -> str | None:
    """Why a payload does not belong to the key's build, or None when it does."""
    key_version = (key.get("build") or {}).get("version")
    version = str(payload.get("version", ""))
    if key_version and version != str(key_version):
        return f"version {version or '(none)'} differs from the key's build version {key_version}"
    items = key.get("items") or {}
    toks = [r.get("tok") for r in payload.get("results", []) if isinstance(r, dict)]
    n_unknown = sum(1 for t in toks if t not in items)
    if n_unknown:
        return f"unknown build: {n_unknown} of {len(toks)} result tokens are not in the key"
    total = sum(_blocks_from_key(key).values())
    if len(toks) != total:
        return f"{len(toks)} counted trials, the key's design has {total}"
    return None


def load_payloads(
    responses_dir, include_pilot: bool = False, key: dict | None = None
) -> tuple[list[dict], dict]:
    """Response payloads that pass the pre-registered load filters, plus a log.

    With a key, a payload must also belong to the key's build (design_problem); a payload that
    does not is skipped with a "wrong_design" log line, pilots included.
    """
    log: dict = defaultdict(list)
    cand = []
    for f in sorted(Path(responses_dir).glob("*.json")):
        try:
            p = json.loads(f.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            log["unreadable"].append(f.name)
            continue
        if not isinstance(p, dict) or "results" not in p:
            log["not_a_payload"].append(f.name)
            continue
        pid = str(p.get("pid") or f.stem)
        p["pid"] = pid
        # the page prefixes pilot_ to every pid of a ?pilot=1 session, so a live self-test
        # (?pilot=1&c=selftest_N) arrives as pilot_selftest_N: strip the pilot prefix first
        bare = pid[len(PILOT_PREFIX) :] if pid.startswith(PILOT_PREFIX) else pid
        if bare.startswith(SKIP_PREFIXES):
            log["test_pid"].append(pid)
            continue
        if pid.startswith(PILOT_PREFIX) and not include_pilot:
            log["pilot"].append(pid)
            continue
        if not str(p.get("version", "")).startswith(PAGE_VERSION_PREFIX):
            log["wrong_version"].append(pid)
            continue
        if key is not None:
            why = design_problem(p, key)
            if why:
                log["wrong_design"].append(f"{pid}: {why}")
                continue
        cand.append((str(p.get("_received") or p.get("submitted") or ""), f.name, p))
    cand.sort(key=lambda t: (t[0], t[1]))
    seen, out = set(), []
    for _, _, p in cand:
        if p["pid"] in seen:
            log["duplicate_pid"].append(p["pid"])
            continue
        seen.add(p["pid"])
        out.append(p)
    return out, dict(log)


def _parse_ts(s) -> float | None:
    if not s:
        return None
    try:
        from datetime import datetime

        return datetime.fromisoformat(str(s).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _display_fields(payload: dict) -> dict:
    """display_px (CSS px one image was painted at), display_px_end, the painting regime and the
    device pixel ratio of a payload; the fixed-size page is reconstructed from the viewport.
    A zoomed browser reports smaller CSS sizes for the same screen pixels; the page does not
    estimate the zoom (register item (12)), so display_px is taken as is."""
    vp = payload.get("viewport") or {}
    d0, d1 = _num(payload.get("display_px")), _num(payload.get("display_px_end"))
    rule = "screen" if d0 is not None else "fixed"
    if d0 is None and _num(vp.get("w")) is not None:
        d0 = d1 = max(300.0, min((_num(vp.get("w")) - 110) / 3, 416.0))
    resized = d0 is not None and d1 is not None and abs(d1 - d0) > 1.0
    return {
        "display_px": d0,
        "display_px_end": d1,
        "sizing_rule": rule,
        "dpr": _num(vp.get("dpr")),
        "resized": resized,
    }


def build_rater(payload: dict, key_items: dict) -> dict:
    trials, unknown = [], 0
    for pos, res in enumerate(payload.get("results", [])):
        it = key_items.get(res.get("tok"))
        if it is None:
            unknown += 1
            continue
        if is_practice(it):
            continue
        chose = str(res.get("chose", "")).lower()
        if chose not in ("a", "b"):
            unknown += 1
            continue
        y = outcome(it, chose)
        blk = block_of(it)
        if y is None or blk not in BLOCKS:
            unknown += 1
            continue
        a_left = res.get("a_left")
        trials.append(
            {
                "tok": res["tok"],
                "item": it,
                "block": blk,
                "chose": chose,
                "y": int(y),
                "a_left": a_left,
                "chose_left": None if a_left is None else bool((chose == "a") == bool(a_left)),
                "pos": res.get("pos", pos),
                "rt_ms": _num(res.get("rt_ms")),
                "hidden_ms": _num(res.get("hidden_ms")) or 0.0,
            }
        )
    end = payload.get("end") or {}
    t0, t1 = _parse_ts(payload.get("started")), _parse_ts(payload.get("submitted"))
    # pause_ms is absent from v5.2 payloads (no pause screen): nothing to subtract then
    dur = (t1 - t0 - (_num(payload.get("pause_ms")) or 0.0) / 1000.0) / 60.0 if t0 and t1 else None
    r = {
        "pid": payload["pid"],
        "group": payload.get("group"),
        "trials": trials,
        "n_unknown": unknown,
        "completer": bool(payload.get("results")) and bool(payload.get("submitted")) and bool(end),
        "cv_background": str(end.get("cv_background", "")).lower() or None,
        "colour_vision": str(end.get("colour_vision", "")).lower() or None,
        "duration_min": dur,
        "comprehension": payload.get("comprehension") or [],  # absent from v5.2 payloads
        "practice": payload.get("practice") or [],
        "viewport": payload.get("viewport"),
        # CSS px one image was painted at: recorded since 2026-10-09 (sizing_rule "screen"); for
        # payloads of the earlier page (sizing_rule "fixed") derived from the viewport width with
        # the old rule clamp(300, (w - 110) / 3, 416)
        **_display_fields(payload),
        "pause_ms": _num(payload.get("pause_ms")),
    }
    screen_rater(r)
    return r


def screen_rater(r: dict) -> None:
    catch = [t for t in r["trials"] if t["block"] == "CATCH"]
    r["n_catch"] = len(catch)
    r["catch_misses"] = sum(1 for t in catch if not t["y"])
    rts = [t["rt_ms"] for t in r["trials"] if t["rt_ms"] is not None]
    r["median_rt_s"] = float(np.median(rts)) / 1000.0 if rts else float("nan")
    left = [t["chose_left"] for t in r["trials"] if t["chose_left"] is not None]
    share = float(np.mean(left)) if left else float("nan")
    r["left_share"] = share
    r["side_share"] = max(share, 1 - share) if left else float("nan")
    r["hidden_s"] = sum(t["hidden_ms"] for t in r["trials"]) / 1000.0
    why = []
    if r["catch_misses"] >= CATCH_MISS_EXCLUDE:
        why.append(f"catch misses {r['catch_misses']}/{r['n_catch']}")
    if r["median_rt_s"] == r["median_rt_s"] and r["median_rt_s"] < RT_MEDIAN_MIN_S:
        why.append(f"median RT {r['median_rt_s']:.2f} s")
    if r["side_share"] == r["side_share"] and r["side_share"] >= SAME_SIDE_MAX:
        why.append(f"same side {r['side_share']:.0%}")
    r["exclusion"] = why


# --------------------------------------------------------------------------
# psychometric engine
# --------------------------------------------------------------------------
class _Tables:
    """log P and log (1-P) of the fit model at every grid point, per design level."""

    def __init__(self, centers: np.ndarray):
        g = len(centers)
        self.lp = np.empty((g, NL * NT * NS), np.float32)
        self.lq = np.empty((g, NL * NT * NS), np.float32)
        step = NT * NS
        for il, lam in enumerate(FIT_LAM):
            q = float(logit(0.25 / (0.5 - lam)))
            z = (centers[:, None, None] - FIT_LOGT[None, :, None]) / FIT_S[None, None, :] + q
            p = 0.5 + (0.5 - lam) / (1.0 + np.exp(-z))
            self.lp[:, il * step : (il + 1) * step] = np.log(np.clip(p, 1e-9, 1.0)).reshape(g, -1)
            self.lq[:, il * step : (il + 1) * step] = np.log(np.clip(1.0 - p, 1e-9, 1.0)).reshape(
                g, -1
            )


_TABLE_CACHE: dict[tuple, _Tables] = {}


def get_tables(centers: np.ndarray) -> _Tables:
    k = tuple(np.round(centers, 6))
    if k not in _TABLE_CACHE:
        if len(_TABLE_CACHE) > 12:
            _TABLE_CACHE.clear()
        _TABLE_CACHE[k] = _Tables(np.asarray(centers, float))
    return _TABLE_CACHE[k]


def point_at(p: float, t75: float, s: float, lam: float) -> float:
    """x at which the fitted curve reaches P(correct) = p (0.5 < p < 1 - lam)."""
    q75 = float(logit(0.25 / (0.5 - lam)))
    arg = (p - 0.5) / (0.5 - lam)
    if not 0.0 < arg < 1.0:
        return float("nan")
    return float(t75 * math.exp(s * (float(logit(arg)) - q75)))


def fit_counts(tables: _Tables, n: np.ndarray, c: np.ndarray) -> dict | None:
    """Grid MLE from per-level totals n and correct counts c."""
    if not np.any(n > 0):
        return None
    n32, c32 = np.asarray(n, np.float32), np.asarray(c, np.float32)
    ll = c32 @ tables.lp + (n32 - c32) @ tables.lq
    k = int(np.argmax(ll))
    il, it, is_ = np.unravel_index(k, (NL, NT, NS))
    lam, s, t = float(FIT_LAM[il]), float(FIT_S[is_]), float(np.exp(FIT_LOGT[it]))
    return {"t75": t, "s": s, "lam": lam, "loglik": float(ll[k])}


def finish_fit(f: dict | None, lo: float, hi: float) -> dict:
    if f is None:
        return {"t": None, "note": "no data", "status": "none"}
    t = f["t75"]
    out = dict(f)
    out["t"] = t
    out["t60"] = point_at(0.60, t, f["s"], f["lam"])
    out["t90"] = point_at(0.90, t, f["s"], f["lam"])
    out["lowest"], out["top"] = lo, hi
    if t > hi:
        out["status"] = "above"
        out["note"] = f"75% point above the top rung (> {hi:g}); fitted {t:.3g}"
    elif t < lo:
        out["status"] = "below"
        out["note"] = f"75% point below the lowest rung (< {lo:g}); upper bound; fitted {t:.3g}"
    else:
        out["status"] = "within"
        out["note"] = "within the ladder"
    return out


def group_levels(lnx: np.ndarray, bin_ln: float) -> tuple[np.ndarray, np.ndarray]:
    keys = np.round(lnx / bin_ln).astype(int)
    uniq, inv = np.unique(keys, return_inverse=True)
    n = np.bincount(inv, minlength=len(uniq))
    centers = np.bincount(inv, weights=lnx, minlength=len(uniq)) / n
    return inv, centers


class PsyData:
    """Trial-level data of one ladder block, with the per-design-level tables."""

    def __init__(self, rater_idx, scene_idx, x, y, n_rater: int, n_scene: int, bin_ln: float):
        self.rater_idx = np.asarray(rater_idx, int)
        self.scene_idx = np.asarray(scene_idx, int)
        self.x = np.asarray(x, float)
        self.y = np.asarray(y, float)
        self.n_rater, self.n_scene = n_rater, n_scene
        self.grp, self.centers = group_levels(np.log(self.x), bin_ln)
        self.tables = get_tables(self.centers)
        self.lo, self.hi = float(self.x.min()), float(self.x.max())
        self.g = len(self.centers)

    def counts(self, w=None):
        w = np.ones(len(self.y)) if w is None else w
        n = np.bincount(self.grp, weights=w, minlength=self.g)
        c = np.bincount(self.grp, weights=w * self.y, minlength=self.g)
        return n, c

    def fit(self, w=None) -> dict | None:
        n, c = self.counts(w)
        return fit_counts(self.tables, n, c)

    def level_rows(self) -> list[dict]:
        n, c = self.counts()
        rows = []
        for gi in range(self.g):
            if n[gi] == 0:
                continue
            lo, hi = wilson(c[gi], n[gi])
            rows.append(
                {
                    "x": float(np.exp(self.centers[gi])),
                    "n": int(n[gi]),
                    "k": int(c[gi]),
                    "p": float(c[gi] / n[gi]),
                    "ci95": (lo, hi),
                }
            )
        return rows


def build_psy(
    raters: list[dict], block: str, x_mode: str = "injected"
) -> tuple[PsyData | None, dict]:
    rows, scenes, fallback = [], {}, 0
    for ri, r in enumerate(raters):
        for t in r["trials"]:
            if t["block"] != block:
                continue
            it = t["item"]
            x = inj_of(it)
            if x_mode == "served":
                sv = served_wrong_reading(it)
                if sv is not None and sv > 0:
                    x = sv
                else:
                    fallback += 1
            if x is None or x <= 0:
                continue
            si = scenes.setdefault(scene_of(it), len(scenes))
            rows.append((ri, si, x, t["y"]))
    info = {"n_trials": len(rows), "n_scenes": len(scenes), "served_fallback": fallback}
    if not rows:
        return None, info
    a = np.array(rows, float)
    bin_ln = BIN_LN_SERVED if x_mode == "served" else BIN_LN_INJECTED
    return PsyData(a[:, 0], a[:, 1], a[:, 2], a[:, 3], len(raters), len(scenes), bin_ln), info


def threshold_boot(
    pdata: dict[str, PsyData | None], n_boot: int, mode: str, rng
) -> dict[str, np.ndarray]:
    """t75 draws per block under a rater / scene / crossed percentile bootstrap.

    Rater multiplicities are shared across the blocks within a draw, so the
    L/R ratio of a crossed draw pairs the same rater sample.
    """
    names = [k for k, v in pdata.items() if v is not None]
    n_rater = max((pdata[k].n_rater for k in names), default=0)
    out = {k: np.full(n_boot, np.nan) for k in names}
    for b in range(n_boot):
        wr = (
            resample_counts(n_rater, rng) if mode in ("crossed", "rater") else np.ones(n_rater, int)
        )
        for k in names:
            p = pdata[k]
            ws = (
                resample_counts(p.n_scene, rng)
                if mode in ("crossed", "scene")
                else np.ones(p.n_scene, int)
            )
            w = wr[p.rater_idx] * ws[p.scene_idx]
            f = p.fit(w)
            if f is not None:
                out[k][b] = f["t75"]
    return out


def ci_from_draws(t_draws: np.ndarray, lo_rung: float, hi_rung: float) -> dict:
    d = np.asarray(t_draws, float)
    d = d[~np.isnan(d)]
    if d.size == 0:
        return {"lo": None, "hi": None, "n_draws": 0}
    cens = float(np.mean(d > hi_rung))
    below = float(np.mean(d < lo_rung))
    capped = np.where(d > hi_rung, np.inf, d)
    lo, hi = pct_ci(capped)
    return {
        "lo": lo if math.isfinite(lo) else None,
        "hi": hi if math.isfinite(hi) else None,
        "hi_censored": not math.isfinite(hi),
        "lo_censored": not math.isfinite(lo),
        "frac_censored": cens,
        "frac_below_lowest": below,
        "n_draws": int(d.size),
    }


def estimate_thresholds(
    raters: list[dict],
    n_boot: int,
    rng,
    x_mode: str = "injected",
    modes: tuple[str, ...] = ("crossed", "rater", "scene"),
) -> dict:
    pdata, info = {}, {}
    for blk in ("R", "L"):
        pdata[blk], info[blk] = build_psy(raters, blk, x_mode)
    res: dict = {"x_mode": x_mode, "info": info, "blocks": {}}
    draws: dict[str, dict] = {}
    for mode in modes if n_boot > 0 else ():
        draws[mode] = threshold_boot(pdata, n_boot, mode, rng)
    for blk, p in pdata.items():
        if p is None:
            res["blocks"][blk] = {"fit": {"t": None, "note": "no data", "status": "none"}}
            continue
        fit = finish_fit(p.fit(), p.lo, p.hi)
        fit["levels"] = p.level_rows()
        cis = {m: ci_from_draws(draws[m][blk], p.lo, p.hi) for m in draws}
        res["blocks"][blk] = {"fit": fit, "ci": cis, "n_trials": p.y.size}
    # ratio t_L / t_R from the paired crossed draws
    if "crossed" in draws and pdata["R"] is not None and pdata["L"] is not None:
        r_ok = pdata["R"]
        l_ok = pdata["L"]
        tr, tl = draws["crossed"]["R"], draws["crossed"]["L"]
        ok = ~np.isnan(tr) & ~np.isnan(tl) & (tr <= r_ok.hi) & (tl <= l_ok.hi)
        ratio = tl[ok] / tr[ok]
        fr, fl = res["blocks"]["R"]["fit"], res["blocks"]["L"]["fit"]
        point = None
        if fr.get("t") and fl.get("t"):
            point = fl["t"] / fr["t"]
        lo, hi = pct_ci(ratio) if ratio.size else (float("nan"), float("nan"))
        res["ratio_L_over_R"] = {
            "point": point,
            "lo": lo if lo == lo else None,
            "hi": hi if hi == hi else None,
            "n_draws_used": int(ok.sum()),
            "note": "draws with a censored fit in either block are dropped",
        }
    res["_pdata"] = pdata
    return res


# --------------------------------------------------------------------------
# S(t): share of real edits reading below a threshold
# --------------------------------------------------------------------------
def load_scores(scores_csv, manifest_path) -> dict:
    scores: dict[str, tuple[float, float]] = {}
    with open(scores_csv, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = row.get("value_refpx", "")
            val = float(v) if v not in ("", None) else float("nan")
            cov = float(row["coverage"]) if row.get("coverage") not in ("", None) else float("nan")
            scores[row["pair_id"]] = (val, cov)
    pid, value, cov, strat, editor, preset, crop = [], [], [], [], [], [], []
    with open(manifest_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            m = json.loads(line)
            prov = m.get("provenance", {})
            name = prov.get("preset_name", "")
            catg = prov.get("preset_category", "")
            if catg == "preserving" or (not catg and name.startswith("pre_")):
                s = "preserving"
            elif name == FOG_PRESET:
                s = "fog"
            else:
                s = "changing_nofog"
            v, c = scores.get(m["pair_id"], (float("nan"), float("nan")))
            pid.append(m["pair_id"])
            value.append(v)
            cov.append(c)
            strat.append(s)
            editor.append(prov.get("provider_id", ""))
            preset.append(name)
            crop.append(m.get("input", {}).get("path", ""))
    return {
        "pair_id": np.array(pid),
        "value": np.array(value, float),
        "cov": np.array(cov, float),
        "stratum": np.array(strat),
        "editor": np.array(editor),
        "preset": np.array(preset),
        "crop": np.array(crop),
    }


def _stratum_mask(tab: dict, stratum: str) -> np.ndarray:
    return np.ones(len(tab["value"]), bool) if stratum == "all" else tab["stratum"] == stratum


def s_table(tab: dict, thresholds) -> dict:
    """Per stratum and coverage gate: S(t) under the three pre-registered denominators.

    scored_cov: edits that are scored and covered (>= gate), the denominator.
    all_generated: every generated edit in the stratum; only covered-and-below counts.
    """
    out: dict = {}
    for st in STRATA:
        m = _stratum_mask(tab, st)
        val, cov = tab["value"][m], tab["cov"][m]
        scored = ~np.isnan(val)
        out[st] = {"n_generated": int(m.sum()), "n_scored": int(scored.sum()), "gates": {}}
        for gate in GATES:
            covered = scored & (cov >= gate)
            nc = int(covered.sum())
            g = {
                "n_covered": nc,
                "abstain_share_of_scored": float(1 - nc / scored.sum()) if scored.sum() else None,
                "unscored_share_of_generated": float(1 - scored.sum() / len(val))
                if len(val)
                else None,
                "covered_share_of_generated": float(nc / len(val)) if len(val) else None,
                "S": {},
            }
            for t in thresholds:
                below = covered & (val < t)
                g["S"][f"{t:.6g}"] = {
                    "t": float(t),
                    "of_scored_covered": float(below.sum() / nc) if nc else None,
                    "of_all_generated": float(below.sum() / len(val)) if len(val) else None,
                    "n_below": int(below.sum()),
                }
            out[st]["gates"][f"{gate:g}"] = g
    return out


def s_value(tab: dict, stratum: str, gate: float, t: float, denom: str = "of_scored_covered"):
    m = _stratum_mask(tab, stratum)
    val, cov = tab["value"][m], tab["cov"][m]
    scored = ~np.isnan(val)
    covered = scored & (cov >= gate)
    below = (covered & (val < t)).sum()
    d = covered.sum() if denom == "of_scored_covered" else len(val)
    return float(below / d) if d else float("nan")


def quote_s_at_threshold(
    est: dict, tab: dict, stratum: str, gate: float, denom: str, scale: float = 1.0
) -> dict:
    """Pre-registered edge wording for S at the human threshold (t_R).

    scale: every threshold position (t, both CI ends, lowest and top rung) is divided by it
    before S is read, the same rule and the same denominator. 1.0 is the registered quote;
    PAN_CROP_TO_FULL gives the second column, which carries "t_scale".
    """
    fit = est["fit"]
    t = fit.get("t")
    ci = dict((est.get("ci") or {}).get("crossed") or {})
    if t is None:
        return {"wording": "no fit"}
    lo_r, hi_r = fit["lowest"], fit["top"]
    if scale != 1.0:
        t, lo_r, hi_r = t / scale, lo_r / scale, hi_r / scale
        for end in ("lo", "hi"):
            if ci.get(end) is not None:
                ci[end] = ci[end] / scale
    tag = {} if scale == 1.0 else {"t_scale": scale}

    def sv(x):
        return s_value(tab, stratum, gate, x, denom)

    if fit["status"] == "below":
        return {
            "status": "below",
            **tag,
            "S_at_lowest_rung": sv(lo_r),
            "wording": f"S quoted at the lowest rung ({lo_r:g} ref-px) as an UPPER bound on the share "
            f"below detection: S <= {sv(lo_r):.1%}",
        }
    if fit["status"] == "above":
        return {
            "status": "above",
            **tag,
            "S_at_top_rung": sv(hi_r),
            "wording": f"at least S(top rung = {hi_r:g} ref-px) = {sv(hi_r):.1%}",
        }
    lo, hi = ci.get("lo"), ci.get("hi")
    parts = {"S_at_t": sv(t)}
    txt = f"S({t:.2f}) = {sv(t):.1%}"
    if lo is not None:
        parts["S_at_ci_lo"] = sv(lo)
        txt += f"; at CI low end {lo:.2f}: {sv(lo):.1%}" + (
            " (upper bound, end below lowest rung)" if lo < lo_r else ""
        )
    if ci.get("hi_censored"):
        parts["S_at_top_rung"] = sv(hi_r)
        txt += f"; CI high end above the top rung: at least {sv(hi_r):.1%} (S at {hi_r:g})"
    elif hi is not None:
        parts["S_at_ci_hi"] = sv(hi)
        txt += f"; at CI high end {hi:.2f}: {sv(hi):.1%}"
    return {"status": "within", **tag, **parts, "wording": txt}


def editor_win_rates(tab: dict, gate: float = 0.15) -> dict:
    """Population frequency of an editor being the metric-preferred side.

    Over every (crop, preset) group with two or more scored and covered edits
    from different editors: each pairwise comparison is won by the lower reading.
    """
    ok = ~np.isnan(tab["value"]) & (tab["cov"] >= gate)
    groups: dict[tuple, list[tuple[str, float]]] = defaultdict(list)
    for i in np.flatnonzero(ok):
        groups[(tab["crop"][i], tab["preset"][i])].append(
            (str(tab["editor"][i]), float(tab["value"][i]))
        )
    wins: dict[str, float] = defaultdict(float)
    comps: dict[str, int] = defaultdict(int)
    for rows in groups.values():
        for i in range(len(rows)):
            for j in range(i + 1, len(rows)):
                (ea, va), (eb, vb) = rows[i], rows[j]
                if ea == eb:
                    continue
                comps[ea] += 1
                comps[eb] += 1
                if va < vb:
                    wins[ea] += 1
                elif vb < va:
                    wins[eb] += 1
                else:
                    wins[ea] += 0.5
                    wins[eb] += 0.5
    return {e: wins[e] / comps[e] for e in comps if comps[e]}


# --------------------------------------------------------------------------
# audit S (the single pass/fail)
# --------------------------------------------------------------------------
def audit_decision(ch: dict, nu: dict, po: dict) -> tuple[str, str]:
    """ch/nu/po: dicts with est, lo, hi, n (pooled rate and crossed 95% CI)."""
    if ch["n"] == 0:
        return "NOT EVALUABLE", "no CHANGE item was answered"
    why = []
    if nu["n"] == 0:
        why.append("no NULL item was answered")
    else:
        if not NULL_BAND[0] <= nu["est"] <= NULL_BAND[1]:
            why.append(
                f"null precondition: designated-side rate {nu['est']:.2f} outside "
                f"[{NULL_BAND[0]:.2f}, {NULL_BAND[1]:.2f}]"
            )
        elif not nu["lo"] <= 0.5 <= nu["hi"]:
            why.append(f"null precondition: CI [{nu['lo']:.2f}, {nu['hi']:.2f}] excludes 0.5")
    if po["n"] == 0:
        why.append("no POSITIVE control was answered")
    else:
        if po["est"] < POS_ACC_MIN:
            why.append(f"positive-control accuracy {po['est']:.2f} < {POS_ACC_MIN:.2f}")
        elif not po["lo"] > POS_LOWER_MIN:
            why.append(f"positive-control lower CI {po['lo']:.2f} <= {POS_LOWER_MIN:.2f}")
    if why:
        return "NOT EVALUABLE", "; ".join(why)
    # The claim is one-sided (the no-op rate is below AUDIT_UPPER), so the bound is the one-sided
    # upper 95% bound: the 95th percentile of the crossed bootstrap. The two-sided 97.5th
    # percentile is still reported next to it.
    hi = ch.get("hi_one_sided_95", ch["hi"])
    if hi < AUDIT_UPPER:
        return "PASS", f"one-sided upper 95% bound {hi:.3f} < {AUDIT_UPPER:.2f}"
    return "FAIL", f"one-sided upper 95% bound {hi:.3f} >= {AUDIT_UPPER:.2f}"


def audit_s(raters: list[dict], n_boot: int, rng) -> dict:
    kinds = {"change": 0, "null": 1, "positive": 2}
    unit_ids: dict[str, int] = {}
    unit_item: dict[str, dict] = {}
    unit_kind: list[int] = []
    ri_l, ui_l, y_l, g_l = [], [], [], []
    per_item: dict[str, list[int]] = defaultdict(list)
    for ri, r in enumerate(raters):
        for t in r["trials"]:
            if t["block"] != "S":
                continue
            k = s_kind(t["item"])
            if k is None:
                continue
            iid = str(t["item"].get("item_id", t["tok"]))
            if iid not in unit_ids:
                unit_ids[iid] = len(unit_ids)
                unit_kind.append(kinds[k])
                unit_item[iid] = t["item"]
            ri_l.append(ri)
            ui_l.append(unit_ids[iid])
            y_l.append(t["y"])
            g_l.append(kinds[k])
            per_item[iid].append(t["y"])
    out: dict = {"n_trials": len(y_l)}
    if not y_l:
        out.update(verdict="NOT EVALUABLE", reason="no S trials", groups={})
        return out
    n_r, n_u = len(raters), len(unit_ids)
    pt, cnt = point_rates(g_l, y_l, 3)
    draws = boot_rates(
        ri_l, ui_l, y_l, g_l, n_r, n_u, 3, n_boot, rng, "crossed", strata_lists(unit_kind)
    )
    groups = {}
    for name, gi in kinds.items():
        d = draws[:, gi]
        d = d[~np.isnan(d)]
        lo, hi = pct_ci(d) if d.size else (float("nan"), float("nan"))
        hi_1s = float(np.percentile(d, 95)) if d.size else float("nan")
        groups[name] = {
            "est": float(pt[gi]) if cnt[gi] else float("nan"),
            "lo": lo,
            "hi": hi,
            "hi_one_sided_95": hi_1s,
            "n": int(cnt[gi]),
            "n_items": int(sum(1 for u in unit_kind if u == gi)),
        }
    diff = draws[:, 0] - draws[:, 1]
    diff = diff[~np.isnan(diff)]
    dlo, dhi = pct_ci(diff) if diff.size else (float("nan"), float("nan"))
    verdict, reason = audit_decision(groups["change"], groups["null"], groups["positive"])
    # item-level view of the CHANGE items (descriptive)
    items_change = {i: v for i, v in per_item.items() if unit_kind[unit_ids[i]] == 0 and len(v) > 0}
    shares = {i: sum(v) / len(v) for i, v in items_change.items()}
    n_it = len(shares)
    clear_noop = sum(1 for s in shares.values() if s >= CLEAR_MAJORITY)
    clear_changed = sum(1 for s in shares.values() if s <= 1 - CLEAR_MAJORITY)
    # cue baseline: how many CHANGE items have the no-op as the sharper side
    sharp_n = sharp_noop = 0
    for i in items_change:
        sp, cs = sharper_side(unit_item[i]), correct_of(unit_item[i])
        if sp and cs:
            sharp_n += 1
            sharp_noop += int(sp == cs)
    # implied visible share: rate = 0.5 + v * (acc_pos - 0.5)
    acc = groups["positive"]["est"]
    implied = None
    if acc == acc and acc > 0.5 and groups["change"]["n"]:
        implied = {
            "point": max(0.0, (groups["change"]["est"] - 0.5) / (acc - 0.5)),
            "upper": max(0.0, (groups["change"]["hi"] - 0.5) / (acc - 0.5)),
            "note": "descriptive: share of CHANGE items humans see, assuming visible items are "
            "answered at the positive-control accuracy and the rest at 0.5",
        }
    out.update(
        verdict=verdict,
        reason=reason,
        groups=groups,
        change_minus_null={
            "est": groups["change"]["est"] - groups["null"]["est"],
            "lo": dlo,
            "hi": dhi,
        },
        item_level={
            "n_items": n_it,
            "clear_noop_majority": clear_noop,
            "clear_changed_majority": clear_changed,
            "unclear": n_it - clear_noop - clear_changed,
            "threshold": CLEAR_MAJORITY,
            "shares": shares,
        },
        implied_visible_share=implied,
        baseline_sharper_side={"n_items": sharp_n, "noop_is_sharper": sharp_noop},
        licenses=(
            "PASS licenses one statement: on real changing edits whose metric reading is below "
            "1 ref-px, raters do not systematically prefer the no-op, so the sub-1 ref-px share of "
            "S(t) is not shown to hide geometry change that people see. It does not extend to "
            "readings above 1 ref-px, to presets outside the three sampled, or to a claim about "
            "the metric's agreement with people on pairs."
        ),
    )
    return out


# --------------------------------------------------------------------------
# block C (descriptive)
# --------------------------------------------------------------------------
def logit_fixed_effects(y, feats, rater_idx, n_rater, ridge: float = 1e-3):
    """Logistic regression with rater intercepts (dummies, no global intercept).

    Plain IRLS with a small ridge so complete separation within a rater cannot
    diverge. Returns coefficients and approximate SEs for the feature columns.
    """
    y = np.asarray(y, float)
    feats = np.asarray(feats, float)
    n, k = feats.shape
    dummies = np.zeros((n, n_rater))
    dummies[np.arange(n), np.asarray(rater_idx, int)] = 1.0
    design = np.hstack([feats, dummies])
    beta = np.zeros(design.shape[1])
    pen = np.full(design.shape[1], ridge)
    for _ in range(60):
        eta = np.clip(design @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        wv = np.clip(p * (1 - p), 1e-6, None)
        hess = design.T @ (design * wv[:, None]) + np.diag(pen)
        grad = design.T @ (y - p) - pen * beta
        step = np.linalg.solve(hess, grad)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-7:
            break
    cov = np.linalg.inv(hess)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    return beta[:k], se[:k]


def fit_choice_model(y, feats, rater_idx, n_rater: int):
    """statsmodels Logit with rater dummies when importable, else the numpy IRLS.

    A statsmodels failure (perfect separation, singular matrix) falls back to the
    ridge-stabilised numpy fit, so the model always returns.
    """
    try:
        import statsmodels.api as sm

        n, k = np.asarray(feats).shape
        dummies = np.zeros((n, n_rater))
        dummies[np.arange(n), np.asarray(rater_idx, int)] = 1.0
        design = np.hstack([np.asarray(feats, float), dummies])
        res = sm.Logit(np.asarray(y, float), design).fit(disp=0, maxiter=200)
        beta, se = np.asarray(res.params)[:k], np.asarray(res.bse)[:k]
        if np.all(np.isfinite(beta)) and np.all(np.isfinite(se)) and np.all(se < 1e3):
            return beta, se, "statsmodels Logit, rater intercepts"
    except Exception:  # any statsmodels problem falls back to numpy
        pass
    beta, se = logit_fixed_effects(y, feats, rater_idx, n_rater)
    return beta, se, "numpy IRLS, rater intercepts, ridge 1e-3"


def block_c(raters: list[dict], n_boot: int, rng) -> dict:
    rows = []
    for ri, r in enumerate(raters):
        for t in r["trials"]:
            if t["block"] != "C":
                continue
            it = t["item"]
            pol, rung = polarity_of(it), rung_of(it, RUNGS_C)
            if pol is None or rung is None:
                continue
            rows.append((ri, scene_of(it), pol, rung, t["y"]))
    out: dict = {"n_trials": len(rows)}
    if not rows:
        return out
    rungs = sorted({r[3] for r in rows})
    scenes = {s: i for i, s in enumerate(sorted({r[1] for r in rows}))}
    cell = np.array([rungs.index(r[3]) * 2 + (0 if r[2] == "forward" else 1) for r in rows])
    ri = np.array([r[0] for r in rows])
    ui = np.array([scenes[r[1]] for r in rows])
    y = np.array([r[4] for r in rows], float)
    n_cell = len(rungs) * 2
    pt, cnt = point_rates(cell, y, n_cell)
    draws = boot_rates(ri, ui, y, cell, len(raters), len(scenes), n_cell, n_boot, rng, "crossed")
    table = []
    for k, rung in enumerate(rungs):
        f_i, r_i = 2 * k, 2 * k + 1
        pull_draws = draws[:, f_i] - draws[:, r_i]
        pull_draws = pull_draws[~np.isnan(pull_draws)]
        plo, phi = pct_ci(pull_draws) if pull_draws.size else (float("nan"), float("nan"))
        row = {"rung": rung}
        for name, ci_ in (("forward", f_i), ("reverse", r_i)):
            lo, hi = wilson(pt[ci_] * cnt[ci_], cnt[ci_]) if cnt[ci_] else (float("nan"),) * 2
            row[name] = {
                "acc": float(pt[ci_]) if cnt[ci_] else None,
                "n": int(cnt[ci_]),
                "wilson95": (lo, hi),
            }
        if cnt[f_i] and cnt[r_i]:
            row["appearance_pull"] = {"est": float(pt[f_i] - pt[r_i]), "lo": plo, "hi": phi}
        table.append(row)
    # per-rater odd-picker signature: forward accuracy minus reverse accuracy
    sig = {}
    for i, r in enumerate(raters):
        f = [rows[j][4] for j in range(len(rows)) if rows[j][0] == i and rows[j][2] == "forward"]
        v = [rows[j][4] for j in range(len(rows)) if rows[j][0] == i and rows[j][2] == "reverse"]
        if f and v:
            sig[r["pid"]] = float(np.mean(f) - np.mean(v))
    # model: P(choose strong) ~ polarity + ln rung + polarity:ln rung, rater intercepts
    pol_rev = np.array([0.0 if r[2] == "forward" else 1.0 for r in rows])
    chose_strong = np.array(
        [r[4] if r[2] == "forward" else 1 - r[4] for r in rows], float
    )  # forward: strong is correct; reverse: strong is the rotated side
    lnr = np.log(np.array([r[3] for r in rows]))
    lnr_c = lnr - lnr.mean()
    feats = np.column_stack([pol_rev, lnr_c, pol_rev * lnr_c])
    try:
        beta, se, engine = fit_choice_model(chose_strong, feats, ri, len(raters))
        model = {
            "engine": engine,
            "terms": {
                name: {"coef": float(b), "se": float(s_), "z": float(b / s_) if s_ > 0 else None}
                for name, b, s_ in zip(
                    ("polarity_reverse", "ln_rung_centered", "polarity_x_ln_rung"),
                    beta,
                    se,
                    strict=True,
                )
            },
            "reading": "polarity_reverse < 0 with the rater intercepts absorbing a fixed style "
            "preference means raters follow geometry (choose the strong restyle when it is "
            "aligned, the mild one when it is aligned); about 0 means the choice does not depend on "
            "which side is aligned.",
        }
    except np.linalg.LinAlgError:
        model = {"engine": "failed", "terms": {}}
    out.update(
        table=table,
        odd_picker_signature=sig,
        n_odd_picker=sum(1 for v in sig.values() if v >= 0.5),
        n_closer_picker=sum(1 for v in sig.values() if v <= -0.5),
        model=model,
    )
    return out


# --------------------------------------------------------------------------
# block B (descriptive) and pan
# --------------------------------------------------------------------------
def tag_class(tag: str) -> str | None:
    t = tag.lower()
    for cls, words in TAG_CLASSES.items():
        if any(w in t for w in words):
            return cls
    return None


def block_b(raters: list[dict], tab: dict | None, n_boot: int, rng) -> dict:
    items: dict[str, dict] = {}
    rows = []
    for ri, r in enumerate(raters):
        for t in r["trials"]:
            if t["block"] != "B":
                continue
            it = t["item"]
            iid = str(it.get("item_id", t["tok"]))
            if iid not in items:
                sa, sb = stored(it, "stored_score")
                gap = _num(_first(it, "gap", "gap_refpx"))
                if gap is None and sa is not None and sb is not None:
                    gap = abs(sa - sb)
                items[iid] = {
                    "idx": len(items),
                    "item": it,
                    "gap": gap if gap is not None else float("nan"),
                    "bin": it.get("bin") if it.get("bin") in B_BINS else b_bin(gap or 0.0),
                    "tags": list(it.get("tags") or []),
                    "conflict": b_conflict(it),
                    "metric_pref": metric_pref(it),
                    "lpips_closer": lpips_closer(it),
                    "editors": pair_val(it, "editors"),
                    "ys": [],
                }
            items[iid]["ys"].append(t["y"])
            rows.append((ri, items[iid]["idx"], t["y"], t["chose"]))
    out: dict = {"n_trials": len(rows), "n_items": len(items)}
    if not rows:
        return out
    ri = np.array([r[0] for r in rows])
    ui = np.array([r[1] for r in rows])
    y = np.array([r[2] for r in rows], float)
    n_u = len(items)
    ordered = sorted(items.values(), key=lambda d: d["idx"])
    bin_names = [b for b in ("[0,1)", *B_BINS) if any(d["bin"] == b for d in ordered)]
    unit_bin = np.array([bin_names.index(d["bin"]) for d in ordered])
    grp = unit_bin[ui]
    n_grp = len(bin_names)
    pt, cnt = point_rates(grp, y, n_grp)
    # one extra group: everything pooled
    all_grp = np.concatenate([grp, np.full(len(grp), n_grp)])
    draws = boot_rates(
        np.concatenate([ri, ri]),
        np.concatenate([ui, ui]),
        np.concatenate([y, y]),
        all_grp,
        len(raters),
        n_u,
        n_grp + 1,
        n_boot,
        rng,
        "crossed",
        strata_lists(unit_bin),
    )
    per_bin = {}
    for k, name in enumerate(bin_names):
        d = draws[:, k]
        d = d[~np.isnan(d)]
        lo, hi = pct_ci(d) if d.size else (float("nan"),) * 2
        per_bin[name] = {
            "agree": float(pt[k]),
            "n": int(cnt[k]),
            "n_items": int((unit_bin == k).sum()),
            "ci95": (lo, hi),
        }
    d_all = draws[:, n_grp]
    d_all = d_all[~np.isnan(d_all)]
    lo, hi = pct_ci(d_all) if d_all.size else (float("nan"),) * 2
    out["overall"] = {"agree": float(y.mean()), "ci95": (lo, hi)}
    out["per_bin"] = per_bin
    # appearance-conflict slice
    for name, flag in (("conflict", True), ("other", False)):
        ids = [d["idx"] for d in ordered if (d["conflict"] is True) is flag]
        sel = np.isin(ui, ids)
        k = int(y[sel].sum())
        out[f"slice_{name}"] = {
            "n_items": len(ids),
            "n": int(sel.sum()),
            "agree": float(y[sel].mean()) if sel.any() else None,
            "wilson95": wilson(k, int(sel.sum())) if sel.any() else (float("nan"),) * 2,
        }
    # per tag
    tags: dict[str, list[int]] = defaultdict(list)
    for d in ordered:
        for tg in d["tags"] or ["(untagged)"]:
            tags[str(tg)].append(d["idx"])
    per_tag = {}
    for tg, ids in sorted(tags.items()):
        sel = np.isin(ui, ids)
        k = int(y[sel].sum())
        per_tag[tg] = {
            "class": tag_class(tg),
            "n_items": len(ids),
            "n": int(sel.sum()),
            "agree": float(y[sel].mean()) if sel.any() else None,
            "wilson95": wilson(k, int(sel.sum())) if sel.any() else (float("nan"),) * 2,
        }
    out["per_tag"] = per_tag
    out["tags_assigned"] = any(d["tags"] for d in ordered)
    # per-item table
    item_rows = []
    for d in ordered:
        n = len(d["ys"])
        item_rows.append(
            {
                "item_id": str(d["item"].get("item_id", "")),
                "gap": d["gap"],
                "bin": d["bin"],
                "n": n,
                "agree": sum(d["ys"]) / n,
                "tags": d["tags"],
                "conflict": d["conflict"],
                "editors": d["editors"],
            }
        )
    out["items"] = item_rows
    # baselines
    lc_agree = [d["lpips_closer"] == d["metric_pref"] for d in ordered if d["lpips_closer"]]
    out["baseline_lpips_closer"] = {
        "agree_with_metric": float(np.mean(lc_agree)) if lc_agree else None,
        "n_items": len(lc_agree),
    }
    sh_agree = [
        sharper_side(d["item"]) == d["metric_pref"] for d in ordered if sharper_side(d["item"])
    ]
    out["baseline_sharper_side"] = {
        "agree_with_metric": float(np.mean(sh_agree)) if sh_agree else None,
        "n_items": len(sh_agree),
    }
    if tab is not None:
        rates = editor_win_rates(tab)
        ed_agree = []
        for d in ordered:
            ea, eb = d["editors"]
            if ea in rates and eb in rates and rates[ea] != rates[eb] and d["metric_pref"]:
                pick = "a" if rates[ea] > rates[eb] else "b"
                ed_agree.append(pick == d["metric_pref"])
        out["baseline_editor_order"] = {
            "agree_with_metric": float(np.mean(ed_agree)) if ed_agree else None,
            "n_items": len(ed_agree),
            "editor_win_rate": dict(sorted(rates.items(), key=lambda kv: -kv[1])),
        }
    # item-level AUC of gap vs majority, crossed bootstrap
    ymat = np.zeros((len(raters), n_u))
    mmat = np.zeros((len(raters), n_u))
    ymat[ri, ui] = y
    mmat[ri, ui] = 1.0
    gaps = np.array([d["gap"] for d in ordered], float)

    def auc_from(agree_frac: np.ndarray, weights: np.ndarray) -> float:
        pos = (agree_frac > 0.5) & (weights > 0)
        neg = (agree_frac < 0.5) & (weights > 0)
        if not pos.any() or not neg.any():
            return float("nan")
        gp, gn = gaps[pos][:, None], gaps[neg][None, :]
        wmat = weights[pos][:, None] * weights[neg][None, :]
        s = ((gp > gn) + 0.5 * (gp == gn)) * wmat
        return float(s.sum() / wmat.sum())

    frac = np.where(mmat.sum(0) > 0, (ymat * mmat).sum(0) / np.maximum(mmat.sum(0), 1), np.nan)
    point_auc = auc_from(np.nan_to_num(frac, nan=0.5), np.ones(n_u))
    auc_draws = []
    strata = strata_lists(unit_bin)
    for _ in range(n_boot):
        wr = resample_counts(len(raters), rng)
        wi = resample_counts(n_u, rng, strata)
        den = wr @ mmat
        fr = np.where(den > 0, (wr @ (ymat * mmat)) / np.maximum(den, 1e-12), 0.5)
        a = auc_from(fr, wi.astype(float))
        if a == a:
            auc_draws.append(a)
    alo, ahi = pct_ci(auc_draws) if auc_draws else (float("nan"),) * 2
    out["auc_gap_vs_majority"] = {"auc": point_auc, "ci95": (alo, ahi), "n_draws": len(auc_draws)}
    # leave-one-out human ceiling
    loo = []
    for d in ordered:
        v = d["ys"]
        if len(v) < 3:
            continue
        for i, x in enumerate(v):
            rest = v[:i] + v[i + 1 :]
            if sum(rest) * 2 != len(rest):
                loo.append(int(x == (sum(rest) * 2 > len(rest))))
    out["human_ceiling_loo"] = float(np.mean(loo)) if loo else None
    # pre-registered reading of the disagreement
    dis = [r for r in item_rows if r["agree"] < 0.5]
    classes: dict[str, list[str]] = defaultdict(list)
    for r in dis:
        cl = {tag_class(t) for t in r["tags"]} - {None}
        if not r["tags"]:
            high = r["bin"] != B_BINS[0]
            classes["untagged high-gap" if high else "untagged low-gap"].append(r["item_id"])
        else:
            for c in cl or {"other tag"}:
                classes[c].append(r["item_id"])
    out["disagreement"] = {"items": [r["item_id"] for r in dis], "by_class": dict(classes)}
    return out


def pan_block(raters: list[dict]) -> list[dict]:
    by: dict[float, list[int]] = defaultdict(list)
    for r in raters:
        for t in r["trials"]:
            if t["block"] == "PAN":
                x = inj_of(t["item"])
                by[round(x, 1) if x is not None else -1].append(t["y"])
    rows = []
    for x, v in sorted(by.items()):
        lo, hi = wilson(sum(v), len(v))
        rows.append({"inj_med": x, "n": len(v), "acc": sum(v) / len(v), "wilson95": (lo, hi)})
    return rows


# --------------------------------------------------------------------------
# descriptive extras
# --------------------------------------------------------------------------
def ladder_tables(raters: list[dict]) -> dict:
    out: dict = {}
    for blk, keyf in (("R", lambda it: rung_of(it, RUNGS_R)), ("L", peak_of)):
        by: dict[float, list[int]] = defaultdict(list)
        for r in raters:
            for t in r["trials"]:
                if t["block"] == blk:
                    k = keyf(t["item"])
                    if k is not None:
                        by[k].append(t["y"])
        out[blk] = [
            {"level": k, "n": len(v), "acc": sum(v) / len(v), "wilson95": wilson(sum(v), len(v))}
            for k, v in sorted(by.items())
        ]
    cat: dict[str, list[int]] = defaultdict(list)
    for r in raters:
        for t in r["trials"]:
            if t["block"] == "CATCH":
                cat[catch_kind(t["item"]) or "?"].append(t["y"])
    out["CATCH"] = [
        {"kind": k, "n": len(v), "acc": sum(v) / len(v), "wilson95": wilson(sum(v), len(v))}
        for k, v in sorted(cat.items())
    ]
    return out


def tilt_signature(raters: list[dict]) -> dict:
    """Signature of the absolute-tilt heuristic ("pick the straighter-looking edit, ignore the
    original"). R and C items below the top rung are split by the sign of t relative to phi:
    +1 ("away"), the rotated side is more tilted from true vertical than the reference, so the
    heuristic is right; -1 ("towards"), it is straighter, so the heuristic is wrong. The builder
    balances the two within every Latin row and rung. A rater who compares against the original
    scores alike on both halves; a heuristic user scores high on "away" and low on "towards"."""
    out: dict = {}
    for blk in ("R", "C"):
        by: dict[int, list[int]] = defaultdict(list)
        by_rung: dict[tuple, list[int]] = defaultdict(list)
        for r in raters:
            for t in r["trials"]:
                if t["block"] != blk:
                    continue
                it = t["item"]
                rel = it.get("sign_rel_phi")
                rung = rung_of(it, RUNGS_R)
                if rel not in (-1, 1) or rung is None or rung >= 32.0:
                    continue
                by[int(rel)].append(t["y"])
                by_rung[(rung, int(rel))].append(t["y"])
        if not by:
            out[blk] = {"note": "no sign_rel_phi in the key (built before v5.1)"}
            continue
        rows: dict = {}
        for rel, name in ((1, "away"), (-1, "towards")):
            v = by.get(rel, [])
            rows[name] = {
                "n": len(v),
                "acc": sum(v) / len(v) if v else None,
                "wilson95": wilson(sum(v), len(v)) if v else None,
            }
        a, b = rows["away"]["acc"], rows["towards"]["acc"]
        rows["away_minus_towards"] = None if a is None or b is None else a - b
        rows["by_rung"] = [
            {"rung": k[0], "rel": k[1], "n": len(v), "acc": sum(v) / len(v)}
            for k, v in sorted(by_rung.items())
        ]
        out[blk] = rows
    return out


def rt_summary(raters: list[dict]) -> dict:
    all_t = [(t, r) for r in raters for t in r["trials"] if t["rt_ms"] is not None]
    out: dict = {}
    by_block = defaultdict(list)
    for t, _ in all_t:
        by_block[t["block"]].append(t["rt_ms"] / 1000.0)
    out["by_block_median_s"] = {k: float(np.median(v)) for k, v in sorted(by_block.items())}
    pos = [(t["pos"], t["rt_ms"] / 1000.0) for t, _ in all_t if _num(t["pos"]) is not None]
    if pos:
        mx = max(p for p, _ in pos) + 1
        q = defaultdict(list)
        for p, v in pos:
            q[min(4, int(5 * p / mx))].append(v)
        out["by_position_fifth_median_s"] = {
            int(k) + 1: float(np.median(v)) for k, v in sorted(q.items())
        }
    side = defaultdict(list)
    for t, _ in all_t:
        if t["chose_left"] is not None:
            side["chose_left" if t["chose_left"] else "chose_right"].append(t["rt_ms"] / 1000.0)
    out["by_side_median_s"] = {k: float(np.median(v)) for k, v in side.items()}
    left = [r["left_share"] for r in raters if r["left_share"] == r["left_share"]]
    allc = [t["chose_left"] for r in raters for t in r["trials"] if t["chose_left"] is not None]
    out["side_bias"] = {
        "pooled_left_share": float(np.mean(allc)) if allc else None,
        "rater_left_share_min_max": (min(left), max(left)) if left else None,
        "raters_outside_30_70": sum(1 for s in left if s < 0.3 or s > 0.7),
    }
    hid = [r["hidden_s"] for r in raters]
    out["hidden_s"] = {
        "median": float(np.median(hid)) if hid else None,
        "max": max(hid) if hid else None,
    }
    dp = [r["display_px"] for r in raters if r.get("display_px") is not None]
    out["display_px"] = {
        "median": float(np.median(dp)) if dp else None,
        "min": min(dp) if dp else None,
        "max": max(dp) if dp else None,
        "n": len(dp),
        "n_fixed_rule": sum(1 for r in raters if r.get("sizing_rule") == "fixed"),
        "n_le_480": sum(1 for x in dp if x <= 480),
        "resized_pids": [r["pid"] for r in raters if r.get("resized")],
    }
    dur = [r["duration_min"] for r in raters if r["duration_min"] is not None]
    out["duration_min"] = {
        "median": float(np.median(dur)) if dur else None,
        "max": max(dur) if dur else None,
        "n": len(dur),
    }
    return out


def _yn(v) -> str:
    s = str(v).strip().lower()
    return (
        "yes"
        if s in ("yes", "y", "true", "1", "ja")
        else "no"
        if s in ("no", "n", "false", "0", "nein")
        else s
    )


def comprehension_summary(raters: list[dict]) -> dict:
    """First-attempt accuracy of the comprehension checks; v5.2 has none ({"collected": False})."""
    if not any(r["comprehension"] for r in raters):
        return {"collected": False}
    qs = []
    for qi, want in enumerate(EXPECTED_COMPREHENSION):
        first_ok, attempts = [], []
        for r in raters:
            comp = r["comprehension"]
            rec = comp[qi] if qi < len(comp) else None
            if not rec:
                continue
            att = rec.get("attempts") or []
            if att:
                first_ok.append(int(_yn(att[0]) == want))
                attempts.append(len(att))
        qs.append(
            {
                "q": qi + 1,
                "expected": want,
                "n": len(first_ok),
                "first_attempt_correct": float(np.mean(first_ok)) if first_ok else None,
                "mean_attempts": float(np.mean(attempts)) if attempts else None,
                "n_repeated": int(sum(1 for a in attempts if a > 1)),
            }
        )
    return {"collected": True, "questions": qs}


def practice_summary(raters: list[dict]) -> dict:
    """Practice accuracy. The v5.2 examples are demonstrations (no choice recorded), so it is
    not applicable there; older payloads with a recorded choice still give an accuracy."""
    answered = [
        e
        for r in raters
        for e in r["practice"]
        if isinstance(e, dict) and e.get("chose") in ("a", "b") and e.get("correct") in ("a", "b")
    ]
    if not answered:
        return {"applicable": False, "note": "not applicable (demonstrations)"}
    k = sum(1 for e in answered if e["chose"] == e["correct"])
    return {"applicable": True, "n": len(answered), "accuracy": k / len(answered)}


def split_half_reliability(raters: list[dict], pr: PsyData | None) -> dict:
    """Per-rater t_R on odd vs even scenes, s and lam fixed at the pooled fit."""
    if pr is None or len(raters) < 4:
        return {"n_raters": len(raters), "note": "needs >= 4 raters and R data"}
    pooled = pr.fit()
    il = int(np.argmin(np.abs(FIT_LAM - pooled["lam"])))
    is_ = int(np.argmin(np.abs(FIT_S - pooled["s"])))
    shape = (pr.g, NL, NT, NS)
    lp = pr.tables.lp.reshape(shape)[:, il, :, is_]
    lq = pr.tables.lq.reshape(shape)[:, il, :, is_]
    t_odd, t_even, ok_r = [], [], []
    for ri in range(pr.n_rater):
        halves = []
        for par in (1, 0):
            sel = (pr.rater_idx == ri) & (pr.scene_idx % 2 == par)
            if sel.sum() < 3:
                halves.append(None)
                continue
            n = np.bincount(pr.grp[sel], minlength=pr.g).astype(np.float32)
            c = np.bincount(pr.grp[sel], weights=pr.y[sel], minlength=pr.g).astype(np.float32)
            ll = c @ lp + (n - c) @ lq
            halves.append(float(np.exp(FIT_LOGT[int(np.argmax(ll))])))
        if None not in halves:
            t_odd.append(halves[0])
            t_even.append(halves[1])
            ok_r.append(ri)
    r = spearman(np.log(t_odd), np.log(t_even)) if len(t_odd) >= 4 else float("nan")
    sb = 2 * r / (1 + r) if r == r and r > 0 else float("nan")
    return {
        "n_raters": len(t_odd),
        "spearman": r,
        "spearman_brown": sb,
        "note": "scene parity = order of first appearance in the observed trials; s and lam fixed at the pooled fit",
    }


DISPLAY_SPLIT_PX = 480  # v5.2 register item (10) of 2026-10-09
DISPLAY_SPLIT_KEY = f"display_px_{DISPLAY_SPLIT_PX}"


def split_summary(raters: list[dict], x_mode: str) -> dict:
    out: dict = {}
    for field in ("cv_background", "colour_vision"):
        if not any(r[field] for r in raters):
            continue  # v5.2 asks no colour-vision question
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in raters:
            groups[r[field] or "(missing)"].append(r)
        out[field] = {}
        for k, rs in sorted(groups.items()):
            est = estimate_thresholds(rs, 0, None, x_mode, modes=())
            row = {"n": len(rs)}
            for blk in ("R", "L"):
                f = est["blocks"][blk]["fit"]
                row[f"t_{blk}"] = f.get("t")
                row[f"status_{blk}"] = f.get("status")
            out[field][k] = row
    out[DISPLAY_SPLIT_KEY] = display_split(raters, x_mode)
    return out


def _pooled(ys: list[int], none_note: str) -> dict:
    return (
        {"rate": float(np.mean(ys)), "n": len(ys)}
        if ys
        else {"rate": None, "n": 0, "note": none_note}
    )


def display_split(raters: list[dict], x_mode: str) -> dict:
    """v5.2 register item (10) of 2026-10-09, a descriptive sensitivity check (no interval, no
    verdict): t_R, t_L, the audit rate on CHANGE items and Block B agreement with the sharper side,
    split at display_px 480 (at or below, above) as the rater record keeps it (no zoom estimate,
    items (11) and (12)). Thresholds are refitted per group as in split_summary; the audit rate is
    audit_s's CHANGE rate (share of answers choosing the no-op side) and the B agreement is the
    share of B answers on the side sharper_side names (the cue of block_b's sharper-side
    baseline), both pooled over the group's answers."""
    lo, hi = f"at or below {DISPLAY_SPLIT_PX}", f"above {DISPLAY_SPLIT_PX}"
    groups: dict[str, list[dict]] = {lo: [], hi: []}
    for r in raters:
        d = r.get("display_px")
        name = "(missing)" if d is None else lo if d <= DISPLAY_SPLIT_PX else hi
        groups.setdefault(name, []).append(r)
    out: dict = {}
    for name, rs in groups.items():
        if not rs:
            out[name] = {"n": 0, "note": "no rater in this group"}
            continue
        est = estimate_thresholds(rs, 0, None, x_mode, modes=())
        row: dict = {"n": len(rs)}
        for blk in ("R", "L"):
            f = est["blocks"][blk]["fit"]
            row[f"t_{blk}"] = f.get("t")
            row[f"status_{blk}"] = f.get("status")
        trials = [t for r in rs for t in r["trials"]]
        ys = [t["y"] for t in trials if t["block"] == "S" and s_kind(t["item"]) == "change"]
        row["audit_change"] = _pooled(ys, "no answer on a change item")
        sharp = [
            int(t["chose"] == sharper_side(t["item"]))
            for t in trials
            if t["block"] == "B" and sharper_side(t["item"])
        ]
        b = _pooled(sharp, "no B answer on an item with a sharper side (served images not read)")
        row["b_sharper_side"] = {"agree": b.pop("rate"), **b}
        out[name] = row
    return out


# --------------------------------------------------------------------------
# one full cohort analysis
# --------------------------------------------------------------------------
def analyze_cohort(
    raters: list[dict],
    key: dict,
    tab: dict | None,
    n_boot: int,
    seed: int,
    x_mode: str = "injected",
) -> dict:
    res: dict = {"n_raters": len(raters), "pids": [r["pid"] for r in raters], "x_mode": x_mode}
    res["design"] = design_counts(key)
    if not raters:
        res["note"] = "no raters"
        if tab is not None:
            res["S_t"] = s_table(tab, FIXED_T)
        return res
    rng = np.random.default_rng([seed, 1])
    est = estimate_thresholds(raters, n_boot, rng, x_mode)
    pr = est.pop("_pdata")["R"]
    res["thresholds"] = est
    res["ladders"] = ladder_tables(raters)
    res["split_half_R"] = split_half_reliability(raters, pr)
    res["tilt_signature"] = tilt_signature(raters)
    # S(t) at the human threshold and at fixed t
    if tab is not None:
        ts = list(FIXED_T)
        fr = est["blocks"]["R"]["fit"]
        ci = (est["blocks"]["R"].get("ci") or {}).get("crossed") or {}
        extra = [x for x in (fr.get("t"), ci.get("lo"), ci.get("hi")) if x]
        res["S_t"] = s_table(tab, sorted(set(ts + extra)))
        res["S_at_t_R"] = {}
        res["S_at_t_R_pan"] = {}  # second column: S(t_R / 1.231), see PAN_CROP_TO_FULL
        if "R" in est["blocks"] and fr.get("t") is not None:
            for st in STRATA:
                for gate in GATES:
                    for denom in ("of_scored_covered", "of_all_generated"):
                        res["S_at_t_R"][f"{st}|{gate:g}|{denom}"] = quote_s_at_threshold(
                            est["blocks"]["R"], tab, st, gate, denom
                        )
                        res["S_at_t_R_pan"][f"{st}|{gate:g}|{denom}"] = quote_s_at_threshold(
                            est["blocks"]["R"], tab, st, gate, denom, scale=PAN_CROP_TO_FULL
                        )
    res["audit"] = audit_s(raters, max(n_boot, 200), np.random.default_rng([seed, 2]))
    res["block_c"] = block_c(raters, max(n_boot, 200), np.random.default_rng([seed, 3]))
    res["block_b"] = block_b(raters, tab, max(n_boot, 200), np.random.default_rng([seed, 4]))
    res["pan"] = pan_block(raters)
    res["catch"] = {
        "misses_per_rater": {r["pid"]: r["catch_misses"] for r in raters},
        "n_with_any_miss": sum(1 for r in raters if r["catch_misses"] > 0),
    }
    res["rt"] = rt_summary(raters)
    res["comprehension"] = comprehension_summary(raters)
    res["practice"] = practice_summary(raters)
    res["splits"] = split_summary(raters, x_mode)
    return res


# --------------------------------------------------------------------------
# synthetic key and cohorts (for --simulate, --demo and the tests)
# --------------------------------------------------------------------------
def _tok(item_id: str, salt: str) -> str:
    return hashlib.sha256(f"v5|{item_id}|{salt}".encode()).hexdigest()[:12]


def _side(item_id: str) -> str:
    return "a" if int(hashlib.md5(item_id.encode()).hexdigest(), 16) % 2 == 0 else "b"


def bump_median_refpx(peak: float, cx: float, cy: float, size: int = 416) -> float:
    """Median |d| of a Gaussian bump (sigma 0.15 size) in cropped-frame ref-px."""
    sig = 0.15 * size
    g = np.linspace(0, size, 105)
    xx, yy = np.meshgrid(g, g)
    mag = (
        peak
        * (512.0 / size)
        * np.exp(-(((xx - cx * size) ** 2 + (yy - cy * size) ** 2) / (2 * sig**2)))
    )
    return float(np.median(mag))


def make_synthetic_key(seed: int = 0, salt: str = "synthetic") -> dict:
    """A key with the v5.2 pool: 14 R x 7 rungs, 8 L x 4 peaks, 2 pan, 4 catch (4 bends at the
    strong peak, no foils), 6 C x 6 cells, 18 S (12 change, 3 null, 3 positive), 8 B, 4 examples."""
    rng = np.random.default_rng(seed)
    items: dict[str, dict] = {}
    n_scene = [0]
    editors = [
        "flux2_klein_4b",
        "flux2_dev_nf4",
        "instructpix2pix_sd15",
        "qwen_image_edit_2509",
        "openai_gpt_image_2",
    ]

    def scene() -> dict:
        n_scene[0] += 1
        n = n_scene[0]
        return {
            "scene": f"sc{n:03d}",
            "crop": f"holicity/p{n:03d}_LD_{(n * 37) % 360}_05_imag.jpg",
            "panorama": f"p{n:03d}",
        }

    def add(item_id: str, block: str, **kw) -> dict:
        kw.update(item_id=item_id, block=block, role="trial")
        kw.setdefault("tags", [])
        items[_tok(item_id, salt)] = kw
        return kw

    def served(correct: str, x: float) -> dict:
        wrong = other_side(correct)
        return {
            f"served_score_{correct}": float(0.25 + 0.05 * rng.random()),
            f"served_score_{wrong}": float(x * (1 + 0.1 * rng.standard_normal()) + 0.25),
            f"served_cov_{correct}": 0.8,
            f"served_cov_{wrong}": 0.8,
        }

    for s in range(14):
        sc = scene()
        for ri, rung in enumerate(RUNGS_R):
            iid = f"R_{s:02d}_{ri}"
            c = _side(iid)
            add(
                iid,
                "R",
                **sc,
                rung=rung,
                sign=1 if (ri - s) % 2 else -1,
                sign_rel_phi=1 if (ri - s) % 2 else -1,
                correct=c,
                phi_deg=3.3,
                inj_med_refpx=rung,
                inj_p90_refpx=rung,
                inj_max_refpx=rung,
                **served(c, rung),
            )
    for s in range(8):
        sc = scene()
        cx, cy = rng.uniform(0.35, 0.65, 2)
        for peak in PEAKS_L:
            iid = f"L_{s:02d}_{int(peak)}"
            c = _side(iid)
            med = bump_median_refpx(peak, float(cx), float(cy))
            add(
                iid,
                "L",
                **sc,
                peak=peak,
                correct=c,
                inj_med_refpx=med,
                inj_p90_refpx=med * 3,
                inj_max_refpx=peak * 512 / 416,
                params={"level": peak, "cx": float(cx), "cy": float(cy)},
                **served(c, med),
            )
    for x in (16.0, 32.0):
        iid = f"PAN_{int(x)}"
        c = _side(iid)
        add(
            iid,
            "PAN",
            **scene(),
            correct=c,
            inj_med_refpx=x,
            inj_p90_refpx=x,
            inj_max_refpx=x,
            **served(c, x),
        )
    for k in range(4):
        iid = f"CATCH_bend_{k}"
        add(iid, "CATCH", **scene(), kind="bend", correct=_side(iid), inj_med_refpx=20.0)
    for s in range(6):
        sc = scene()
        for k in range(6):
            rung, pol = RUNGS_C[k // 2], ("forward", "reverse")[k % 2]
            iid = f"C_{s:02d}_{pol[:3]}_{int(rung)}"
            add(
                iid,
                "C",
                **sc,
                rung=rung,
                polarity=pol,
                correct=_side(iid),
                inj_med_refpx=rung,
                lpips_a=0.5,
                lpips_b=0.1,
            )
    for i, pre in enumerate(
        ("chg_layout_move_object_across", "chg_stretch_object", "chg_persp_flatten")
    ):
        for j in range(4):
            iid = f"S_change_{i}{j}"
            c = _side(iid)
            ed = editors[(i + j) % 5]
            noop = c
            sc_noop, sc_chg = 0.2, float(rng.uniform(0.3, 0.95))
            add(
                iid,
                "S",
                **scene(),
                kind="change",
                correct=c,
                editors=[ed, ed],
                presets=[pre, "pre_noop_reemit"] if noop == "b" else ["pre_noop_reemit", pre],
                **{
                    f"stored_score_{noop}": sc_noop,
                    f"stored_score_{other_side(noop)}": sc_chg,
                    f"coverage_{noop}": 0.8,
                    f"coverage_{other_side(noop)}": 0.7,
                    f"lpips_{noop}": 0.2,
                    f"lpips_{other_side(noop)}": 0.22,
                },
            )
    for j in range(3):
        iid = f"S_null_{j}"
        ref = _side(iid)
        add(
            iid,
            "S",
            **scene(),
            kind="null",
            correct=ref,
            ref_side=ref,
            editors=[editors[j % 5], editors[(j + 1) % 5]],
            presets=["pre_noop_reemit"] * 2,
            **{
                f"stored_score_{ref}": 0.2,
                f"stored_score_{other_side(ref)}": 0.25,
                "coverage_a": 0.8,
                "coverage_b": 0.8,
                "lpips_a": 0.2,
                "lpips_b": 0.21,
            },
        )
    for j in range(3):
        iid = f"S_pos_{j}"
        c = _side(iid)
        ed = editors[j % 5]
        add(
            iid,
            "S",
            **scene(),
            kind="positive",
            correct=c,
            editors=[ed, ed],
            **{
                f"stored_score_{c}": 0.2,
                f"stored_score_{other_side(c)}": float(rng.uniform(8, 30)),
                "coverage_a": 0.8,
                "coverage_b": 0.6,
                "lpips_a": 0.2,
                "lpips_b": 0.3,
            },
        )
    quota = [("[1,3)", 2, (1.2, 2.9)), ("[3,10)", 3, (3.2, 9.5)), ("[10,inf)", 3, (10.5, 40.0))]
    n = 0
    for bname, cnt, (glo, ghi) in quota:
        for _ in range(cnt):
            iid = f"B_{n:02d}"
            n += 1
            gap = float(rng.uniform(glo, ghi))
            mp = _side(iid)
            conflict = n % 3 == 0
            lc = other_side(mp) if conflict else mp
            add(
                iid,
                "B",
                **scene(),
                bin=bname,
                gap=gap,
                correct=mp,
                appearance_aligned=not conflict,
                editors=[editors[n % 5], editors[(n + 2) % 5]],
                tags=[],
                **{
                    f"stored_score_{mp}": 0.3,
                    f"stored_score_{other_side(mp)}": 0.3 + gap,
                    "coverage_a": 0.7,
                    "coverage_b": 0.7,
                    f"lpips_{lc}": 0.2,
                    f"lpips_{other_side(lc)}": 0.35,
                },
            )
    for k in range(1, 5):
        add(f"P{k}", "P", **scene(), correct=_side(f"P{k}"), order=k)
        items[_tok(f"P{k}", salt)]["role"] = "practice"
    return {
        "build": {
            "synthetic": True,
            "version": "v5.2",
            "design": "v5.2",
            "constants": {
                "EXPECTED_BLOCKS": dict(BLOCK_COUNTS),
                "TRIALS_PER_RATER": sum(BLOCK_COUNTS.values()),
                "GROUPS": N_GROUPS,
                "N_FOIL": 0,
                "N_BEND": BLOCK_COUNTS["CATCH"],
            },
            "seed": seed,
            "salt": salt,
            "stratum_map": {
                "q": "R",
                "w": "L",
                "e": "PAN",
                "r": "CATCH",
                "t": "C",
                "y": "S",
                "u": "B",
            },
        },
        "items": items,
    }


def trials_for_group(key_items: dict, g: int) -> list[str]:
    """Tokens a group sees under the pre-registered Latin rules (key-derived, no items.json)."""
    by: dict[str, list] = defaultdict(list)
    for tok, it in key_items.items():
        if not is_practice(it):
            by[block_of(it)].append((tok, it))
    out: list[str] = []

    def by_scene(blk):
        m: dict[str, list] = defaultdict(list)
        for tok, it in by[blk]:
            m[scene_of(it)].append((tok, it))
        return [m[s] for s in sorted(m)]

    for si, cand in enumerate(by_scene("R")):
        want = (si + g) % len(RUNGS_R)
        out += [t for t, it in cand if RUNGS_R.index(rung_of(it, RUNGS_R)) == want]
    for si, cand in enumerate(by_scene("L")):
        want = (si + g) % len(PEAKS_L)
        out += [t for t, it in cand if PEAKS_L.index(peak_of(it)) == want]
    out += [t for t, _ in by["PAN"]]
    out += [t for t, _ in by["CATCH"]]
    for si, cand in enumerate(by_scene("C")):
        want = (si + g) % 6
        out += [
            t
            for t, it in cand
            if RUNGS_C.index(rung_of(it, RUNGS_C)) * 2 + (0 if polarity_of(it) == "forward" else 1)
            == want
        ]
    for kind, mod in (("change", 3), ("null", 3), ("positive", 3)):
        sel = sorted((it["item_id"], t) for t, it in by["S"] if s_kind(it) == kind)
        out += [t for i, (_, t) in enumerate(sel) if (i + g) % mod != 0]
    sel = sorted((it["item_id"], t) for t, it in by["B"])
    out += [t for i, (_, t) in enumerate(sel) if (i + g) % 2 == 0]
    return out


DEFAULT_TRUTH = {
    "t_R": 2.0,
    "t_L": None,  # None -> set from the key's L ladder
    "lam": 0.03,
    "slope": 0.5,
    "scene_sd": 0.3,
    "rater_sd": 0.3,
    "visible_frac": 0.0,
    "vis_acc": 0.95,
    "lapse_catch": 0.02,
    "random_clicker": False,
    "c_threshold_factor": 2.5,
    "b_agree": {"[1,3)": 0.6, "[3,10)": 0.75, "[10,inf)": 0.9},
}


def _l_threshold_default(key_items: dict) -> float:
    xs = sorted(
        {round(inj_of(it), 4) for it in key_items.values() if block_of(it) == "L" and inj_of(it)}
    )
    return float(np.exp(np.mean(np.log(xs[len(xs) // 2 - 1 : len(xs) // 2 + 1])))) if xs else 1.0


def _sim_x(it: dict) -> float:
    """x of a constructed trial for the simulator: the injected median, else the design level."""
    x = inj_of(it)
    if x is None or x <= 0:
        x = _num(it.get("rung")) or _num(it.get("peak")) or _num(it.get("pan_target")) or 1.0
    return x


def _p_psy(x: float, t75: float, slope: float, lam: float) -> float:
    q = float(logit(0.25 / (0.5 - lam)))
    return 0.5 + (0.5 - lam) / (1.0 + math.exp(-((math.log(x) - math.log(t75)) / slope + q)))


def simulate_cohort(
    key: dict, n_raters: int, truth: dict, rng, pid_prefix: str = "sim"
) -> list[dict]:
    """Payloads in the page's format for synthetic raters generated from the key."""
    items = key["items"]
    tr = {**DEFAULT_TRUTH, **truth}
    t_l = tr["t_L"] or _l_threshold_default(items)
    groups = rng.choice(N_GROUPS, n_raters, replace=n_raters > N_GROUPS)
    scene_eff = {}
    chg_ids = sorted(
        it["item_id"] for it in items.values() if block_of(it) == "S" and s_kind(it) == "change"
    )
    practice_toks = [
        t
        for t, _ in sorted(
            ((t, it) for t, it in items.items() if is_practice(it)),
            key=lambda ti: _num(ti[1].get("order")) or 0.0,
        )
    ]
    n_vis = round(tr["visible_frac"] * len(chg_ids))
    visible = set(rng.choice(chg_ids, n_vis, replace=False)) if n_vis else set()
    payloads = []
    for ri in range(n_raters):
        g = int(groups[ri])
        a_r = rng.normal(0, tr["rater_sd"])
        toks = trials_for_group(items, g)
        order = list(rng.permutation(len(toks)))
        half = len(toks) // 2
        a_left_flags = [True] * half + [False] * (len(toks) - half)
        rng.shuffle(a_left_flags)
        results = []
        clicker = bool(tr["random_clicker"])
        for pos, oi in enumerate(order):
            tok = toks[oi]
            it = items[tok]
            blk = block_of(it)
            if blk not in scene_eff:
                scene_eff[blk] = {}
            sc = scene_of(it)
            b_s = scene_eff[blk].setdefault(sc, rng.normal(0, tr["scene_sd"]))
            x_it = _sim_x(it)
            if blk == "R":
                p = _p_psy(x_it, tr["t_R"] * math.exp(a_r + b_s), tr["slope"], tr["lam"])
            elif blk == "L":
                p = _p_psy(x_it, t_l * math.exp(a_r + b_s), tr["slope"], tr["lam"])
            elif blk == "PAN":
                p = _p_psy(x_it, tr["t_R"] * math.exp(a_r + b_s), tr["slope"], tr["lam"])
            elif blk == "CATCH":
                p = 1.0 - tr["lapse_catch"]
            elif blk == "C":
                p = _p_psy(
                    x_it,
                    tr["t_R"] * tr["c_threshold_factor"] * math.exp(a_r + b_s),
                    tr["slope"],
                    tr["lam"],
                )
            elif blk == "S":
                k = s_kind(it)
                if k == "change":
                    p = tr["vis_acc"] if it["item_id"] in visible else 0.5
                elif k == "null":
                    p = 0.5
                else:
                    p = tr["vis_acc"]
            else:  # B
                gap = _num(_first(it, "gap", "gap_refpx")) or 5.0
                p = tr["b_agree"][b_bin(gap)]
            if clicker:
                p = 0.5
            ok = rng.random() < p
            target = (
                null_ref_side(it)
                if (blk == "S" and s_kind(it) == "null")
                else metric_pref(it)
                if blk == "B"
                else correct_of(it)
            )
            chose = target if ok else other_side(target)
            results.append(
                {
                    "tok": tok,
                    "chose": chose,
                    "a_left": bool(a_left_flags[pos]),
                    "pos": pos,
                    "onset_ms": 150.0,
                    "rt_ms": float(np.exp(rng.normal(np.log(2500.0), 0.4))),
                    "hidden_ms": 0.0,
                }
            )
        payloads.append(
            {
                "pid": f"{pid_prefix}{ri:03d}",
                "version": "v5.2",
                "group": g,
                "seed": int(rng.integers(0, 2**32 - 1)),
                "page_loaded": "2026-10-08T10:00:00.000Z",
                "started": "2026-10-08T10:00:30.000Z",
                "practice": [
                    {
                        "tok": tok,
                        "correct": correct_of(items[tok]),
                        "a_left": bool(rng.random() < 0.5),
                        "ms": float(rng.uniform(4000.0, 9000.0)),
                    }
                    for tok in practice_toks
                ],
                "results": results,
                "end": {"cv_background": "yes" if rng.random() < 0.5 else "no"},
                "viewport": {"w": 1600, "h": 900, "dpr": 1},
                "submitted": "2026-10-08T10:08:30.000Z",
            }
        )
    return payloads


def raters_from_payloads(payloads: list[dict], key: dict) -> list[dict]:
    return [build_rater(p, key["items"]) for p in payloads]


# --------------------------------------------------------------------------
# simulation study (--simulate N)
# --------------------------------------------------------------------------
def catch_exclusion_analytic(
    p_miss: float, n: int | None = None, k: int = CATCH_MISS_EXCLUDE
) -> float:
    """P(a rater with per-catch miss probability p_miss is excluded): k or more misses of n
    catches. n is the catch count of the key's design (design_counts); the default is the
    registered v5.2 literal."""
    n = BLOCK_COUNTS["CATCH"] if n is None else n
    surv = sum(math.comb(n, j) * p_miss**j * (1 - p_miss) ** (n - j) for j in range(k))
    return 1.0 - surv


def run_simulation(
    key: dict,
    n_cohorts: int,
    n_boot: int,
    seed: int,
    n_raters: int = 12,
    truth: dict | None = None,
    audit_cohorts: int = 300,
    audit_boot: int = 500,
    x_mode: str = "injected",
) -> dict:
    t0 = time.time()
    design = design_counts(key)
    n_catch = design["n_catch"]
    tr = {**DEFAULT_TRUTH, **(truth or {})}
    t_l_true = tr["t_L"] or _l_threshold_default(key["items"])
    tr["t_L"] = t_l_true
    rng = np.random.default_rng([seed, 99])
    modes = ("crossed", "rater", "scene")
    cover = {b: {m: [] for m in modes} for b in ("R", "L")}
    cover["ratio"] = {"crossed": []}
    width = {b: {m: [] for m in modes} for b in ("R", "L")}
    cens = {b: {m: [] for m in modes} for b in ("R", "L")}
    est_ratio = {"R": [], "L": []}
    for c in range(n_cohorts):
        payloads = simulate_cohort(key, n_raters, tr, rng)
        raters = raters_from_payloads(payloads, key)
        est = estimate_thresholds(
            raters, n_boot, np.random.default_rng([seed, 100 + c]), x_mode, modes
        )
        for blk, truth_t in (("R", tr["t_R"]), ("L", t_l_true)):
            bl = est["blocks"][blk]
            t_hat = bl["fit"].get("t")
            if t_hat:
                est_ratio[blk].append(t_hat / truth_t)
            for m in modes:
                ci = bl["ci"][m]
                if ci["n_draws"] == 0:
                    continue
                lo = ci["lo"] if ci["lo"] is not None else 0.0
                hi = ci["hi"] if ci["hi"] is not None else float("inf")
                cover[blk][m].append(lo <= truth_t <= hi)
                cens[blk][m].append(ci["frac_censored"])
                if ci["hi"] is not None and ci["lo"] is not None and ci["lo"] > 0:
                    width[blk][m].append(math.log(ci["hi"] / ci["lo"]))
        rl = est.get("ratio_L_over_R")
        if rl and rl["lo"] is not None and rl["hi"] is not None:
            cover["ratio"]["crossed"].append(rl["lo"] <= t_l_true / tr["t_R"] <= rl["hi"])
        est.pop("_pdata", None)
    coverage = {
        b: {m: (float(np.mean(v)) if v else None) for m, v in d.items()} for b, d in cover.items()
    }
    ci_width = {
        b: {m: (float(np.mean(v)) if v else None) for m, v in d.items()} for b, d in width.items()
    }
    # which method is conservative: coverage >= 0.95 and the widest (R and L pooled)
    summary = {}
    for m in modes:
        cv = [coverage[b][m] for b in ("R", "L") if coverage[b][m] is not None]
        wd = [ci_width[b][m] for b in ("R", "L") if ci_width[b][m] is not None]
        summary[m] = {
            "coverage": float(np.mean(cv)) if cv else None,
            "mean_ln_width": float(np.mean(wd)) if wd else None,
        }
    # audit operating curve
    audit = {}
    for vis in (0.0, 0.2, 0.4, 0.6):
        n_pass = n_main = n_null_ok = n_pos_ok = n_main_1s = 0
        for c in range(audit_cohorts):
            ttr = {**tr, "visible_frac": vis}
            payloads = simulate_cohort(key, n_raters, ttr, rng)
            raters = raters_from_payloads(payloads, key)
            a = audit_s(raters, audit_boot, np.random.default_rng([seed, 5000 + c]))
            g = a["groups"]
            n_pass += a["verdict"] == "PASS"
            n_main += g["change"]["hi"] < AUDIT_UPPER
            n_main_1s += g["change"]["hi_one_sided_95"] < AUDIT_UPPER
            n_null_ok += (NULL_BAND[0] <= g["null"]["est"] <= NULL_BAND[1]) and (
                g["null"]["lo"] <= 0.5 <= g["null"]["hi"]
            )
            n_pos_ok += (g["positive"]["est"] >= POS_ACC_MIN) and (
                g["positive"]["lo"] > POS_LOWER_MIN
            )
        audit[f"{vis:.0%}"] = {
            "pass_all_conditions": n_pass / audit_cohorts,
            "pass_main_criterion_only": n_main / audit_cohorts,
            "pass_main_one_sided_95": n_main_1s / audit_cohorts,
            "null_precondition_met": n_null_ok / audit_cohorts,
            "positive_precondition_met": n_pos_ok / audit_cohorts,
            "n_cohorts": audit_cohorts,
        }
    # catch exclusion
    catch = {}
    for name, p in (
        ("honest (2% lapse)", 0.02),
        ("5% lapse", 0.05),
        ("10% lapse", 0.10),
        ("random clicker", 0.5),
    ):
        catch[name] = {
            "excluded_analytic": catch_exclusion_analytic(p, n_catch),
            "survives_analytic": 1 - catch_exclusion_analytic(p, n_catch),
            "excluded_empirical": float(
                np.mean(rng.binomial(n_catch, p, 20000) >= CATCH_MISS_EXCLUDE)
            ),
        }
    return {
        "n_cohorts": n_cohorts,
        "n_raters": n_raters,
        "n_boot": n_boot,
        "truth": {k: v for k, v in tr.items() if k != "b_agree"},
        "coverage": coverage,
        "mean_ln_ci_width": ci_width,
        "mean_frac_censored": {
            b: {m: (float(np.mean(v)) if v else None) for m, v in d.items()}
            for b, d in cens.items()
        },
        "median_t_hat_over_truth": {
            b: (float(np.median(v)) if v else None) for b, v in est_ratio.items()
        },
        "method_summary": summary,
        "audit": audit,
        "catch": catch,
        "design": design,
        "runtime_s": time.time() - t0,
    }


def conservative_statement(sim: dict | None) -> str:
    if not sim:
        return "Interval conservativeness is not measured in this run (use --simulate N)."
    sm = {m: v for m, v in sim["method_summary"].items() if v["coverage"] is not None}
    if not sm:
        return "Simulation produced no interval."
    widest = max(sm, key=lambda m: sm[m]["mean_ln_width"] or 0)
    over = [m for m, v in sm.items() if v["coverage"] >= 0.95]
    return (
        f"From the simulation ({sim['n_cohorts']} cohorts of {sim['n_raters']} raters): the widest "
        f"interval is '{widest}'; methods with coverage >= 95%: {', '.join(over) or 'none'}. "
        "The crossed interval is the one quoted; a rater-only or scene-only interval ignores one "
        "variance component and is the anti-conservative choice."
    )


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------
def _f(x, nd: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def _pct(x, nd: int = 1) -> str:
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{100 * x:.{nd}f}%"


def _ci(lo, hi, nd: int = 2, pct: bool = False) -> str:
    fm = (lambda v: _pct(v, 0)) if pct else (lambda v: _f(v, nd))
    return f"[{fm(lo)}, {fm(hi)}]"


def _t_line(label: str, bl: dict) -> list[str]:
    f = bl["fit"]
    lines = []
    if f.get("t") is None:
        return [f"  {label}: no data"]
    if f["status"] == "above":
        lines.append(
            f"  {label} > {f['top']:g} ref-px (censored: fitted 75% point {f['t']:.2f}, above the top rung)"
        )
    elif f["status"] == "below":
        lines.append(
            f"  {label} < {f['lowest']:g} ref-px (below the lowest rung; fitted {f['t']:.3f}; an upper bound)"
        )
    else:
        lines.append(f"  {label} = {f['t']:.2f} ref-px (75% point)")
    lines.append(
        f"     60% point {_f(f.get('t60'))}   90% point {_f(f.get('t90'))}   lam {f['lam']:.2f}   s {f['s']:.2f}"
    )
    for m, ci in (bl.get("ci") or {}).items():
        if ci["n_draws"] == 0:
            continue
        hi = f"> {f['top']:g} (censored)" if ci.get("hi_censored") else _f(ci["hi"])
        lo = _f(ci["lo"])
        lines.append(
            f"     {m:<8} 95% CI [{lo}, {hi}]   censored draws {_pct(ci['frac_censored'], 0)}   "
            f"below lowest rung {_pct(ci['frac_below_lowest'], 0)}   ({ci['n_draws']} draws)"
        )
    return lines


def format_cohort(res: dict, title: str) -> list[str]:
    lines: list[str] = []
    lines.append("=" * 78)
    lines.append(f"{title}: {res['n_raters']} raters (x basis: {res['x_mode']})")
    lines.append("=" * 78)
    if res["n_raters"] == 0:
        lines.append("  no raters. S(t) at fixed thresholds only.")
        if "S_t" in res:
            lines += format_s_fixed(res["S_t"])
        return lines
    th = res["thresholds"]
    if res["x_mode"] == "served":
        fb = {b: th["info"][b].get("served_fallback", 0) for b in ("R", "L")}
        lines.append(
            f"  (x = served reading of the displaced side; trials that fell back to the injected median: "
            f"R {fb['R']}, L {fb['L']})"
        )
    lines.append(
        "\n1. Human detection thresholds (psychometric fit, P = 0.5 + (0.5 - lam) * logistic)"
    )
    for blk, name in (("R", "t_R global rotation"), ("L", "t_L local bend")):
        lines += _t_line(name, th["blocks"][blk])
        lv = res["ladders"].get(blk, [])
        lines.append(
            "     levels: " + "  ".join(f"{r['level']:g}:{r['acc']:.2f} (n={r['n']})" for r in lv)
        )
    rl = th.get("ratio_L_over_R")
    if rl:
        lines.append(
            f"  t_L / t_R = {_f(rl['point'])} crossed 95% CI {_ci(rl['lo'], rl['hi'])} "
            f"({rl['n_draws_used']} paired draws; {rl['note']}). Descriptive."
        )
    sh = res["split_half_R"]
    lines.append(
        f"  split-half reliability of per-rater t_R (odd vs even scenes): Spearman {_f(sh.get('spearman'))}, "
        f"Spearman-Brown {_f(sh.get('spearman_brown'))}, {sh.get('n_raters')} raters"
    )
    for blk in ("R", "C"):
        d = (res.get("tilt_signature") or {}).get(blk) or {}
        if d.get("away", {}).get("n") and d.get("towards", {}).get("n"):
            lines.append(
                f"  absolute-tilt heuristic signature, {blk} below rung 32: accuracy when the rotated "
                f"side is more tilted than the reference {_f(d['away']['acc'])} (n={d['away']['n']}) "
                f"vs straighter {_f(d['towards']['acc'])} (n={d['towards']['n']}); difference "
                f"{_f(d['away_minus_towards'])} (near 0: raters compare against the original; "
                f"large positive: they pick the straighter-looking edit)"
            )
        elif d.get("note"):
            lines.append(f"  absolute-tilt heuristic signature, {blk}: {d['note']}")

    lines.append("\n2. S(t): share of real edits (holicity_test) reading below t")
    if "S_at_t_R" in res:
        if res.get("S_at_t_R_pan"):
            lines.append(
                "  t_R is in ref-px of the shown 416 crop, D in ref-px of the full 512 frame: "
                "equal units for a rotation; for a pan the crop unit is 1.231 full-frame units, "
                "so the second line of each row reads S at every threshold divided by 1.231"
            )
        for st in STRATA:
            for gate in GATES:
                key = f"{st}|{gate:g}|of_scored_covered"
                q = res["S_at_t_R"].get(key)
                if q:
                    lines.append(f"  {st:<15} cov>={gate:<4g} {q['wording']}")
                    qp = (res.get("S_at_t_R_pan") or {}).get(key)
                    if qp:
                        lines.append(f"  {'':<15} pan unit (t / 1.231): {qp['wording']}")
    if "S_t" in res:
        lines += format_s_fixed(res["S_t"])

    lines.append("\n3. Transfer audit S (the single pass/fail)")
    d = res.get("design") or {}
    if d:
        lines.append(
            f"  per rater (from the key): {d['s_change']} of {d['s_change_pool']} change items, "
            f"{d['s_null']} null, {d['s_pos']} positive"
        )
    lines += format_audit(res["audit"])

    lines.append("\n4. Block PAN (descriptive; compliance with the frame-anchored instruction)")
    for r in res["pan"]:
        lines.append(
            f"  pan {r['inj_med']:g} ref-px: P(correct) {r['acc']:.2f} {_ci(*r['wilson95'])} n={r['n']}"
        )

    lines.append("\n5. Block C: conflict ladder (descriptive)")
    lines += format_block_c(res["block_c"])

    lines.append("\n6. Block B: real edit pairs (descriptive)")
    lines += format_block_b(res["block_b"])
    pan = ", ".join(f"{r['inj_med']:g}: {_f(r['acc'])}" for r in res["pan"]) or "n/a"
    pulls = ", ".join(
        f"{row['rung']:g}: {row['appearance_pull']['est']:+.2f}"
        for row in res["block_c"].get("table", [])
        if row.get("appearance_pull")
    )
    lines.append(
        f"  cross-checks: pan accuracy by level ({pan}); block C forward minus reverse by rung ({pulls or 'n/a'})"
    )

    lines.append("\n7. Catch, timing, comprehension, practice, splits")
    cs = res["catch"]
    n_catch = (res.get("design") or {}).get("n_catch")
    lines.append(
        f"  raters with any catch miss: {cs['n_with_any_miss']} of {res['n_raters']} "
        f"({n_catch if n_catch is not None else 'n/a'} catches each; "
        f"excluded at >= {CATCH_MISS_EXCLUDE} misses)"
    )
    for r in res["ladders"].get("CATCH", []):
        lines.append(f"  catch {CATCH_LABELS.get(r['kind'], r['kind'])}: {r['acc']:.2f} n={r['n']}")
    rt = res["rt"]
    lines.append(
        "  median RT by block (s): "
        + "  ".join(f"{k} {v:.1f}" for k, v in rt["by_block_median_s"].items())
    )
    if "by_position_fifth_median_s" in rt:
        lines.append(
            "  median RT by position fifth (s): "
            + "  ".join(f"{k}:{v:.1f}" for k, v in rt["by_position_fifth_median_s"].items())
        )
    lines.append(
        "  median RT by chosen side (s): "
        + "  ".join(f"{k} {v:.1f}" for k, v in rt["by_side_median_s"].items())
    )
    sb = rt["side_bias"]
    lines.append(
        f"  side bias: pooled left share {_f(sb['pooled_left_share'])}, per-rater range "
        f"{_ci(*sb['rater_left_share_min_max']) if sb['rater_left_share_min_max'] else 'n/a'}, "
        f"{sb['raters_outside_30_70']} outside 0.3 to 0.7"
    )
    dx = rt.get("display_px") or {}
    if dx.get("n"):
        lines.append(
            f"  display size (CSS px per image): median {_f(dx['median'], 0)}, range "
            f"{_f(dx['min'], 0)} to {_f(dx['max'], 0)} (n={dx['n']}, {dx['n_le_480']} at or below 480, "
            f"{dx['n_fixed_rule']} from the fixed-size page); resized during the study: "
            f"{', '.join(dx['resized_pids']) or 'none'}"
        )
    du = rt["duration_min"]
    lines.append(
        f"  duration (minutes, any pause removed): median {_f(du['median'], 1)}, max {_f(du['max'], 1)} (n={du['n']})"
    )
    if res["comprehension"].get("collected"):
        for q in res["comprehension"]["questions"]:
            lines.append(
                f"  comprehension Q{q['q']} (expected {q['expected']}): first attempt correct "
                f"{_pct(q['first_attempt_correct'], 0)}, repeated by {q['n_repeated']} (n={q['n']})"
            )
    else:
        lines.append("  comprehension questions: not collected (v5.2)")
    pr_ = res.get("practice") or {}
    if pr_.get("applicable"):
        lines.append(f"  practice accuracy: {_pct(pr_['accuracy'], 0)} (n={pr_['n']})")
    else:
        lines.append("  practice accuracy: not applicable (demonstrations)")
    for fld, groups in res["splits"].items():
        if fld == DISPLAY_SPLIT_KEY:
            continue
        for k, row in groups.items():
            lines.append(
                f"  split {fld}={k}: n={row['n']}  t_R {_f(row.get('t_R'))} ({row.get('status_R')})  "
                f"t_L {_f(row.get('t_L'))} ({row.get('status_L')})"
            )
    if DISPLAY_SPLIT_KEY in res["splits"]:
        lines += format_display_split(res["splits"][DISPLAY_SPLIT_KEY])
    return lines


def format_display_split(groups: dict) -> list[str]:
    lines = [
        f"  split display_px at {DISPLAY_SPLIT_PX} (descriptive, no verdict), CSS px per image as "
        "recorded, register item (10) of 2026-10-09:"
    ]
    for k, row in groups.items():
        if not row.get("n"):
            lines.append(f"    {k}: n=0, {row.get('note', 'no data')}")
            continue
        au, bs = row["audit_change"], row["b_sharper_side"]
        lines.append(
            f"    {k}: n={row['n']}  t_R {_f(row.get('t_R'))} ({row.get('status_R')})  "
            f"t_L {_f(row.get('t_L'))} ({row.get('status_L')})  audit rate on change items "
            f"{_pct(au['rate'])} (n={au['n']} answers)  B agreement with the sharper side "
            f"{_pct(bs['agree'])} (n={bs['n']} answers)"
        )
        for what, part in (("audit", au), ("B", bs)):
            if part.get("note"):
                lines.append(f"      {what}: {part['note']}")
    return lines


def format_s_fixed(s_t: dict) -> list[str]:
    lines = ["  S(t) at fixed thresholds (share of edits with reading < t):"]
    ts = sorted({float(k) for st in s_t.values() for g in st["gates"].values() for k in g["S"]})
    ts = [t for t in ts if t in FIXED_T]
    for gate in GATES:
        lines.append(f"   coverage >= {gate:g}:   t = " + "  ".join(f"{t:>6g}" for t in ts))
        for st in STRATA:
            g = s_t[st]["gates"][f"{gate:g}"]
            v1 = "  ".join(f"{_pct(g['S'][f'{t:.6g}']['of_scored_covered']):>6}" for t in ts)
            v3 = "  ".join(f"{_pct(g['S'][f'{t:.6g}']['of_all_generated']):>6}" for t in ts)
            lines.append(f"     {st:<15} of scored+covered {v1}   (n={g['n_covered']})")
            lines.append(f"     {'':<15} of all generated {v3}   (n={s_t[st]['n_generated']})")
        g = s_t["all"]["gates"][f"{gate:g}"]
        lines.append(
            f"     abstention at this gate: {_pct(g['abstain_share_of_scored'])} of scored edits; "
            f"{_pct(g['unscored_share_of_generated'])} of generated edits are unscored"
        )
    return lines


def format_audit(a: dict) -> list[str]:
    lines = []
    if not a.get("groups"):
        return [f"  {a['verdict']}: {a.get('reason', '')}"]
    g = a["groups"]
    lines.append(f"  VERDICT: {a['verdict']} ({a['reason']})")
    lines.append(
        f"  CHANGE items, rate of choosing the no-op side: {g['change']['est']:.3f} crossed 95% CI "
        f"{_ci(g['change']['lo'], g['change']['hi'], 3)}, one-sided upper 95% bound "
        f"{_f(g['change'].get('hi_one_sided_95'), 3)} (the bound tested against {AUDIT_UPPER:.2f})  "
        f"(n={g['change']['n']} judgments, {g['change']['n_items']} items)"
    )
    lines.append(
        f"  NULL items, rate of choosing the designated reference side: {_f(g['null']['est'], 3)} "
        f"{_ci(g['null']['lo'], g['null']['hi'], 3)} (n={g['null']['n']}); required in "
        f"[{NULL_BAND[0]:.2f}, {NULL_BAND[1]:.2f}] with the CI containing 0.5"
    )
    lines.append(
        f"  POSITIVE controls, accuracy: {_f(g['positive']['est'], 3)} {_ci(g['positive']['lo'], g['positive']['hi'], 3)} "
        f"(n={g['positive']['n']}); required >= {POS_ACC_MIN:.2f} with lower CI > {POS_LOWER_MIN:.2f}"
    )
    c = a["change_minus_null"]
    lines.append(f"  change minus null: {c['est']:+.3f} {_ci(c['lo'], c['hi'], 3)}")
    il = a["item_level"]
    lines.append(
        f"  item level (descriptive), {il['n_items']} change items: {il['clear_noop_majority']} with a clear no-op "
        f"majority (>= {il['threshold']:.0%}), {il['clear_changed_majority']} with a clear majority for the changed edit, "
        f"{il['unclear']} unclear"
    )
    bsh = a.get("baseline_sharper_side") or {}
    if bsh.get("n_items"):
        lines.append(
            f"  cue baseline (descriptive): the no-op is the sharper side on {bsh['noop_is_sharper']} "
            f"of {bsh['n_items']} change items; a rater who picks the sharper side would choose the "
            f"no-op on {bsh['noop_is_sharper'] / bsh['n_items']:.0%}"
        )
    if a.get("implied_visible_share"):
        v = a["implied_visible_share"]
        lines.append(
            f"  implied visible share (descriptive): {_pct(v['point'], 0)}, upper {_pct(v['upper'], 0)}"
        )
    lines.append("  " + a["licenses"])
    return lines


def format_block_c(c: dict) -> list[str]:
    if not c.get("table"):
        return ["  no block C data"]
    lines = []
    for row in c["table"]:
        f, r = row["forward"], row["reverse"]
        pull = row.get("appearance_pull")
        lines.append(
            f"  rung {row['rung']:>4g}: forward (strong aligned) {_f(f['acc'])} n={f['n']}   reverse (mild aligned) "
            f"{_f(r['acc'])} n={r['n']}   forward minus reverse "
            + (f"{pull['est']:+.2f} {_ci(pull['lo'], pull['hi'])}" if pull else "n/a")
        )
    lines.append(
        "  reading: about 0 = the choice follows geometry; negative = the closer-looking (mild) side attracts; "
        "positive = the more strongly restyled side attracts (odd-picker)."
    )
    lines.append(
        f"  per-rater odd-picker signature >= 0.5: {c['n_odd_picker']} raters; <= -0.5 (closer-picker): {c['n_closer_picker']}"
    )
    m = c["model"]
    lines.append(f"  P(choose strong) model [{m['engine']}]:")
    for k, v in m["terms"].items():
        lines.append(f"     {k:<20} coef {v['coef']:+.2f}  se {v['se']:.2f}  z {_f(v['z'])}")
    return lines


def format_block_b(b: dict) -> list[str]:
    if not b.get("items"):
        return ["  no block B data"]
    lines = []
    ov = b["overall"]
    lines.append(
        f"  agreement with the metric-preferred side: {ov['agree']:.3f} {_ci(*ov['ci95'], 3)}  "
        f"({b['n_trials']} judgments, {b['n_items']} items); human leave-one-out ceiling {_f(b['human_ceiling_loo'], 3)}"
    )
    for k, v in b["per_bin"].items():
        lines.append(
            f"    gap {k:<9} agree {v['agree']:.3f} {_ci(*v['ci95'], 3)}  n={v['n']} ({v['n_items']} items)"
        )
    for name in ("conflict", "other"):
        s = b[f"slice_{name}"]
        lines.append(
            f"    appearance {name:<8} agree {_f(s['agree'], 3)} {_ci(*s['wilson95'], 3)} n={s['n']} ({s['n_items']} items)"
        )
    bl = b["baseline_lpips_closer"]
    lines.append(
        f"  baseline LPIPS-closer rater: agrees with the metric on {_pct(bl['agree_with_metric'], 0)} of {bl['n_items']} items"
    )
    bs = b.get("baseline_sharper_side") or {}
    if bs.get("n_items"):
        lines.append(
            f"  baseline sharper-side rater (Laplacian energy): agrees with the metric on "
            f"{_pct(bs['agree_with_metric'], 0)} of {bs['n_items']} items; read human agreement "
            "against this, not against 50%"
        )
    if "baseline_editor_order" in b:
        be = b["baseline_editor_order"]
        line = (
            f"  baseline editor-order rater: agrees with the metric on {_pct(be['agree_with_metric'], 0)} of "
            f"{be['n_items']} items"
        )
        if "editor_win_rate" in be:  # only with --show-editor-win-rates
            order = ", ".join(f"{e} {v:.2f}" for e, v in be["editor_win_rate"].items())
            line += f"; editor win rates: {order}"
        lines.append(line)
    a = b["auc_gap_vs_majority"]
    lines.append(
        f"  AUC of gap vs human majority: {_f(a['auc'], 3)} {_ci(*a['ci95'], 3)} ({a['n_draws']} draws)"
    )
    lines.append("  per tag:")
    for tg, v in b["per_tag"].items():
        lines.append(
            f"    {tg:<26} class {v['class']!s:<20} agree {_f(v['agree'], 3)} n={v['n']} ({v['n_items']} items)"
        )
    if not b["tags_assigned"]:
        lines.append("    tags are empty: blind tagging has not been run yet")
    lines.append(
        "  pre-registered reading of disagreement (items where agreement with the metric is < 0.5):"
    )
    lines.append(
        "    concentrated in coverage-channel tags    -> read the score together with its coverage"
    )
    lines.append(
        "    concentrated in camera-motion tags       -> rater compliance with the frame-anchored instruction, "
        "checked against pan accuracy"
    )
    lines.append(
        "    concentrated in appearance-conflict tags -> appearance pull, compared with block C forward minus reverse"
    )
    lines.append(
        "    untagged high-gap disagreement           -> evidence against the metric's ordering"
    )
    d = b["disagreement"]
    lines.append(
        f"  disagreement items: {len(d['items'])}; by class: "
        + ("; ".join(f"{k}: {len(v)}" for k, v in d["by_class"].items()) or "none")
    )
    return lines


def format_exclusions(load_log: dict, all_r: list[dict], ana: list[dict]) -> list[str]:
    lines = ["=" * 78, "Load and exclusions", "=" * 78]
    for k, v in load_log.items():
        lines.append(f"  skipped {k}: {len(v)}")
        if k == "wrong_design":
            lines += [f"    {w}" for w in v]
    comp = [r for r in all_r if r["completer"]]
    lines.append(
        f"  payloads loaded: {len(all_r)}; completers: {len(comp)}; analysable after exclusions: {len(ana)}"
    )
    for r in all_r:
        if r["n_unknown"]:
            lines.append(
                f"  {r['pid']}: {r['n_unknown']} trials with an unknown token or unusable choice"
            )
        if r["exclusion"]:
            lines.append(f"  excluded {r['pid']}: " + "; ".join(r["exclusion"]))
    if comp:
        lines.append(
            "  rater table (pid, group, catch misses, median RT s, same-side share, hidden s):"
        )
        for r in comp:
            lines.append(
                f"    {r['pid']:<24} g={r['group']!s:<3} miss {r['catch_misses']}/{r['n_catch']}  "
                f"rt {_f(r['median_rt_s'])}  side {_f(r['side_share'])}  hidden {r['hidden_s']:.0f}"
            )
    return lines


def format_simulation(sim: dict) -> list[str]:
    lines = [
        "=" * 78,
        f"Simulation: {sim['n_cohorts']} cohorts of {sim['n_raters']} raters, {sim['n_boot']} bootstrap draws",
        "=" * 78,
    ]
    tr = sim["truth"]
    lines.append(
        f"  truth: t_R {tr['t_R']:g}, t_L {tr['t_L']:.3f}, lam {tr['lam']}, slope {tr['slope']}, "
        f"scene SD {tr['scene_sd']}, rater SD {tr['rater_sd']} (log scale)"
    )
    lines.append("  CI coverage of the true threshold (nominal 95%):")
    for b in ("R", "L"):
        lines.append(
            f"    {b}: "
            + "  ".join(
                f"{m} {_pct(sim['coverage'][b][m], 0)} (ln-width {_f(sim['mean_ln_ci_width'][b][m])})"
                for m in ("crossed", "rater", "scene")
            )
        )
    lines.append(f"    L/R ratio (crossed): {_pct(sim['coverage']['ratio']['crossed'], 0)}")
    lines.append(
        f"  median fitted t over truth: R {_f(sim['median_t_hat_over_truth']['R'])}  L {_f(sim['median_t_hat_over_truth']['L'])}"
    )
    lines.append("  " + conservative_statement(sim))
    d = sim.get("design") or {}
    lines.append(
        f"  audit operating curve (share of cohorts; {sim['n_raters']} raters, "
        f"{d.get('s_change', 8)} of {d.get('s_change_pool', 12)} change items each, "
        f"{d.get('s_null', 2)} null, {d.get('s_pos', 2)} positive):"
    )
    for v, a in sim["audit"].items():
        lines.append(
            f"    {v:>4} visible: PASS (all conditions) {a['pass_all_conditions']:.2f}   main criterion only "
            f"{a['pass_main_criterion_only']:.2f}   main, one-sided 95% {a['pass_main_one_sided_95']:.2f}   "
            f"null precondition met {a['null_precondition_met']:.2f}   positive precondition met {a['positive_precondition_met']:.2f}"
        )
    lines.append(
        f"  catch rule (>= {CATCH_MISS_EXCLUDE} misses of {d.get('n_catch', BLOCK_COUNTS['CATCH'])} excludes):"
    )
    for name, c in sim["catch"].items():
        lines.append(
            f"    {name:<20} excluded {c['excluded_analytic']:.3f} (survives {c['survives_analytic']:.3f}); empirical {c['excluded_empirical']:.3f}"
        )
    lines.append(f"  runtime {sim['runtime_s']:.0f} s")
    return lines


# --------------------------------------------------------------------------
# json
# --------------------------------------------------------------------------
def clean(obj):
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items() if k != "_pdata"}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    return obj


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def _inside(path: Path, folder: Path) -> bool:
    p, f = Path(path).resolve(), Path(folder).resolve()
    return p == f or f in p.parents


def _same_file(a: Path, b: Path) -> bool:
    return Path(a).resolve() == Path(b).resolve()


def apply_population(tab: dict, scores_csv, manifest_path, rule: str) -> tuple[dict, dict]:
    """The population of S(t). rule "scores": the manifest rows that have a row in the score
    file (the registered population: the score file lists every edit that existed when the
    study was built, the unscored ones with an empty value); manifest rows without one are
    edits generated later and are left out. rule "manifest": every manifest row."""
    with open(scores_csv, newline="", encoding="utf-8") as f:
        ids = {row["pair_id"] for row in csv.DictReader(f)}
    n_manifest = len(tab["pair_id"])
    if rule == "scores":
        keep = np.isin(tab["pair_id"], sorted(ids))
        tab = {k: v[keep] for k, v in tab.items()}
    elif rule != "manifest":
        raise ValueError(f"unknown population rule {rule!r}")
    info = {
        "rule": rule,
        "scores": str(scores_csv),
        "manifest": str(manifest_path),
        "n_score_ids": len(ids),
        "n_manifest_rows": n_manifest,
        "n_population": len(tab["pair_id"]),
        "n_left_out": n_manifest - len(tab["pair_id"]),
    }
    return tab, info


def hide_editor_win_rates(res: dict) -> None:
    """Remove what a cohort result holds of single readings of the metric on test edits: the
    ranking of editors by the metric, and the per-pair gap of block B (the difference of
    the two readings of a real pair, from the key). The agreement of the editor-order
    baseline, the per-bin agreement and the AUC of block B stay: they are computed before."""
    block = res.get("block_b") or {}
    block.get("baseline_editor_order", {}).pop("editor_win_rate", None)
    for item in block.get("items") or []:
        item.pop("gap", None)


def run(args) -> dict:
    t0 = time.time()
    key_path = Path(args.key)
    synthetic_note = None
    if args.demo or not key_path.exists():
        if not args.demo and not args.simulate:
            raise SystemExit(
                f"key not found: {key_path} (build the bundle first, or use --demo / --simulate)"
            )
        key = make_synthetic_key(args.seed)
        synthetic_note = (
            "SYNTHETIC KEY (no key file found)"
            if not args.demo
            else "DEMO on a synthetic key and cohort"
        )
    else:
        key = load_key(key_path)
        attach_sharpness(key, args.bundle)
    out_dir = Path(args.out_dir)
    if synthetic_note and _inside(out_dir, STUDY):
        raise SystemExit(
            "a synthetic run (--demo, or no key file) never writes into the study folder "
            f"{STUDY}: pass another --out-dir"
        )
    if synthetic_note and args.scores and _inside(Path(args.scores), STUDY):
        raise SystemExit("a synthetic run never reads the scores of the study")
    stored = [p for p in (out_dir / "report_v5.txt", out_dir / "report_v5.json") if p.exists()]
    if stored and not args.overwrite:
        raise SystemExit(f"{stored[0]} exists; pass --overwrite to replace the stored report")
    tab, population = None, None
    if args.scores:
        for what, path in (("--scores", args.scores), ("--manifest", args.manifest)):
            if not Path(path).exists():
                raise SystemExit(
                    f"{what} {path}: file not found (omit --scores for a run without S(t))"
                )
        tab = load_scores(args.scores, args.manifest)
        tab, population = apply_population(tab, args.scores, args.manifest, args.population)
        expect = args.expect_edits
        if _same_file(Path(args.scores), DEFAULT_SCORES):
            if expect not in (None, REGISTERED_EDITS):
                raise SystemExit(
                    f"--expect-edits {expect}: with the study's own score file the population "
                    f"is the registered {REGISTERED_EDITS} edits and cannot be set"
                )
            expect = REGISTERED_EDITS
        if expect is not None and population["n_population"] != expect:
            raise SystemExit(
                f"the population of S(t) holds {population['n_population']} edits, expected "
                f"{expect} (manifest rows {population['n_manifest_rows']}, ids in the score "
                f"file {population['n_score_ids']}, rule {population['rule']!r})"
            )

    if args.demo:
        payloads = simulate_cohort(
            key, args.demo, {"t_R": 2.0, "visible_frac": 0.0}, np.random.default_rng(args.seed)
        )
        load_log: dict = {}
    else:
        payloads, load_log = load_payloads(args.responses, args.include_pilot, key)
    all_r = raters_from_payloads(payloads, key)
    completers = [r for r in all_r if r["completer"]]
    analysable = [r for r in completers if not r["exclusion"]]

    out_lines: list[str] = []
    if synthetic_note:
        out_lines += [synthetic_note, ""]
    out_lines.append(
        f"Human study v5 analysis ({time.strftime('%Y-%m-%d %H:%M')}), x basis {args.x}, {args.boot} bootstrap draws"
    )
    out_lines += format_exclusions(load_log, all_r, analysable)
    primary = analyze_cohort(analysable, key, tab, args.boot, args.seed, args.x)
    if not args.show_editor_win_rates:
        hide_editor_win_rates(primary)
    out_lines += format_cohort(primary, "PRIMARY: analysable raters")
    sensitivity = None
    if len(completers) != len(analysable):
        sensitivity = analyze_cohort(completers, key, tab, args.boot, args.seed, args.x)
        if not args.show_editor_win_rates:
            hide_editor_win_rates(sensitivity)
        out_lines += format_cohort(
            sensitivity, "SENSITIVITY: all completers (exclusions not applied)"
        )
    else:
        out_lines.append(
            "\nAll completers are analysable: the all-completers analysis equals the primary one."
        )
    sim = None
    if args.simulate:
        sim = run_simulation(
            key,
            args.simulate,
            args.sim_boot,
            args.seed,
            n_raters=args.sim_raters,
            truth=None,
            audit_cohorts=args.sim_audit_n,
            x_mode="injected",
        )
        out_lines += format_simulation(sim)
    out_lines.append("")
    out_lines.append("Interval note: " + conservative_statement(sim))
    out_lines.append(f"\nanalysis runtime {time.time() - t0:.0f} s")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report_v5.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    payload = {
        "meta": {
            "version": "v5",
            "x_mode": args.x,
            "boot": args.boot,
            "seed": args.seed,
            "synthetic": bool(synthetic_note),
            "load_log": load_log,
            "n_loaded": len(all_r),
            "n_completers": len(completers),
            "n_analysable": len(analysable),
            "excluded": {r["pid"]: r["exclusion"] for r in all_r if r["exclusion"]},
            "scores": str(args.scores) if tab is not None else None,
            "manifest": str(args.manifest) if tab is not None else None,
            "population": population,
            "editor_win_rates_shown": bool(args.show_editor_win_rates),
        },
        "analysable": primary,
        "completers": sensitivity if sensitivity is not None else "same as analysable",
        "simulation": sim,
    }
    (out_dir / "report_v5.json").write_text(json.dumps(clean(payload), indent=1), encoding="utf-8")
    print("\n".join(out_lines))
    return payload


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--responses", default=str(DEFAULT_RESPONSES))
    ap.add_argument("--key", default=str(DEFAULT_KEY))
    ap.add_argument(
        "--scores",
        default=None,
        help=f"score file for S(t); not read unless given (the study's: {DEFAULT_SCORES})",
    )
    ap.add_argument("--population", choices=("scores", "manifest"), default="scores")
    ap.add_argument("--expect-edits", type=int, default=None, metavar="N")
    ap.add_argument("--show-editor-win-rates", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="replace a stored report_v5.*")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument(
        "--bundle", default=str(STUDY / "bundle"), help="served PNGs (sharpness baseline)"
    )
    ap.add_argument("--include-pilot", action="store_true")
    ap.add_argument(
        "--simulate", type=int, default=0, metavar="N", help="synthetic cohorts from the key"
    )
    ap.add_argument("--x", choices=("injected", "served"), default="injected")
    ap.add_argument("--boot", type=int, default=BOOT_N)
    ap.add_argument("--sim-boot", type=int, default=300)
    ap.add_argument("--sim-audit-n", type=int, default=300)
    ap.add_argument(
        "--sim-raters", type=int, default=12, help="raters per simulated cohort (recommended 18)"
    )
    ap.add_argument("--seed", type=int, default=BOOT_SEED)
    ap.add_argument("--out-dir", default=str(STUDY))
    ap.add_argument(
        "--demo",
        type=int,
        default=0,
        metavar="N_RATERS",
        help="analyse N synthetic raters on a synthetic key",
    )
    args = ap.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
