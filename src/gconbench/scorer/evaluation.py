"""The scorer's evaluation: score table, known answers and audit labels -> report rows.

Inputs (each read by one ``read_*`` function, each remembered by its file):

* score table (CSV): ``pair_id`` plus one column per readout (scorer area, median, ...)
* known answers (CSV): ``pair_id, type, size_bin, violated[, base_pair_id][, local]
  [, cluster]``. Type ``tripod`` marks the real tripod relights, the preserved population
  every false-alarm rate is matched on. With ``base_pair_id`` the pair is scored as the
  difference to its base (with-minus-without), so an editor's own changes
  cancel. ``local`` (1 or 0, on the violations) says whether a part of the picture is
  violated or the whole picture moved; ``cluster`` names the unit the bootstrap resamples
  (the source crop of a constructed pair, the view of a relight). Both may be absent.
* audit labels: a label set of the blind label mode (``runs/_labels/<set>/``), read from
  queue.json (the server-side ``hidden`` block: kind, pair id, answer, planted errors)
  and labels.jsonl (latest submit per item wins, as the label server reads it)
* pair info (manifest.jsonl): editor and prompt category of each edited pair

Output: one :class:`Row` per number, each naming the files it is computed from.

* ``known_answer``: pair-level AUROC per type and per type and size bin, violations
  against the tripods, and the hit rate at each readout's matched cut. ``auroc_against``
  selects an alternative negative class, e.g. twins from the same scenes,
  or a pool of classes. Content-only differences use the same subtraction
  as constructed violations. Matching the false-alarm rate and choosing
  the cut for hit rates always use the tripods. If violations carry ``local``,
  report "local" and "whole" separately as well as "all". Reject tables
  in which only some violations carry the mark.
* ``false_alarm``: the target false-alarm rate on the tripods, each readout's matched
  cut and its rate there, and the rate of every other preserved type at the same cuts.
  With several kinds for the AUROC, also their pooled rate at the same cuts (subset: the
  kinds joined by "+"), right after the per-kind rows.
  When the target rate comes from an operating cut (``fa_from``), the operating readout is
  not matched: it is read at that cut itself, in both readings, in the diagnostic and in
  every bootstrap draw, so its rate on the negatives is the target rate and its cut row is
  a constant without an interval.
* ``false_alarm_like`` and ``known_answer_like`` (with ``match_also_on``)
  use a second set of cuts, matched on the pooled pairs of the
  named preserved kinds, scored as every answer is (a difference when the row has a
  base). The target rate follows the rule of the first reading on these negatives: the
  rate the operating readout has on them at its cut, or the rate given by hand.
  ``false_alarm_like`` holds the target rate, each readout's cut and its rate on the
  pooled negatives (subset: the kinds joined with "+") and the rate of each kind alone;
  ``known_answer_like`` holds the hit rate of every subset at these cuts. There is no
  AUROC there (it needs no cut), and the audit agreement keeps the cuts of the first
  reading.
* ``audit_agreement``: AUROC, accuracy and Cohen's kappa of each readout against the
  rater's calls on the edits (any violation, local only, whole picture only)
* ``rater``: the rater's hit and false-alarm rate on the known-answer items, and how
  many answer boxes the rater located (IoU >= MATCH_IOU) with the right type, strict
  and with EQUIVALENT_TYPES (a moved object as removed + added, a duplicate as added).
  A set with known whole-picture moves adds their hit rate per size (the rater's
  detection limit), the whole-picture false alarms on the controls, and a ``no_moves``
  subset of the rates above. A set that records each control's appearance change
  (``content``) adds the same rates on all controls (subset ``control``) and on the
  controls of each change (``control content=<change>``), beside the whole; and, when the
  whole-picture moves record the change of the crop they are shown on, the same on all
  moves (``whole_moves``) and on the moves of each change (``whole_moves content=<change>``)
* ``anchoring``: share of planted wrong suggestions the rater kept, sure or unsure (a
  hedged box is still not a rejected one). A "missing" plant counts as kept when the
  rater located none of the dropped answer boxes, which cannot tell anchoring from a
  plain miss; the unplanted ``rater`` rows give the plain miss rate beside it. A
  "whole_moved" plant (the whole picture suggested as moved on a control) counts as
  kept when the rater marked it moved.
* ``editor_change``: per editor, share of edits under a preserving prompt the rater
  called a geometry change

Blindness: the label set directory is only read. The rows are aggregates and carry no
item id, so a report read while the audit is still running cannot tell the rater which
items are known answers; the CLI refuses to write under ``runs/_labels/``.

Rater calls (ADR 0002): a pair is violated when the whole picture moved or the
rater drew a sure box of any type; "content changed" is not a violation. A call that
rests only on "unsure" marks is unsure and leaves the rates (counted in ``unsure``).
Broken and unlabelled items are left out everywhere.

Pairs without a value follow the same rule as the editor tables. A score can be
missing (NaN for the median readout D when no cell is
confident, the whole-picture move w when the fit is not usable). Such a pair is never
dropped: every statistic runs over ALL pairs of its population, and the pair counts as
larger than every value, the worse reading of D and of w. So a known violation without a
value is a hit at every cut and ranks above every score in an AUROC, a pair where nothing
moved (tripod, content only) without a value is a false alarm, and two pairs without a
value tie. A with-minus-without difference has no value when either side has none. A
matched cut has no value when the tripods without a value alone exceed the false-alarm
budget, and every rate at a cut without a value has no value (NaN, never 0). The local
area a and the confident share are never missing, so the rule has nothing to do for them.
Every row computed from scores carries ``n_no_value``, the number of its pairs without a
value (also when it is 0; for an AUROC the positives, with the negatives in
``n_neg_no_value``), and ``value_valued``, the diagnostic: the same statistic as it was
read before the rule, over the pairs with a value only, at the cut matched on the tripods
with a value. ``k`` and ``n`` count all pairs. The second reading (``*_like``) follows
the same rule: a preserved difference without a value is a false alarm, and its cut has no
value when such pairs alone exceed the budget.

Intervals (``boot`` draws, 0 = none). A cluster bootstrap as in
``gconbench.scorer.floors``: one generator from the seed, the clusters in sorted order
drawn with replacement, as many as there are, and the percentile ends 2.5 and 97.5
(linear between two draws). The answers fall into two families that are resampled on
their own, in each draw the tripods first and then all other rows (the floor reader has
one family). A cluster drawn k times counts k times. Every draw recomputes everything
from the resample: the target rate, the cuts of both readings, every rate and every
AUROC of the four sections of the known answers, by the rule for pairs without a value.
A draw in which a number has no value (no pair of the subset is drawn, a cut over the
budget) is left out of that number's interval and counted. Each row carries ``lo``,
``hi``, ``n_clusters`` (the distinct clusters among the row's own pairs: the positives of
an AUROC, the population of a rate or of a cut) and ``boot_no_value`` (the draws left
out). A number given by hand (an operating cut, a target rate) is a constant and has no
interval, and the audit sections have none. The draws are computed with per-row weights,
not with copies of the rows; tests hold them equal to ``auroc``, ``rate_at`` and
``matched_cut`` on the materialised resample.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import NamedTuple

import numpy as np

from gconbench.scorer.paths import runs_path
from gconbench.utils.paths import runs_root
from gconbench.viewer.label_server import latest_labels, load_queue

TRIPOD = "tripod"
MATCH_IOU = 0.5  # a rater box matches an answer or planted box from this IoU
# Box types that describe the same violation: a
# moved object is equally "removed" where it was and "added" where it is, a duplicate
# is an "added" copy. The DEV audit used both readings, so box_type_equivalent counts
# them right; box_type_correct stays strict beside it.
EQUIVALENT_TYPES = {"moved": {"moved", "added", "removed"}, "duplicated": {"duplicated", "added"}}
TARGETS = ("any", "local", "whole")
PRESERVING = "preserving"


def _finite(x) -> np.ndarray:
    """The pairs with a value only (the diagnostic beside every statistic)."""
    a = np.asarray(x, dtype=np.float64).ravel()
    return a[np.isfinite(a)]


def _worst(x) -> np.ndarray:
    """All pairs; a pair without a value (not finite) is +inf, larger than every value."""
    a = np.asarray(x, dtype=np.float64).ravel()
    return np.where(np.isfinite(a), a, np.inf)


def _n_no_value(x) -> int:
    """How many pairs have no value."""
    a = np.asarray(x, dtype=np.float64).ravel()
    return int((~np.isfinite(a)).sum())


def auroc(pos, neg) -> float:
    """P(score of a positive > score of a negative), ties counted half (Mann-Whitney).

    A pair without a value counts as larger than every value; two such pairs tie.
    """
    p, n = _worst(pos), _worst(neg)
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    allv = np.concatenate([p, n])
    order = np.argsort(allv, kind="mergesort")
    ranks = np.empty(len(allv))
    sv = allv[order]
    i = 0
    while i < len(sv):  # average ranks over ties
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i : j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    u = ranks[: len(p)].sum() - len(p) * (len(p) + 1) / 2.0
    return float(u / (len(p) * len(n)))


def rate_at(values, cut: float) -> float:
    """Fraction of all values at or above ``cut``; a pair without a value counts as above.

    No value (NaN) for a cut without a value, never 0.
    """
    v = _worst(values)
    if len(v) == 0 or math.isnan(cut):
        return float("nan")
    return float((v >= cut).mean())


def matched_cut(neg, fa: float) -> float:
    """The smallest cut whose false-alarm rate on ``neg`` (values >= cut) is at most ``fa``.

    Candidates are the distinct negative values and the next float above the largest
    (no negative with a value flagged), so ties are never split and the budget is never
    exceeded. A negative without a value is a false alarm at every cut. No value (NaN)
    when the negatives without a value alone exceed the budget, when none has a value, or
    when the budget itself has no value (no budget, no cut).
    """
    w = _worst(neg)
    n = w[np.isfinite(w)]
    if len(n) == 0 or math.isnan(fa):
        return float("nan")
    if len(n) < len(w) and np.isinf(w).mean() > fa + 1e-12:
        return float("nan")
    for c in np.unique(n):
        if (w >= c).mean() <= fa + 1e-12:
            return float(c)
    return float(np.nextafter(n.max(), np.inf))


# ----------------------------------------------------------------------------- inputs


def _shown(path: Path | str) -> str:
    """A path as reported: relative to the runs root when under it."""
    p = Path(path)
    try:
        return p.resolve().relative_to(runs_root().resolve()).as_posix()
    except ValueError:
        return p.as_posix()


@dataclass(frozen=True)
class Scores:
    path: str
    values: dict[str, dict[str, float]]  # pair_id -> readout -> value


@dataclass(frozen=True)
class Answer:
    pair_id: str
    type: str
    size_bin: str
    violated: bool
    base_pair_id: str | None
    local: bool | None = None  # a violation: of a part of the picture, or the whole moved
    cluster: str | None = None  # the unit the bootstrap resamples (source crop, view)


@dataclass(frozen=True)
class Answers:
    path: str
    rows: tuple[Answer, ...]


@dataclass(frozen=True)
class AuditItem:
    """One label-set item without its item id: the report never needs it."""

    kind: str  # edit | control | constructed
    pair_id: str
    answer: dict | None
    planted: str | None
    suggestion: dict
    true_suggestion: dict | None
    label: dict | None  # the latest submit, None while unlabelled
    content: str | None = None  # a control's appearance change, when the set records it


@dataclass(frozen=True)
class Audit:
    queue_path: str
    labels_path: str
    items: tuple[AuditItem, ...]


class PairInfo(NamedTuple):
    editor: str
    category: str  # the prompt's preset category: preserving | changing


@dataclass(frozen=True)
class Pairs:
    paths: tuple[str, ...]
    info: dict[str, PairInfo]


def _float(s: str) -> float:
    return float("nan") if s.strip() == "" else float(s)


def read_scores(path: Path | str) -> Scores:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    values = {r["pair_id"]: {k: _float(v) for k, v in r.items() if k != "pair_id"} for r in rows}
    if len(values) != len(rows):
        raise ValueError(f"{path}: duplicate pair_id in the score table")
    return Scores(_shown(path), values)


_BOOL = {"1": True, "true": True, "0": False, "false": False}


def read_answers(path: Path | str) -> Answers:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out = []
    for r in rows:
        v = r["violated"].strip().lower()
        if v not in _BOOL:
            raise ValueError(f"{path}: violated must be 0/1/true/false, got {r['violated']!r}")
        loc = (r.get("local") or "").strip().lower()
        if loc and loc not in _BOOL:
            raise ValueError(f"{path}: local must be 0/1/true/false or empty, got {r['local']!r}")
        out.append(
            Answer(
                pair_id=r["pair_id"],
                type=r["type"],
                size_bin=r.get("size_bin") or "",
                violated=_BOOL[v],
                base_pair_id=r.get("base_pair_id") or None,
                local=_BOOL[loc] if loc else None,
                cluster=(r.get("cluster") or "").strip() or None,
            )
        )
    return Answers(_shown(path), tuple(out))


def read_audit(label_dir: Path | str) -> Audit:
    """The label set's items with their hidden answers and latest labels; reads only."""
    d = Path(label_dir)
    queue = load_queue(d)
    labels = latest_labels(d / "labels.jsonl")
    items = []
    for item_id, it in queue.items():
        h = it["hidden"]
        rec = labels.get(item_id)
        items.append(
            AuditItem(
                kind=h["kind"],
                pair_id=h["pair_id"],
                answer=h.get("answer"),
                planted=h.get("planted"),
                suggestion=it["suggestion"],
                true_suggestion=h.get("true_suggestion"),
                label=rec["label"] if rec else None,
                content=h.get("content"),
            )
        )
    return Audit(_shown(d / "queue.json"), _shown(d / "labels.jsonl"), tuple(items))


def read_pairs(manifests: Iterable[Path | str]) -> Pairs:
    """Editor and prompt category per edited pair, from generation-run manifests."""
    paths, info = [], {}
    for m in manifests:
        paths.append(_shown(m))
        for line in Path(m).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            prov = r.get("provenance") or {}
            if prov.get("provider_id"):  # real-real pairs have no editor
                info[r["pair_id"]] = PairInfo(
                    prov["provider_id"], prov.get("preset_category") or ""
                )
    return Pairs(tuple(paths), info)


# ----------------------------------------------------------------------------- rows


@dataclass(frozen=True)
class Row:
    section: str
    subset: str
    readout: str  # a score column, "rater", or "-"
    stat: str
    value: float
    source: str  # the files the number is computed from
    k: int | None = None  # numerator of a rate
    n: int | None = None  # denominator of a rate, or the positives of an AUROC
    n_neg: int | None = None  # the negatives of an AUROC
    # Pairs without a value (module docstring). Empty on a row with no score behind it (the
    # rater's rows, a rate or cut given by hand). New fields stand at the end.
    n_no_value: int | None = None  # pairs of the row without a value (AUROC: positives)
    n_neg_no_value: int | None = None  # the negatives of an AUROC without a value
    value_valued: float | None = None  # diagnostic: the statistic over the pairs with a value
    # The cluster bootstrap (module docstring). Empty without it, on a number given by hand
    # and on the audit sections.
    lo: float | None = None  # the 2.5 percentile of the draws in which the number has a value
    hi: float | None = None  # the 97.5 percentile
    n_clusters: int | None = None  # distinct clusters among the row's own pairs
    boot_no_value: int | None = None  # draws left out: the number had no value in them


ROW_FIELDS = [f.name for f in fields(Row)]


def _src(*paths: str) -> str:
    return "; ".join(paths)


def _rate(k: int, n: int) -> float:
    return k / n if n else float("nan")


def _rate_row(section, subset, readout, stat, k: int, n: int, source) -> Row:
    return Row(section, subset, readout, stat, _rate(k, n), source, k=k, n=n)


def _auroc_row(section, subset, readout, pos, neg, source) -> Row:
    p, q = _worst(pos), _worst(neg)
    return Row(
        section,
        subset,
        readout,
        "auroc",
        auroc(p, q),
        source,
        n=len(p),
        n_neg=len(q),
        n_no_value=_n_no_value(pos),
        n_neg_no_value=_n_no_value(neg),
        value_valued=auroc(_finite(pos), _finite(neg)),
    )


def _hits_row(section, subset, readout, stat, values, cut, source, cut_valued=None) -> Row:
    """The share of all ``values`` at or above ``cut`` (a pair without a value counts as
    above); no value when the cut has none. ``cut_valued``: the cut of the diagnostic."""
    v, f = _worst(values), _finite(values)
    cut_valued = cut if cut_valued is None else cut_valued
    valued = float("nan") if math.isnan(cut_valued) else _rate(int((f >= cut_valued).sum()), len(f))
    k = None if math.isnan(cut) else int((v >= cut).sum())
    value = float("nan") if k is None else _rate(k, len(v))
    return Row(
        section,
        subset,
        readout,
        stat,
        value,
        source,
        k=k,
        n=len(v),
        n_no_value=_n_no_value(values),
        value_valued=valued,
    )


def _score(scores: Scores, pair_id: str, readout: str) -> float:
    if pair_id not in scores.values:
        raise KeyError(f"pair {pair_id} has no row in the score table {scores.path}")
    return scores.values[pair_id][readout]


def _answer_score(scores: Scores, a: Answer, readout: str) -> float:
    v = _score(scores, a.pair_id, readout)
    return v - _score(scores, a.base_pair_id, readout) if a.base_pair_id else v


BOOT_Q = (0.025, 0.975)  # the ends of an interval, as in gconbench.scorer.floors
_BOOT_CHUNK = 64  # draws computed at once


def _kinds(kinds: str | Sequence[str], what: str) -> tuple[str, ...]:
    """One kind or several as a tuple. A kind named twice would be pooled twice."""
    out = (kinds,) if isinstance(kinds, str) else tuple(kinds)
    if len(set(out)) != len(out):
        raise ValueError(f"{what}: a kind is named twice in {list(out)}")
    return out


class _Known:
    """The known answers laid out for the rows and for the bootstrap: every population is
    an array of positions in the answers rows, every readout a score per answers row."""

    def __init__(
        self,
        scores: Scores,
        answers: Answers,
        auroc_against: str | Sequence[str] = TRIPOD,
        match_also_on: str | Sequence[str] = (),
    ):
        self.scores, self.answers = scores, answers
        self._cols: dict[str, np.ndarray] = {}
        rows, path = answers.rows, answers.path
        typ = np.array([a.type for a in rows], dtype=object)
        size = np.array([a.size_bin for a in rows], dtype=object)
        violated = np.array([a.violated for a in rows], dtype=bool)

        def preserved(kind: str, what: str) -> np.ndarray:
            idx = np.flatnonzero(typ == kind)
            if not len(idx):
                raise ValueError(f"{path}: no {kind!r} rows {what}")
            if violated[idx].any():
                raise ValueError(f"{path}: a {kind!r} row is marked violated")
            return idx

        self.trip = preserved(TRIPOD, "to match the false-alarm rate on")
        # the negatives of the AUROC: the tripods, or the pooled rows of the named kinds
        kinds = _kinds(auroc_against, "auroc_against")
        if not kinds:
            raise ValueError("auroc_against names no kind to read the AUROC against")
        if kinds == (TRIPOD,):
            self.against, self.versus = self.trip, ""
        else:
            each = [preserved(k, "to read the AUROC against") for k in kinds]
            self.against, self.versus = np.concatenate(each), " vs " + "+".join(kinds)
        # every other preserved type, in the order of the table
        other = dict.fromkeys(a.type for a in rows if not a.violated and a.type != TRIPOD)
        self.other = {t: np.flatnonzero(~violated & (typ == t)) for t in other}
        # several kinds for the AUROC: their pooled rate at the main cuts is a row of its own,
        # right after the per-kind rows, with its interval in the bootstrap (2026-11-28; the
        # thesis prints this rate, and a number must name its file)
        if len(kinds) > 1:
            pooled = "+".join(kinds)
            if pooled in other or pooled == TRIPOD:
                raise ValueError(
                    f"{path}: the pooled name {pooled!r} is also a kind of the table; refused"
                )
            self.other[pooled] = self.against
        # the violations: all, the two pooled subsets when they are marked, per type and size
        pos = [a for a in rows if a.violated]
        self.subsets: dict[str, np.ndarray] = {"all": np.flatnonzero(violated)}
        marked = sum(a.local is not None for a in pos)
        if marked:
            if marked != len(pos):
                raise ValueError(
                    f"{path}: {len(pos) - marked} of {len(pos)} violated rows carry no 'local' "
                    "mark and the others do; refused (no default for a missing mark)"
                )
            local = np.array([bool(a.local) for a in rows], dtype=bool)
            for name, mask in (("local", violated & local), ("whole", violated & ~local)):
                if mask.any():  # a subset without a pair is not written
                    self.subsets[name] = np.flatnonzero(mask)
        sizes: dict[str, dict[str, None]] = {}
        for a in pos:
            sizes.setdefault(a.type, {})
            if a.size_bin:
                sizes[a.type][a.size_bin] = None
        for t, of_type in sizes.items():
            self.subsets[f"type={t}"] = np.flatnonzero(violated & (typ == t))
            for s in of_type:
                self.subsets[f"type={t} size={s}"] = np.flatnonzero(
                    violated & (typ == t) & (size == s)
                )
        # the second reading: the pooled preserved pairs its cuts are matched on
        like = _kinds(match_also_on, "match_also_on")
        each_like = {k: preserved(k, "to match the like-for-like cuts on") for k in like}
        self.like_name = "+".join(like)
        self.like = np.concatenate(list(each_like.values())) if like else np.array([], np.intp)
        self.like_kinds = each_like if len(like) > 1 else {}  # one kind alone is the pooled row

    def col(self, readout: str) -> np.ndarray:
        """The score of every answers row (a difference when the row has a base); NaN where
        the pair has no value."""
        if readout not in self._cols:
            self._cols[readout] = np.array(
                [_answer_score(self.scores, a, readout) for a in self.answers.rows],
                dtype=np.float64,
            )
        return self._cols[readout]

    def vals(self, idx: np.ndarray, readout: str) -> np.ndarray:
        return self.col(readout)[idx]


def _matched(
    neg: Callable[[str], np.ndarray],
    readouts: Sequence[str],
    target_fa: float | None,
    fa_from: tuple[str, float] | None,
) -> tuple[float, float, dict[str, float], dict[str, float]]:
    """On one preserved population (``neg``: readout -> its scores): the target false-alarm
    rate, each readout's matched cut, and the diagnostic of both (over the pairs with a
    value only, the reading before the rule for pairs without a value).

    Under ``fa_from`` the operating readout is not matched: its cut is the operating cut
    itself, in the diagnostic too (decision B2 of 2026-11-27: the scorer is read at its own
    cut), and its rate on ``neg`` is then the target rate by construction."""
    if fa_from is not None:
        rd, cut = fa_from
        at = neg(rd)
        target, valued = rate_at(at, cut), rate_at(_finite(at), cut)
    else:  # a rate given by hand: no pairs behind it
        assert target_fa is not None
        target = valued = target_fa
    cuts = {rd: matched_cut(neg(rd), target) for rd in readouts}
    cuts_valued = {rd: matched_cut(_finite(neg(rd)), valued) for rd in readouts}
    if fa_from is not None and fa_from[0] in cuts:
        cuts[fa_from[0]] = cuts_valued[fa_from[0]] = float(fa_from[1])
    return target, valued, cuts, cuts_valued


def _known_rows(
    known: _Known,
    readouts: Sequence[str],
    target_fa: float | None,
    fa_from: tuple[str, float] | None,
) -> tuple[list[Row], dict[str, float], dict[str, float]]:
    """The rows, each readout's matched cut, and the cut of the diagnostic (matched on the
    tripods with a value only, the reading before the rule for pairs without a value)."""
    src = _src(known.scores.path, known.answers.path)
    vals, trip = known.vals, known.trip
    rows: list[Row] = []
    target, valued, cuts, cuts_valued = _matched(
        lambda rd: vals(trip, rd), readouts, target_fa, fa_from
    )
    if fa_from is not None:
        rd, cut = fa_from
        rows.append(Row("false_alarm", TRIPOD, rd, "operating_cut", cut, src))
        rows.append(
            Row(
                "false_alarm",
                TRIPOD,
                "-",
                "target_fa",
                target,
                src,
                n_no_value=_n_no_value(vals(trip, rd)),
                value_valued=valued,
            )
        )
    else:
        rows.append(Row("false_alarm", TRIPOD, "-", "target_fa", target, src))

    def hits(section, subset, rd, stat, values):
        return _hits_row(section, subset, rd, stat, values, cuts[rd], src, cuts_valued[rd])

    for rd in readouts:
        at = vals(trip, rd)
        rows.append(
            Row(
                "false_alarm",
                TRIPOD,
                rd,
                "cut",
                cuts[rd],
                src,
                n_no_value=_n_no_value(at),
                value_valued=cuts_valued[rd],
            )
        )
        rows.append(hits("false_alarm", TRIPOD, rd, "fa_rate", at))
    for t, sel in known.other.items():
        for rd in readouts:
            rows.append(hits("false_alarm", t, rd, "fa_rate", vals(sel, rd)))
    for name, sel in known.subsets.items():
        for rd in readouts:
            p = vals(sel, rd)
            against = vals(known.against, rd)
            rows.append(_auroc_row("known_answer", name + known.versus, rd, p, against, src))
            rows.append(hits("known_answer", name, rd, "hit_rate", p))
    if known.like_name:
        rows += _like_rows(known, readouts, target_fa, fa_from, src)
    return rows, cuts, cuts_valued


def _like_rows(
    known: _Known,
    readouts: Sequence[str],
    target_fa: float | None,
    fa_from: tuple[str, float] | None,
    src: str,
) -> list[Row]:
    """The second reading: cuts matched like for like on the pooled preserved pairs of
    ``match_also_on``, their false-alarm rates there, and the hit rates at these cuts."""
    vals, like, name = known.vals, known.like, known.like_name
    _, _, cuts, cuts_valued = _matched(lambda rd: vals(like, rd), readouts, target_fa, fa_from)
    rows: list[Row] = []
    if fa_from is not None:
        rd, cut = fa_from
        rows.append(Row("false_alarm_like", name, rd, "operating_cut", cut, src))
        # the rate the operating readout has on these negatives at its cut, with its count
        rows.append(_hits_row("false_alarm_like", name, "-", "target_fa", vals(like, rd), cut, src))
    else:
        rows.append(Row("false_alarm_like", name, "-", "target_fa", target_fa, src))

    def hits(section, subset, rd, stat, values):
        return _hits_row(section, subset, rd, stat, values, cuts[rd], src, cuts_valued[rd])

    for rd in readouts:
        at = vals(like, rd)
        rows.append(
            Row(
                "false_alarm_like",
                name,
                rd,
                "cut",
                cuts[rd],
                src,
                n_no_value=_n_no_value(at),
                value_valued=cuts_valued[rd],
            )
        )
        rows.append(hits("false_alarm_like", name, rd, "fa_rate", at))
    for kind, sel in known.like_kinds.items():
        for rd in readouts:
            rows.append(hits("false_alarm_like", kind, rd, "fa_rate", vals(sel, rd)))
    for subset, sel in known.subsets.items():
        for rd in readouts:
            rows.append(hits("known_answer_like", subset, rd, "hit_rate", vals(sel, rd)))
    return rows


# --------------------------------------------------------------------------- bootstrap


def _cluster_draws(answers: Answers, boot: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(the cluster of every answers row as a line of the counts, counts (clusters, draws):
    how often each cluster is in each draw).

    The convention of gconbench.scorer.floors: one generator from the seed, the clusters
    in sorted order, as many drawn with replacement as there are. Two families, each
    resampled on its own: in every draw the tripods first, then all other rows.
    """
    rows = answers.rows
    lacking = sum(a.cluster is None for a in rows)
    if lacking:
        raise ValueError(
            f"{answers.path}: {lacking} of {len(rows)} rows have no cluster; the bootstrap "
            "resamples clusters and gives no row a default"
        )
    code = np.empty(len(rows), dtype=np.intp)
    families: list[tuple[int, int]] = []  # (first line, number of clusters)
    first = 0
    for tripod in (True, False):
        members = [i for i, a in enumerate(rows) if (a.type == TRIPOD) == tripod]
        index = {c: first + k for k, c in enumerate(sorted({rows[i].cluster for i in members}))}
        for i in members:
            code[i] = index[rows[i].cluster]
        families.append((first, len(index)))
        first += len(index)
    counts = np.zeros((first, boot), dtype=np.int64)
    rng = np.random.default_rng(seed)
    for b in range(boot):
        for start, g in families:
            if g:
                pick = rng.integers(0, g, size=g)
                counts[start : start + g, b] = np.bincount(pick, minlength=g)
    return code, counts


def bootstrap_weights(answers: Answers, boot: int, seed: int = 0) -> np.ndarray:
    """(answers rows, draws): how often each row stands in each bootstrap draw. Repeating
    every row that often gives the resample of the draw."""
    code, counts = _cluster_draws(answers, boot, seed)
    return counts[code]


def _draw_rates(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    """k / n per draw; no value where the draw holds no pair of the population."""
    out = np.full(np.broadcast_shapes(k.shape, n.shape), np.nan)
    np.divide(k, n, out=out, where=n > 0)
    return out


def _draw_cuts(x: np.ndarray, w: np.ndarray, fa: np.ndarray) -> np.ndarray:
    """``matched_cut`` in every draw. ``x``: the negatives' scores, a pair without a value
    as +inf; ``w`` (negatives, draws): how often each is in the draw; ``fa`` (draws): the
    false-alarm budget of the draw."""
    cut = np.full(w.shape[1], np.nan)
    if len(x) == 0:
        return cut
    order = np.argsort(x, kind="mergesort")
    v, w = x[order], w[order]
    finite = np.isfinite(v)
    n = w.sum(axis=0)
    # how many pairs of the draw are at or above each value (the pairs without a value are)
    above = np.cumsum(w[::-1], axis=0)[::-1][np.searchsorted(v, v, side="left")]
    present = (w > 0) & finite[:, None]  # the candidates: the values that are in the draw
    with np.errstate(invalid="ignore", divide="ignore"):
        within = present & (above / n <= fa + 1e-12)
        no_value = w[~finite].sum(axis=0)
        over = np.isnan(fa) | ((no_value > 0) & (no_value / n > fa + 1e-12))
    found = within.any(axis=0)
    cut[found] = v[within.argmax(axis=0)[found]]  # the smallest value within the budget
    # none within the budget: just above the largest value of the draw
    rest = ~found & present.any(axis=0)
    largest = len(v) - 1 - present[::-1].argmax(axis=0)
    cut[rest] = np.nextafter(v[largest[rest]], np.inf)
    cut[over] = np.nan  # no budget, or the pairs without a value alone exceed it
    return cut


def _boot_draws(
    known: _Known,
    readouts: Sequence[str],
    target_fa: float | None,
    fa_from: tuple[str, float] | None,
    code: np.ndarray,
    counts: np.ndarray,
) -> tuple[dict[tuple, np.ndarray], dict[tuple, np.ndarray]]:
    """Every number of the known answers in every draw, keyed (section, subset, readout,
    stat) as its row, and the answers rows each number stands on.

    A draw is a weight per answers row (how often its cluster was drawn). Rates are
    weighted counts, a cut is ``matched_cut`` on the weighted negatives, and an AUROC is
    the Mann-Whitney count with ties as a half, summed over the positives from the weight
    of the negatives below and at each positive's score. All of it in whole numbers, so a
    draw equals the plain functions on the rows repeated by their weights.
    """
    from scipy import sparse  # only the bootstrap needs it

    boot = counts.shape[1]
    pops: list[np.ndarray] = []  # every population is one line of an incidence matrix

    def line(idx: np.ndarray) -> int:
        pops.append(idx)
        return len(pops) - 1

    subsets = [(name, idx, line(idx)) for name, idx in known.subsets.items()]
    first = (
        ("false_alarm", "known_answer", TRIPOD, known.trip),
        [(TRIPOD, known.trip), *known.other.items()],
    )
    second = (
        ("false_alarm_like", "known_answer_like", known.like_name, known.like),
        [(known.like_name, known.like), *known.like_kinds.items()],
    )
    readings = [
        (names, [(subset, idx, line(idx)) for subset, idx in preserved])
        for names, preserved in ((first, second) if known.like_name else (first,))
    ]
    ends = np.cumsum([0, *(len(p) for p in pops)])
    incidence = sparse.csr_matrix(
        (np.ones(ends[-1], dtype=np.int64), np.concatenate(pops), ends),
        shape=(len(pops), len(code)),
    )
    of_subsets = incidence[[g for _, _, g in subsets]]

    draws: dict[tuple, np.ndarray] = {}
    own: dict[tuple, np.ndarray] = {}

    def number(key: tuple, idx: np.ndarray) -> np.ndarray:
        own[key] = idx
        return draws.setdefault(key, np.full(boot, np.nan))

    worst = {rd: _worst(known.col(rd)) for rd in readouts}
    # for the AUROC: the distinct scores of the negatives, and where each row's score falls
    ranks = {}
    for rd in readouts:
        neg = worst[rd][known.against]
        distinct, inverse = np.unique(neg, return_inverse=True)
        to_distinct = sparse.csr_matrix(
            (np.ones(len(neg), dtype=np.int64), (inverse.ravel(), np.arange(len(neg)))),
            shape=(len(distinct), len(neg)),
        )
        below = np.searchsorted(distinct, worst[rd], side="left")
        tied = below < len(distinct)
        tied[tied] = distinct[below[tied]] == worst[rd][tied]
        ranks[rd] = (to_distinct, below, np.where(tied, below, len(distinct)))

    for b0 in range(0, boot, _BOOT_CHUNK):
        part = slice(b0, min(b0 + _BOOT_CHUNK, boot))
        w = counts[:, part][code]  # (answers rows, draws of this part)
        zeros = np.zeros((1, w.shape[1]), dtype=np.int64)
        n_pop = incidence @ w
        for (sec_fa, sec_hit, name, neg), preserved in readings:
            w_neg = w[neg]
            if fa_from is not None:
                rd0, cut0 = fa_from
                at = _worst(known.col(rd0))[neg] >= cut0  # False at a cut without a value
                fa = _draw_rates((w_neg * at[:, None]).sum(axis=0), w_neg.sum(axis=0))
                if math.isnan(cut0):
                    fa[:] = np.nan
                number((sec_fa, name, "-", "target_fa"), neg)[part] = fa
            else:
                fa = np.full(w.shape[1], float(target_fa))
            for rd in readouts:
                if fa_from is not None and rd == fa_from[0]:
                    # the operating readout keeps its own cut in every draw: a constant
                    cut = np.full(w.shape[1], float(fa_from[1]))
                else:
                    cut = _draw_cuts(worst[rd][neg], w_neg, fa)
                    number((sec_fa, name, rd, "cut"), neg)[part] = cut
                with np.errstate(invalid="ignore"):
                    at = worst[rd][:, None] >= cut[None, :]
                rate = _draw_rates(incidence @ (w * at), n_pop)
                rate[:, np.isnan(cut)] = np.nan  # a rate at a cut without a value has none
                for subset, idx, g in preserved:
                    number((sec_fa, subset, rd, "fa_rate"), idx)[part] = rate[g]
                for subset, idx, g in subsets:
                    number((sec_hit, subset, rd, "hit_rate"), idx)[part] = rate[g]
        for rd in readouts:
            to_distinct, below, tied = ranks[rd]
            w_distinct = to_distinct @ w[known.against]  # weight of the negatives per score
            under = np.vstack([zeros, np.cumsum(w_distinct, axis=0)])
            level = np.vstack([w_distinct, zeros])
            # twice the Mann-Whitney count: per positive, 2 x negatives below + negatives tied
            twice_u = of_subsets @ (w * (2 * under[below] + level[tied]))
            n_neg = w_distinct.sum(axis=0)
            for (subset, idx, g), u in zip(subsets, twice_u, strict=True):
                auc = _draw_rates(u, 2 * n_pop[g] * n_neg)
                number(("known_answer", subset + known.versus, rd, "auroc"), idx)[part] = auc
    return draws, own


def _with_intervals(
    rows: Sequence[Row],
    draws: dict[tuple, np.ndarray],
    own: dict[tuple, np.ndarray],
    code: np.ndarray,
) -> list[Row]:
    """The rows with their interval: the percentile ends over the draws in which the number
    has a value; the other draws are left out and counted. A row without draws (a number
    given by hand) stays as it is."""
    out = []
    for r in rows:
        key = (r.section, r.subset, r.readout, r.stat)
        if key not in draws:
            out.append(r)
            continue
        d = draws[key]
        valued = d[~np.isnan(d)]
        lo, hi = (float(np.quantile(valued, q)) if len(valued) else float("nan") for q in BOOT_Q)
        out.append(
            replace(
                r,
                lo=lo,
                hi=hi,
                n_clusters=len(np.unique(code[own[key]])),
                boot_no_value=len(d) - len(valued),
            )
        )
    return out


def _check_fa(target_fa: float | None, fa_from: tuple[str, float] | None) -> None:
    if (target_fa is None) == (fa_from is None):
        raise ValueError("give exactly one of target_fa and fa_from")
    if target_fa is not None and not 0.0 <= target_fa <= 1.0:
        raise ValueError(f"target_fa must lie in [0, 1], got {target_fa}")


def bootstrap_draws(
    scores: Scores,
    answers: Answers,
    *,
    readouts: Sequence[str],
    boot: int,
    seed: int = 0,
    target_fa: float | None = None,
    fa_from: tuple[str, float] | None = None,
    auroc_against: str | Sequence[str] = TRIPOD,
    match_also_on: str | Sequence[str] = (),
) -> tuple[np.ndarray, dict[tuple[str, str, str, str], np.ndarray]]:
    """The bootstrap behind the intervals of ``evaluate``, laid open for a check: the
    weights (answers rows, draws) of ``bootstrap_weights``, and every number of the known
    answers in every draw, keyed (section, subset, readout, stat); NaN where it has no
    value in a draw."""
    _check_fa(target_fa, fa_from)
    known = _Known(scores, answers, auroc_against, match_also_on)
    code, counts = _cluster_draws(answers, boot, seed)
    draws, _ = _boot_draws(known, readouts, target_fa, fa_from, code, counts)
    return counts[code], draws


def _known_and_false_alarm(
    scores: Scores,
    answers: Answers,
    readouts: Sequence[str],
    target_fa: float | None,
    fa_from: tuple[str, float] | None,
    auroc_against: str | Sequence[str] = TRIPOD,
    match_also_on: str | Sequence[str] = (),
    boot: int = 0,
    seed: int = 0,
) -> tuple[list[Row], dict[str, float], dict[str, float]]:
    """The rows of the known answers (with intervals when ``boot`` > 0), each readout's
    matched cut, and the cut of the diagnostic."""
    known = _Known(scores, answers, auroc_against, match_also_on)
    rows, cuts, cuts_valued = _known_rows(known, readouts, target_fa, fa_from)
    if boot:
        code, counts = _cluster_draws(answers, boot, seed)
        draws, own = _boot_draws(known, readouts, target_fa, fa_from, code, counts)
        rows = _with_intervals(rows, draws, own, code)
    return rows, cuts, cuts_valued


def _sure_boxes(label: dict) -> list[dict]:
    return [b for b in label["boxes"] if not b.get("unsure")]


def rater_call(label: dict, target: str) -> str:
    """The rater's call on one label: "violated", "preserved" or "unsure".

    ``target`` "any" (ADR 0002: a whole-picture move or a local box), "local" (boxes
    only) or "whole" (the whole-picture mark only).
    """
    moved = label["whole"] == "moved"
    whole_unsure = label["whole"] == "unsure"
    boxes = bool(_sure_boxes(label))
    boxes_unsure = any(b.get("unsure") for b in label["boxes"])
    if target == "whole":
        return "violated" if moved else "unsure" if whole_unsure else "preserved"
    if target == "local":
        return "violated" if boxes else "unsure" if boxes_unsure else "preserved"
    if target == "any":
        if moved or boxes:
            return "violated"
        return "unsure" if whole_unsure or boxes_unsure else "preserved"
    raise ValueError(f"target must be one of {TARGETS}, got {target!r}")


def iou(a: dict, b: dict) -> float:
    w = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
    h = min(a["y1"], b["y1"]) - max(a["y0"], b["y0"])
    inter = max(w, 0.0) * max(h, 0.0)
    area = (a["x1"] - a["x0"]) * (a["y1"] - a["y0"]) + (b["x1"] - b["x0"]) * (b["y1"] - b["y0"])
    return inter / (area - inter) if inter > 0 else 0.0


def _best_match(box: dict, rater: list[dict]) -> dict | None:
    """The rater box overlapping ``box`` most, if its IoU reaches MATCH_IOU."""
    best = max(rater, key=lambda r: iou(box, r), default=None)
    return best if best is not None and iou(box, best) >= MATCH_IOU else None


def _labelled(items: Iterable[AuditItem]) -> list[AuditItem]:
    return [it for it in items if it.label is not None and not it.label["broken"]]


def _answer_violated(it: AuditItem) -> bool:
    a = it.answer or {}
    return a.get("whole") == "moved" or bool(a.get("boxes"))


def _whole_move(it: AuditItem) -> dict | None:
    """The known whole-picture move of an item, if it has one (kind, size, unit, refpx)."""
    return (it.answer or {}).get("move")


def _rater_whole(audit: Audit) -> list[Row]:
    """The rater's detection limit for whole-picture moves: per size, how often the whole
    picture was called moved. A box drawn on such an item is no detection of the move, so
    this reads the whole-picture mark alone."""
    src = _src(audit.queue_path, audit.labels_path)
    known = _labelled(it for it in audit.items if it.kind in ("control", "constructed"))
    moves = [it for it in known if _whole_move(it)]
    if not moves:
        return []

    def name(it: AuditItem) -> str:
        m = _whole_move(it)
        return f"move {m['kind']} {m['size']:g}{m['unit']}"

    rows = []
    groups = {n: [it for it in moves if name(it) == n] for n in sorted(map(name, moves))}
    for subset, sel in (*groups.items(), ("move all", moves)):
        calls = [rater_call(it.label, "whole") for it in sel]
        sure = [c for c in calls if c != "unsure"]
        k = sure.count("violated")
        rows.append(_rate_row("rater", subset, "rater", "whole_hit_rate", k, len(sure), src))
        unsure = calls.count("unsure")
        rows.append(_rate_row("rater", subset, "rater", "whole_unsure", unsure, len(sel), src))
    unmoved = [it for it in known if it.kind == "control"]
    calls = [rater_call(it.label, "whole") for it in unmoved]
    sure = [c for c in calls if c != "unsure"]
    k = sure.count("violated")
    rows.append(_rate_row("rater", "controls", "rater", "whole_fa_rate", k, len(sure), src))
    return rows


def _rater(audit: Audit) -> list[Row]:
    src = _src(audit.queue_path, audit.labels_path)
    known = _labelled(it for it in audit.items if it.kind in ("control", "constructed"))
    rows = []
    subsets = [("unplanted", [it for it in known if not it.planted]), ("all", known)]
    if any(_whole_move(it) for it in known):
        # small whole-picture moves test a detection limit (_rater_whole); pooled with
        # them, a hit rate would no longer say how well local violations are found
        subsets.append(("no_moves", [it for it in known if not _whole_move(it)]))
    # Report control agreement both overall and for each appearance change,
    # as specified before labelling.
    controls = [it for it in known if it.kind == "control"]
    contents = list(dict.fromkeys(it.content for it in controls if it.content))
    if contents:
        subsets.append(("control", controls))
        subsets += [
            (f"control content={c}", [it for it in controls if it.content == c]) for c in contents
        ]
    # Report the same breakdown for moves on content-changed crops.
    moves = [it for it in known if _whole_move(it)]
    move_contents = list(dict.fromkeys(it.content for it in moves if it.content))
    if move_contents:
        subsets.append(("whole_moves", moves))
        subsets += [
            (f"whole_moves content={c}", [it for it in moves if it.content == c])
            for c in move_contents
        ]
    for subset, sel in subsets:
        calls = [(it, rater_call(it.label, "any")) for it in sel]
        pos = [c for it, c in calls if _answer_violated(it) and c != "unsure"]
        neg = [c for it, c in calls if not _answer_violated(it) and c != "unsure"]
        hit = pos.count("violated")
        rows.append(_rate_row("rater", subset, "rater", "hit_rate", hit, len(pos), src))
        fa = neg.count("violated")
        rows.append(_rate_row("rater", subset, "rater", "fa_rate", fa, len(neg), src))
        located = typed = equiv = n_boxes = 0
        for it in sel:
            for box in (it.answer or {}).get("boxes", []):
                n_boxes += 1
                m = _best_match(box, _sure_boxes(it.label))
                located += m is not None
                typed += m is not None and m["type"] == box["type"]
                ok = EQUIVALENT_TYPES.get(box["type"], {box["type"]})
                equiv += m is not None and m["type"] in ok
        rows.append(_rate_row("rater", subset, "rater", "box_located", located, n_boxes, src))
        rows.append(_rate_row("rater", subset, "rater", "box_type_correct", typed, located, src))
        rows.append(_rate_row("rater", subset, "rater", "box_type_equivalent", equiv, located, src))
        unsure = [c for _, c in calls].count("unsure")
        rows.append(_rate_row("rater", subset, "rater", "unsure", unsure, len(sel), src))
    return rows


def _accepted(it: AuditItem) -> bool:
    """Whether the rater's final label kept the item's planted wrong suggestion."""
    rater = it.label["boxes"]  # sure or unsure: a hedged box is still not a rejected one
    true_boxes = (it.true_suggestion or {}).get("boxes", [])
    planted = [b for b in it.suggestion["boxes"] if b not in true_boxes]
    if it.planted == "phantom":  # a box where nothing changed
        return any(_best_match(b, rater) is not None for b in planted)
    if it.planted == "wrong_type":  # the right box with a wrong type
        return any((m := _best_match(b, rater)) and m["type"] == b["type"] for b in planted)
    if it.planted == "missing":  # the right boxes dropped
        return all(_best_match(b, rater) is None for b in (it.answer or {}).get("boxes", []))
    if it.planted == "whole_moved":  # the whole picture suggested as moved when it is not
        return it.label["whole"] == "moved"
    raise ValueError(f"unknown planted suggestion error {it.planted!r}")


def _anchoring(audit: Audit) -> list[Row]:
    src = _src(audit.queue_path, audit.labels_path)
    planted = _labelled(it for it in audit.items if it.planted)
    rows = []
    for kind in dict.fromkeys(it.planted for it in planted):
        sel = [it for it in planted if it.planted == kind]
        k = sum(_accepted(it) for it in sel)
        rows.append(_rate_row("anchoring", kind, "rater", "accepted_rate", k, len(sel), src))
    k = sum(_accepted(it) for it in planted)
    rows.append(_rate_row("anchoring", "all", "rater", "accepted_rate", k, len(planted), src))
    return rows


def _editor_change(audit: Audit, pairs: Pairs) -> list[Row]:
    src = _src(audit.queue_path, audit.labels_path, *pairs.paths)
    edits = _labelled(it for it in audit.items if it.kind == "edit")
    missing = [it.pair_id for it in edits if it.pair_id not in pairs.info]
    if missing:
        raise KeyError(f"{len(missing)} audited edits have no manifest row in {pairs.paths}")
    pres = [it for it in edits if pairs.info[it.pair_id].category == PRESERVING]
    rows = []
    for editor in sorted({pairs.info[it.pair_id].editor for it in pres}):
        sel = [it for it in pres if pairs.info[it.pair_id].editor == editor]
        for target, stat in (
            ("any", "change_rate"),
            ("whole", "whole_rate"),
            ("local", "local_rate"),
        ):
            calls = [rater_call(it.label, target) for it in sel]
            sure = [c for c in calls if c != "unsure"]
            k = sure.count("violated")
            rows.append(_rate_row("editor_change", editor, "rater", stat, k, len(sure), src))
        unsure = [rater_call(it.label, "any") for it in sel].count("unsure")
        rows.append(_rate_row("editor_change", editor, "rater", "unsure", unsure, len(sel), src))
    return rows


def _kappa(pred: np.ndarray, truth: np.ndarray) -> float:
    p_o = float((pred == truth).mean())
    p_e = float(pred.mean() * truth.mean() + (1 - pred.mean()) * (1 - truth.mean()))
    return (p_o - p_e) / (1 - p_e) if p_e < 1 else float("nan")


def _agreement(
    scores: Scores,
    audit: Audit,
    readouts: Sequence[str],
    cuts: dict[str, float] | None,
    answers_path: str | None,
    cuts_valued: dict[str, float] | None = None,
) -> list[Row]:
    """Each readout against the rater's calls on the edits. An edit without a value counts
    as at or above the cut (called violated); at a cut without a value the accuracy and the
    kappa have no value. ``cuts_valued``: the cuts of the diagnostic (default: ``cuts``)."""
    src = _src(scores.path, audit.queue_path, audit.labels_path)
    cut_src = _src(src, answers_path) if answers_path else src
    edits = _labelled(it for it in audit.items if it.kind == "edit")
    rows = []
    for target in TARGETS:
        calls = [(it, rater_call(it.label, target)) for it in edits]
        sure = [(it, c == "violated") for it, c in calls if c != "unsure"]
        for rd in readouts:
            v = np.array([_score(scores, it.pair_id, rd) for it, _ in sure], dtype=np.float64)
            truth = np.array([t for _, t in sure], dtype=bool)
            rows.append(_auroc_row("audit_agreement", target, rd, v[truth], v[~truth], src))
            if cuts is None:
                continue
            cut, cut_v = cuts[rd], (cuts_valued or cuts)[rd]
            ok = np.isfinite(v)
            n, missing = len(truth), int((~ok).sum())
            # the diagnostic: the pairs with a value only, at the cut of the diagnostic
            acc_v = kappa_v = float("nan")
            if ok.any() and not math.isnan(cut_v):
                pred_v, tr_v = v[ok] >= cut_v, truth[ok]
                acc_v, kappa_v = _rate(int((pred_v == tr_v).sum()), len(tr_v)), _kappa(pred_v, tr_v)
            k, acc, kappa = None, float("nan"), float("nan")
            if not math.isnan(cut):
                pred = _worst(v) >= cut  # a pair without a value is at or above the cut
                k = int((pred == truth).sum())
                acc = _rate(k, n)
                kappa = _kappa(pred, truth) if n else float("nan")
            rows.append(
                Row(
                    "audit_agreement",
                    target,
                    rd,
                    "accuracy",
                    acc,
                    cut_src,
                    k=k,
                    n=n,
                    n_no_value=missing,
                    value_valued=acc_v,
                )
            )
            rows.append(
                Row(
                    "audit_agreement",
                    target,
                    rd,
                    "kappa",
                    kappa,
                    cut_src,
                    n=n,
                    n_no_value=missing,
                    value_valued=kappa_v,
                )
            )
    return rows


def evaluate(
    scores: Scores,
    *,
    readouts: Sequence[str],
    answers: Answers | None = None,
    audit: Audit | None = None,
    pairs: Pairs | None = None,
    target_fa: float | None = None,
    fa_from: tuple[str, float] | None = None,
    auroc_against: str | Sequence[str] = TRIPOD,
    match_also_on: str | Sequence[str] = (),
    boot: int = 0,
    seed: int = 0,
) -> list[Row]:
    """All report rows the inputs allow.

    With known answers, exactly one of ``target_fa`` (a fixed false-alarm rate on the
    tripods) or ``fa_from`` ((readout, operating cut): the rate that readout has on the
    tripods at its own cut) sets the false-alarm rate every readout is matched at.
    ``auroc_against``: the preserved type the known-answer AUROC is read against, or
    several, pooled (default: the tripods); the matching is on the tripods either way.
    ``match_also_on``: preserved kinds for a second set of cuts, matched like for like on
    their pooled pairs (sections ``false_alarm_like`` and ``known_answer_like``).
    ``boot``: draws of the cluster bootstrap behind the intervals of the known-answer
    rows (0: no intervals), ``seed`` its seed; every answers row then needs a cluster.
    """
    missing = [rd for rd in readouts if rd not in next(iter(scores.values.values()), {})]
    if missing:
        raise ValueError(f"readouts {missing} are not columns of the score table {scores.path}")
    if boot < 0:
        raise ValueError(f"boot is a number of draws (0: no intervals), got {boot}")
    rows: list[Row] = []
    cuts = cuts_valued = None
    if answers is not None:
        _check_fa(target_fa, fa_from)
        known, cuts, cuts_valued = _known_and_false_alarm(
            scores, answers, readouts, target_fa, fa_from, auroc_against, match_also_on, boot, seed
        )
        rows += known
    if audit is not None:
        rows += _agreement(
            scores, audit, readouts, cuts, answers.path if answers else None, cuts_valued
        )
        rows += _rater(audit)
        rows += _rater_whole(audit)
        rows += _anchoring(audit)
        if pairs is not None:
            rows += _editor_change(audit, pairs)
    return rows


# ----------------------------------------------------------------------------- output


def write_csv(path: Path, rows: Sequence[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ROW_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in asdict(r).items()})


def _num(x: float) -> str:
    return "nan" if math.isnan(x) else f"{x:.4g}"


def as_text(rows: Sequence[Row]) -> str:
    lines: list[str] = []
    section = source = None
    for r in rows:
        if r.section != section:
            section, source = r.section, None
            lines += ["", f"== {section}"]
        if r.source != source:
            source = r.source
            lines.append(f"   file: {source}")
        counts = f"{r.k}/{r.n}" if r.k is not None else f"n={r.n}" if r.n is not None else ""
        if r.n_neg is not None:
            counts += f" vs {r.n_neg}"
        line = f"   {r.subset:<26} {r.readout:<22} {r.stat:<17} {_num(r.value):>8}  {counts}"
        if r.n_no_value is not None:  # appended, so the line of the old report is its start
            line += f"  no_value={r.n_no_value}"
            if r.n_neg_no_value is not None:
                line += f" vs {r.n_neg_no_value}"
            line += f"  valued={_num(r.value_valued)}"
        if r.lo is not None:  # the interval, only when there is one: also appended
            line += f"  lo={_num(r.lo)} hi={_num(r.hi)}  clusters={r.n_clusters}"
            line += f"  boot_no_value={r.boot_no_value}"
        lines.append(line)
    return "\n".join(lines).lstrip("\n") + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m gconbench.scorer.evaluation",
        description=__doc__.splitlines()[0],
    )
    ap.add_argument("--scores", required=True, help="score table CSV")
    ap.add_argument("--readouts", nargs="+", required=True, help="score columns to report")
    ap.add_argument("--answers", help="known answers CSV")
    fa = ap.add_mutually_exclusive_group()
    fa.add_argument("--fa", type=float, help="false-alarm rate on the tripods to match at")
    fa.add_argument("--fa-from", help="readout:cut, match at that readout's tripod rate")
    ap.add_argument(
        "--auroc-against",
        nargs="+",
        default=[TRIPOD],
        metavar="KIND",
        help="preserved type of the known answers the AUROC is read against, or several, "
        "pooled into one set of negatives (default: tripod)",
    )
    ap.add_argument(
        "--match-also-on",
        nargs="+",
        default=[],
        metavar="KIND",
        help="preserved kinds for a second set of cuts, matched like for like on their "
        "pooled pairs (sections false_alarm_like and known_answer_like)",
    )
    ap.add_argument(
        "--boot",
        type=int,
        default=0,
        help="draws of the cluster bootstrap for the intervals of the known-answer rows "
        "(default 0: no intervals); the answers then need the column cluster",
    )
    ap.add_argument("--seed", type=int, default=0, help="seed of the bootstrap (default 0)")
    ap.add_argument("--label-set", help="label set name under runs/_labels/")
    ap.add_argument("--manifest", nargs="*", default=[], help="manifest.jsonl of the edits")
    ap.add_argument("--out", required=True, help="output directory")
    a = ap.parse_args(argv)

    out = runs_path(a.out).resolve()
    labels_root = (runs_root() / "_labels").resolve()
    if out == labels_root or labels_root in out.parents:
        raise SystemExit(f"refusing to write under {labels_root}: the label page serves from it")
    if a.label_set and Path(a.label_set).name != a.label_set:
        raise SystemExit(f"--label-set takes a set name under {labels_root}, got {a.label_set!r}")
    fa_from = None
    if a.fa_from:
        rd, _, cut = a.fa_from.rpartition(":")
        fa_from = (rd, float(cut))
    rows = evaluate(
        read_scores(runs_path(a.scores)),
        readouts=a.readouts,
        answers=read_answers(runs_path(a.answers)) if a.answers else None,
        audit=read_audit(labels_root / a.label_set) if a.label_set else None,
        pairs=read_pairs(runs_path(m) for m in a.manifest) if a.manifest else None,
        target_fa=a.fa,
        fa_from=fa_from,
        auroc_against=a.auroc_against,
        match_also_on=a.match_also_on,
        boot=a.boot,
        seed=a.seed,
    )
    write_csv(out / "report.csv", rows)
    text = as_text(rows)
    (out / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
