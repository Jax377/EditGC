"""Pre-registered comparison of scorer architectures.

The comparison uses the rule fixed before training with the amendments of
2026-10-14 and 2026-10-17.

Input: per arm, the head folders of its seeds, each holding the two evaluations that
scripts/scorer_eval_tracer.py wrote (``eval_multilum/`` and ``eval/``, the multilum and
the Hypersim DEV held-out pairs, each with the same tripod relights).

Per domain the driver writes the two inputs of the evaluation module (a score table
with one column per arm, seed-averaged per pair, and the known answers: the domain's
local violations by type, its identity and relight twins as type ``twin``, the tripods
as type ``tripod``) and runs it with a fixed false-alarm rate of 0.10 on the tripods
and the AUROC read against the twins. Whole-picture pairs are left out.

The numbers of the rule:

* deciding number of an arm: the mean of its two within-domain AUROCs ("all local
  violations against the twins"), on the seed-averaged local area. It is the
  evaluation module's number (checked to be equal).
* interval of a difference of two arms: BOOT-BOTH within each domain, the same draws
  for every arm (paired): the scenes are drawn with replacement, then inside every
  drawn scene its violation pairs and its twins, each with replacement. Draw i of one
  domain is combined with draw i of the other for the mean.
* seed range of an arm: largest minus smallest deciding number of its single seeds.
* guard, on the tripods: the 95th percentile of the seed-averaged local area and the
  share of tripods at or above 0.5 % of the frame; intervals of differences from the
  same two-level bootstrap over the tripods' scenes.

Verdict (:func:`decide`): arm X beats arm Y when the 95 % interval of X minus Y lies
entirely above 0 and the difference is at least the seed range of either arm. The
simplest arm that no other arm beats is taken; among equally simple arms the one with
the higher deciding number. Then the guard, as in the original rule ("SYM's control
p95 significantly above the better single arm's: the better single arm is taken"):
if the arm taken is not of the simplest class and its guard is significantly above
that of the better arm (higher deciding number) of a simpler class, it is set aside
and the rule is applied again to the remaining arms. If for any two arms the two
domains disagree significantly (one interval entirely above 0, the other entirely
below), nothing is decided.

Leave-one-type-out (:func:`leave_one_out`) is a diagnostic only::

    python -m gconbench.scorer.ablation --full scorer/HEAD \\
        --without move=scorer/HEAD_no_move --out scorer/ablation_12/leave_one_out

Usage (relative paths under the runs root)::

    python -m gconbench.scorer.ablation --name direction \
        --arm AB=scorer/abl11_ab_s0,scorer/abl11_ab_s1,scorer/abl11_ab_s2 \
        --arm SYM=scorer/real_v2raw640_f2,scorer/real_v2raw640_f2_s1,scorer/real_v2raw640_f2_s2 \
        --order AB,BA SYM FUSE --out scorer/ablation_11/read
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from gconbench.scorer import evaluation as ev
from gconbench.scorer.cache_guard import test_slice_scenes
from gconbench.scorer.head import KINDS
from gconbench.scorer.paths import runs_path
from gconbench.scorer.readout import ARMS

TWIN = "twin"
TWIN_RECIPES = ("identity", "relight")
DOMAINS = {"multilum": "eval_multilum", "hypersim": "eval"}  # domain -> evaluation folder
FA = 0.10  # the fixed false-alarm rate on the tripods (amendment 2026-10-17)
FA_AREA_PCT = 0.5  # guard cut, percent of the frame
TRIPOD_TOL = 0.01  # percent of the frame (31 cells) between a head's two tripod readings
N_DRAWS = 3000
SCORE = "local_area_pct"
FIXED = ("median_refpx", "hole_max")  # readouts that do not depend on the head
# config.json fields that may differ between the heads of one comparison
# (workers and log_every change neither the batches nor the weights)
FREE_FIELDS = ("out", "seed", "workers", "log_every")
FREE_HEAD_FIELDS = ("arm", "kind")
DEFAULT_KIND = "unet_attn"  # Default for older heads without a kind field.
MIN_SEEDS = 3  # the rule: three seeds per arm
DATASET = {"multilum": "multilum", "hypersim": "hypersim", "tripods": "multilum"}


# ------------------------------------------------------------------------- statistics


def fast_auroc(pos, neg) -> float:
    """evaluation.auroc for finite values (ties counted half), vectorised."""
    p, n = np.asarray(pos, dtype=np.float64), np.asarray(neg, dtype=np.float64)
    if len(p) == 0 or len(n) == 0:
        return float("nan")
    allv = np.concatenate([p, n])
    if not np.isfinite(allv).all():
        raise ValueError("fast_auroc takes finite scores only")
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    rank = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]  # average rank of each tie group
    u = rank[: len(p)].sum() - len(p) * (len(p) + 1) / 2.0
    return float(u / (len(p) * len(n)))


def boot_both(
    scene: np.ndarray, positive: np.ndarray, n_draws: int, seed: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """BOOT-BOTH draws of one population: (indices of positives, indices of negatives).

    The scenes are drawn with replacement; inside every drawn scene its positives are
    drawn with replacement, and its negatives. The stream depends on ``seed`` and the
    population only, so every column read on a draw is read on the same pairs.
    """
    rng = np.random.default_rng(seed)
    scenes = sorted(set(scene.tolist()))
    pos_of = [np.flatnonzero((scene == s) & positive) for s in scenes]
    neg_of = [np.flatnonzero((scene == s) & ~positive) for s in scenes]
    empty = np.zeros(0, dtype=np.int64)
    for _ in range(n_draws):
        pi, ni = [empty], [empty]
        for k in rng.integers(len(scenes), size=len(scenes)):
            if len(pos_of[k]):
                pi.append(rng.choice(pos_of[k], size=len(pos_of[k])))
            if len(neg_of[k]):
                ni.append(rng.choice(neg_of[k], size=len(neg_of[k])))
        yield np.concatenate(pi), np.concatenate(ni)


def interval(draws) -> tuple[float, float]:
    lo, hi = np.nanpercentile(np.asarray(draws, dtype=np.float64), [2.5, 97.5])
    return float(lo), float(hi)


def guard_stats(values) -> dict[str, float]:
    v = np.asarray(values, dtype=np.float64)
    return {"p95": float(np.quantile(v, 0.95)), "rate": float((v >= FA_AREA_PCT).mean())}


# ------------------------------------------------------------------------- populations


@dataclass(frozen=True)
class Population:
    """Pairs of one kind (a domain's held-out pairs, or the tripods) with one value per
    column: an arm (seed-averaged), an arm's single seed (``ARM_s0``) or a fixed readout."""

    name: str
    pair_id: np.ndarray
    scene: np.ndarray
    positive: np.ndarray  # a local violation; False: a preserved pair
    type: tuple[str, ...]  # known-answer type
    size_bin: tuple[str, ...]
    values: dict[str, np.ndarray]
    sources: dict[str, tuple[str, ...]]  # column -> the files it was read from


def _read(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"missing evaluation file {path}")
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _g(x: str) -> str:
    return f"{float(x):g}" if x not in ("", None) else ""


def assemble(name: str, arms: dict[str, Sequence[Path]], file: str, key: str) -> Population:
    """The score columns of every arm on one population, read from ``file`` of each
    seed's evaluation folder. Every head must have scored the same pairs, and the
    readouts that do not depend on the head must be equal (same maps)."""
    ref: dict[str, dict] | None = None
    ids: list[str] = []
    values: dict[str, np.ndarray] = {}
    sources: dict[str, tuple[str, ...]] = {}
    for arm, dirs in arms.items():
        per_seed = []
        for k, d in enumerate(dirs):
            rows = [r for r in _read(Path(d) / file) if r.get("whole_picture", "False") != "True"]
            by_id = {r[key]: r for r in rows}
            if len(by_id) != len(rows):
                raise ValueError(f"{d}/{file}: duplicate {key}")
            if ref is None:
                ref, ids = by_id, sorted(by_id)
            if set(by_id) != set(ref):
                raise ValueError(
                    f"{d}/{file} scored other pairs than the first head: "
                    f"{len(set(by_id) - set(ref))} extra, {len(set(ref) - set(by_id))} missing"
                )
            for c in FIXED:
                a = np.array([float(by_id[i][c] or "nan") for i in ids])
                b = np.array([float(ref[i][c] or "nan") for i in ids])
                if not np.allclose(a, b, rtol=0, atol=1e-6, equal_nan=True):
                    raise ValueError(f"{d}/{file}: {c} differs from the first head (other maps?)")
            v = np.array([float(by_id[i][SCORE]) for i in ids])
            values[f"{arm}_s{k}"] = v
            sources[f"{arm}_s{k}"] = (ev._shown(Path(d) / file),)
            per_seed.append(v)
        values[arm] = np.mean(per_seed, axis=0)
        sources[arm] = tuple(s for k in range(len(dirs)) for s in sources[f"{arm}_s{k}"])
    assert ref is not None
    for c in FIXED:
        values[c] = np.array([float(ref[i][c] or "nan") for i in ids])
        sources[c] = next(iter(sources.values()))
    types, sizes, positive = [], [], []
    for i in ids:
        r = ref[i]
        if key == "pair_id":  # a tripod relight
            t, s, p = ev.TRIPOD, "", False
        elif r["violation"]:
            t, s, p = r["violation"], _g(r.get("area_target", "")), True
        elif r["recipe"] in TWIN_RECIPES:
            t, s, p = TWIN, r["recipe"], False
        else:
            raise ValueError(f"{name}: pair {i} is neither a local violation nor a twin")
        types.append(t), sizes.append(s), positive.append(p)
    prefix = "tripod/" if key == "pair_id" else ""
    return Population(
        name=name,
        pair_id=np.array([prefix + i for i in ids]),
        scene=np.array([ref[i]["scene"] for i in ids]),
        positive=np.array(positive, dtype=bool),
        type=tuple(types),
        size_bin=tuple(sizes),
        values=values,
        sources=sources,
    )


def write_tables(out: Path, held: Population, trip: Population) -> tuple[Path, Path]:
    """The evaluation module's two inputs for one domain, and units.csv (pair, scene)."""
    out.mkdir(parents=True, exist_ok=True)
    if set(held.pair_id) & set(trip.pair_id):
        raise ValueError("a tripod id equals a held-out pair id")
    cols = list(held.values)
    with (out / "scores.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", *cols])
        for pop in (held, trip):
            for j, pid in enumerate(pop.pair_id):
                w.writerow([pid, *(repr(float(pop.values[c][j])) for c in cols)])
    with (out / "answers.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "type", "size_bin", "violated"])
        for pop in (held, trip):
            for j, pid in enumerate(pop.pair_id):
                w.writerow([pid, pop.type[j], pop.size_bin[j], int(pop.positive[j])])
    with (out / "units.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["pair_id", "scene"])
        for pop in (held, trip):
            w.writerows(zip(pop.pair_id, pop.scene, strict=True))
    return out / "scores.csv", out / "answers.csv"


# ----------------------------------------------------------------------------- the rule


@dataclass(frozen=True)
class Comparison:
    """Arm x minus arm y. Guard differences: positive = x raises more false alarms."""

    x: str
    y: str
    diff: float
    ci: tuple[float, float]
    domain_diff: dict[str, float]
    domain_ci: dict[str, tuple[float, float]]
    guard_diff: dict[str, float] = field(default_factory=dict)
    guard_ci: dict[str, tuple[float, float]] = field(default_factory=dict)

    @property
    def domains_disagree(self) -> bool:
        los = [lo for lo, _ in self.domain_ci.values()]
        his = [hi for _, hi in self.domain_ci.values()]
        return any(lo > 0 for lo in los) and any(hi < 0 for hi in his)

    @property
    def guard_worse(self) -> bool:
        """x's guard is significantly above y's (either statistic)."""
        return any(lo > 0 for lo, _ in self.guard_ci.values())


@dataclass(frozen=True)
class Verdict:
    winner: str | None
    status: str  # "decided" | "domains disagree"
    beats: tuple[tuple[str, str], ...]  # (x, y): x beats y on the deciding number
    readings: dict[str, str]  # "X vs Y" -> why it is a win or a tie
    notes: tuple[str, ...]  # guard vetoes, and what the rule does not cover
    vetoed: tuple[tuple[str, str], ...] = ()  # (x, y): x set aside, its guard above y's


def decide(
    point: dict[str, float],
    seed_range: dict[str, float],
    comparisons: dict[tuple[str, str], Comparison],
    order: Sequence[Sequence[str]],
) -> Verdict:
    """Apply the rule of the module docstring. ``order``: the arms by complexity, simplest
    class first, e.g. (("AB", "BA"), ("SYM",), ("FUSE",)). ``comparisons`` holds every
    ordered pair of arms."""
    arms = [a for cls in order for a in cls]
    level = {a: i for i, cls in enumerate(order) for a in cls}
    if sorted(arms) != sorted(point) or len(set(arms)) != len(arms):
        raise ValueError(f"order {order} does not name the arms {sorted(point)} once each")
    readings: dict[str, str] = {}
    beats: list[tuple[str, str]] = []
    disagree: list[str] = []
    for i, a in enumerate(arms):
        for b in arms[i + 1 :]:
            x, y = (a, b) if point[a] >= point[b] else (b, a)
            c = comparisons[x, y]
            name = f"{x} vs {y}"
            if c.domains_disagree:
                disagree.append(name)
                readings[name] = "the two domains disagree significantly"
                continue
            need = max(seed_range[x], seed_range[y])
            if not c.ci[0] > 0:
                readings[name] = "tie: the interval of the difference includes 0"
            elif c.diff < need:
                readings[name] = (
                    f"tie: the difference {c.diff:+.4f} is inside the seed range {need:.4f}"
                )
            else:
                readings[name] = f"{x} beats {y}"
                beats.append((x, y))
    if disagree:
        return Verdict(
            None,
            "domains disagree",
            tuple(beats),
            readings,
            (
                "The rule does not decide: " + ", ".join(disagree) + ". Both domains' "
                "estimates are reported separately.",
            ),
        )
    pool = list(arms)
    vetoed: list[tuple[str, str]] = []
    notes: list[str] = []
    while True:
        beaten = {y for x, y in beats if x in pool and y in pool}
        winner = None
        for cls in order:
            free = [a for a in cls if a in pool and a not in beaten]
            if free:
                winner = max(free, key=lambda a: point[a])
                break
        assert winner is not None  # the highest deciding number of the pool is never beaten
        stop = None
        for cls in order[: level[winner]]:
            rest = [a for a in cls if a in pool]
            if rest:
                better = max(rest, key=lambda a: point[a])
                if comparisons[winner, better].guard_worse:
                    stop = better
                    break
        if stop is None:
            break
        vetoed.append((winner, stop))
        notes.append(
            f"{winner} is the arm by the deciding number, but its tripod guard is significantly "
            f"above {stop}'s (the better arm of a simpler class): {winner} is set aside and the "
            "rule is applied to the remaining arms."
        )
        pool.remove(winner)
    for other in arms:
        if other != winner and comparisons[winner, other].guard_worse:
            notes.append(
                f"{winner}'s tripod guard is significantly above {other}'s; the rule reads the "
                "guard only against the better arm of a simpler class, so this is reported, "
                "not decided."
            )
    return Verdict(winner, "decided", tuple(beats), readings, tuple(notes), tuple(vetoed))


# ------------------------------------------------------------------------------ driver


def check_recipes(arms: dict[str, Sequence[Path]]) -> dict:
    """Every head of the comparison must come from the same recipe: equal config.json
    apart from the output folder, the seed and what is compared (arm, kind), and the
    same seeds in every arm. Returns the shared recipe."""
    shared, seeds = None, {}
    for arm, dirs in arms.items():
        seeds[arm] = []
        for d in dirs:
            cfg = json.loads((Path(d) / "config.json").read_text(encoding="utf-8"))
            seeds[arm].append(cfg["seed"])
            head = {k: v for k, v in cfg.get("head", {}).items() if k not in FREE_HEAD_FIELDS}
            rest = {k: v for k, v in cfg.items() if k not in (*FREE_FIELDS, "head")}
            rest.setdefault("without", None)
            rest["without"] = rest["without"] or None
            recipe = {**rest, "head": head}
            if shared is None:
                shared = recipe
            elif recipe != shared:
                diff = sorted(k for k in {*recipe, *shared} if recipe.get(k) != shared.get(k))
                raise ValueError(f"{d}/config.json differs from the first head in {diff}")
    if len({tuple(sorted(s)) for s in seeds.values()}) != 1:
        raise ValueError(f"the arms do not have the same seeds: {seeds}")
    assert shared is not None
    return {**shared, "seeds": sorted(next(iter(seeds.values())))}


def check_labels(arms: dict[str, Sequence[Path]], labels: str) -> str:
    """``labels`` "arm" or "kind": what the names of the comparison are. Every head must
    be of the arm (kind) it is listed under, and all heads must share the other of the
    two, so a folder under a wrong name cannot enter a comparison. Returns the shared
    kind (arm)."""
    if labels not in FREE_HEAD_FIELDS:
        raise ValueError(f"labels must be one of {FREE_HEAD_FIELDS}, got {labels!r}")
    other = "kind" if labels == "arm" else "arm"
    shared = set()
    for name, dirs in arms.items():
        for d in dirs:
            cfg = json.loads((Path(d) / "config.json").read_text(encoding="utf-8"))
            head = {"kind": DEFAULT_KIND, **cfg.get("head", {})}
            if head.get(labels) != name:
                raise ValueError(
                    f"{d} is a head of {labels} {head.get(labels)!r}, listed under {name!r}"
                )
            shared.add(head.get(other))
    if len(shared) != 1:
        raise ValueError(
            f"a comparison of {labels}s needs one {other} in all heads, got {sorted(map(str, shared))}"
        )
    return str(shared.pop())


def compare(
    arms: dict[str, Sequence[Path]],
    order: Sequence[Sequence[str]],
    out: Path,
    n_draws: int = N_DRAWS,
    seed: int = 0,
    labels: str | None = None,
    exclusions: Path | None = None,
) -> dict:
    """Tables, the evaluation module's report per domain, the bootstrap and the verdict.
    ``labels`` ("arm" or "kind"): check the names against the heads (:func:`check_labels`;
    the CLI always does). ``exclusions``: another exclusion list than the repo's (tests)."""
    names = list(arms)
    shared_other = check_labels(arms, labels) if labels else None
    n_seeds = {len(d) for d in arms.values()}
    if len(n_seeds) != 1:
        raise ValueError("every arm needs the same number of seeds")
    seed_cols = {a: [f"{a}_s{k}" for k in range(len(arms[a]))] for a in names}
    recipe = check_recipes(arms)
    point: dict[str, dict[str, float]] = {}  # domain -> column -> AUROC
    boot: dict[str, dict[str, np.ndarray]] = {}
    files: dict[str, dict[str, str]] = {}
    counts: dict[str, dict[str, int]] = {}
    slice_check: dict[str, int] = {}

    def no_test_slice(pop: Population) -> None:
        scenes = set(pop.scene.tolist())
        hits = test_slice_scenes(DATASET[pop.name], scenes, exclusions)
        if hits:
            raise ValueError(
                f"{pop.name}: {len(hits)} scored test-slice scenes, e.g. {sorted(hits)[0]}"
            )
        slice_check[pop.name] = len(scenes)

    trip = None
    tripod_diff = 0.0
    for i, (dom, folder) in enumerate(DOMAINS.items()):
        dirs = {a: [Path(d) / folder for d in ds] for a, ds in arms.items()}
        held = assemble(dom, dirs, "heldout_scores.csv", "stem")
        t = assemble("tripods", dirs, "tripod_scores.csv", "pair_id")
        no_test_slice(held)
        if trip is None:
            trip = t  # the tripods are read from the first domain's evaluation
            no_test_slice(trip)
        else:
            # the same head on the same maps in a second GPU process: a cell at the cut may
            # fall on the other side; more than TRIPOD_TOL percent of the frame is an error
            if not np.array_equal(t.pair_id, trip.pair_id):
                raise ValueError("the two evaluations of a head scored other tripods")
            tripod_diff = max(
                float(np.abs(t.values[c] - trip.values[c]).max())
                for c in t.values
                if c not in FIXED
            )
            if tripod_diff > TRIPOD_TOL:
                raise ValueError(
                    f"the two evaluations of a head disagree on the tripods by {tripod_diff:g} "
                    f"percent of the frame (tolerance {TRIPOD_TOL})"
                )
        scores_csv, answers_csv = write_tables(out / dom, held, trip)
        cols = [*names, *(c for a in names for c in seed_cols[a]), *FIXED]
        rows = ev.evaluate(
            ev.read_scores(scores_csv),
            readouts=cols,
            answers=ev.read_answers(answers_csv),
            target_fa=FA,
            auroc_against=TWIN,
        )
        ev.write_csv(out / dom / "report.csv", rows)
        (out / dom / "report.txt").write_text(ev.as_text(rows), encoding="utf-8")
        # reported, not deciding (amendment 2026-10-17): the violations against the tripods
        vs_tripods = ev.evaluate(
            ev.read_scores(scores_csv),
            readouts=cols,
            answers=ev.read_answers(answers_csv),
            target_fa=FA,
        )
        ev.write_csv(out / dom / "report_tripods.csv", vs_tripods)
        (out / dom / "report_tripods.txt").write_text(ev.as_text(vs_tripods), encoding="utf-8")
        module = {
            r.readout: r.value
            for r in rows
            if (r.section, r.subset, r.stat) == ("known_answer", f"all vs {TWIN}", "auroc")
        }
        pos, neg = held.positive, ~held.positive
        point[dom] = {c: fast_auroc(held.values[c][pos], held.values[c][neg]) for c in cols[:-2]}
        for c, v in point[dom].items():
            if abs(v - module[c]) > 1e-12:
                raise ValueError(f"{dom} {c}: {v} is not the evaluation module's {module[c]}")
        point[dom].update({c: module[c] for c in FIXED})
        boot[dom] = {a: np.empty(n_draws) for a in names}
        for j, (pi, ni) in enumerate(boot_both(held.scene, pos, n_draws, seed + i)):
            for a in names:
                boot[dom][a][j] = fast_auroc(held.values[a][pi], held.values[a][ni])
        files[dom] = {
            "scores": ev._shown(scores_csv),
            "answers": ev._shown(answers_csv),
            "report": ev._shown(out / dom / "report.txt"),
            "report_tripods": ev._shown(out / dom / "report_tripods.txt"),
        }
        counts[dom] = {
            "violations": int(pos.sum()),
            "twins": int(neg.sum()),
            "scenes": len(set(held.scene.tolist())),
        }
    assert trip is not None
    doms = list(DOMAINS)

    def mean(col: str) -> float:
        return float(np.mean([point[d][col] for d in doms]))

    deciding = {a: mean(a) for a in names}
    per_seed = {a: [mean(c) for c in seed_cols[a]] for a in names}
    seed_range = {a: max(per_seed[a]) - min(per_seed[a]) for a in names}
    own_ci = {a: interval(np.mean([boot[d][a] for d in doms], axis=0)) for a in names}

    guard = {a: guard_stats(trip.values[a]) for a in names}
    guard_seed = {a: [guard_stats(trip.values[c]) for c in seed_cols[a]] for a in names}
    gboot = {a: {"p95": np.empty(n_draws), "rate": np.empty(n_draws)} for a in names}
    nobody = np.zeros(len(trip.scene), dtype=bool)
    for j, (_, ni) in enumerate(boot_both(trip.scene, nobody, n_draws, seed + len(doms))):
        for a in names:
            g = guard_stats(trip.values[a][ni])
            gboot[a]["p95"][j], gboot[a]["rate"][j] = g["p95"], g["rate"]

    comparisons = {}
    for x in names:
        for y in names:
            if x == y:
                continue
            comparisons[x, y] = Comparison(
                x=x,
                y=y,
                diff=deciding[x] - deciding[y],
                ci=interval(np.mean([boot[d][x] - boot[d][y] for d in doms], axis=0)),
                domain_diff={d: point[d][x] - point[d][y] for d in doms},
                domain_ci={d: interval(boot[d][x] - boot[d][y]) for d in doms},
                guard_diff={k: guard[x][k] - guard[y][k] for k in ("p95", "rate")},
                guard_ci={k: interval(gboot[x][k] - gboot[y][k]) for k in ("p95", "rate")},
            )
    verdict = decide(deciding, seed_range, comparisons, order)
    return {
        "arms": {
            a: {
                "heads": [ev._shown(d) for d in arms[a]],
                "deciding": deciding[a],
                "deciding_ci": own_ci[a],
                "domain": {d: point[d][a] for d in doms},
                "per_seed": per_seed[a],
                "per_seed_domain": {d: [point[d][c] for c in seed_cols[a]] for d in doms},
                "seed_range": seed_range[a],
                "guard": guard[a],
                "guard_per_seed": guard_seed[a],
            }
            for a in names
        },
        "fixed": {c: {d: point[d][c] for d in doms} for c in FIXED},
        "comparisons": [asdict(c) for c in comparisons.values()],
        "verdict": asdict(verdict),
        "order": [list(c) for c in order],
        "recipe": recipe,
        "files": files,
        "counts": {
            **counts,
            "tripods": len(trip.scene),
            "tripod_scenes": len(set(trip.scene.tolist())),
        },
        "draws": n_draws,
        "seed": seed,
        "fa": FA,
        "tripod_max_abs_diff": tripod_diff,
        "test_slice_check": slice_check,
        "labels": {"what": labels, "shared": shared_other},
    }


def leave_one_out(
    full: Path, without: dict[str, Path], out: Path, n_draws: int = N_DRAWS, seed: int = 0
) -> dict:
    """Leave-one-type-out: per held-out violation type and domain, the AUROC
    of that type's pairs against the twins for the head trained without the type, for the
    full head and for the median readout, with the paired interval of (without minus
    full) from the bootstrap of the rule. ``without``: type -> head folder. Both heads
    must be one recipe and one seed, the diagnostic head with exactly that type left
    out. A type with no pair in a domain has no row there. Decides nothing."""

    def recipe(d: Path) -> tuple[dict, list]:
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))
        left_out = list(cfg.get("without") or [])
        rest = {k: v for k, v in cfg.items() if k not in ("out", "without", "device", "workers")}
        # an older head has no kind in its config: it is the default kind
        rest["head"] = {"kind": "unet_attn", **rest.get("head", {})}
        return rest, left_out

    ref, left = recipe(full)
    if left:
        raise ValueError(f"{full} is not a full head: it was trained without {left}")
    rows = []
    for t, d in without.items():
        got, left = recipe(d)
        if left != [t]:
            raise ValueError(f"{d} was trained without {left}, not without [{t!r}]")
        if got != ref:
            diff = sorted(k for k in {*got, *ref} if got.get(k) != ref.get(k))
            raise ValueError(f"{d}/config.json differs from the full head in {diff}")
        for i, (dom, folder) in enumerate(DOMAINS.items()):
            dirs = {"full": [full / folder], "without": [d / folder]}
            held = assemble(dom, dirs, "heldout_scores.csv", "stem")
            kind = np.array(held.type)
            if not (kind == t).any():
                continue
            keep = (kind == t) | ~held.positive
            pos, scene = held.positive[keep], held.scene[keep]
            val = {c: held.values[c][keep] for c in ("full", "without", "median_refpx")}
            finite = np.isfinite(val["median_refpx"])
            point = {c: fast_auroc(val[c][pos], val[c][~pos]) for c in ("full", "without")}
            point["median_refpx"] = fast_auroc(
                val["median_refpx"][pos & finite], val["median_refpx"][~pos & finite]
            )
            diffs = [
                fast_auroc(val["without"][pi], val["without"][ni])
                - fast_auroc(val["full"][pi], val["full"][ni])
                for pi, ni in boot_both(scene, pos, n_draws, seed + i)
            ]
            rows.append(
                {
                    "type": t,
                    "domain": dom,
                    "n_pos": int(pos.sum()),
                    "n_neg": int((~pos).sum()),
                    "without": point["without"],
                    "full": point["full"],
                    "median": point["median_refpx"],
                    "diff": point["without"] - point["full"],
                    "ci": interval(diffs),
                    "files": [
                        ev._shown(d / folder / "heldout_scores.csv"),
                        ev._shown(full / folder / "heldout_scores.csv"),
                    ],
                }
            )
    rep_ = {"full": ev._shown(full), "rows": rows, "draws": n_draws, "seed": seed}
    out.mkdir(parents=True, exist_ok=True)
    (out / "leave_one_out.json").write_text(json.dumps(rep_, indent=1), encoding="utf-8")
    lines = [
        "Leave-one-type-out: AUROC of the held-out type against the twins, local",
        f"violated area; full head {rep_['full']}; 95 % interval of (without minus full),",
        f"{n_draws} BOOT-BOTH draws, paired.",
        "",
        f"  {'type':<10} {'domain':<9} {'n+':>5} {'n-':>4} {'without':>8} {'full':>7} "
        f"{'median':>7}  without - full",
    ]
    for r in rows:
        lines.append(
            f"  {r['type']:<10} {r['domain']:<9} {r['n_pos']:>5} {r['n_neg']:>4} "
            f"{r['without']:>8.4f} {r['full']:>7.4f} {r['median']:>7.4f}  "
            f"{r['diff']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]   {r['files'][0]}"
        )
    text = "\n".join(lines) + "\n"
    (out / "leave_one_out.txt").write_text(text, encoding="utf-8")
    return {**rep_, "text": text}


def as_text(name: str, rep: dict) -> str:
    doms = list(DOMAINS)
    c = rep["counts"]
    lines = [
        f"Scorer comparison '{name}': the pre-registered rule (research note section 3a, "
        "amendments 2026-10-14 and 2026-10-17)",
        "",
        "Deciding number: mean of the two within-domain AUROCs of the local violated area, all",
        "local violations against the twins of the same scenes, seed-averaged per pair.",
    ]
    for d in doms:
        lines.append(
            f"  {d}: {c[d]['violations']} violations, {c[d]['twins']} twins, {c[d]['scenes']} scenes; "
            f"files: {rep['files'][d]['scores']}, {rep['files'][d]['answers']}; per type and size, "
            f"hit rates at tripod false-alarm rate {rep['fa']}: {rep['files'][d]['report']}; "
            f"the same against the tripods (reported): {rep['files'][d]['report_tripods']}"
        )
    chk = rep["test_slice_check"]
    lines.append(
        "  no test-slice scene of configs/training_exclusions.json among the scored pairs: "
        + ", ".join(f"{k} {v} scenes" for k, v in chk.items())
    )
    if rep["labels"]["what"]:
        other = "kind" if rep["labels"]["what"] == "arm" else "arm"
        lines.append(
            f"  every head is of the {rep['labels']['what']} it is listed under; all heads are "
            f"of {other} {rep['labels']['shared']}"
        )
    lines.append(
        f"  intervals: 95 %, {rep['draws']} BOOT-BOTH draws per domain (scenes, then pairs), "
        f"paired over the arms, seed {rep['seed']}"
    )
    lines += [
        "",
        "Arms (simplest class first: " + " < ".join("/".join(k) for k in rep["order"]) + ")",
    ]
    lines.append(
        f"  {'arm':<12} {'deciding':>8}  {'95 % CI':<18} "
        + " ".join(f"{d:>9}" for d in doms)
        + f"  {'single seeds':<24} {'range':>7}"
    )
    for a, r in rep["arms"].items():
        lines.append(
            f"  {a:<12} {r['deciding']:>8.4f}  [{r['deciding_ci'][0]:.4f}, {r['deciding_ci'][1]:.4f}]   "
            + " ".join(f"{r['domain'][d]:>9.4f}" for d in doms)
            + "  "
            + f"{' / '.join(f'{v:.4f}' for v in r['per_seed']):<24} {r['seed_range']:>7.4f}"
        )
    for col, r in rep["fixed"].items():
        lines.append(
            f"  {col:<12} {np.mean(list(r.values())):>8.4f}  {'(no head, reference)':<18} "
            + " ".join(f"{r[d]:>9.4f}" for d in doms)
        )
    lines += [
        "",
        f"Guard on the {c['tripods']} tripods ({c['tripod_scenes']} scenes), seed-averaged local area",
    ]
    lines.append(f"  {'arm':<12} {'p95 (%)':>8} {'share >= 0.5 %':>15}   single seeds: p95 | share")
    for a, r in rep["arms"].items():
        lines.append(
            f"  {a:<12} {r['guard']['p95']:>8.3f} {r['guard']['rate']:>15.4f}   "
            + " / ".join(f"{g['p95']:.3f}" for g in r["guard_per_seed"])
            + " | "
            + " / ".join(f"{g['rate']:.4f}" for g in r["guard_per_seed"])
        )
    lines += ["", "Differences (first arm minus second), 95 % intervals"]
    lines.append(
        f"  {'pair':<16} {'deciding':>20}   "
        + "   ".join(f"{d:>26}" for d in doms)
        + "   guard p95 | share"
    )

    def ci(v, iv):
        return f"{v:+.4f} [{iv[0]:+.4f}, {iv[1]:+.4f}]"

    for name_, reading in rep["verdict"]["readings"].items():
        x, y = name_.split(" vs ")
        k = next(q for q in rep["comparisons"] if q["x"] == x and q["y"] == y)
        lines.append(
            f"  {x + ' - ' + y:<16} {ci(k['diff'], k['ci'])}   "
            + "   ".join(ci(k["domain_diff"][d], k["domain_ci"][d]) for d in doms)
            + f"   {ci(k['guard_diff']['p95'], k['guard_ci']['p95'])} | "
            + ci(k["guard_diff"]["rate"], k["guard_ci"]["rate"])
        )
        lines.append(f"      -> {reading}")
    v = rep["verdict"]
    lines += ["", f"Verdict: {v['winner'] or 'none'} ({v['status']})"]
    lines += [f"  note: {n}" for n in v["notes"]]
    lines += ["", "Heads (same recipe checked: " + json.dumps(rep["recipe"], sort_keys=True) + ")"]
    for a, r in rep["arms"].items():
        lines.append(f"  {a}: " + ", ".join(r["heads"]))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m gconbench.scorer.ablation", description=__doc__.splitlines()[0]
    )
    ap.add_argument("--name", help="what is compared, e.g. direction")
    ap.add_argument("--arm", action="append", help="NAME=HEAD_DIR,HEAD_DIR,... (one per seed)")
    ap.add_argument("--order", nargs="+", help="classes by complexity, simplest first: AB,BA SYM")
    ap.add_argument("--full", help="leave-one-type-out: the head trained on every type")
    ap.add_argument(
        "--without", action="append", help="leave-one-type-out: TYPE=HEAD_DIR, the head without it"
    )
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--labels",
        default="infer",
        choices=("infer", "arm", "kind", "none"),
        help="what the --arm names are, checked against each head's config (infer: all names "
        "are arms, or all are kinds; none: no check)",
    )
    ap.add_argument("--min-seeds", type=int, default=MIN_SEEDS, help="seeds per arm at least")
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    out = runs_path(a.out)
    if a.full or a.without:
        if not (a.full and a.without) or a.arm:
            ap.error("leave-one-type-out takes --full and --without, and no --arm")
        heads = {t: runs_path(d) for t, _, d in (w.partition("=") for w in a.without)}
        print(leave_one_out(runs_path(a.full), heads, out, a.draws, a.seed)["text"])
        return 0
    if not (a.name and a.arm and a.order):
        ap.error("a comparison takes --name, --arm and --order")
    arms = {}
    for spec in a.arm:
        name, _, dirs = spec.partition("=")
        arms[name] = [runs_path(d) for d in dirs.split(",")]
    few = {n: len(d) for n, d in arms.items() if len(d) < a.min_seeds}
    if few:
        ap.error(f"the rule takes {a.min_seeds} seeds per arm, got {few}")
    labels = None if a.labels == "none" else a.labels
    if labels == "infer":
        if all(n in ARMS for n in arms):
            labels = "arm"
        elif all(n in KINDS for n in arms):
            labels = "kind"
        else:
            ap.error(f"the names {list(arms)} are neither all arms {ARMS} nor all kinds {KINDS}")
    rep = compare(arms, [c.split(",") for c in a.order], out, a.draws, a.seed, labels=labels)
    (out / "verdict.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    text = as_text(a.name, rep)
    (out / "verdict.txt").write_text(text, encoding="utf-8")
    print(text)
    return 0 if rep["verdict"]["status"] == "decided" else 3


if __name__ == "__main__":
    sys.exit(main())
