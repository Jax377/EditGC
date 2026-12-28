"""Tests for the human-study analyzer v5 (synthetic key and cohorts, no images, no data access)."""

from __future__ import annotations

import contextlib
import csv
import json
import math
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import human_study_analyze as hsa

EM_DASH = chr(0x2014)  # built at runtime so this file itself stays free of the character
KEY = hsa.make_synthetic_key(0)
ITEMS = KEY["items"]


# helpers


def target_side(it: dict) -> str:
    """The side that counts as 'success' for a trial: correct / metric-preferred / reference."""
    if hsa.block_of(it) == "B":
        return hsa.metric_pref(it)
    if hsa.block_of(it) == "S" and hsa.s_kind(it) == "null":
        return hsa.null_ref_side(it)
    return hsa.correct_of(it)


def payloads_from_rule(groups, rule, rt_ms: float = 2500.0, a_left_rule=None) -> list[dict]:
    """Deterministic payloads: rule(rater_idx, item, k) -> True when the rater succeeds."""
    out = []
    for ri, g in enumerate(groups):
        toks = hsa.trials_for_group(ITEMS, g)
        results = []
        for k, tok in enumerate(toks):
            it = ITEMS[tok]
            tgt = target_side(it)
            ok = rule(ri, it, k)
            a_left = (k % 2 == 0) if a_left_rule is None else a_left_rule(ri, k)
            results.append(
                {
                    "tok": tok,
                    "chose": tgt if ok else hsa.other_side(tgt),
                    "a_left": a_left,
                    "pos": k,
                    "onset_ms": 100.0,
                    "rt_ms": rt_ms,
                    "hidden_ms": 0.0,
                }
            )
        out.append(
            {
                "pid": f"t{ri:03d}",
                "version": "v5.2",
                "group": g,
                "practice": practice_entries(),
                "results": results,
                "end": {"cv_background": "no"},
                "started": "2026-10-08T10:00:00Z",
                "submitted": "2026-10-08T10:08:00Z",
            }
        )
    return out


def practice_entries() -> list[dict]:
    """v5.2 examples: demonstrations, no choice recorded."""
    toks = [t for t, it in ITEMS.items() if hsa.is_practice(it)]
    return [
        {"tok": t, "correct": hsa.correct_of(ITEMS[t]), "a_left": True, "ms": 5000.0} for t in toks
    ]


def as_v51(payload: dict) -> dict:
    """The same payload in the v5.1 shape: comprehension, pause, colour vision, strategy, choices."""
    p = json.loads(json.dumps(payload))
    p["version"] = "v5.1"
    p["practice"] = [{**e, "chose": e["correct"]} for e in p["practice"]]
    p["comprehension"] = [
        {"q": i + 1, "attempts": [hsa.EXPECTED_COMPREHENSION[i]]} for i in range(3)
    ]
    p["end"] = {"cv_background": "no", "colour_vision": "no", "strategy": ""}
    p["pause_ms"] = 10000
    return p


def raters_of(payloads) -> list[dict]:
    return hsa.raters_from_payloads(payloads, KEY)


def cohort(n: int, truth: dict, seed: int = 0) -> list[dict]:
    return hsa.raters_from_payloads(
        hsa.simulate_cohort(KEY, n, truth, np.random.default_rng(seed)), KEY
    )


# key, tokens, latin rows


def test_token_determinism_and_salt():
    assert hsa._tok("R_00_0", "s") == hsa._tok("R_00_0", "s")
    assert hsa._tok("R_00_0", "s") != hsa._tok("R_00_0", "t")
    assert len(hsa._tok("R_00_0", "s")) == 12
    assert len(ITEMS) == len({*ITEMS})


def test_synthetic_key_block_structure():
    c = Counter(hsa.block_of(it) for it in ITEMS.values() if not hsa.is_practice(it))
    assert c["R"] == 14 * 7 and c["L"] == 8 * 4 and c["PAN"] == 2 and c["CATCH"] == 4
    assert c["C"] == 6 * 6 and c["S"] == 18 and c["B"] == 8
    kinds = Counter(hsa.s_kind(it) for it in ITEMS.values() if hsa.block_of(it) == "S")
    assert kinds == {"change": 12, "null": 3, "positive": 3}
    ck = Counter(hsa.catch_kind(it) for it in ITEMS.values() if hsa.block_of(it) == "CATCH")
    assert ck == {"bend": 4}  # four strong bends, no foils
    practice = [it for it in ITEMS.values() if hsa.is_practice(it)]
    assert sorted(it["order"] for it in practice) == [1, 2, 3, 4]


def test_every_group_sees_the_preregistered_block_counts():
    sets = {}
    for g in range(hsa.N_GROUPS):
        toks = hsa.trials_for_group(ITEMS, g)
        assert len(toks) == len(set(toks))
        assert dict(Counter(hsa.block_of(ITEMS[t]) for t in toks)) == hsa.BLOCK_COUNTS
        assert len(toks) == sum(hsa.BLOCK_COUNTS.values()) == 50
        sets[g] = frozenset(toks)
    assert sets[0] != sets[1] and len(set(sets.values())) > 20


def test_latin_rows_balance_rungs_and_cells():
    for g in (0, 1, 41, 83):
        toks = hsa.trials_for_group(ITEMS, g)
        r = Counter(hsa.rung_of(ITEMS[t]) for t in toks if hsa.block_of(ITEMS[t]) == "R")
        assert set(r.values()) == {2} and len(r) == 7
        lp = Counter(hsa.peak_of(ITEMS[t]) for t in toks if hsa.block_of(ITEMS[t]) == "L")
        assert set(lp.values()) == {2} and len(lp) == 4
        cc = Counter(
            (hsa.rung_of(ITEMS[t], hsa.RUNGS_C), hsa.polarity_of(ITEMS[t]))
            for t in toks
            if hsa.block_of(ITEMS[t]) == "C"
        )
        assert set(cc.values()) == {1} and len(cc) == 6


def test_accessors_read_the_sampler_key_conventions():
    """Key records as the v5 sampler writes them: kind field, side-keyed dicts, gap_refpx."""
    sc = {"item_id": "SC03", "block": "S", "kind": "change", "correct": "a"}
    sn = {"item_id": "SN1", "block": "S", "kind": "null", "ref_side": "b", "correct": "b"}
    sp = {"item_id": "SP2", "block": "S", "kind": "positive", "correct": "a"}
    assert (hsa.s_kind(sc), hsa.s_kind(sn), hsa.s_kind(sp)) == ("change", "null", "positive")
    # no kind field: fall back to the id prefixes
    assert hsa.s_kind({"item_id": "SC03"}) == "change" and hsa.s_kind({"item_id": "SN1"}) == "null"
    assert hsa.catch_kind({"item_id": "CF0", "kind": "foil"}) == "foil"
    assert hsa.catch_kind({"item_id": "CB1", "block": "CATCH", "kind": "bend"}) == "bend"
    assert hsa.catch_kind({"item_id": "CB1"}) == "bend"
    b = {
        "item_id": "B03",
        "block": "B",
        "editors": {"a": "flux2_klein_4b", "b": "qwen_image_edit_2509"},
        "stored_score_a": 0.4,
        "stored_score_b": 6.0,
        "lpips_a": 0.5,
        "lpips_b": 0.3,
        "gap_refpx": 5.6,
        "appearance_aligned": False,
        "appearance_conflict": True,
    }
    assert hsa.pair_val(b, "editors") == ("flux2_klein_4b", "qwen_image_edit_2509")
    assert hsa.metric_pref(b) == "a" and hsa.lpips_closer(b) == "b" and hsa.b_conflict(b) is True
    assert hsa.b_conflict({**b, "appearance_conflict": False}) is False
    assert hsa.b_conflict({k: v for k, v in b.items() if not k.startswith("appearance")}) is True
    assert hsa.outcome({**b}, "a") == 1 and hsa.outcome(sn, "b") == 1 and hsa.outcome(sc, "b") == 0
    assert hsa.polarity_of({"item_id": "C00_c0", "polarity": "reverse"}) == "reverse"
    assert hsa.rung_of({"rung": 16, "cell": 3}, hsa.RUNGS_C) == 16.0


# psychometric fit


def test_grid_mle_matches_an_independent_brute_force():
    x = np.array([0.5, 1, 2, 4, 8, 16, 32])
    n = np.full(7, 30.0)
    c = np.array([16, 17, 19, 24, 28, 30, 30], float)
    pd = hsa.PsyData(np.zeros(7), np.zeros(7), x, np.zeros(7), 1, 1, hsa.BIN_LN_INJECTED)
    got = hsa.fit_counts(pd.tables, n, c)
    best, arg = -1e18, None
    for lam in hsa.FIT_LAM:
        q = math.log((0.25 / (0.5 - lam)) / (1 - 0.25 / (0.5 - lam)))
        lt, s = np.meshgrid(hsa.FIT_LOGT, hsa.FIT_S, indexing="ij")
        ll = np.zeros_like(lt)
        for xi, ni, ci in zip(x, n, c, strict=True):
            p = 0.5 + (0.5 - lam) / (1 + np.exp(-((math.log(xi) - lt) / s + q)))
            ll += ci * np.log(np.clip(p, 1e-9, 1)) + (ni - ci) * np.log(np.clip(1 - p, 1e-9, 1))
        i = np.unravel_index(np.argmax(ll), ll.shape)
        if ll[i] > best:
            best, arg = ll[i], (lam, math.exp(hsa.FIT_LOGT[i[0]]), hsa.FIT_S[i[1]])
    assert got["lam"] == pytest.approx(arg[0])
    assert got["t75"] == pytest.approx(arg[1], rel=1e-6)
    assert got["s"] == pytest.approx(arg[2])


def test_t_is_the_75_percent_point_for_any_lapse():
    for lam in (0.0, 0.03, 0.06):
        for t, s in ((0.8, 0.3), (5.0, 0.9)):
            p = hsa._p_psy(t, t, s, lam)
            assert p == pytest.approx(0.75)
            assert hsa.point_at(0.60, t, s, lam) < t < hsa.point_at(0.90, t, s, lam)
            assert hsa._p_psy(hsa.point_at(0.90, t, s, lam), t, s, lam) == pytest.approx(0.90)
            assert hsa._p_psy(hsa.point_at(0.60, t, s, lam), t, s, lam) == pytest.approx(0.60)


def test_fit_recovers_threshold_from_noiseless_counts():
    x = np.array([0.5, 1, 2, 4, 8, 16, 32])
    t_true, s_true, lam = 2.0, 0.4, 0.03
    n = np.full(7, 20000.0)
    c = n * np.array([hsa._p_psy(v, t_true, s_true, lam) for v in x])
    pd = hsa.PsyData(np.zeros(7), np.zeros(7), x, np.zeros(7), 1, 1, hsa.BIN_LN_INJECTED)
    f = hsa.fit_counts(pd.tables, n, c)
    assert f["t75"] == pytest.approx(t_true, rel=0.03)
    assert abs(f["lam"] - lam) <= 0.011


def test_threshold_recovery_on_a_synthetic_cohort():
    raters = cohort(60, {"t_R": 2.0}, seed=3)
    est = hsa.estimate_thresholds(raters, 60, np.random.default_rng(0))
    f = est["blocks"]["R"]["fit"]
    assert f["status"] == "within" and f["t"] == pytest.approx(2.0, rel=0.25)
    ci = est["blocks"]["R"]["ci"]["crossed"]
    assert ci["lo"] <= f["t"] <= ci["hi"]
    fl = est["blocks"]["L"]["fit"]
    t_l = hsa._l_threshold_default(ITEMS)
    assert fl["t"] == pytest.approx(t_l, rel=0.5)
    assert est["ratio_L_over_R"]["n_draws_used"] > 0


def test_censoring_at_the_top_rung_and_its_wording():
    raters = cohort(30, {"t_R": 400.0}, seed=1)
    est = hsa.estimate_thresholds(raters, 60, np.random.default_rng(0))
    bl = est["blocks"]["R"]
    assert bl["fit"]["status"] == "above" and "above the top rung" in bl["fit"]["note"]
    assert bl["ci"]["crossed"]["frac_censored"] > 0.5
    tab = tiny_scores_table()
    q = hsa.quote_s_at_threshold(bl, tab, "all", 0.15, "of_scored_covered")
    assert q["status"] == "above" and q["wording"].startswith("at least S(top rung")
    assert q["S_at_top_rung"] == hsa.s_value(tab, "all", 0.15, 32.0)


def test_lower_rung_edge_wording_is_an_upper_bound():
    raters = cohort(30, {"t_R": 0.05, "lam": 0.0}, seed=2)
    est = hsa.estimate_thresholds(raters, 40, np.random.default_rng(0))
    bl = est["blocks"]["R"]
    assert bl["fit"]["status"] == "below"
    tab = tiny_scores_table()
    q = hsa.quote_s_at_threshold(bl, tab, "all", 0.15, "of_scored_covered")
    assert "UPPER bound" in q["wording"] and "lowest rung" in q["wording"]
    assert q["S_at_lowest_rung"] == hsa.s_value(tab, "all", 0.15, 0.5)


def test_reached_wording_reports_s_at_t_and_both_ci_ends():
    est = {
        "fit": {"t": 2.0, "status": "within", "lowest": 0.5, "top": 32.0},
        "ci": {"crossed": {"lo": 1.0, "hi": 4.0, "hi_censored": False}},
    }
    tab = tiny_scores_table()
    q = hsa.quote_s_at_threshold(est, tab, "all", 0.15, "of_scored_covered")
    assert q["status"] == "within"
    assert q["S_at_ci_lo"] <= q["S_at_t"] <= q["S_at_ci_hi"]
    assert "CI low end" in q["wording"] and "CI high end" in q["wording"]


# second threshold column (decided 2026-11-28): S(t_R / 1.231) beside S(t_R)
# t_R is in ref-px of the shown 416 crop, D in ref-px of the full 512 frame; for a uniform
# shift (pan) the crop unit is 512/416 of the full unit, for a rotation the two agree.


def _pan_table() -> dict:
    # values between t / 1.231 and t, so a quote read at the wrong threshold cannot pass
    val = np.array([0.5, 0.9, 1.8, 3.5, 3.9, 10.0, np.nan])
    return {
        "value": val,
        "cov": np.array([0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.0]),
        "stratum": np.array(["preserving"] * 7),
    }


def test_pan_unit_factor_is_the_crop_to_full_frame_ratio():
    assert pytest.approx(512 / 416) == hsa.PAN_CROP_TO_FULL
    assert round(hsa.PAN_CROP_TO_FULL, 3) == 1.231


def test_pan_quote_reads_s_at_every_end_divided_by_the_factor_same_denominators():
    est = {
        "fit": {"t": 2.0, "status": "within", "lowest": 0.5, "top": 32.0},
        "ci": {"crossed": {"lo": 1.0, "hi": 4.0, "hi_censored": False}},
    }
    tab, k = _pan_table(), hsa.PAN_CROP_TO_FULL
    for denom in ("of_scored_covered", "of_all_generated"):
        q = hsa.quote_s_at_threshold(est, tab, "all", 0.15, denom, scale=k)
        assert q["status"] == "within" and q["t_scale"] == k
        assert q["S_at_t"] == hsa.s_value(tab, "all", 0.15, 2.0 / k, denom)
        assert q["S_at_ci_lo"] == hsa.s_value(tab, "all", 0.15, 1.0 / k, denom)
        assert q["S_at_ci_hi"] == hsa.s_value(tab, "all", 0.15, 4.0 / k, denom)
        plain = hsa.quote_s_at_threshold(est, tab, "all", 0.15, denom)
        assert q["S_at_t"] < plain["S_at_t"]  # the table tells the two thresholds apart
    q = hsa.quote_s_at_threshold(est, tab, "all", 0.15, "of_scored_covered", scale=k)
    assert q["S_at_t"] == pytest.approx(2 / 6)
    q = hsa.quote_s_at_threshold(est, tab, "all", 0.15, "of_all_generated", scale=k)
    assert q["S_at_t"] == pytest.approx(2 / 7)


def test_pan_quote_converts_the_rung_edges_and_a_censored_ci_end():
    tab, k = _pan_table(), hsa.PAN_CROP_TO_FULL
    below = {"fit": {"t": 0.1, "status": "below", "lowest": 2.0, "top": 32.0}, "ci": {}}
    q = hsa.quote_s_at_threshold(below, tab, "all", 0.15, "of_scored_covered", scale=k)
    assert q["status"] == "below" and "UPPER bound" in q["wording"]
    assert q["S_at_lowest_rung"] == hsa.s_value(tab, "all", 0.15, 2.0 / k)
    above = {"fit": {"t": 40.0, "status": "above", "lowest": 0.5, "top": 4.0}, "ci": {}}
    q = hsa.quote_s_at_threshold(above, tab, "all", 0.15, "of_scored_covered", scale=k)
    assert q["status"] == "above" and q["wording"].startswith("at least S(top rung")
    assert q["S_at_top_rung"] == hsa.s_value(tab, "all", 0.15, 4.0 / k)
    cens = {
        "fit": {"t": 2.0, "status": "within", "lowest": 0.5, "top": 4.0},
        "ci": {"crossed": {"lo": 1.0, "hi": None, "hi_censored": True}},
    }
    q = hsa.quote_s_at_threshold(cens, tab, "all", 0.15, "of_scored_covered", scale=k)
    assert q["S_at_top_rung"] == hsa.s_value(tab, "all", 0.15, 4.0 / k)


def test_scale_one_is_the_registered_quote_unchanged():
    est = {
        "fit": {"t": 2.0, "status": "within", "lowest": 0.5, "top": 32.0},
        "ci": {"crossed": {"lo": 1.0, "hi": 4.0, "hi_censored": False}},
    }
    tab = _pan_table()
    q1 = hsa.quote_s_at_threshold(est, tab, "all", 0.15, "of_scored_covered", scale=1.0)
    assert q1 == hsa.quote_s_at_threshold(est, tab, "all", 0.15, "of_scored_covered")
    assert "t_scale" not in q1


# bootstrap machinery


def test_crossed_bootstrap_is_wider_than_either_single_factor():
    rng = np.random.default_rng(0)
    n_r, n_u = 10, 10
    ri = np.repeat(np.arange(n_r), n_u)
    ui = np.tile(np.arange(n_u), n_r)
    eff_r, eff_u = rng.normal(0, 1, n_r), rng.normal(0, 1, n_u)
    y = (eff_r[ri] + eff_u[ui] + rng.normal(0, 0.3, ri.size) > 0).astype(float)
    grp = np.zeros(ri.size, int)
    widths = {}
    for mode in ("crossed", "rater", "unit"):
        d = hsa.boot_rates(ri, ui, y, grp, n_r, n_u, 1, 600, np.random.default_rng(1), mode)
        lo, hi = hsa.pct_ci(d[:, 0])
        widths[mode] = hi - lo
    assert widths["crossed"] > widths["rater"] and widths["crossed"] > widths["unit"]


def test_pct_ci_handles_censored_draws():
    lo, hi = hsa.pct_ci(np.r_[np.linspace(1, 2, 90), np.full(10, np.inf)])
    assert math.isfinite(lo) and hi == math.inf


# S(t)


def tiny_scores_table(tmp_dir: Path | None = None) -> dict:
    import tempfile

    d = Path(tmp_dir) if tmp_dir else Path(tempfile.mkdtemp())
    rows = [
        # pair_id, preset, category, provider, value, coverage
        ("p1", "pre_noop_reemit", "preserving", "e1", 0.3, 0.9),
        ("p2", "pre_noop_reemit", "preserving", "e2", 0.8, 0.9),
        ("p3", "pre_hue_rotate_extreme", "preserving", "e1", 3.0, 0.9),
        ("p4", "pre_hue_rotate_extreme", "preserving", "e2", 1.0, 0.1),  # abstains at 0.15
        ("p5", "chg_stretch_object", "changing", "e1", 12.0, 0.9),
        ("p6", "chg_stretch_object", "changing", "e2", 0.6, 0.3),  # covered at 0.15 only
        ("p7", "chg_fog_depth_heavy", "changing", "e1", 0.2, 0.9),
        ("p8", "chg_fog_depth_heavy", "changing", "e2", None, 0.0),  # saturated, unscored
    ]
    with open(d / "scores.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "value_refpx", "coverage", "saturated", "checkpoint", "secs"])
        for pid, _, _, _, v, c in rows:
            w.writerow([pid, "" if v is None else v, c, v is None, "ck", 0.5])
    with open(d / "manifest.jsonl", "w", encoding="utf-8") as f:
        for i, (pid, preset, cat, prov, _, _) in enumerate(rows):
            f.write(
                json.dumps(
                    {
                        "pair_id": pid,
                        "input": {"path": f"crop{i // 2}.jpg"},
                        "provenance": {
                            "preset_name": preset,
                            "preset_category": cat,
                            "provider_id": prov,
                        },
                    }
                )
                + "\n"
            )
    return hsa.load_scores(d / "scores.csv", d / "manifest.jsonl")


def test_s_table_strata_denominators_and_abstention(tmp_path):
    tab = tiny_scores_table(tmp_path)
    s = hsa.s_table(tab, [0.5, 1.0, 4.0])
    assert s["preserving"]["n_generated"] == 4 and s["changing_nofog"]["n_generated"] == 2
    assert s["fog"]["n_generated"] == 2 and s["all"]["n_generated"] == 8
    assert s["all"]["n_scored"] == 7
    g15, g50 = s["all"]["gates"]["0.15"], s["all"]["gates"]["0.5"]
    # covered at 0.15: p1 p2 p3 p5 p6 p7 (p4 has coverage 0.1, p8 is unscored)
    assert g15["n_covered"] == 6 and g50["n_covered"] == 5
    assert g15["abstain_share_of_scored"] == pytest.approx(1 / 7)
    assert g50["abstain_share_of_scored"] == pytest.approx(2 / 7)
    # strict '<': t = 1.0 excludes the 1.0 reading, which is abstained anyway; 0.3, 0.8, 0.6, 0.2 are below
    c15 = g15["S"]["1"]
    assert c15["n_below"] == 4
    assert c15["of_scored_covered"] == pytest.approx(4 / 6)
    assert c15["of_all_generated"] == pytest.approx(4 / 8)
    # coverage >= 0.5 drops p6 (coverage 0.3): p1 (0.3), p2 (0.8), p7 (0.2) are below 1; p3 and p5 are above
    c50 = g50["S"]["1"]
    assert c50["n_below"] == 3 and c50["of_scored_covered"] == pytest.approx(3 / 5)
    # the strict inequality: exactly-equal readings are not below
    assert hsa.s_value(tab, "all", 0.15, 0.3) == pytest.approx(1 / 6)  # only 0.2 is < 0.3
    assert hsa.s_value(tab, "preserving", 0.15, 1.0) == pytest.approx(2 / 3)
    assert hsa.s_value(tab, "fog", 0.15, 1.0) == pytest.approx(1.0)


def test_editor_win_rates(tmp_path):
    tab = tiny_scores_table(tmp_path)
    rates = hsa.editor_win_rates(tab, 0.15)
    # crop0: p1 (e1 0.3) vs p2 (e2 0.8) -> e1 wins; crop1 p3 vs p4: p4 not covered -> no pair;
    # crop2 p5 (12.0) vs p6 (0.6) -> e2 wins; crop3 p7 vs p8: p8 unscored -> no pair
    assert rates == {"e1": 0.5, "e2": 0.5}


# audit S


def _audit_rule(visible: int, alt_offset: int = 0):
    chg = sorted(
        it["item_id"]
        for it in ITEMS.values()
        if hsa.block_of(it) == "S" and hsa.s_kind(it) == "change"
    )
    vis = set(chg[:visible])

    def rule(ri, it, k):
        kind = hsa.s_kind(it) if hsa.block_of(it) == "S" else None
        if kind == "change":
            if it["item_id"] in vis:
                return True
            return (ri + chg.index(it["item_id"]) + alt_offset) % 2 == 0
        if kind == "null":
            return (ri + int(it["item_id"][-1])) % 2 == 0
        return True

    return rule


def test_audit_passes_with_no_visible_change_and_fails_at_sixty_percent():
    groups = list(range(0, 84, 7))  # 12 raters
    p0 = hsa.audit_s(
        raters_of(payloads_from_rule(groups, _audit_rule(0))), 600, np.random.default_rng(0)
    )
    assert p0["verdict"] == "PASS", p0["reason"]
    assert p0["groups"]["change"]["est"] == pytest.approx(0.5, abs=0.05)
    assert p0["groups"]["change"]["hi"] < hsa.AUDIT_UPPER
    p60 = hsa.audit_s(  # 7 of 12 change items visible (58%)
        raters_of(payloads_from_rule(groups, _audit_rule(7))), 600, np.random.default_rng(0)
    )
    assert p60["verdict"] == "FAIL", p60["reason"]
    assert p60["groups"]["change"]["est"] > 0.75
    assert p60["implied_visible_share"]["point"] > 0.5


def test_audit_not_evaluable_when_preconditions_fail():
    ok = {"est": 0.5, "lo": 0.4, "hi": 0.6, "n": 48}
    ch = {"est": 0.5, "lo": 0.4, "hi": 0.6, "n": 144}
    pos = {"est": 0.95, "lo": 0.85, "hi": 1.0, "n": 48}
    assert hsa.audit_decision(ch, ok, pos)[0] == "PASS"
    v, why = hsa.audit_decision(ch, {**ok, "est": 0.80, "lo": 0.6, "hi": 0.9}, pos)
    assert v == "NOT EVALUABLE" and "null precondition" in why
    # the band edges are inside the band; just outside is not
    edge = {"lo": 0.4, "hi": 0.6, "n": 24}
    assert hsa.audit_decision(ch, {**edge, "est": 0.75}, pos)[0] == "PASS"
    assert hsa.audit_decision(ch, {**edge, "est": 0.25}, pos)[0] == "PASS"
    assert hsa.audit_decision(ch, {**edge, "est": 0.76}, pos)[0] == "NOT EVALUABLE"
    assert hsa.audit_decision(ch, {**edge, "est": 0.24}, pos)[0] == "NOT EVALUABLE"
    v, why = hsa.audit_decision(ch, {**ok, "est": 0.59, "lo": 0.52, "hi": 0.69}, pos)
    assert v == "NOT EVALUABLE" and "excludes 0.5" in why
    v, why = hsa.audit_decision(ch, ok, {**pos, "est": 0.7, "lo": 0.5})
    assert v == "NOT EVALUABLE" and "positive-control" in why
    v, why = hsa.audit_decision(ch, ok, {**pos, "est": 0.85, "lo": 0.6})
    assert v == "NOT EVALUABLE" and "lower CI" in why
    assert hsa.audit_decision({**ch, "hi": 0.8}, ok, pos)[0] == "FAIL"
    assert hsa.audit_decision({**ch, "n": 0}, ok, pos)[0] == "NOT EVALUABLE"


def test_audit_positive_control_failure_blocks_a_pass_through_the_raters():
    groups = list(range(0, 84, 7))

    def rule(ri, it, k):
        if hsa.block_of(it) == "S" and hsa.s_kind(it) == "positive":
            return ri % 2 == 0  # raters miss half of the obvious controls
        return _audit_rule(0)(ri, it, k)

    a = hsa.audit_s(raters_of(payloads_from_rule(groups, rule)), 400, np.random.default_rng(0))
    assert a["verdict"] == "NOT EVALUABLE" and "positive" in a["reason"]


def test_audit_report_text_states_what_pass_licenses():
    groups = list(range(0, 84, 7))
    a = hsa.audit_s(
        raters_of(payloads_from_rule(groups, _audit_rule(0))), 200, np.random.default_rng(0)
    )
    text = "\n".join(hsa.format_audit(a))
    assert "VERDICT: PASS" in text and "sub-1 ref-px share" in text and "NULL items" in text


# loading and exclusions


def test_load_filters_and_first_file_per_pid(tmp_path):
    base = payloads_from_rule([0], lambda *a: True)[0]
    cases = {
        "good1": {**base, "pid": "good1"},
        "smoke_1": {**base, "pid": "smoke_1"},
        "selftest_1": {**base, "pid": "selftest_1"},
        "pilot_1": {**base, "pid": "pilot_1"},
        "pilot_selftest_7": {**base, "pid": "pilot_selftest_7"},
        "old": {**base, "pid": "old", "version": "v4.4"},
        "dup_a": {**base, "pid": "dupe", "submitted": "2026-10-07T10:30:00Z", "marker": "second"},
        "dup_b": {**base, "pid": "dupe", "submitted": "2026-10-07T10:10:00Z", "marker": "first"},
    }
    for name, p in cases.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(p))
    (tmp_path / "junk.json").write_text("{not json")
    out, log = hsa.load_payloads(tmp_path)
    assert sorted(p["pid"] for p in out) == ["dupe", "good1"]
    assert next(p for p in out if p["pid"] == "dupe")["marker"] == "first"
    assert set(log) >= {"test_pid", "pilot", "wrong_version", "duplicate_pid", "unreadable"}
    out2, _ = hsa.load_payloads(tmp_path, include_pilot=True)
    assert "pilot_1" in {p["pid"] for p in out2}
    # a live self-test (?pilot=1&c=selftest_N) is never analysed, even with --include-pilot
    assert "pilot_selftest_7" not in {p["pid"] for p in out2}


def test_design_check_skips_other_builds_and_designs(tmp_path):
    good = payloads_from_rule([0], lambda *a: True)[0]
    v50 = {  # a v5.0-shaped pilot payload: 85 trials, tokens of the old build
        **good,
        "pid": "pilot_",
        "version": "v5.0",
        "results": [{**good["results"][i % 50], "tok": f"old{i:04d}", "pos": i} for i in range(85)],
    }
    wrong_count = {  # right version and tokens, but 85 counted trials
        **good,
        "pid": "long",
        "results": [dict(good["results"][i % 50], pos=i) for i in range(85)],
    }
    unknown = {
        **good,
        "pid": "unk",
        "results": [*good["results"][:-1], {**good["results"][-1], "tok": "feedfacecafe"}],
    }
    wrong_version = {**good, "pid": "ver", "version": "v5.1"}
    cases = {
        "good": good,
        "pilot_": v50,
        "long": wrong_count,
        "unk": unknown,
        "ver": wrong_version,
    }
    for name, p in cases.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(p))
    for include_pilot in (False, True):
        out, log = hsa.load_payloads(tmp_path, include_pilot=include_pilot, key=KEY)
        assert [p["pid"] for p in out] == ["t000"]
        why = " | ".join(log["wrong_design"])
        assert "long: 85 counted trials" in why and "design has 50" in why
        assert "unk: unknown build" in why and "ver: version v5.1 differs" in why
        assert ("pilot_: version v5.0 differs" in why) is include_pilot
        assert ("pilot_" in log.get("pilot", [])) is (not include_pilot)
    # without a key nothing is checked (older callers)
    out, _ = hsa.load_payloads(tmp_path, include_pilot=True)
    assert {p["pid"] for p in out} == {"t000", "pilot_", "long", "unk", "ver"}
    # the report lists the skipped payloads with their reason
    _, log = hsa.load_payloads(tmp_path, True, KEY)
    text = "\n".join(hsa.format_exclusions(log, [], []))
    assert "skipped wrong_design: 4" in text and "unknown build" in text


def test_design_check_accepts_an_old_key_with_its_own_payloads():
    """A v5.0 key (85 trials, version v5.0) still loads its own v5.0 payloads."""
    old = json.loads(json.dumps(KEY))
    old["build"]["version"] = "v5.0"
    old["build"]["constants"]["EXPECTED_BLOCKS"] = {
        "R": 21,
        "L": 12,
        "PAN": 4,
        "CATCH": 6,
        "C": 12,
        "S": 20,
        "B": 10,
    }
    p = payloads_from_rule([0], lambda *a: True)[0]
    assert hsa.design_problem(p, old) is not None  # v5.2 payload, 50 trials
    assert hsa.design_problem({**p, "version": "v5.0"}, old).startswith("50 counted trials")


def test_exclusion_rules():
    groups = [0, 1, 2, 3, 4]

    def rule(ri, it, k):
        if hsa.block_of(it) == "CATCH" and ri == 1:
            return not it["item_id"].endswith(("0", "1"))  # two of four wrong for rater 1
        return True

    pl = payloads_from_rule(groups, rule)
    # rater 2: very fast; rater 3: same side 90%
    for r in pl[2]["results"]:
        r["rt_ms"] = 600.0
    for i, r in enumerate(pl[3]["results"]):
        r["chose"] = "a" if i % 10 else "b"
        r["a_left"] = True
    rs = raters_of(pl)
    reasons = {r["pid"]: r["exclusion"] for r in rs}
    assert reasons["t000"] == [] and reasons["t004"] == []
    assert reasons["t001"] and "catch" in reasons["t001"][0]
    assert any("median RT" in w for w in reasons["t002"])
    assert any("same side" in w for w in reasons["t003"])
    assert rs[1]["catch_misses"] == 2


def test_unknown_tokens_are_counted_not_fatal():
    pl = payloads_from_rule([0], lambda *a: True)
    pl[0]["results"].append(
        {"tok": "deadbeef0000", "chose": "a", "a_left": True, "pos": 99, "rt_ms": 1000}
    )
    r = raters_of(pl)[0]
    assert r["n_unknown"] == 1 and len(r["trials"]) == 50 and r["completer"]


def test_completer_needs_submission_and_end_answers():
    pl = payloads_from_rule([0, 1], lambda *a: True)
    del pl[1]["submitted"]
    rs = raters_of(pl)
    assert rs[0]["completer"] and not rs[1]["completer"]


# blocks C, B, pan and descriptive pieces


def test_block_c_odd_picker_signature_and_pull():
    groups = list(range(0, 84, 7))

    def odd_picker(ri, it, k):
        if hsa.block_of(it) == "C":
            # always choose the more strongly restyled side: correct in forward, wrong in reverse
            return hsa.polarity_of(it) == "forward"
        return True

    c = hsa.block_c(
        raters_of(payloads_from_rule(groups, odd_picker)), 200, np.random.default_rng(0)
    )
    assert c["n_odd_picker"] == len(groups) and c["n_closer_picker"] == 0
    for row in c["table"]:
        assert row["forward"]["acc"] == 1.0 and row["reverse"]["acc"] == 0.0
        assert row["appearance_pull"]["est"] == pytest.approx(1.0)
    assert math.isfinite(c["model"]["terms"]["polarity_reverse"]["coef"])


def test_block_c_geometry_follower_has_no_pull():
    groups = list(range(0, 84, 7))
    c = hsa.block_c(
        raters_of(payloads_from_rule(groups, lambda *a: True)), 200, np.random.default_rng(0)
    )
    for row in c["table"]:
        assert row["appearance_pull"]["est"] == pytest.approx(0.0)
    assert c["model"]["terms"]["polarity_reverse"]["coef"] < -3  # strong geometry following
    assert c["n_odd_picker"] == 0


def test_choice_model_uses_statsmodels_when_importable(monkeypatch):
    class Res:
        params = np.r_[np.array([-1.0, 0.5, 0.1]), np.zeros(4)]
        bse = np.r_[np.array([0.2, 0.2, 0.2]), np.ones(4)]

    class Logit:
        def __init__(self, y, x):
            pass

        def fit(self, **kw):
            return Res()

    sm = types.ModuleType("statsmodels.api")
    sm.Logit = Logit
    pkg = types.ModuleType("statsmodels")
    pkg.api = sm
    monkeypatch.setitem(sys.modules, "statsmodels", pkg)
    monkeypatch.setitem(sys.modules, "statsmodels.api", sm)
    beta, se, engine = hsa.fit_choice_model(
        np.array([0, 1, 0, 1.0]), np.zeros((4, 3)), np.arange(4), 4
    )
    assert engine.startswith("statsmodels") and beta[0] == -1.0 and se[1] == 0.2


def test_choice_model_falls_back_to_numpy():
    rng = np.random.default_rng(0)
    n = 200
    pol = rng.integers(0, 2, n).astype(float)
    ln = rng.normal(size=n)
    r = np.repeat(np.arange(10), 20)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2 * pol + 0.5 * ln)))).astype(float)
    beta, se, engine = hsa.fit_choice_model(y, np.c_[pol, ln, pol * ln], r, 10)
    assert "numpy" in engine or "statsmodels" in engine
    assert beta[0] < -0.8 and se[0] > 0


def test_block_b_agreement_baselines_and_disagreement_classes(tmp_path):
    tab = tiny_scores_table(tmp_path)
    groups = list(range(0, 84, 7))
    # raters agree with the metric on every B item except the two lowest-gap ones
    low = sorted((it["gap"], it["item_id"]) for it in ITEMS.values() if hsa.block_of(it) == "B")[:2]
    low_ids = {i for _, i in low}

    def rule(ri, it, k):
        if hsa.block_of(it) == "B":
            return it["item_id"] not in low_ids
        return True

    # tag the lowest-gap item so the disagreement class is visible
    tok = next(t for t, it in ITEMS.items() if it.get("item_id") == low[0][1])
    ITEMS[tok]["tags"] = ["camera shift"]
    try:
        b = hsa.block_b(
            raters_of(payloads_from_rule(groups, rule)), tab, 200, np.random.default_rng(0)
        )
    finally:
        ITEMS[tok]["tags"] = []
    assert b["n_items"] == 8 and b["overall"]["agree"] == pytest.approx(0.75, abs=0.1)
    assert set(b["per_bin"]) == set(hsa.B_BINS)
    assert b["slice_conflict"]["n_items"] + b["slice_other"]["n_items"] == 8
    assert [b["per_bin"][k]["n_items"] for k in hsa.B_BINS] == [2, 3, 3]
    assert b["per_bin"]["[10,inf)"]["agree"] == 1.0
    assert b["human_ceiling_loo"] == pytest.approx(1.0)
    assert 0.0 <= b["baseline_lpips_closer"]["agree_with_metric"] <= 1.0
    assert "baseline_editor_order" in b
    assert b["auc_gap_vs_majority"]["auc"] == pytest.approx(1.0)  # larger gap, majority agrees
    assert (
        "camera shift" in b["per_tag"] and b["per_tag"]["camera shift"]["class"] == "camera-motion"
    )
    assert b["tags_assigned"] is True
    assert "camera-motion" in b["disagreement"]["by_class"]
    assert any(k.startswith("untagged") for k in b["disagreement"]["by_class"])


def test_sharpness_baseline_from_served_pngs(tmp_path):
    import cv2

    rng = np.random.default_rng(0)
    sharp = (rng.random((64, 64)) * 255).astype(np.uint8)
    soft = cv2.GaussianBlur(sharp, (0, 0), 3)
    key = {
        "items": {
            "t1": {"block": "B", "files": {"a": "t/t1/a.png", "b": "t/t1/b.png"}},
            "t2": {"block": "S", "files": {"a": "t/t2/a.png", "b": "t/t2/b.png"}},
            "t3": {"block": "R", "files": {"a": "t/t3/a.png", "b": "t/t3/b.png"}},
        }
    }
    for tok, (a, b) in {"t1": (sharp, soft), "t2": (soft, sharp)}.items():
        (tmp_path / "t" / tok).mkdir(parents=True)
        cv2.imwrite(str(tmp_path / "t" / tok / "a.png"), a)
        cv2.imwrite(str(tmp_path / "t" / tok / "b.png"), b)
    assert hsa.attach_sharpness(key, tmp_path) == 2  # R items are left alone
    assert hsa.sharper_side(key["items"]["t1"]) == "a"
    assert hsa.sharper_side(key["items"]["t2"]) == "b"
    assert "sharp_a" not in key["items"]["t3"]
    assert hsa.sharper_side({"block": "B"}) is None


def test_block_b_reports_the_sharper_side_baseline(tmp_path):
    tab = tiny_scores_table(tmp_path)
    keep = {}
    for tok, it in ITEMS.items():
        if hsa.block_of(it) == "B":
            keep[tok] = (it.get("sharp_a"), it.get("sharp_b"))
            mp = hsa.metric_pref(it)
            it["sharp_a"], it["sharp_b"] = (2.0, 1.0) if mp == "a" else (1.0, 2.0)
    try:
        b = hsa.block_b(
            raters_of(payloads_from_rule([0, 7, 14], lambda ri, it, k: True)),
            tab,
            50,
            np.random.default_rng(0),
        )
    finally:
        for tok, (sa, sb) in keep.items():
            ITEMS[tok].pop("sharp_a", None)
            ITEMS[tok].pop("sharp_b", None)
            if sa is not None:
                ITEMS[tok]["sharp_a"], ITEMS[tok]["sharp_b"] = sa, sb
    bs = b["baseline_sharper_side"]
    assert bs["n_items"] > 0 and bs["agree_with_metric"] == pytest.approx(1.0)
    assert "sharper-side rater" in " ".join(hsa.format_block_b(b))


def test_pan_and_ladder_tables():
    rs = cohort(20, {"t_R": 2.0}, seed=5)
    pan = hsa.pan_block(rs)
    assert [r["inj_med"] for r in pan] == [16.0, 32.0] and all(r["n"] == 20 for r in pan)
    lad = hsa.ladder_tables(rs)
    assert [r["level"] for r in lad["R"]] == list(hsa.RUNGS_R)
    assert [r["level"] for r in lad["L"]] == list(hsa.PEAKS_L)
    assert {r["kind"] for r in lad["CATCH"]} == {"bend"}
    assert lad["R"][-1]["acc"] > lad["R"][0]["acc"]


def test_comprehension_summary_counts_repeats():
    pl = [as_v51(p) for p in payloads_from_rule([0, 1, 2], lambda *a: True)]
    pl[0]["comprehension"][0]["attempts"] = ["yes", "no"]
    cs = hsa.comprehension_summary(raters_of(pl))
    assert cs["collected"] is True
    q1 = cs["questions"][0]
    assert q1["first_attempt_correct"] == pytest.approx(2 / 3) and q1["n_repeated"] == 1
    assert cs["questions"][1]["first_attempt_correct"] == 1.0


def test_comprehension_summary_reports_not_collected_for_v52():
    rs = raters_of(payloads_from_rule([0, 1, 2], lambda *a: True))
    assert hsa.comprehension_summary(rs) == {"collected": False}
    res = hsa.analyze_cohort(rs, KEY, None, 20, 0)
    assert res["comprehension"] == {"collected": False}
    text = "\n".join(hsa.format_cohort(res, "T"))
    assert "comprehension questions: not collected (v5.2)" in text
    assert "practice accuracy: not applicable (demonstrations)" in text


def test_v52_shaped_payload_loads_and_analyses(tmp_path):
    """No comprehension, no pause_ms, end with cv_background only, examples without a choice."""
    pl = payloads_from_rule([0, 7, 14, 21], _audit_rule(0))
    for p in pl:
        assert "comprehension" not in p and "pause_ms" not in p
        assert set(p["end"]) == {"cv_background"}
        assert p["practice"] and all("chose" not in e for e in p["practice"])
        (tmp_path / f"{p['pid']}.json").write_text(json.dumps(p))
    loaded, log = hsa.load_payloads(tmp_path)
    assert len(loaded) == 4 and "wrong_version" not in log
    rs = hsa.raters_from_payloads(loaded, KEY)
    r = rs[0]
    assert r["completer"] and len(r["trials"]) == 50 and r["n_unknown"] == 0
    assert r["cv_background"] == "no" and r["colour_vision"] is None
    assert r["comprehension"] == [] and r["pause_ms"] is None
    assert r["duration_min"] == pytest.approx(8.0)  # submitted minus started, nothing subtracted
    assert hsa.practice_summary(rs) == {
        "applicable": False,
        "note": "not applicable (demonstrations)",
    }
    res = hsa.analyze_cohort(rs, KEY, None, 20, 0)
    assert res["n_raters"] == 4 and res["audit"]["n_trials"] == 4 * 12
    assert "colour_vision" not in res["splits"] and "cv_background" in res["splits"]
    assert res["rt"]["duration_min"]["median"] == pytest.approx(8.0)
    text = "\n".join(hsa.format_cohort(res, "T"))
    assert EM_DASH not in text and "not collected (v5.2)" in text


def test_v51_shaped_payload_still_loads_and_subtracts_the_pause(tmp_path):
    p = as_v51(payloads_from_rule([0], lambda *a: True)[0])
    (tmp_path / "t000.json").write_text(json.dumps(p))
    loaded, _ = hsa.load_payloads(tmp_path)
    r = hsa.raters_from_payloads(loaded, KEY)[0]
    assert r["completer"] and r["colour_vision"] == "no" and r["pause_ms"] == 10000.0
    assert r["duration_min"] == pytest.approx(8.0 - 10.0 / 60.0)
    pr = hsa.practice_summary([r])
    assert pr["applicable"] is True and pr["accuracy"] == 1.0 and pr["n"] == 4
    assert hsa.comprehension_summary([r])["collected"] is True


def test_split_half_reliability_runs_and_reports_n():
    rs = cohort(14, {"t_R": 2.0, "rater_sd": 0.8}, seed=6)
    est = hsa.estimate_thresholds(rs, 0, None, modes=())
    sh = hsa.split_half_reliability(rs, est["_pdata"]["R"])
    assert sh["n_raters"] >= 10 and -1.0 <= sh["spearman"] <= 1.0


def test_x_served_uses_the_served_reading():
    rs = cohort(40, {"t_R": 2.0}, seed=7)
    base = hsa.estimate_thresholds(rs, 0, None, "injected", modes=())["blocks"]["R"]["fit"]["t"]
    doubled = json.loads(json.dumps(KEY))
    for it in doubled["items"].values():
        if hsa.block_of(it) in ("R", "L"):
            c = hsa.correct_of(it)
            it[f"served_score_{hsa.other_side(c)}"] = 2.0 * it["inj_med_refpx"]
    rs2 = hsa.raters_from_payloads(
        [
            {
                "pid": r["pid"],
                "version": "v5.0",
                "results": [
                    {
                        "tok": t["tok"],
                        "chose": t["chose"],
                        "a_left": t["a_left"],
                        "pos": t["pos"],
                        "rt_ms": t["rt_ms"],
                    }
                    for t in r["trials"]
                ],
                "submitted": "x",
                "end": {"a": 1},
            }
            for r in rs
        ],
        doubled,
    )
    served = hsa.estimate_thresholds(rs2, 0, None, "served", modes=())["blocks"]["R"]["fit"]["t"]
    assert 1.8 < served / base < 2.2


def test_json_clean_drops_nan_and_numpy():
    obj = {
        "a": np.float64("nan"),
        "b": np.int64(3),
        "c": (1, np.array([1.5, np.inf])),
        "_pdata": 1,
        "d": np.True_,
    }
    out = hsa.clean(obj)
    assert out == {"a": None, "b": 3, "c": [1, [1.5, None]], "d": True}
    json.dumps(out, allow_nan=False)


# simulation, report, cli


def test_catch_rule_operating_characteristics():
    assert hsa.catch_exclusion_analytic(0.5) == pytest.approx(
        1 - 5 / 16
    )  # random clicker survives 5/16 = 31% (>= 2 misses of 4 excludes)
    assert 1 - hsa.catch_exclusion_analytic(0.05) == pytest.approx(0.986, abs=0.001)
    # the catch count comes from the key's design, not from a literal
    assert hsa.catch_exclusion_analytic(0.5, 6) == pytest.approx(1 - 7 / 64)
    assert hsa.catch_exclusion_analytic(0.5, hsa.design_counts(KEY)["n_catch"]) == pytest.approx(
        hsa.catch_exclusion_analytic(0.5)
    )


def test_null_band_is_wide_enough_for_two_null_judgments_per_rater():
    assert hsa.NULL_BAND == (0.25, 0.75)

    def outside(n: int) -> float:
        return sum(
            math.comb(n, k) / 2**n
            for k in range(n + 1)
            if not hsa.NULL_BAND[0] <= k / n <= hsa.NULL_BAND[1]
        )

    assert outside(24) < 0.01  # 12 raters x 2 null items
    assert outside(36) < 0.005  # 18 raters x 2 null items
    assert "[0.40, 0.60]" not in hsa.__doc__ and "NULL_BAND" in hsa.__doc__


def test_design_counts_read_the_key():
    d = hsa.design_counts(KEY)
    assert d["blocks"] == hsa.BLOCK_COUNTS and d["total"] == 50 and d["n_catch"] == 4
    assert (d["s_change"], d["s_null"], d["s_pos"], d["s_change_pool"]) == (8, 2, 2, 12)
    # a key with another design is read as such, not through the module literals
    other = json.loads(json.dumps(KEY))
    other["build"]["constants"]["EXPECTED_BLOCKS"] = {**hsa.BLOCK_COUNTS, "CATCH": 6, "R": 21}
    other["build"]["constants"]["N_BEND"] = 6
    d2 = hsa.design_counts(other)
    assert d2["n_catch"] == 6 and d2["total"] == 50 - 4 + 6 - 14 + 21
    # no constants and no S items: the literals
    bare = hsa.design_counts({"items": {}})
    assert bare["total"] == 50 and (bare["s_change"], bare["s_null"], bare["s_pos"]) == (8, 2, 2)


def test_simulation_small_run_has_the_documented_outputs():
    sim = hsa.run_simulation(KEY, 2, 30, 0, audit_cohorts=6, audit_boot=60)
    assert set(sim["coverage"]) == {"R", "L", "ratio"}
    assert set(sim["coverage"]["R"]) == {"crossed", "rater", "scene"}
    assert set(sim["audit"]) == {"0%", "20%", "40%", "60%"}
    assert (
        sim["audit"]["60%"]["pass_main_criterion_only"]
        <= sim["audit"]["0%"]["pass_main_criterion_only"]
    )
    text = "\n".join(hsa.format_simulation(sim))
    assert "CI coverage" in text and "audit operating curve" in text and "random clicker" in text
    assert "widest interval" in hsa.conservative_statement(sim)
    assert "not measured" in hsa.conservative_statement(None)


def test_cli_demo_writes_reports_without_em_dashes(tmp_path):
    rc = hsa.main(["--demo", "8", "--boot", "40", "--out-dir", str(tmp_path), "--sim-audit-n", "5"])
    assert rc == 0
    txt = (tmp_path / "report_v5.txt").read_text(encoding="utf-8")
    js = json.loads((tmp_path / "report_v5.json").read_text(encoding="utf-8"))
    assert "VERDICT" in txt and "t_R" in txt and "Interval note" in txt
    assert EM_DASH not in txt
    assert js["analysable"]["n_raters"] == len(js["analysable"]["pids"]) > 0
    assert js["meta"]["synthetic"] is True
    assert "audit" in js["analysable"] and "thresholds" in js["analysable"]


def test_cli_without_key_or_responses_explains(tmp_path):
    with pytest.raises(SystemExit):
        hsa.main(["--key", str(tmp_path / "nokey.json"), "--out-dir", str(tmp_path)])


def test_cli_real_layout_roundtrip(tmp_path):
    """key file + response files on disk + scores/manifest: the production path."""
    (tmp_path / "key_v5.json").write_text(json.dumps(KEY))
    resp = tmp_path / "responses"
    resp.mkdir()
    groups = list(range(0, 84, 7))
    for p in payloads_from_rule(groups, _audit_rule(0)):
        (resp / f"{p['pid']}.json").write_text(json.dumps(p))
    tab_dir = tmp_path / "tab"
    tab_dir.mkdir()
    tiny_scores_table(tab_dir)
    rc = hsa.main(
        [
            "--key",
            str(tmp_path / "key_v5.json"),
            "--responses",
            str(resp),
            "--scores",
            str(tab_dir / "scores.csv"),
            "--manifest",
            str(tab_dir / "manifest.jsonl"),
            "--boot",
            "30",
            "--out-dir",
            str(tmp_path),
        ]
    )
    assert rc == 0
    js = json.loads((tmp_path / "report_v5.json").read_text(encoding="utf-8"))
    assert js["meta"]["n_loaded"] == 12 and js["meta"]["synthetic"] is False
    assert js["analysable"]["audit"]["verdict"] in ("PASS", "NOT EVALUABLE")
    assert "S_t" in js["analysable"] and "S_at_t_R" in js["analysable"]
    a = js["analysable"]
    # the second threshold column: same strata, gates and denominators as the registered one
    assert set(a["S_at_t_R_pan"]) == set(a["S_at_t_R"])
    for key, q in a["S_at_t_R_pan"].items():
        assert q.get("status") == a["S_at_t_R"][key].get("status")
        if q.get("status"):
            assert q["t_scale"] == pytest.approx(512 / 416)
    txt = (tmp_path / "report_v5.txt").read_text(encoding="utf-8")
    assert txt.count("pan unit (t / 1.231)") == sum(
        1 for k in a["S_at_t_R"] if k.endswith("|of_scored_covered")
    )


def test_display_fields_screen_rule_and_resize():
    # the page since 2026-10-09 records the painted size at Start and at submit
    f = hsa._display_fields(
        {
            "viewport": {"w": 1920, "h": 940, "dpr": 1.25},
            "display_px": 597.0,
            "display_px_end": 597.0,
        }
    )
    assert f["sizing_rule"] == "screen"
    assert f["display_px"] == 597.0 and f["display_px_end"] == 597.0
    assert f["dpr"] == 1.25 and f["resized"] is False
    g = hsa._display_fields(
        {"viewport": {"w": 2560, "h": 1300, "dpr": 1}, "display_px": 810, "display_px_end": 437}
    )
    assert g["resized"] is True
    # a zoomed browser (payloads of the 18:32 to 19:xx page carried zoom fields in the
    # viewport): the painted CSS size is taken as is, extra viewport keys are ignored
    z = hsa._display_fields(
        {
            "viewport": {"w": 910, "h": 512, "dpr": 1.5, "zoom": 1.5, "outer_w": 1366},
            "display_px": 260.7,
            "display_px_end": 260.7,
        }
    )
    assert z["display_px"] == 260.7 and z["dpr"] == 1.5 and "zoom" not in z


def test_display_fields_fixed_rule_reconstructed_from_viewport():
    # a payload of the earlier page (no display_px, same version string): 416 px for any window
    # wider than about 1360 px, (w - 110) / 3 below that, never below 300
    wide = hsa._display_fields({"viewport": {"w": 1600, "h": 900, "dpr": 1}})
    assert wide["sizing_rule"] == "fixed" and wide["display_px"] == 416.0
    assert wide["display_px_end"] == 416.0 and wide["resized"] is False
    narrow = hsa._display_fields({"viewport": {"w": 1100, "h": 700, "dpr": 2}})
    assert narrow["display_px"] == 330.0 and narrow["dpr"] == 2
    assert hsa._display_fields({"viewport": {"w": 1000, "h": 700, "dpr": 1}})["display_px"] == 300.0
    none = hsa._display_fields({})
    assert (
        none["sizing_rule"] == "fixed" and none["display_px"] is None and none["resized"] is False
    )


# split at display_px 480 (v5.2 register item (10) of 2026-10-09, descriptive)


def _sized(payload: dict, px: float) -> dict:
    """The payload as the page since 2026-10-09 writes it: the painted size at Start and submit."""
    payload["viewport"] = {"w": 1920, "h": 940, "dpr": 1}
    payload["display_px"] = payload["display_px_end"] = px
    return payload


@contextlib.contextmanager
def _b_sharper_side_is_the_metric_side():
    """Laplacian energies on every B item, the metric-preferred side the sharper one."""
    keep = {}
    for tok, it in ITEMS.items():
        if hsa.block_of(it) == "B":
            keep[tok] = (it.get("sharp_a"), it.get("sharp_b"))
            it["sharp_a"], it["sharp_b"] = (2.0, 1.0) if hsa.metric_pref(it) == "a" else (1.0, 2.0)
    try:
        yield
    finally:
        for tok, (sa, sb) in keep.items():
            ITEMS[tok].pop("sharp_a", None)
            ITEMS[tok].pop("sharp_b", None)
            if sa is not None:
                ITEMS[tok]["sharp_a"], ITEMS[tok]["sharp_b"] = sa, sb


def test_display_split_gives_thresholds_audit_rate_and_sharper_side_per_group():
    groups = list(range(0, 84, 7))  # 12 raters: 0 to 5 paint at or below 480 px, 6 to 11 above
    small, large = _audit_rule(0), _audit_rule(7)

    def rule(ri, it, k):
        if hsa.block_of(it) == "B":
            return ri < 6  # small screens take the metric (= sharper) side, large ones never
        return (small if ri < 6 else large)(ri, it, k)

    pl = payloads_from_rule(groups, rule)
    for i, p in enumerate(pl):
        _sized(p, 480.0 if i == 0 else 437.0 if i < 6 else 603.0)  # 480 itself is at or below
    with _b_sharper_side_is_the_metric_side():
        rs = raters_of(pl)
        res = hsa.analyze_cohort(rs, KEY, None, 20, 0)
    sp = res["splits"]["display_px_480"]
    assert list(sp) == ["at or below 480", "above 480"]  # every rater has a display_px
    for name, part, b_agree in (("at or below 480", rs[:6], 1.0), ("above 480", rs[6:], 0.0)):
        row = sp[name]
        assert row["n"] == 6
        fit = hsa.estimate_thresholds(part, 0, None, "injected", modes=())["blocks"]
        for blk in ("R", "L"):
            assert row[f"t_{blk}"] == fit[blk]["fit"]["t"]
            assert row[f"status_{blk}"] == fit[blk]["fit"]["status"]
            assert row[f"status_{blk}"] is not None
        # the audit rate is audit_s's CHANGE rate on the same raters, pooled over answers
        ch = hsa.audit_s(part, 50, np.random.default_rng(0))["groups"]["change"]
        assert row["audit_change"]["rate"] == pytest.approx(ch["est"])
        assert row["audit_change"]["n"] == ch["n"] > 0
        n_b = sum(1 for r in part for t in r["trials"] if t["block"] == "B")
        assert row["b_sharper_side"]["agree"] == b_agree
        assert row["b_sharper_side"]["n"] == n_b > 0
    assert sp["at or below 480"]["audit_change"]["rate"] == pytest.approx(0.5, abs=0.05)
    assert sp["above 480"]["audit_change"]["rate"] > 0.75
    text = "\n".join(hsa.format_cohort(res, "T"))
    assert "split display_px at 480 (descriptive, no verdict)" in text
    assert "  at or below 480: n=6  t_R " in text and "  above 480: n=6  t_R " in text
    assert "B agreement with the sharper side 100.0% (n=" in text
    assert "B agreement with the sharper side 0.0% (n=" in text
    assert "split display_px_480=" not in text  # not printed as a cv_background-style row


def test_display_split_missing_size_and_groups_without_data_give_a_note():
    pl = payloads_from_rule([0, 7, 14, 21], _audit_rule(0))
    _sized(pl[0], 603.0)  # one large screen; three payloads without any size and no viewport
    rs = raters_of(pl)
    assert [r["display_px"] for r in rs] == [603.0, None, None, None]
    res = hsa.analyze_cohort(rs, KEY, None, 20, 0)
    sp = res["splits"]["display_px_480"]
    assert list(sp) == ["at or below 480", "above 480", "(missing)"]
    assert sp["at or below 480"] == {"n": 0, "note": "no rater in this group"}
    assert sp["above 480"]["n"] == 1 and sp["(missing)"]["n"] == 3
    assert sp["(missing)"]["audit_change"]["n"] > 0
    # the synthetic key carries no sharpness (no served images read): a note, not a number
    b = sp["(missing)"]["b_sharper_side"]
    assert b["agree"] is None and b["n"] == 0 and "sharper side" in b["note"]
    text = "\n".join(hsa.format_cohort(res, "T"))
    assert "  at or below 480: n=0, no rater in this group" in text
    assert "  (missing): n=3  t_R " in text
    # a rater in the group but no answers at all: notes on every reading, no crash
    empty = hsa.display_split([{**rs[1], "display_px": 437.0, "trials": []}], "injected")
    row = empty["at or below 480"]
    assert row["n"] == 1 and row["t_R"] is None and row["status_R"] == "none"
    assert row["audit_change"]["rate"] is None and row["audit_change"]["n"] == 0
    assert row["audit_change"]["note"] and row["b_sharper_side"]["note"]
    assert empty["above 480"] == {"n": 0, "note": "no rater in this group"}
    assert "(missing)" not in empty
    lines = "\n".join(hsa.format_display_split(empty))
    assert "audit rate on change items n/a (n=0" in lines


def test_source_has_no_em_dash():
    src = (Path(hsa.__file__)).read_text(encoding="utf-8")
    assert EM_DASH not in src
    assert EM_DASH not in Path(__file__).read_text(encoding="utf-8")


# Safe defaults and the registered population (2026-11-16, found by an audit while the blind
# hand audit was still unlabelled). The script used to read runs/human_study/scores_r3.csv
# (readings of the metric on test edits) by default, also under --demo, and printed an
# editor ranking from it; a plain --demo overwrote the stored report. The share denominator
# followed the manifest, which grew after the registration.

import hashlib  # noqa: E402


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def _check_synthetic_report(report, expected_digest, expected_terms):
    """Compare fitted terms numerically and keep the original digest for all other fields."""
    model = report["block_c"]["model"]
    actual = model["terms"]
    assert actual.keys() == expected_terms.keys()
    for term, reference in expected_terms.items():
        # The IRLS solve uses different accumulation orders on AVX2 and AVX-512.
        assert actual[term] == pytest.approx(reference, rel=0, abs=1e-12)
    reference_model = {**model, "terms": expected_terms}
    block = {**report["block_c"], "model": reference_model}
    assert _digest({**report, "block_c": block}) == expected_digest


def _production_args(d):
    """The production path on synthetic input: key file, response files, tiny score table."""
    (d / "key_v5.json").write_text(json.dumps(KEY))
    resp = d / "responses"
    resp.mkdir()
    for p in payloads_from_rule(list(range(0, 84, 7)), _audit_rule(0)):
        (resp / f"{p['pid']}.json").write_text(json.dumps(p))
    tab = d / "tab"
    tab.mkdir()
    tiny_scores_table(tab)
    # --bundle: an empty folder, so that no test looks into the served images of the study
    return ["--key", str(d / "key_v5.json"), "--responses", str(resp), "--scores",
            str(tab / "scores.csv"), "--manifest", str(tab / "manifest.jsonl"), "--boot", "30",
            "--bundle", str(d / "no_bundle")]  # fmt: skip


def _report(out_dir):
    return json.loads((out_dir / "report_v5.json").read_text(encoding="utf-8"))


def test_the_registered_analysis_gives_the_numbers_it_gave_before_the_safe_defaults(tmp_path):
    # the hashes were taken from the script as it was before this change (commit c535323),
    # on the same synthetic input: thresholds, audit, shares and the whole cohort are equal
    # --show-editor-win-rates keeps the per-pair gaps of block B, which the old script wrote
    hsa.main(["--demo", "8", "--boot", "40", "--out-dir", str(tmp_path / "a"),
              "--sim-audit-n", "5", "--show-editor-win-rates"])  # fmt: skip
    a = _report(tmp_path / "a")["analysable"]
    # the split at display_px 480 (2026-11-29, register item (10) of 2026-10-09) is an addition
    assert "at or below 480" in a["splits"].pop("display_px_480")
    assert _digest(a["thresholds"]) == "6fd1a9b966c8d9bf"
    assert _digest(a["audit"]) == "cf4ec1a61728ece6"
    _check_synthetic_report(
        a,
        "dd6bdeda6863265b",
        {
            "polarity_reverse": {
                "coef": -10.378785037547589,
                "se": 4.753158427804527,
                "z": -2.183555460056804,
            },
            "ln_rung_centered": {
                "coef": 5.88221019624016,
                "se": 3.954022315164054,
                "z": 1.487652250641409,
            },
            "polarity_x_ln_rung": {
                "coef": -7.301844376008666,
                "se": 4.067099475668977,
                "z": -1.7953444265849,
            },
        },
    )

    args = _production_args(tmp_path)
    hsa.main([*args, "--out-dir", str(tmp_path / "b"), "--show-editor-win-rates",
              "--population", "manifest"])  # fmt: skip
    b = _report(tmp_path / "b")["analysable"]
    # the second threshold column (2026-11-28) is an addition; everything registered is unchanged
    assert "S_at_t_R_pan" not in a
    pan_b = b.pop("S_at_t_R_pan")
    assert set(pan_b) == set(b["S_at_t_R"])
    split_b = b["splits"].pop("display_px_480")
    assert "(missing)" in split_b  # the synthetic payloads carry no size
    assert _digest(b["thresholds"]) == "f169bc4694d4cb4f"
    assert _digest(b["S_t"]) == "f9ec5234bfc7de6e"
    assert _digest(b["S_at_t_R"]) == "b8d824394f942cdc"
    assert _digest(b["block_b"]) == "473e587e1df7625d"
    _check_synthetic_report(
        b,
        "b10b9873baa1ab8b",
        {
            "polarity_reverse": {
                "coef": -13.891058638529554,
                "se": 8.715993717832083,
                "z": -1.593743534958015,
            },
            "ln_rung_centered": {
                "coef": 1.8493417077279823e-15,
                "se": 3.885675020374685,
                "z": 4.759383371051075e-16,
            },
            "polarity_x_ln_rung": {
                "coef": -1.9631911757502494e-15,
                "se": 10.022561176333564,
                "z": -1.9587719558010425e-16,
            },
        },
    )

    # the defaults (no ranking, population from the score file) change nothing else
    hsa.main([*args, "--out-dir", str(tmp_path / "c")])
    c = _report(tmp_path / "c")["analysable"]
    assert c.pop("S_at_t_R_pan") == pan_b
    assert c["splits"].pop("display_px_480") == split_b
    assert "editor_win_rate" not in c["block_b"]["baseline_editor_order"]
    assert b["block_b"]["items"] and all("gap" in it for it in b["block_b"]["items"])
    assert not any("gap" in it for it in c["block_b"]["items"])  # readings of single pairs
    b["block_b"]["baseline_editor_order"].pop("editor_win_rate")
    for it in b["block_b"]["items"]:
        it.pop("gap")
    assert c == b


def test_no_ranking_is_printed_or_written_unless_it_is_asked_for(tmp_path, capsys):
    args = _production_args(tmp_path)
    hsa.main([*args, "--out-dir", str(tmp_path / "plain")])
    out = capsys.readouterr().out
    txt = (tmp_path / "plain" / "report_v5.txt").read_text(encoding="utf-8")
    js = (tmp_path / "plain" / "report_v5.json").read_text(encoding="utf-8")
    for text in (out, txt, js):
        assert "win rate" not in text and '"editor_win_rate"' not in text  # the json key
    assert "baseline editor-order rater" in txt  # the agreement, a registered number, stays
    assert json.loads(js)["meta"]["editor_win_rates_shown"] is False

    hsa.main([*args, "--out-dir", str(tmp_path / "asked"), "--show-editor-win-rates"])
    assert "editor win rates" in capsys.readouterr().out
    asked = (tmp_path / "asked" / "report_v5.json").read_text(encoding="utf-8")
    assert '"editor_win_rate"' in asked


def test_without_scores_argument_no_score_file_is_read(tmp_path, capsys, monkeypatch):
    # the old defaults pointed at the real score file; here they point at a file that would
    # show up in the report if it were read
    tab = tmp_path / "tab"
    tab.mkdir()
    tiny_scores_table(tab)
    monkeypatch.setattr(hsa, "DEFAULT_SCORES", tab / "scores.csv")
    monkeypatch.setattr(hsa, "DEFAULT_MANIFEST", tab / "manifest.jsonl")
    hsa.main(
        ["--demo", "8", "--boot", "40", "--out-dir", str(tmp_path / "o"), "--sim-audit-n", "5"]
    )
    js = _report(tmp_path / "o")
    assert "S_t" not in js["analysable"] and "S_at_t_R" not in js["analysable"]
    assert "S_at_t_R_pan" not in js["analysable"]
    assert js["meta"]["scores"] is None
    assert "thresholds" in js["analysable"]  # the thresholds need no scores
    out = capsys.readouterr().out
    # the heading of the S(t) section is printed, no value of it
    assert "win rate" not in out and "S(t) at fixed thresholds" not in out
    assert "of scored+covered" not in out and "of all generated" not in out


def test_a_synthetic_run_never_touches_the_study_folder(tmp_path, monkeypatch):
    study = tmp_path / "study"
    study.mkdir()
    (study / "report_v5.json").write_text("STORED", encoding="utf-8")
    (study / "scores_r3.csv").write_text("pair_id,value_refpx,coverage\n", encoding="utf-8")
    monkeypatch.setattr(hsa, "STUDY", study)
    monkeypatch.setattr(hsa, "DEFAULT_SCORES", study / "scores_r3.csv")
    with pytest.raises(SystemExit, match="study folder"):  # the default --out-dir
        hsa.main(["--demo", "8", "--boot", "40"])
    with pytest.raises(SystemExit, match="study folder"):
        hsa.main(["--demo", "8", "--boot", "40", "--out-dir", str(study), "--overwrite"])
    with pytest.raises(SystemExit, match="scores of the study"):
        hsa.main(["--demo", "8", "--boot", "40", "--out-dir", str(tmp_path / "o"),
                  "--scores", str(study / "scores_r3.csv")])  # fmt: skip
    assert (study / "report_v5.json").read_text(encoding="utf-8") == "STORED"
    assert not (tmp_path / "o").exists()


def test_a_stored_report_is_not_overwritten_unless_asked(tmp_path):
    args = _production_args(tmp_path)
    out = tmp_path / "out"
    hsa.main([*args, "--out-dir", str(out)])
    first = (out / "report_v5.json").read_bytes()
    with pytest.raises(SystemExit, match="--overwrite"):
        hsa.main([*args, "--out-dir", str(out)])
    assert (out / "report_v5.json").read_bytes() == first
    hsa.main([*args, "--out-dir", str(out), "--overwrite"])


def test_the_share_population_is_the_score_file_not_a_manifest_that_grew(tmp_path):
    # after the registration, more edits were generated into the same manifest: they are
    # not part of the registered population and must not enter the denominators
    args = _production_args(tmp_path)
    man = tmp_path / "tab" / "manifest.jsonl"
    rows = [json.loads(ln) for ln in man.read_text(encoding="utf-8").splitlines() if ln.strip()]
    n = len(rows)
    with man.open("a", encoding="utf-8") as fh:
        for i in range(3):
            fh.write(json.dumps(dict(rows[0], pair_id=f"generated_later_{i}")) + "\n")

    hsa.main([*args, "--out-dir", str(tmp_path / "o")])
    js = _report(tmp_path / "o")
    assert js["analysable"]["S_t"]["all"]["n_generated"] == n
    pop = js["meta"]["population"]
    assert (pop["n_population"], pop["n_manifest_rows"], pop["n_left_out"]) == (n, n + 3, 3)
    assert pop["rule"] == "scores" and js["meta"]["scores"].endswith("scores.csv")

    hsa.main([*args, "--out-dir", str(tmp_path / "m"), "--population", "manifest"])
    assert _report(tmp_path / "m")["analysable"]["S_t"]["all"]["n_generated"] == n + 3

    with pytest.raises(SystemExit, match=rf"{n} edits.*{n + 1}|{n + 1}.*{n} edits"):
        hsa.main([*args, "--out-dir", str(tmp_path / "x"), "--expect-edits", str(n + 1)])
    assert not (tmp_path / "x").exists()


def test_the_registered_score_file_must_hold_the_registered_number_of_edits(tmp_path, monkeypatch):
    # run on the study's own score file, the population has to be the 9,630 edits of the
    # registration; anything else stops the run
    assert hsa.REGISTERED_EDITS == 9630
    args = _production_args(tmp_path)
    monkeypatch.setattr(hsa, "DEFAULT_SCORES", tmp_path / "tab" / "scores.csv")
    with pytest.raises(SystemExit, match="9630"):
        hsa.main([*args, "--out-dir", str(tmp_path / "o")])
    with pytest.raises(SystemExit, match="9630"):  # also with every manifest row
        hsa.main([*args, "--out-dir", str(tmp_path / "o"), "--population", "manifest"])
    with pytest.raises(SystemExit, match="cannot be set"):  # and the number is not negotiable
        hsa.main([*args, "--out-dir", str(tmp_path / "o"), "--expect-edits", "8"])
    assert not (tmp_path / "o").exists()


def test_a_score_file_that_does_not_exist_stops_the_run(tmp_path):
    # a typo in the registered call must not give a report without S(t)
    args = _production_args(tmp_path)
    i = args.index("--scores")
    with pytest.raises(SystemExit, match="not found"):
        hsa.main([*args[:i], "--scores", str(tmp_path / "typo.csv"), *args[i + 2 :],
                  "--out-dir", str(tmp_path / "o")])  # fmt: skip
    assert not (tmp_path / "o").exists()
