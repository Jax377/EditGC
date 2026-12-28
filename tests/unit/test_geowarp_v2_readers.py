"""Selection readers for the RoMa v2 fine-tune rounds:
geowarp_v2_holicity_row.py, geowarp_round_rule.py, geowarp_step_rule.py.

CPU-only, tiny synthetic score CSVs plus sidecars in a temp runs root; the bootstrap
count is patched down. No model, no GPU.
"""

from __future__ import annotations

import io
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import geowarp_round_rule as rr
import geowarp_select as gs
import geowarp_step_rule as sr
import geowarp_v2_holicity_row as hr

N_FLOOR = 10
SUB = "geowarp_v2"
REF = "v201base640"


def _scores(
    top_floor_off=0.0,
    conf_floor_off=0.0,
    seed=None,
    jitter=1e-4,
    floor_noise=0.0,
    top_neg_noise=0.0,
    conf_neg_noise=0.0,
    holes=False,
    hole_conf_anti=False,
    hole_top_anti=False,
    nan_conf_neg=False,
    cov=0.9,
):
    """One probe table, the same pair_ids for every tag. Floors = 0.1 + i/100 + offset
    (+ noise). Negatives are monotone in warp (rho 1) up to `jitter` (values differ from
    the reference, ranks do not) unless *_neg_noise scrambles that readout. `holes` adds 8
    hole_frac_base 0.5 negatives, anti-monotone on the readouts named by hole_*_anti."""
    rng = np.random.default_rng(0 if seed is None else seed)
    j = jitter if seed is not None else 0.0
    rows = []
    for recipe in ("intrinsic_albedo", "intrinsic_relight"):
        for i in range(N_FLOOR):
            base = 0.1 + i / 100 + floor_noise * rng.normal()
            rows.append(dict(pair_id=f"{recipe}_{i}", run="hypersim_test", pair_kind="model_edit",
                             polarity="positive", recipe=recipe, warp_magnitude=np.nan,
                             flow_target=np.nan, hole_frac_base=np.nan,
                             disp_med_top25=base + top_floor_off,
                             disp_med_conf=base + conf_floor_off, coverage_ab=cov))  # fmt: skip
    for i in range(40):
        wm = 1.5 * (i + 1)
        conf = 0.01 * wm + j * rng.normal() + conf_neg_noise * rng.normal()
        top = 0.01 * wm + j * rng.normal() + top_neg_noise * rng.normal()
        if nan_conf_neg and i == 7:
            conf = np.nan
        rows.append(dict(pair_id=f"neg_{i}", run="hypersim_ladder", pair_kind="ladder",
                         polarity="negative", recipe=np.nan, warp_magnitude=wm, flow_target=wm,
                         hole_frac_base=0.0, disp_med_top25=top, disp_med_conf=conf,
                         coverage_ab=cov))  # fmt: skip
    for i in range(8 if holes else 0):
        wm = 2.0 + 7.0 * i
        rows.append(dict(pair_id=f"hole_{i}", run="hypersim_ladder", pair_kind="ladder",
                         polarity="negative", recipe=np.nan, warp_magnitude=wm, flow_target=wm,
                         hole_frac_base=0.5,
                         disp_med_top25=(1.0 - 0.01 * wm) if hole_top_anti else 0.01 * wm,
                         disp_med_conf=(1.0 - 0.01 * wm) if hole_conf_anti else 0.01 * wm,
                         coverage_ab=cov))  # fmt: skip
    for kind, top25, conf in (("real_real", 0.0, 0.0), ("model_edit", 1.0, 1.0)):
        for i in range(6):
            rows.append(dict(pair_id=f"ml_{kind}_{i}", run="multilum_test", pair_kind=kind,
                             polarity="positive", recipe=np.nan, warp_magnitude=np.nan,
                             flow_target=np.nan, hole_frac_base=np.nan, disp_med_top25=top25,
                             disp_med_conf=conf, coverage_ab=cov))  # fmt: skip
    return pd.DataFrame(rows)


def _put(root, tag, df, res=640, kind="ema", sidecar=True, ref=False, ident=None,
         objective=None, backbone=hr.REF_BACKBONE, checkpoint=None):  # fmt: skip
    """CSV + sidecar. The identity fields follow `ident` (default: the tag), so a HoliCity
    file written with ident=<dev tag> carries the DEV tag's checkpoint identity."""
    d = Path(root) / SUB
    d.mkdir(exist_ok=True)
    df.to_csv(d / f"probe_scores_{tag}.csv", index=False)
    if sidecar:
        i = ident or tag
        meta = {"backbone": backbone, "setting": {"H_lr": res}, "model_kind": kind,
                "checkpoint": None if ref else (checkpoint or f"ck/{i}.pt"),
                "model_sha256": None if ref else f"sha_{i}"}  # fmt: skip
        if objective:
            meta["objective"] = objective
        (d / f"probe_scores_{tag}.meta.json").write_text(json.dumps(meta), encoding="utf-8")


def _grid(root, runs: dict, steps, **kw):
    """runs: name -> kwargs for _scores (or {step: kwargs}); written for every step."""
    for run, spec in runs.items():
        for s in steps:
            sc = spec[s] if spec and all(isinstance(k, int) for k in spec) else spec
            tag = hr.tag_of(run, s)
            sc = {"seed": zlib.crc32(tag.encode()) % 1000, **sc}
            _put(root, tag, _scores(**sc), **kw)


@pytest.fixture(autouse=True)
def small_b(monkeypatch):
    monkeypatch.setattr(gs, "B", 20)
    rr._CACHE.clear()


@pytest.fixture
def root(tmp_path):
    _put(tmp_path, REF, _scores(), kind="raw", ref=True)
    return tmp_path


# reference identity


def test_reference_must_be_untrained_201_by_sidecar_not_tag(tmp_path):
    _put(tmp_path, "v2base640", _scores(), kind="raw", ref=True, backbone="romav2_2.0.0")
    with pytest.raises(SystemExit, match=r"not the untrained romav2_2.0.1"):
        hr.require_reference("v2base640", str(tmp_path), SUB, 640)
    _put(tmp_path, "trained", _scores(), kind="raw")  # has checkpoint + sha
    with pytest.raises(SystemExit, match="not the untrained"):
        hr.require_reference("trained", str(tmp_path), SUB, 640)
    _put(tmp_path, "v2base640x", _scores(), kind="raw", ref=True, res=560)
    with pytest.raises(SystemExit, match="resolution mismatch"):
        hr.require_reference("v2base640x", str(tmp_path), SUB, 640)
    _put(tmp_path, "whatever_name", _scores(), kind="raw", ref=True)  # the tag is irrelevant
    hr.require_reference("whatever_name", str(tmp_path), SUB, 640)


# HoliCity row


def _holicity(n_hole=0) -> pd.DataFrame:
    rows = []
    for i in range(30):
        wm = float(i + 1)
        rows.append(dict(pair_id=f"h{i}", run="holicity_warp", polarity="negative",
                         warp_magnitude=wm, flow_target=wm,
                         hole_frac_base=0.9 if i < n_hole else 0.0,
                         disp_med_conf=wm if i >= n_hole else 100 - wm, disp_med_top25=wm,
                         coverage_ab=0.9))  # fmt: skip
    for i in range(5):
        rows.append(dict(pair_id=f"a{i}", run="holicity_warp", polarity="negative",
                         warp_magnitude=0.0, flow_target=0.0, hole_frac_base=0.0,
                         disp_med_conf=0.001 * i, disp_med_top25=0.001 * i,
                         coverage_ab=0.9))  # fmt: skip
    return pd.DataFrame(rows)


def _hol(root, tag="t", df=None, n_hole=0, **kw):
    """DEV tag + its HoliCity file + the manifest; returns (manifest path, holicity df)."""
    df = _holicity(n_hole) if df is None else df
    _put(root, tag, _scores())
    _put(root, f"{tag}_hw", df, ident=tag, **kw)
    m = Path(root) / "holicity_warp" / "manifest.jsonl"
    m.parent.mkdir(exist_ok=True)
    m.write_text(
        "\n".join(json.dumps({"pair_id": p}) for p in _holicity().pair_id), encoding="utf-8"
    )
    return str(m), df


def test_row_is_flow_target_positive_without_hole_filter(tmp_path):
    man, df = _hol(tmp_path, n_hole=10)
    rows = hr.make_rows("t", "t_hw", str(tmp_path), SUB, 640, man)
    conf = rows[rows.statistic == "disp_med_conf"].iloc[0]
    neg = df[df.flow_target > 0]
    assert conf.n_neg == 30  # the 10 hole rows stay in
    assert conf.rho_flow == pytest.approx(
        spearmanr(neg.disp_med_conf, neg.warp_magnitude).statistic
    )
    assert conf.rho_flow < 1.0
    band = neg[neg.warp_magnitude <= 20]
    assert conf.n_band == len(band) == 20
    assert conf.rho_flow_20px == pytest.approx(
        spearmanr(band.disp_med_conf, band.warp_magnitude).statistic
    )
    top = rows[rows.statistic == "disp_med_top25"].iloc[0]
    assert top.rho_flow == pytest.approx(1.0)
    assert top.n_anchor == 5 and top.anchor_med == pytest.approx(0.002)
    assert list(rows.statistic) == list(hr.READOUTS)
    assert top.model_sha256 == "sha_t" and top.res == 640 and top.model_kind == "ema"


def test_row_main_appends_and_refuses_duplicate(tmp_path):
    _hol(tmp_path)
    argv = ["--tag", "t", "--runs-root", str(tmp_path)]
    assert hr.main(argv) == 0
    saved = hr.read_row(str(tmp_path / SUB / hr.ROW_FILE), "t", "disp_med_conf")
    assert saved.rho_flow == pytest.approx(1.0)
    with pytest.raises(SystemExit, match="already has rows"):
        hr.main(argv)


def test_row_refusals(tmp_path):
    man, _ = _hol(tmp_path)
    _put(tmp_path, "nosc_hw", _holicity(), sidecar=False)
    _put(tmp_path, "nosc", _scores())
    with pytest.raises(SystemExit, match="no sidecar"):
        hr.make_rows("nosc", "nosc_hw", str(tmp_path), SUB, 640, man)
    _put(tmp_path, "r560", _scores(), res=560)
    _put(tmp_path, "r560_hw", _holicity(), res=560, ident="r560")
    with pytest.raises(SystemExit, match="resolution mismatch"):
        hr.make_rows("r560", "r560_hw", str(tmp_path), SUB, 640, man)
    _put(tmp_path, "dev", _scores())
    _put(tmp_path, "dev_hw", _scores(), ident="dev")
    with pytest.raises(SystemExit, match="not a holicity_warp"):
        hr.make_rows("dev", "dev_hw", str(tmp_path), SUB, 640, man)


def test_row_refuses_partial_probe_against_manifest(tmp_path):
    man, _ = _hol(tmp_path, df=_holicity().iloc[:-3])
    with pytest.raises(SystemExit, match=r"3 missing.*partial probe"):
        hr.make_rows("t", "t_hw", str(tmp_path), SUB, 640, man)


def test_row_refuses_checkpoint_identity_different_from_dev_sidecar(tmp_path):
    man, _ = _hol(tmp_path)
    _put(tmp_path, "t_hw", _holicity(), ident="other_ckpt")
    with pytest.raises(SystemExit, match="identity"):
        hr.make_rows("t", "t_hw", str(tmp_path), SUB, 640, man)


def test_abs_rho_set_choice_changes_n_and_value():
    sc = _scores(holes=True, hole_top_anti=True).set_index("pair_id")
    full, n_full = hr.abs_rho(sc, "disp_med_top25")
    filt, n_filt = hr.abs_rho(sc, "disp_med_top25", hole_filter=True)
    assert (n_full, n_filt) == (48, 40)
    assert filt == pytest.approx(1.0, abs=1e-6) and full < 0.9914


def test_abs_rho_nan_negative_makes_the_statistic_nan_like_probe_log():
    sc = _scores(nan_conf_neg=True).set_index("pair_id")
    for band in (None, 20):
        rho, _ = hr.abs_rho(sc, "disp_med_conf", band)
        assert np.isnan(rho)
    assert not np.isnan(hr.abs_rho(sc, "disp_med_top25")[0])  # only the NaN readout is affected


# round rule


def test_separation_is_strict_3_vs_3():
    assert rr.separation([-3, -2, -1], [0, 1, 2], True) == "rebuilt BETTER"
    assert rr.separation([0, 1, 2], [-3, -2, -1], True) == "v1robust BETTER"
    assert rr.separation([-3, -2, 0.5], [0, 1, 2], True) == "tied"
    assert rr.separation([1, 2, 3], [0, 0.5, 0.9], False) == "rebuilt BETTER"
    assert rr.separation([1, 2, 3], [4, 5, 6], False) == "v1robust BETTER"


REB, V1R = ["reb_s0", "reb_s1", "reb_s2"], ["v1r_s0", "v1r_s1", "v1r_s2"]


def _rows(root, reb_rho, v1r_rho, ref_rho=0.990):
    out = []
    pairs = zip(REB + V1R, reb_rho + v1r_rho, strict=True)
    for tag, rho in [(REF, ref_rho)] + [(hr.tag_of(r, 1000), x) for r, x in pairs]:
        ident = hr.identity(hr.read_meta(tag, str(root), SUB))
        for col in hr.READOUTS:
            out.append(dict(tag=tag, res=640, statistic=col, rho_flow=rho, rho_flow_20px=rho - 0.01,
                            anchor_med=0.0001, anchor_p95=0.0002, **ident))  # fmt: skip
    pd.DataFrame(out).to_csv(Path(root) / SUB / hr.ROW_FILE, index=False)


def _round_grid(root, reb_off, v1r_off, **kw):
    reb = {r: {"top_floor_off": o, "conf_floor_off": o} for r, o in zip(REB, reb_off, strict=True)}
    v1r = {r: {"top_floor_off": o, "conf_floor_off": o} for r, o in zip(V1R, v1r_off, strict=True)}
    _grid(root, reb, (500, 1000), objective="v2", **kw)
    _grid(root, v1r, (500, 1000), objective="v1robust", **kw)


def _argv(root, *extra):
    return ["--rebuilt", *REB, "--v1robust", *V1R, "--ref-tag", REF, "--step", "1000",
            "--runs-root", str(root), "--boot-seeds", "0", "1", *extra]  # fmt: skip


def test_round_rule_adopts_rebuilt_when_v1robust_is_better_nowhere(root, capsys):
    _round_grid(root, [-0.10, -0.11, -0.12], [0.0, 0.01, 0.02])
    _rows(root, [0.992, 0.993, 0.994], [0.990, 0.991, 0.9915])
    assert rr.main(_argv(root)) == 0
    out = capsys.readouterr().out
    assert "DECISION: rebuilt adopted unless v1robust BETTER on any axis" in out
    assert "v1robust is BETTER on no axis: rebuilt adopted" in out
    assert "albedo" in out and "rebuilt BETTER" in out
    assert "not in the score files, not printed: illum_rho, F1 calibration" in out
    assert "anchor_med" in out and "coverage_med 0.9000" in out
    assert "s1: alb" in out  # stability seed quoted


def test_round_rule_rejects_rebuilt_when_v1robust_better_on_one_axis(root, capsys):
    _round_grid(root, [0.0, 0.01, 0.02], [-0.10, -0.11, -0.12])
    _rows(root, [0.992, 0.993, 0.994], [0.990, 0.991, 0.9915])
    rr.main(_argv(root))
    out = capsys.readouterr().out
    assert "v1robust BETTER on" in out and "rebuilt NOT adopted" in out
    assert "disp_med_conf/albedo" in out and "disp_med_top25/relight" in out


def test_round_rule_holicity_axis_alone_can_reject(root, capsys):
    _round_grid(root, [-0.10, -0.11, -0.12], [0.0, 0.01, 0.02])
    _rows(root, [0.980, 0.981, 0.982], [0.995, 0.996, 0.997])
    rr.main(_argv(root))
    out = capsys.readouterr().out
    assert "disp_med_conf/holicity_rho" in out and "rebuilt NOT adopted" in out


@pytest.fixture
def round_ok(root):
    _round_grid(root, [-0.1] * 3, [0.0] * 3)
    _rows(root, [0.992] * 3, [0.99] * 3)
    return root


def test_round_rule_refusals(round_ok):
    root = round_ok
    with pytest.raises(SystemExit, match="exactly 3 distinct"):
        rr.main(["--rebuilt", *REB[:2], "--v1robust", *V1R, "--ref-tag", REF,
                 "--runs-root", str(root)])  # fmt: skip
    (root / SUB / "probe_scores_reb_s1_s001000.csv").unlink()
    with pytest.raises(SystemExit, match="missing score file"):
        rr.main(_argv(root))


def test_round_rule_refuses_resolution_mismatch(round_ok):
    _put(round_ok, hr.tag_of("v1r_s2", 500), _scores(), res=560, objective="v1robust")
    with pytest.raises(SystemExit, match="resolution mismatch"):
        rr.main(_argv(round_ok))


def test_round_rule_refuses_missing_holicity_row(round_ok):
    df = pd.read_csv(round_ok / SUB / hr.ROW_FILE)
    df[df.tag != hr.tag_of("reb_s0", 1000)].to_csv(round_ok / SUB / hr.ROW_FILE, index=False)
    with pytest.raises(SystemExit, match="0 rows for"):
        rr.main(_argv(round_ok))


def test_round_rule_refuses_the_2_0_0_reference(round_ok):
    _put(round_ok, "v2base640", _scores(), kind="raw", ref=True, backbone="romav2_2.0.0")
    with pytest.raises(SystemExit, match=r"not the untrained romav2_2.0.1"):
        argv = _argv(round_ok)
        argv[argv.index(REF)] = "v2base640"
        rr.main(argv)


def test_round_rule_refuses_raw_weights_at_any_run_and_step(round_ok):
    _put(round_ok, hr.tag_of("v1r_s1", 500), _scores(), kind="raw", objective="v1robust")
    with pytest.raises(SystemExit, match="model_kind 'raw'"):
        rr.main(_argv(round_ok))


def test_round_rule_refuses_swapped_arms(round_ok):
    swapped = ["--rebuilt", *V1R, "--v1robust", *REB, *_argv(round_ok)[8:]]
    with pytest.raises(SystemExit, match="objective 'v1robust', expected 'v2'"):
        rr.main(swapped)


def test_round_rule_reads_the_objective_from_the_checkpoint_recipe(round_ok):
    import torch

    ck = round_ok / "reb_s0.pt"
    torch.save({"recipe": {"objective": "v1robust"}}, ck)  # wrong objective for --rebuilt
    _put(round_ok, hr.tag_of("reb_s0", 1000), _scores(), checkpoint=str(ck))
    _rows(round_ok, [0.992] * 3, [0.99] * 3)
    with pytest.raises(SystemExit, match="objective 'v1robust', expected 'v2'"):
        rr.main(_argv(round_ok))
    torch.save({"recipe": {"objective": "v2"}}, ck)
    assert rr.main(_argv(round_ok)) == 0


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("res", 560),
        ("model_kind", "raw"),
        ("model_sha256", "sha_other"),
        ("backbone", "romav2_2.0.0"),
    ],
)
def test_round_rule_refuses_saved_rows_that_do_not_match_the_dev_sidecar(round_ok, field, bad):
    p = round_ok / SUB / hr.ROW_FILE
    df = pd.read_csv(p)
    df[field] = df[field].astype(object)
    df.loc[df.tag == hr.tag_of("v1r_s0", 1000), field] = bad
    df.to_csv(p, index=False)
    with pytest.raises(SystemExit, match="HoliCity row"):
        rr.main(_argv(round_ok))


# step rule

STEPS = (500, 1000, 1500, 2000)
RUNS = ("s3", "s4", "s5")
ALL = list(STEPS)


def _step_argv(root, *extra, runs=RUNS, min_step="500"):
    return ["--runs", *runs, "--ref-tag", REF, "--runs-root", str(root), "--max-step", "2000",
            "--min-step", min_step, *extra]  # fmt: skip


def _all(root, spec=None, **kw):
    """Same _scores kwargs for every run (spec: run -> kwargs or {step: kwargs})."""
    _grid(root, spec or {r: {} for r in RUNS}, STEPS, **kw)


def _qualifying(capsys, root, **kw):
    """The candidate steps the rule prints (amendment 2026-11-14: every step that passes all
    gates in all three seeds); [] when no step qualifies."""
    sr.main(_step_argv(root, **kw))
    out = capsys.readouterr().out
    if "NO qualifying" in out:
        return []
    return [int(x) for x in re.search(r"\(candidates: \[([\d, ]+)\]\)", out).group(1).split(",")]


def test_step_rule_requires_min_step(root):
    argv = _step_argv(root)
    i = argv.index("--min-step")
    with pytest.raises(SystemExit) as e:
        sr.main(argv[:i] + argv[i + 2 :])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:  # --rho-set no longer exists
        sr.main([*argv, "--rho-set", "unfiltered"])
    assert e.value.code == 2
    with pytest.raises(SystemExit, match="multiples of 500"):
        sr.main(_step_argv(root, min_step="750"))


def test_step_rule_requires_exactly_three_distinct_seeds(root):
    _all(root)
    with pytest.raises(SystemExit, match="exactly three distinct"):
        sr.main(_step_argv(root, runs=("s3", "s4")))
    with pytest.raises(SystemExit, match="exactly three distinct"):
        sr.main(_step_argv(root, runs=("s3", "s4", "s4")))
    with pytest.raises(SystemExit, match="exactly three distinct"):
        sr.main(_step_argv(root, runs=("s3", "s4", "s5", "s6")))


def test_step_rule_candidates_qualify_in_all_seeds(root, capsys):
    bad = {"top_floor_off": 0.5, "conf_floor_off": 0.5}
    _all(root, {"s3": {500: bad, 1000: {}, 1500: {}, 2000: {}},
                "s4": {500: {}, 1000: bad, 1500: {}, 2000: {}},
                "s5": {500: {}, 1000: {}, 1500: {}, 2000: {}}})  # fmt: skip
    assert _qualifying(capsys, root) == [1500, 2000]


def test_step_rule_min_step_excludes_earlier_steps(root, capsys):
    _all(root)
    assert _qualifying(capsys, root, min_step="1500") == [1500, 2000]
    assert _qualifying(capsys, root) == ALL


def test_step_rule_fp_gate_on_conf(root, capsys):
    _all(root)
    bad = _scores(seed=5)
    bad.loc[bad.pair_kind == "real_real", "disp_med_conf"] = 2.0
    for s in (1500, 2000):
        _put(root, hr.tag_of("s4", s), bad)
    assert _qualifying(capsys, root) == [500, 1000]
    assert _qualifying(capsys, root, min_step="1500") == []


def test_step_rule_nan_on_a_gate_negative_fails_the_gate(root, capsys):
    _all(root, {r: {"nan_conf_neg": True} for r in RUNS})
    assert _qualifying(capsys, root) == []


def test_step_rule_gates_read_the_unfiltered_set(root, capsys):
    # anti-monotone conf on the 8 hole negatives: unfiltered rho < 0.9914, filtered rho = 1
    _put(root, REF, _scores(holes=True), kind="raw", ref=True)
    _all(root, {r: {"holes": True, "hole_conf_anti": True} for r in RUNS})
    assert _qualifying(capsys, root) == []


def test_step_rule_paired_rho_reads_the_hole_filtered_set(root, capsys):
    # top25 is scrambled on the hole negatives only; conf is clean. A paired rho on the
    # unfiltered set would be worse, on geowarp_select's filtered set it is tied.
    _put(root, REF, _scores(holes=True), kind="raw", ref=True)
    _all(root, {r: {"holes": True, "hole_top_anti": True} for r in RUNS})
    assert _qualifying(capsys, root) == ALL


def test_step_rule_paired_rho_worse_blocks_and_better_passes(root, capsys):
    scrambled = _scores(seed=1, top_neg_noise=0.5)
    # candidate top25 negatives scrambled, reference clean: rho worse, must not qualify
    _all(root, {r: {"top_neg_noise": 0.5} for r in RUNS})
    assert _qualifying(capsys, root) == []
    # reference scrambled, candidates clean: rho BETTER, qualifies (an inverted sign fails here)
    _put(root, REF, scrambled, kind="raw", ref=True)
    _all(root, {r: {} for r in RUNS})
    assert _qualifying(capsys, root) == ALL


def test_step_rule_conf_and_top25_are_not_swapped(root, capsys):
    # scrambled conf negatives, clean top25: the conf gate fails
    _all(root, {r: {"conf_neg_noise": 0.5} for r in RUNS})
    assert _qualifying(capsys, root) == []
    # clean conf, scrambled top25 negatives: gates pass, paired top25 rho worse
    _all(root, {r: {"top_neg_noise": 0.5} for r in RUNS})
    assert _qualifying(capsys, root) == []
    # worse top25 floors, identical conf floors: the paired comparison reads top25
    _all(root, {r: {"top_floor_off": 0.5} for r in RUNS})
    assert _qualifying(capsys, root) == []
    # worse conf floors only: paired comparison must not read conf
    _all(root, {r: {"conf_floor_off": 0.5} for r in RUNS})
    assert _qualifying(capsys, root) == ALL


def test_step_rule_numbers_do_not_depend_on_min_step(root):
    noisy = {r: {"floor_noise": 0.05, "top_floor_off": -0.01, "top_neg_noise": 0.02} for r in RUNS}
    _all(root, noisy)
    a1 = sr.evaluate_all(sr.parse_args(_step_argv(root, min_step="500")))
    a2 = sr.evaluate_all(sr.parse_args(_step_argv(root, min_step="1000")))
    keys = ["albedo_lo", "albedo_hi", "relight_lo", "relight_hi", "rho_lo", "rho_hi"]
    assert (RUNS[0], 500) not in a2
    for run in RUNS:
        tab = hr.compare_table(run, str(root), SUB, REF, sr.TOP25, 0, STEPS)
        for s in (1000, 1500, 2000):
            for k in keys:
                assert a1[(run, s)][k] == a2[(run, s)][k]
                assert a1[(run, s)][k] == pytest.approx(tab.loc[hr.tag_of(run, s), k], nan_ok=True)
    assert not np.isclose(a1[("s3", 1000)]["albedo_lo"], a1[("s3", 1000)]["albedo_hi"])


def test_step_rule_prints_coverage_per_step(root, capsys):
    _all(root, {r: {"cov": 0.8} for r in RUNS})
    res = sr.evaluate_all(sr.parse_args(_step_argv(root)))
    assert res[("s3", 1000)]["coverage"] == pytest.approx(0.8)
    assert res[("s3", 1000)]["coverage_ref"] == pytest.approx(0.9)
    sr.main(_step_argv(root))
    assert "coverage" in capsys.readouterr().out


def test_step_rule_refusals(root):
    _all(root)
    argv = _step_argv(root)
    _put(root, hr.tag_of("s4", 1000), _scores(seed=3), kind="raw")
    with pytest.raises(SystemExit, match="model_kind"):
        sr.main(argv)
    _put(root, hr.tag_of("s4", 1000), _scores(seed=3), res=560)
    with pytest.raises(SystemExit, match="resolution mismatch"):
        sr.main(argv)
    _put(root, hr.tag_of("s4", 1000), _scores(seed=3))
    (root / SUB / "probe_scores_s4_s001500.csv").unlink()
    with pytest.raises(SystemExit, match="missing score file"):
        sr.main(argv)


def test_step_rule_refuses_the_2_0_0_reference(root):
    _all(root)
    _put(root, "v2base640", _scores(), kind="raw", ref=True, backbone="romav2_2.0.0")
    argv = _step_argv(root)
    argv[argv.index(REF)] = "v2base640"
    with pytest.raises(SystemExit, match=r"not the untrained romav2_2.0.1"):
        sr.main(argv)


# step rule, --max-step

FULL = tuple(range(500, 6001, 500))


def _no_max(argv):
    i = argv.index("--max-step")
    return argv[:i] + argv[i + 2 :]


def test_step_rule_default_max_step_unchanged_when_nothing_is_probed_beyond_it(root, capsys):
    # the recorded commands that relied on the default (6000-step runs) answer as before
    _grid(root, {r: {} for r in RUNS}, FULL)
    sr.main(_no_max(_step_argv(root, min_step="3000")))
    out_default = capsys.readouterr().out
    argv = _step_argv(root, min_step="3000")
    argv[argv.index("--max-step") + 1] = "6000"
    sr.main(argv)
    assert capsys.readouterr().out == out_default
    assert "(candidates: [3000, 3500, 4000, 4500, 5000, 5500, 6000])" in out_default
    assert "--max-step" not in out_default
    # the header records the max-step the rule ran with, also when it is the default
    assert "min-step 3000, max-step 6000, runs" in out_default.splitlines()[0]


def test_step_rule_refuses_the_default_max_step_when_a_run_is_probed_beyond_it(root):
    # a 9000-step run and a forgotten flag: steps beyond 6000 would never be candidates
    _grid(root, {r: {} for r in RUNS}, FULL)
    _grid(root, {"s4": {}}, (6500, 7000))
    with pytest.raises(SystemExit) as e:
        sr.main(_no_max(_step_argv(root, min_step="3000")))
    msg = str(e.value)
    assert "--max-step" in msg and "6000" in msg
    assert "s4: [6500, 7000]" in msg and "s3:" not in msg and "s5:" not in msg
    _grid(root, {"s3": {}, "s5": {}}, (6500, 7000))
    with pytest.raises(SystemExit, match=r"s3: \[6500, 7000\].*s4: \[6500, 7000\].*s5: \["):
        sr.evaluate_all(sr.parse_args(_no_max(_step_argv(root, min_step="3000"))))
    argv = _step_argv(root, min_step="3000")
    argv[argv.index("--max-step") + 1] = "7000"
    assert ("s5", 7000) in sr.evaluate_all(sr.parse_args(argv))


def test_step_rule_explicit_max_step_names_the_probed_steps_it_leaves_out(root, capsys):
    # For a slow node, the rule runs with --max-step at the last step all three
    # seeds reached; the steps left out on purpose are named in one line, nothing else changes
    _all(root)
    sr.main(_step_argv(root))
    before = capsys.readouterr().out
    assert "--max-step" not in before
    _grid(root, {"s3": {}, "s4": {}}, (2500, 3000))
    sr.main(_step_argv(root))
    after = capsys.readouterr().out.splitlines()
    note = [ln for ln in after if "--max-step" in ln]
    assert len(note) == 1 and after.index(note[0]) == 1
    assert "max-step 2000, runs" in after[0]
    assert "2000" in note[0] and "s3: [2500, 3000]" in note[0] and "s4: [2500, 3000]" in note[0]
    assert "s5:" not in note[0]
    assert [ln for ln in after if ln is not note[0]] == before.splitlines()


def _best(capsys, root, **kw):
    """The step main prints as BEST QUALIFYING STEP, or None."""
    sr.main(_step_argv(root, **kw))
    out = capsys.readouterr().out
    m = re.search(r"BEST QUALIFYING STEP [^:]*\): (\d+)", out)
    return int(m.group(1)) if m else None


def test_step_rule_main_prints_the_best_step_not_the_earliest(root, capsys):
    # every step qualifies; the top25 floors are lowest at 1500 in all three seeds
    better = {"top_floor_off": -0.05}
    _all(root, {r: {500: {}, 1000: {}, 1500: better, 2000: {}} for r in RUNS})
    assert _qualifying(capsys, root) == ALL
    assert _best(capsys, root) == 1500


def test_step_rule_main_can_pick_the_last_step(root, capsys):
    # the retired rule needed s and s+500, so the last step could never ship
    _all(root, {r: {500: {}, 1000: {}, 1500: {}, 2000: {"top_floor_off": -0.05}} for r in RUNS})
    assert _best(capsys, root) == 2000


# --out selection record


def _strict_json(path):
    def _refuse(tok):
        raise AssertionError(f"non-JSON constant {tok} in {path}")

    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_refuse)


def test_step_rule_out_holds_what_is_printed_and_stdout_is_unchanged(root, capsys, tmp_path):
    _all(root, {r: {500: {}, 1000: {}, 1500: {"top_floor_off": -0.05}, 2000: {}} for r in RUNS})
    sr.main(_step_argv(root))
    plain = capsys.readouterr().out
    out = tmp_path / "selection" / "step_rule.json"
    sr.main(_step_argv(root, "--out", str(out)))
    assert capsys.readouterr().out == plain  # byte-identical stdout, header line included
    d = _strict_json(out)
    assert d["header_line"] == plain.splitlines()[0]
    assert "max-step 2000" in d["header_line"]
    assert (d["reference"], d["min_step"], d["max_step"]) == (REF, 500, 2000)
    assert d["runs"] == list(RUNS)
    assert d["best_step"] == 1500
    assert d["n_candidates"] == 4
    assert [c["step"] for c in d["candidates"]] == ALL
    assert len(d["rows"]) == len(RUNS) * len(STEPS)
    assert {(r["run"], r["step"]) for r in d["rows"]} == {(r, s) for r in RUNS for s in STEPS}
    at = [r for r in d["rows"] if r["step"] == 1500]
    assert all(r["ok"] and r["abs_ok"] and r["pair_ok"] for r in at)
    mean = sum(r["score"] for r in at) / 3
    best = next(c for c in d["candidates"] if c["step"] == 1500)
    assert abs(best["mean_score"] - mean) < 1e-12
    for k in ("rho", "band", "fp", "albedo_d", "relight_d", "rho_d", "verdicts", "coverage"):
        assert k in at[0]
    # the same inputs give the same file, byte for byte
    out2 = tmp_path / "selection" / "again.json"
    sr.main(_step_argv(root, "--out", str(out2)))
    assert out2.read_bytes() == out.read_bytes()


def test_step_rule_out_refuses_an_existing_file_before_anything_is_read(root, tmp_path):
    out = tmp_path / "step_rule.json"
    out.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="exists"):  # no run files exist: refused first
        sr.main(_step_argv(root, "--out", str(out)))
    assert out.read_text(encoding="utf-8") == "{}"


def test_step_rule_out_without_a_qualifying_step(root, capsys, tmp_path):
    _all(root, {r: {"nan_conf_neg": True} for r in RUNS})
    out = tmp_path / "none.json"
    sr.main(_step_argv(root, "--out", str(out)))
    assert "NO qualifying" in capsys.readouterr().out
    d = _strict_json(out)  # NaN readings are null, never the bare token NaN
    assert d["best_step"] is None
    assert d["n_candidates"] == 0 and d["candidates"] == []
    assert len(d["rows"]) == len(RUNS) * len(STEPS)
    assert not any(r["ok"] for r in d["rows"])
    assert all(r["rho"] is None for r in d["rows"])


def test_step_rule_out_names_the_shipped_run_only_when_told(root, capsys, tmp_path):
    _all(root)
    sr.main(_step_argv(root))
    plain = capsys.readouterr().out
    named = tmp_path / "named.json"
    sr.main(_step_argv(root, "--out", str(named), "--ships", "s4"))
    assert capsys.readouterr().out == plain  # --ships changes the record, never stdout
    assert _strict_json(named)["shipped_run"] == "s4"
    unnamed = tmp_path / "unnamed.json"
    sr.main(_step_argv(root, "--out", str(unnamed)))
    assert _strict_json(unnamed)["shipped_run"] is None  # not guessed from the order of --runs
    with pytest.raises(SystemExit, match="--ships"):
        sr.main(_step_argv(root, "--ships", "s9"))


def test_step_rule_out_reservation_is_removed_when_the_rule_refuses(root, tmp_path):
    out = tmp_path / "refused.json"
    with pytest.raises(SystemExit):  # no run files exist
        sr.main(_step_argv(root, "--out", str(out)))
    assert not out.exists()


def test_step_rule_out_is_reserved_while_the_rule_runs(root, tmp_path, monkeypatch):
    _all(root)
    out = tmp_path / "reserved.json"
    seen = {}
    evaluate = sr.evaluate_all

    def spy(a):
        seen["reserved"] = out.exists()
        with pytest.raises(SystemExit, match="exists"):  # a second run with the same --out
            sr.main(_step_argv(root, "--out", str(out)))
        seen["still_reserved"] = out.exists()
        return evaluate(a)

    monkeypatch.setattr(sr, "evaluate_all", spy)
    sr.main(_step_argv(root, "--out", str(out)))
    assert seen == {"reserved": True, "still_reserved": True}
    assert _strict_json(out)["best_step"] is not None


def test_step_rule_flushes_stdout_before_the_stderr_note(root, tmp_path, monkeypatch):
    _all(root)
    events = []

    class Out(io.StringIO):
        def write(self, s):
            events.append("out")
            return super().write(s)

        def flush(self):
            events.append("flush")
            super().flush()

    class Err(io.StringIO):
        def write(self, s):
            if "wrote" in s:
                events.append("note")
            return super().write(s)

    monkeypatch.setattr(sys, "stdout", Out())
    monkeypatch.setattr(sys, "stderr", Err())
    sr.main(_step_argv(root, "--out", str(tmp_path / "order.json")))
    note = events.index("note")
    last_out = max(i for i, e in enumerate(events[:note]) if e == "out")
    assert "flush" in events[last_out:note]  # merged streams keep the header as line 1
