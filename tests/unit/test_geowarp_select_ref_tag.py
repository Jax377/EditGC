"""Tests for scripts/geowarp_select.py: --ref-tag, fp_rate under --statistic, rho_le20_hf,
partial pair sets, NaN axes and a self-referencing candidate.

CPU-only, tiny synthetic probe_scores csvs in a temp runs root, no model:
  - --ref-tag TAG reads probe_scores_<TAG>.csv from the active --scores-subdir as the
    reference, bootstraps EVERY step of --run (the last one included) and every
    --extra tag against it, and the output header names TAG;
  - without the flag the reference is still the last step, the candidates are the
    other steps plus --extra, and every delta and CI equals the pre-flag draw order;
  - fp_rate reads the --statistic column, not the module default;
  - the printed table carries rho_le20_hf (<= 20 px after the hole filter) next to the
    full rho-flow, and the paired n of every axis;
  - a candidate whose pair_id set differs from the reference's prints a WARNING with the
    counts, and --strict-pairs turns that into a non-zero exit;
  - an axis with too few pairs is NaN, prints n/a (not tied) and keeps the candidate out
    of the not-worse list;
  - a candidate equal to the reference is dropped before any bootstrap draw, so the other
    candidates' numbers equal a run without it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import geowarp_select as gs

N_FLOOR = 10
N_NEG = 40
N_ML = 6
OFFSETS = {"v2base560": 0.0, "pilot_s000500": 0.5, "pilot_s001000": 0.2}


def _sidecar(csv_path) -> None:
    """geowarp_v2 score files need their .meta.json (the selector reads the resolution)."""
    import json

    Path(csv_path).with_suffix(".meta.json").write_text(
        json.dumps({"setting": {"H_lr": 560}}), encoding="utf-8"
    )


def _scores(offset: float) -> pd.DataFrame:
    """One probe_scores table; every value axis is the base shifted by `offset`."""
    rng = np.random.default_rng(123)
    rows = []
    for recipe in ("intrinsic_albedo", "intrinsic_relight"):
        base = rng.uniform(0.1, 0.2, N_FLOOR)
        for i in range(N_FLOOR):
            v = base[i] + offset
            rows.append(
                dict(
                    pair_id=f"{recipe}_{i}",
                    run="hypersim_test",
                    pair_kind="model_edit",
                    polarity="positive",
                    recipe=recipe,
                    warp_magnitude=np.nan,
                    flow_target=np.nan,
                    hole_frac_base=np.nan,
                    disp_med_top25=v,
                    disp_med_conf=v,
                )
            )
    for i in range(N_NEG):
        wm = 1.5 * (i + 1)  # 1.5 .. 60 px, 13 of them <= 20 px
        v = 0.01 * wm + offset + rng.normal(0, 0.05)
        rows.append(
            dict(
                pair_id=f"neg_{i}",
                run="hypersim_ladder",
                pair_kind="ladder",
                polarity="negative",
                recipe=np.nan,
                warp_magnitude=wm,
                flow_target=wm,
                hole_frac_base=0.0,
                disp_med_top25=v,
                disp_med_conf=v,
            )
        )
    # multilum: controls sit below the edits on top25 (FP 0) but above them on conf (FP 1)
    for kind, top25, conf in (("real_real", 0.0, 2.0), ("model_edit", 1.0, 1.0)):
        for i in range(N_ML):
            rows.append(
                dict(
                    pair_id=f"ml_{kind}_{i}",
                    run="multilum_test",
                    pair_kind=kind,
                    polarity="positive",
                    recipe=np.nan,
                    warp_magnitude=np.nan,
                    flow_target=np.nan,
                    hole_frac_base=np.nan,
                    disp_med_top25=top25,
                    disp_med_conf=conf,
                )
            )
    return pd.DataFrame(rows)


@pytest.fixture
def runs_root(tmp_path, monkeypatch):
    monkeypatch.setattr(gs, "B", 60)
    d = tmp_path / "geowarp_v2"
    d.mkdir()
    for tag, off in OFFSETS.items():
        _scores(off).to_csv(d / f"probe_scores_{tag}.csv", index=False)
        _sidecar(d / f"probe_scores_{tag}.csv")
    return tmp_path


def _args(runs_root, *extra):
    return gs.parse_args(
        ["--run", "pilot", "--runs-root", str(runs_root), "--scores-subdir", "geowarp_v2", *extra]
    )


def test_ref_tag_is_the_reference_and_every_step_is_a_candidate(runs_root, capsys):
    ref_tag, _, df = gs.compare(_args(runs_root, "--ref-tag", "v2base560"))
    assert ref_tag == "v2base560"
    assert list(df.index) == ["pilot_s000500", "pilot_s001000"]
    # candidate minus base: the constant shift moves the median by exactly the offset
    assert df.loc["pilot_s000500", "albedo_d"] == pytest.approx(0.5)
    assert df.loc["pilot_s001000", "albedo_d"] == pytest.approx(0.2)
    assert df.loc["pilot_s001000", "relight_d"] == pytest.approx(0.2)
    assert df.loc["pilot_s001000", "n_albedo"] == N_FLOOR

    gs.main(
        [
            "--run",
            "pilot",
            "--runs-root",
            str(runs_root),
            "--scores-subdir",
            "geowarp_v2",
            "--ref-tag",
            "v2base560",
        ]
    )
    out = capsys.readouterr().out
    assert out.startswith("reference: v2base560 (")
    assert "paired deltas vs v2base560" in out


def test_ref_tag_reads_from_the_active_scores_subdir(runs_root):
    (runs_root / "geowarp").mkdir()
    _scores(9.0).to_csv(runs_root / "geowarp" / "probe_scores_v2base560.csv", index=False)
    _, _, df = gs.compare(_args(runs_root, "--ref-tag", "v2base560"))
    assert df.loc["pilot_s000500", "albedo_d"] == pytest.approx(0.5)


def test_ref_tag_missing_file_exits(runs_root):
    with pytest.raises(SystemExit, match=r"probe_scores_nosuch\.csv"):
        gs.compare(_args(runs_root, "--ref-tag", "nosuch"))


def test_default_path_unchanged(runs_root):
    ref_tag, _, df = gs.compare(_args(runs_root, "--extra", "v2base560"))
    assert ref_tag == "pilot_s001000"
    assert list(df.index) == ["pilot_s000500", "v2base560"]
    assert df.loc["pilot_s000500", "albedo_d"] == pytest.approx(0.3)
    assert df.loc["v2base560", "albedo_d"] == pytest.approx(-0.2)

    # the pre-flag draw order: per candidate albedo, relight, rho, rho20 off one rng
    sub = runs_root / "geowarp_v2"
    load = lambda t: pd.read_csv(sub / f"probe_scores_{t}.csv").set_index("pair_id")  # noqa: E731
    ref = load("pilot_s001000")
    rng = np.random.default_rng(0)
    for tag in ("pilot_s000500", "v2base560"):
        oth = load(tag)
        for recipe, name in gs.FLOORS:
            d, lo, hi, n = gs.paired_delta(ref, oth, ref.recipe == recipe, np.median, rng)
            assert (
                df.loc[tag, f"{name}_d"],
                df.loc[tag, f"{name}_lo"],
                df.loc[tag, f"{name}_hi"],
                df.loc[tag, f"n_{name}"],
            ) == (d, lo, hi, n)
        # paired_rho keeps its three-value return (geowarp_final_report and
        # geowarp_threshold_posthoc unpack it); n comes from rho_n
        assert tuple(df.loc[tag, ["rho_d", "rho_lo", "rho_hi"]]) == gs.paired_rho(ref, oth, rng)
        assert tuple(
            df.loc[tag, ["rho_le20_hf_d", "rho_le20_hf_lo", "rho_le20_hf_hi"]]
        ) == gs.paired_rho(ref, oth, rng, band=20)
        assert df.loc[tag, "n_rho"] == gs.rho_n(ref, oth) == N_NEG
        assert df.loc[tag, "n_rho_le20_hf"] == gs.rho_n(ref, oth, band=20) == 13


def test_ref_step_still_works_without_ref_tag(runs_root):
    ref_tag, _, df = gs.compare(_args(runs_root, "--ref", "500"))
    assert ref_tag == "pilot_s000500"
    assert list(df.index) == ["pilot_s001000"]


def test_fp_rate_follows_the_statistic(runs_root):
    sc = _scores(0.0)
    assert gs.fp_rate(sc) == 0.0
    assert gs.fp_rate(sc, "disp_med_top25") == 0.0
    assert gs.fp_rate(sc, "disp_med_conf") == 1.0
    _, _, df = gs.compare(
        _args(runs_root, "--ref-tag", "v2base560", "--statistic", "disp_med_conf")
    )
    assert (df.fp_rate == 1.0).all()
    _, _, df = gs.compare(_args(runs_root, "--ref-tag", "v2base560"))
    assert (df.fp_rate == 0.0).all()


def _main(runs_root, *extra) -> None:
    gs.main(
        ["--run", "pilot", "--runs-root", str(runs_root), "--scores-subdir", "geowarp_v2", *extra]
    )


def _header(out: str) -> list[str]:
    return next(ln for ln in out.splitlines() if "albedo_d" in ln).split()


def _row(out: str, tag: str) -> list[str]:
    return next(ln for ln in out.splitlines() if ln.startswith(tag + " ")).split()


def _selection(out: str) -> str:
    return next(ln for ln in out.splitlines() if ln.startswith("candidates not significantly"))


def _write(runs_root, tag: str, df: pd.DataFrame) -> None:
    df.to_csv(runs_root / "geowarp_v2" / f"probe_scores_{tag}.csv", index=False)
    _sidecar(runs_root / "geowarp_v2" / f"probe_scores_{tag}.csv")


def _reduced(offset: float, drop_albedo: int, drop_neg: int) -> pd.DataFrame:
    """_scores(offset) without the first `drop_albedo` albedo rows and the last `drop_neg`
    negatives."""
    sc = _scores(offset)
    gone = {f"intrinsic_albedo_{i}" for i in range(drop_albedo)}
    gone |= {f"neg_{i}" for i in range(N_NEG - drop_neg, N_NEG)}
    return sc[~sc.pair_id.isin(gone)]


def test_table_prints_rho_le20_hf_and_the_paired_n(runs_root, capsys):
    _main(runs_root, "--ref-tag", "v2base560")
    out = capsys.readouterr().out
    cols = _header(out)
    assert "rho20_d" not in cols and "rho20" not in cols
    assert "rho_le20_hf_d" in cols and "rho_le20_hf" in cols
    assert cols.index("rho_le20_hf_d") == cols.index("rho") + 1
    for c in ("n_albedo", "n_relight", "n_rho", "n_rho_le20_hf"):
        assert c in cols
    # full pair sets: no warning; 40 negatives, 13 of them <= 20 px, all hole-free
    assert "WARNING" not in out
    row = dict(zip(["candidate", *cols], _row(out, "pilot_s001000"), strict=True))
    assert (row["n_albedo"], row["n_relight"], row["n_rho"], row["n_rho_le20_hf"]) == (
        str(N_FLOOR),
        str(N_FLOOR),
        str(N_NEG),
        "13",
    )
    # the docstring says what the band is and how it differs from the probe log column
    doc = gs.__doc__
    assert "rho_le20_hf" in doc and "hole_frac_base <= 0.05" in doc
    assert "rho_flow_20px" in doc and "0.5 px" in doc


def test_reduced_pair_set_warns_and_shows_n(runs_root, capsys):
    _write(runs_root, "pilot_s001500", _reduced(0.1, drop_albedo=3, drop_neg=10))
    _main(runs_root, "--ref-tag", "v2base560")
    out = capsys.readouterr().out
    warn = [ln for ln in out.splitlines() if ln.startswith("WARNING")]
    assert len(warn) == 1
    assert "pilot_s001500" in warn[0]
    n_ref = 2 * N_FLOOR + N_NEG + 2 * N_ML
    n_cand = n_ref - 3 - 10
    assert f"{n_cand} in candidate" in warn[0]
    assert f"{n_ref} in reference" in warn[0]
    assert f"{n_cand} shared" in warn[0]
    cols = _header(out)
    row = dict(zip(["candidate", *cols], _row(out, "pilot_s001500"), strict=True))
    assert (row["n_albedo"], row["n_relight"], row["n_rho"]) == (
        str(N_FLOOR - 3),
        str(N_FLOOR),
        str(N_NEG - 10),
    )


def test_strict_pairs_exits_nonzero(runs_root, capsys):
    _write(runs_root, "pilot_s001500", _reduced(0.1, drop_albedo=3, drop_neg=10))
    with pytest.raises(SystemExit) as e:
        _main(runs_root, "--ref-tag", "v2base560", "--strict-pairs")
    assert e.value.code not in (0, None)
    assert "pilot_s001500" in str(e.value.code)
    # full pair sets pass the strict check
    (runs_root / "geowarp_v2" / "probe_scores_pilot_s001500.csv").unlink()
    assert _main(runs_root, "--ref-tag", "v2base560", "--strict-pairs") is None


def test_nan_axis_prints_na_and_is_not_selected(runs_root, capsys):
    # both at offset 0 (= the reference): all deltas 0, CIs [0, 0], i.e. "tied" everywhere;
    # the reduced one keeps 3 albedo pairs, below the 5-pair minimum, so albedo is NaN
    _write(runs_root, "pilot_s002000", _scores(0.0))
    _write(runs_root, "pilot_s001500", _reduced(0.0, drop_albedo=N_FLOOR - 3, drop_neg=0))
    _, _, df = gs.compare(_args(runs_root, "--ref-tag", "v2base560"))
    assert np.isnan(df.loc["pilot_s001500", "albedo_d"])
    assert gs.verdict(df.loc["pilot_s001500"], "albedo") == "n/a"
    assert gs.verdict(df.loc["pilot_s002000"], "albedo") == "tied"

    _main(runs_root, "--ref-tag", "v2base560")
    out = capsys.readouterr().out
    cols = _header(out)
    row = dict(zip(["candidate", *cols], _row(out, "pilot_s001500"), strict=True))
    assert row["albedo"] == "n/a"
    assert row["n_albedo"] == "3"
    sel = _selection(out)
    assert "pilot_s002000" in sel
    assert "pilot_s001500" not in sel


def test_self_referencing_step_is_dropped_before_any_draw(runs_root, capsys):
    _, _, with_self = gs.compare(_args(runs_root, "--ref-tag", "pilot_s000500"))
    _, _, without = gs.compare(_args(runs_root, "--ref", "500"))
    assert list(with_self.index) == ["pilot_s001000"]
    pd.testing.assert_frame_equal(with_self, without)

    _main(runs_root, "--ref-tag", "pilot_s000500")
    out = capsys.readouterr().out
    notes = [ln for ln in out.splitlines() if "pilot_s000500" in ln and "dropped" in ln]
    assert len(notes) == 1


def test_self_referencing_extra_is_dropped_before_any_draw(runs_root):
    _, _, with_self = gs.compare(_args(runs_root, "--ref-tag", "v2base560", "--extra", "v2base560"))
    _, _, without = gs.compare(_args(runs_root, "--ref-tag", "v2base560"))
    assert list(with_self.index) == ["pilot_s000500", "pilot_s001000"]
    pd.testing.assert_frame_equal(with_self, without)
