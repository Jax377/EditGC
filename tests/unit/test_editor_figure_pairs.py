"""The pairs of the figure of real edits in thesis section 5.4, picked by a rule
(scripts/editor_figure_pairs.py).

Synthetic fixtures only: an invented manifest, invented eval and scorer rows, an invented
cells file. No editor output, no checkpoint, no head, no real eval file. CPU only. The
helpers of the editor-table tests are reused; those files are not changed.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "scripts"))

import test_geowarp_editor_tables as tw  # noqa: E402
import test_geowarp_editor_tables_scorer as ts  # noqa: E402

import editor_figure_pairs as fp  # noqa: E402
import geowarp_editor_tables as et  # noqa: E402

NAN = float("nan")
MAT = "pre_material_plastic"
NOOP = "pre_noop_reemit"
CUT = 2.0  # ref-px, the cut the toy cells file names
CELL_COLS = ("run", "tag", "quantity", "manifest_sha256", "scorer_sha256", "source_sha256",
             "cut_refpx", "editors_restriction")  # fmt: skip


def e(editor, i, d, a, w, *, preset=MAT, u=0.1, crop=None, box=None):
    """One edit: D in ref-px (None = no confident pixel), a in percent, w in ref-px (None =
    no w), on input ``i`` of one scene."""
    return dict(editor=editor, path=tw.hs(tw.C2, i), d=d, a=a, w=w, preset=preset, u=u,
                crop=crop, box=box)  # fmt: skip


def entries() -> list[dict]:
    """Twelve edits under the prompt of the rule (pair ids p0000 to p0011) and two under
    other prompts. With the cut at 2.0 ref-px: A = p0000, p0001, p0002; B and C = p0007 to
    p0010; D = p0003, p0004, p0005; p0006 is below the cut with a large a but w above 1
    ref-px (no group); p0011 has no D (no group)."""
    return [
        e("ed_a", 0, 0.5, 0.0, 0.1),
        e("ed_a", 1, 1.0, 0.2, 0.2),
        e("ed_a", 2, 1.5, 0.4, 0.3),
        e("ed_a", 3, 1.9, 0.6, 0.5),
        e("ed_a", 4, 1.2, 3.0, 0.9, crop=[0, 0, 8, 8], box=[0.5, 0.5, 7.5, 7.5]),
        e("ed_a", 5, 1.0, 9.0, 1.0),  # w exactly 1 ref-px: still "up to 1"
        e("ed_b", 0, 0.8, 5.0, 1.5),
        e("ed_b", 1, 2.0, 0.0, 2.0),  # D exactly on the cut: counts as changed
        e("ed_b", 2, 4.0, 0.0, 4.0),
        e("ed_b", 3, 10.0, 1.0, 9.0),
        e("ed_b", 4, 30.0, 0.0, None),
        e("ed_b", 5, None, 0.0, None),
        e("ed_a", 0, 0.0, 0.0, 0.0, preset=NOOP),
        e("ed_a", 0, 50.0, 0.0, 50.0, preset=tw.CHG),
    ]


def write_cells(path: Path, rows: list[tuple]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(CELL_COLS)
        w.writerows(rows)
    return path


def make(tmp_path: Path, es: list[dict] | None = None, *, cut=CUT) -> dict:
    """A toy run "toy" under a runs root: manifest, GeoWarp eval file and scorer file with
    their sidecars and manifest records, and the cells file of "final tables"."""
    es = entries() if es is None else es
    root = tmp_path / "runs"
    man, ev, sc, pan = [], [], [], []
    for i, x in enumerate(es):
        pid = f"p{i:04d}"
        pan.append((pid, "pyiqa_ssim", 0.5, False, ""))  # another metric of the panel file
        pan.append((pid, et.LPIPS_METRIC, 0.01 * (i + 1), False, ""))  # p0000 0.01, p0001 0.02 ...
        man.append(tw.edit(pid, x["editor"], x["preset"], x["path"], crop=x["crop"], box=x["box"]))
        if x["d"] is None:
            ev.append((pid, tw.M, NAN, False, "", 0.0, 1.0 - x["u"]))
            sc.append(ts.srow(pid, a=x["a"], cov=0.0, w=None))
        else:
            ev.append((pid, tw.M, x["d"] / 256.0, False, "", 0.9, 1.0 - x["u"]))
            sc.append(ts.srow(pid, a=x["a"], w=x["w"]))
    manifest = tw.write_manifest(root / "toy" / "manifest.jsonl", man)
    eval_csv = tw.write_eval(root / "toy" / "_eval" / "eval_geowarp_s3.csv", ev)
    tw.sidecar(eval_csv)
    tw.scored_on(eval_csv, manifest)
    scorer = ts.write_scorer(root / "toy" / "_eval" / "eval_scorer_s3.csv", sc)
    ts.scorer_sidecar(scorer)
    tw.scored_on(scorer, manifest)
    panel = tw.panel(root / "toy" / "_eval" / "eval.csv", pan)
    sha = et.file_sha256
    cells = write_cells(
        root / "tables" / "editor_cells_s3.csv",
        [
            ("toy", "s3", "D", sha(manifest), sha(scorer), sha(eval_csv), repr(cut), ""),
            ("toy", "s3", "lpips", sha(manifest), sha(scorer), sha(panel), repr(cut), ""),
            ("toy", "s3", "a", sha(manifest), sha(scorer), sha(scorer), repr(cut), ""),
            ("other_run", "s3", "D", "0" * 64, "1" * 64, "2" * 64, "9.0", ""),
        ],
    )
    rule = fp.Rule(run="toy", prompt=MAT, tag="s3", weights_sha256=tw.SHA,
                   head_sha256=ts.HEAD_SHA, scorer_file_sha256=sha(scorer))  # fmt: skip
    return dict(root=root, manifest=manifest, eval_csv=eval_csv, scorer=scorer, cells=cells,
                rule=rule, panel=panel)  # fmt: skip


def build(f: dict, **kw) -> dict:
    want = dict(spec=tw.spec(run="toy"), manifest=f["manifest"], eval_csv=f["eval_csv"],
                scorer_csv=f["scorer"], panel_csv=f["panel"], cells_csv=f["cells"],
                wordings=tw.WORDS)  # fmt: skip
    want.update(kw)
    rule = want.pop("rule", f["rule"])
    return fp.build(rule, **want)


def ids(rec: dict, slot: str) -> list[str]:
    return [c["pair_id"] for c in rec["slots"][slot]["candidates"]]


# the order of the candidates
def test_order_by_distance_breaks_ties_by_the_pair_id():
    got = fp.order_by_distance(["b", "a", "c", "d"], np.array([3.0, 1.0, 2.0, 9.0]), 2.0)
    assert [g[0] for g in got] == ["c", "a", "b", "d"]
    assert [g[1] for g in got] == [0.0, 1.0, 1.0, 7.0]


def test_two_members_at_the_same_distance_up_to_rounding_are_a_tie():
    """The median of a group with an even number of members is the midpoint of its two middle
    members: both are equally near, whatever the last bits of the floats say (found on the
    first real run, where a second reading of the files ordered the two the other way)."""
    lo, hi = 2.2621173469387754, 2.2869897959183674
    target = float(np.quantile([lo, hi], 0.5))
    assert abs(hi - target) != abs(lo - target)  # the floats disagree in the last bits
    got = fp.order_by_distance(["z_lo", "a_hi"], np.array([lo, hi]), target)
    assert [g[0] for g in got] == ["a_hi", "z_lo"]
    got = fp.order_by_distance(["a_lo", "z_hi"], np.array([lo, hi]), target)
    assert [g[0] for g in got] == ["a_lo", "z_hi"]
    assert got[0][1] == abs(lo - target)  # the distance itself is reported unrounded


def test_known_answer_of_the_four_slots(tmp_path):
    rec = build(make(tmp_path))
    pop = rec["population"]
    assert (pop["n_edits"], pop["n_without_D"], pop["prompt"]) == (12, 1, MAT)
    assert pop["lpips_median"] == pytest.approx(0.065)  # 0.01 ... 0.12 of the twelve edits
    assert rec["cut_refpx"] == CUT and rec["a_cut_pct"] == 0.5
    s = rec["slots"]
    # A: D 0.5, 1.0, 1.5 -> median 1.0; the tie of p0000 and p0002 goes to the smaller id
    assert (s["A"]["n_group"], s["A"]["target"]) == (3, 1.0)
    assert ids(rec, "A") == ["p0001", "p0000", "p0002"]
    # B: D 2, 4, 10, 30 -> median 7.0; p0008 and p0009 tie at a distance of 3
    assert (s["B"]["n_group"], s["B"]["target"]) == (4, 7.0)
    assert ids(rec, "B") == ["p0008", "p0009", "p0007", "p0010"]
    # C: the same group, 90th percentile 24.0; p0008 is the first of B and is skipped
    assert (s["C"]["n_group"], s["C"]["target"]) == (4, pytest.approx(24.0))
    assert ids(rec, "C") == ["p0010", "p0009", "p0007"]
    # D: a 0.6, 3.0, 9.0 -> median 3.0
    assert (s["D"]["n_group"], s["D"]["target"]) == (3, 3.0)
    assert ids(rec, "D") == ["p0004", "p0003", "p0005"]
    assert all(s[k]["population"] == "the prompt of the rule" for k in "ABCD")
    assert [s[k]["reading"] for k in "ABCD"] == ["d_refpx", "d_refpx", "d_refpx", "a_pct"]
    assert [s[k]["quantile"] for k in "ABCD"] == [0.5, 0.5, 0.9, 0.5]


def test_a_candidate_carries_its_readings_and_its_files(tmp_path):
    rec = build(make(tmp_path))
    c = rec["slots"]["D"]["candidates"][0]
    assert c["rank"] == 1 and c["pair_id"] == "p0004" and c["editor"] == "ed_a"
    assert c["prompt"] == MAT
    assert c["d_refpx"] == pytest.approx(1.2) and c["a_pct"] == 3.0 and c["w_refpx"] == 0.9
    assert c["u_out"] == pytest.approx(0.1)
    assert c["distance"] == 0.0
    assert c["lpips"] == pytest.approx(0.05)  # the LPIPS row of p0004, not its SSIM row
    assert c["input"] == {"path": tw.hs(tw.C2, 4), "crop": [0, 0, 8, 8]}
    assert c["output"] == {"path": "out/p0004.png", "resample_box": [0.5, 0.5, 7.5, 7.5]}
    plain = rec["slots"]["A"]["candidates"][0]
    assert plain["input"]["crop"] is None and plain["output"]["resample_box"] is None
    no_w = rec["slots"]["C"]["candidates"][0]
    assert no_w["pair_id"] == "p0010" and no_w["w_refpx"] is None


def test_the_number_of_candidates_is_capped(tmp_path):
    rec = build(make(tmp_path), n_candidates=2)
    assert ids(rec, "A") == ["p0001", "p0000"]
    assert rec["slots"]["A"]["n_group"] == 3


def test_an_empty_group_is_filled_from_all_preserving_prompts(tmp_path):
    es = [x for i, x in enumerate(entries()) if i not in (3, 4, 5)]  # no member of D
    es.append(e("ed_b", 0, 0.3, 7.0, 0.2, preset=NOOP))  # D's only member, another prompt
    rec = build(make(tmp_path, es))
    d = rec["slots"]["D"]
    assert d["population"] == "all preserving prompts"
    assert (d["n_group"], d["n_population"]) == (1, 11)  # nine of the prompt, two of the other
    assert [c["prompt"] for c in d["candidates"]] == [NOOP]
    assert rec["slots"]["A"]["population"] == "the prompt of the rule"
    assert rec["slots"]["A"]["n_population"] == 9


def test_a_group_that_is_empty_everywhere_has_no_candidate(tmp_path):
    es = [x for i, x in enumerate(entries()) if i not in (3, 4, 5)]
    d = build(make(tmp_path, es))["slots"]["D"]
    assert d["n_group"] == 0 and d["candidates"] == [] and d["target"] is None
    assert d["population"] == "all preserving prompts"


def test_the_cut_comes_from_the_tables(tmp_path):
    rec = build(make(tmp_path, cut=1.1))
    assert rec["cut_refpx"] == 1.1
    assert rec["slots"]["A"]["n_group"] == 2  # p0000 (0.5) and p0001 (1.0)
    assert rec["slots"]["B"]["n_group"] == 7  # every edit with a D of 1.1 ref-px or more


# refusals
def test_another_scorer_file_than_the_pinned_one_is_refused(tmp_path):
    f = make(tmp_path)
    rule = fp.Rule(**{**f["rule"].__dict__, "scorer_file_sha256": "f" * 64})
    with pytest.raises(et.RuleError, match="pinned"):
        build(f, rule=rule)


@pytest.mark.parametrize(
    "change",
    [dict(tag="other"), dict(weights_sha256="b" * 64), dict(head_sha256="6" * 64)],
)
def test_files_of_another_checkpoint_or_head_are_refused(tmp_path, change):
    f = make(tmp_path)
    with pytest.raises(et.RuleError):
        build(f, rule=fp.Rule(**{**f["rule"].__dict__, **change}))


@pytest.mark.parametrize(
    ("row", "match"),
    [
        (("toy", "s3", "D", "f" * 64, None, None, "2.0", ""), "manifest"),
        (("toy", "s3", "D", None, None, "f" * 64, "2.0", ""), "GeoWarp file"),
        (("toy", "s3", "a", None, None, None, "2.0", ""), "no row of the quantity D"),
    ],
)
def test_files_that_are_not_those_of_the_final_tables_are_refused(tmp_path, row, match):
    f = make(tmp_path)
    run, tag, q, man, sc, src, cut, restriction = row
    sha = et.file_sha256
    write_cells(
        f["cells"],
        [(run, tag, q, man or sha(f["manifest"]), sc or sha(f["scorer"]),
          src or sha(f["eval_csv"]), cut, restriction)],
    )  # fmt: skip
    with pytest.raises(et.RuleError, match=match):
        build(f)


@pytest.mark.parametrize(
    ("lpips_row", "match"),
    [(None, "no row of the quantity lpips"), ("f" * 64, "panel file")],
)
def test_a_panel_file_that_is_not_the_one_of_the_final_tables_is_refused(
    tmp_path, lpips_row, match
):
    f = make(tmp_path)
    sha = et.file_sha256
    rows = [("toy", "s3", "D", sha(f["manifest"]), sha(f["scorer"]), sha(f["eval_csv"]), "2.0", "")]
    if lpips_row:
        rows.append(
            ("toy", "s3", "lpips", sha(f["manifest"]), sha(f["scorer"]), lpips_row, "2.0", "")
        )
    write_cells(f["cells"], rows)
    with pytest.raises(et.RuleError, match=match):
        build(f)


def test_a_prompt_without_an_edit_is_refused(tmp_path):
    f = make(tmp_path)
    with pytest.raises(et.RuleError, match="no edit"):
        build(f, rule=fp.Rule(**{**f["rule"].__dict__, "prompt": "pre_hue_rotate_extreme"}))


def test_a_changing_prompt_is_refused(tmp_path):
    f = make(tmp_path)
    with pytest.raises(et.RuleError, match="preserving"):
        build(f, rule=fp.Rule(**{**f["rule"].__dict__, "prompt": tw.CHG}))


# the command line
def test_main_writes_one_record_and_never_overwrites(tmp_path, monkeypatch, capsys):
    f = make(tmp_path)
    monkeypatch.setitem(et.RUNS, "toy", tw.spec(run="toy"))
    monkeypatch.setenv("GCONBENCH_RUNS_ROOT", str(f["root"]))
    monkeypatch.setattr(et, "current_wordings", lambda: tw.WORDS)
    monkeypatch.setattr(fp, "RULE", f["rule"])
    out = tmp_path / "out" / "pairs.json"
    args = ["--cells", str(f["cells"]), "--out", str(out)]
    assert fp.main(args) == 0
    raw = out.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    rec = json.loads(raw)
    assert rec["rule"]["prompt"] == MAT and rec["rule"]["head_sha256"] == ts.HEAD_SHA
    assert rec["inputs"]["manifest"]["path"] == "runs/toy/manifest.jsonl"
    assert rec["inputs"]["scorer_file"]["sha256"] == f["rule"].scorer_file_sha256
    assert ids(rec, "D") == ["p0004", "p0003", "p0005"]
    printed = capsys.readouterr().out
    assert "p0004" not in printed and "ed_a" not in printed  # counts only
    assert fp.main(args) == 1
    assert out.read_bytes() == raw
    assert "refused" in capsys.readouterr().out


def test_the_committed_rule_is_the_agreed_one():
    r = fp.RULE
    assert (r.run, r.prompt, r.tag) == ("holicity_test", "pre_material_plastic", "def_s3")
    assert r.weights_sha256.startswith("7742c1f5") and r.head_sha256.startswith("f561be91")
    assert r.scorer_file_sha256.startswith("9f46f5fe")
    assert (fp.A_CUT_PCT, fp.W_STILL_REFPX, fp.N_CANDIDATES) == (0.5, 1.0, 12)
    assert fp.RECORD_VERSION == 2  # r2: LPIPS per candidate; the pick is that of the first record
    assert fp.SLOTS == {"A": ("d_refpx", 0.5), "B": ("d_refpx", 0.5), "C": ("d_refpx", 0.9),
                        "D": ("a_pct", 0.5)}  # fmt: skip
