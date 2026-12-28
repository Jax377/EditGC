"""Held-out evaluation on ScanNet++ nvs_sem_val: the pinned draw in the eval-only QC file.

The exam scenes come from nvs_sem_val, which is in our `train` list (r3 and the scorer
experiments of 2026-11-14 trained on them; the final scorer heads train on no ScanNet++
pair), and they must never enter the training exclusions; the draw is the first
N of sorted(nvs_sem_val), pinned before any QC (configs/scannetpp_eval_qc.json `exam`).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))

import build_scannetpp_exam as bx  # noqa: E402

QC = REPO / "configs" / "scannetpp_eval_qc.json"
SPLIT = REPO / "data" / "scannetpp" / "splits" / "nvs_sem_val.txt"


def _qc() -> dict:
    return json.loads(QC.read_text(encoding="utf-8"))


@pytest.mark.integration
def test_exam_pin_is_the_head_of_sorted_nvs_sem_val():
    if not SPLIT.is_file():
        pytest.skip("ScanNet++ split files not on this machine")
    exam = _qc()["exam"]["scenes"]
    val = sorted(SPLIT.read_text(encoding="utf-8").split())
    assert len(exam) >= 30 and exam == val[: len(exam)]


def test_exam_scenes_are_train_scenes_outside_every_test_tier_and_exclusion():
    qc = _qc()
    exam = set(qc["exam"]["scenes"])
    cfg = json.loads((REPO / "configs" / "scannetpp_eval_scenes.json").read_text(encoding="utf-8"))
    assert exam <= set(cfg["train"])
    assert not exam & set(cfg["test"])
    assert not exam & set(qc["test_qc_dropped"]["scenes"])
    excl = json.loads((REPO / "configs" / "training_exclusions.json").read_text(encoding="utf-8"))
    assert not exam & {e["scene"] for e in excl.get("scannetpp", [])}
    assert "exam" not in cfg  # the fingerprinted scene config stays untouched


def test_the_definitive_v2_recipe_draws_no_scannetpp_sample():
    """The exam is unseen by the fine-tuned matcher because of the recipe, not because of the
    exclusion list (the exam scenes are `train` scenes, see above): the definitive recipe
    gives every ScanNet++ cell the share 0.0."""
    recipe = json.loads(
        (REPO / "configs" / "recipes" / "v2_round1_current.json").read_text(encoding="utf-8")
    )
    spp = {k: v for k, v in recipe["shares"].items() if "scannet" in k.lower()}
    assert set(spp) == {"replay_scannetpp", "scannetpp_crossed"}
    assert all(v == 0.0 for v in spp.values())
    # The trainer renormalizes the shares, so a zero stays a zero whatever the others sum to.
    assert sum(recipe["shares"].values()) > 0


# scripts/build_scannetpp_exam.py: selection and the verify step


def _v(passed: bool, wm: int = 5) -> dict:
    return {"pairs": 9, "well_matched": wm, "median_epe_px": 0.5 if passed else 3.0,
            "flags": [] if passed else ["epe"], "pass": passed}  # fmt: skip


def test_final_is_the_first_n_passes_in_candidate_order():
    cands = ["a", "b", "c", "d", "e"]
    verdicts = {"a": _v(True), "b": _v(False), "c": _v(True), "d": _v(True), "e": _v(True)}
    final, short = bx.select_final(cands, verdicts, n=3)
    assert final == ["a", "c", "d"] and not short


def test_a_candidate_without_a_verdict_fails_and_a_short_draw_is_reported():
    cands = ["a", "b", "c"]
    final, short = bx.select_final(cands, {"a": _v(True), "c": _v(True)}, n=3)
    assert final == ["a", "c"] and short


def test_exam_qc_records_every_candidate_with_pass():
    qc = bx.exam_qc(["a", "b"], {"a": _v(True)})
    assert qc["a"]["pass"] is True
    assert qc["b"]["pass"] is False and qc["b"]["flags"] == ["unverifiable"]
    assert qc["b"]["well_matched"] == 0


def test_generated_scene_config_holds_only_the_slice(tmp_path):
    p = bx.write_scene_config(tmp_path / "run", ["x", "y"], "exam", "abc")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    assert cfg[bx.SLICE] == ["x", "y"] and cfg["_from"]["key"] == "exam"
    assert cfg["_from"]["qc_sha256"] == "abc"


def test_rows_of_selects_scene_rows_in_order():
    rows = [json.dumps({"provenance": {"scene": s}, "i": i}).encode() + b"\n"
            for i, s in enumerate(["a", "b", "a", "c"])]  # fmt: skip
    assert bx.rows_of(rows, {"a", "c"}) == [rows[0], rows[2], rows[3]]


def test_recorded_exam_final_is_the_first_20_passes_of_the_recorded_qc():
    qc = _qc()
    if "exam_final" not in qc:
        pytest.skip("exam_final not recorded yet")
    cands = qc["exam"]["scenes"]
    screen = qc["exam_qc"]["screen"]
    assert set(screen) == set(cands)
    p = qc["exam_qc"]["rule_params"]
    for v in screen.values():  # the rule, recomputed from the recorded numbers
        ok = v["well_matched"] >= p["min_pairs"] and v["median_epe_px"] is not None
        ok = ok and v["median_epe_px"] <= p["gate_px"]
        assert v["pass"] is ok
    final, short = bx.select_final(cands, screen, n=bx.N_FINAL)
    assert not short and qc["exam_final"]["scenes"] == final
