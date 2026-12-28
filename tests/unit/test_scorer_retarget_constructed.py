"""Recompute targets and areas for constructed pairs made with the original homography fit.

Use synthetic content changes and object motions at two scales. The
original files must remain available when the targets are replaced.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from gconbench.scorer import constructed as co

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import scorer_retarget_constructed as cli

SIDE = 128
BASE = "ed-pre-000"
ENTRIES = (
    ("recolor", "", {}),
    ("move", "2% 8px", {"area": 0.02, "distance_refpx": 8.0, "relit": False}),
    ("move", "20% 8px", {"area": 0.2, "distance_refpx": 8.0, "relit": False}),
)


def _texture(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, size=(SIDE // 8, SIDE // 8, 3), dtype=np.uint8)
    return np.array(Image.fromarray(coarse).resize((SIDE, SIDE), Image.NEAREST))


def _png(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path)


def _rows(root: Path) -> list[dict]:
    rows = []
    for k in range(4):
        crop = f"pano{k:03d}_LD_{k:03d}_29"
        in_rel = f"holicity/{crop}_imag.jpg"
        out_rel = f"generated/ed/pre/{crop}.png"
        _png(root / in_rel, _texture(k))
        _png(root / out_rel, _texture(100 + k))
        rows.append(
            {
                "pair_id": f"ed-pre-{k:03d}",
                "pair_kind": "model_edit",
                "input": {"path": in_rel},
                "output": {"path": out_rel},
                "provenance": {"provider_id": "ed", "preset_name": "pre"},
            }
        )
    return rows


@pytest.fixture
def run(tmp_path):
    """(out, rows, data root, plan): a constructed set of three pairs as fit version 1 built it."""
    data, out = tmp_path / "data", tmp_path / "runs" / "constructed"
    rows = _rows(data)
    source = co.TestEdits(rows, data_root=data)
    crop = co.crop_of(rows[0])
    plan, index = [], []
    for recipe, size_bin, params in ENTRIES:
        e = {
            "pair_id": co.pair_id_of(BASE, recipe, 0, params),
            "base_pair_id": BASE,
            "crop": crop,
            "recipe": recipe,
            "seed": 0,
            "size_bin": size_bin,
            "params": params,
        }
        built = cli.build_v1(source, e)
        rel = f"constructed/{recipe}/{e['pair_id']}.png"
        _png(data / rel, built.image_b)
        (out / "targets").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / "targets" / f"{e['pair_id']}.npz",
            target_ab=built.target_ab.as_uint8(),
            target_ba=built.target_ba.as_uint8(),
        )
        plan.append(e)
        index.append(
            {
                "pair_id": e["pair_id"],
                "row": {"output": {"path": rel}},
                "answer": built.answer,
                "meta": {},
            }
        )
    (out / "plan.json").write_text(json.dumps({"seed": 0, "plan": plan}), encoding="utf-8")
    with (out / "index.jsonl").open("w", encoding="utf-8", newline="\n") as fh:
        for rec in reversed(index):  # the index is in finishing order, not plan order
            fh.write(json.dumps(rec) + "\n")
    cli.write_answers(out / "answers.csv", plan, {r["pair_id"]: r for r in index})
    return out, rows, data, plan


def _files(out: Path) -> dict[str, bytes]:
    return {str(p.relative_to(out)): p.read_bytes() for p in out.rglob("*") if p.is_file()}


def _answers(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return {r["pair_id"]: r for r in csv.DictReader(fh)}


def _go(run, **kw) -> dict:
    out, rows, data, _ = run
    return cli.retarget(out, rows, data, workers=1, **kw)


def test_the_fixture_is_the_defect(run):
    out, _, _, plan = run
    small, big = (cli.load_targets(out / "targets" / f"{e['pair_id']}.npz") for e in plan[1:])
    assert (big[0] == 0).mean() < 0.5  # version 1 marks most of the frame of the 20 % move
    assert (small[0] == 0).mean() > 0.9
    assert cli.unchanged_by_construction(*small) and not cli.unchanged_by_construction(*big)


def test_dry_run_counts_the_pulled_pair_and_writes_nothing(run):
    before = _files(run[0])
    counts = _go(run, dry_run=True)
    assert counts["pairs"] == 3 and counts["kept"] == 2 and counts["changed"] == 1
    assert counts["changed_by_size"] == {"move 20% 8px": 1}
    assert counts["errors"] == 0 and counts["dry_run"] is True
    assert _files(run[0]) == before


def test_retarget_rewrites_the_pulled_pair_and_keeps_the_old_files(run):
    out, rows, data, plan = run
    before = _files(out)
    big = plan[2]["pair_id"]
    old_answers = _answers(out / "answers.csv")
    counts = _go(run, dry_run=False, verify_kept=3)
    assert counts["changed"] == 1 and counts["kept"] == 2 and counts["kept_verified"] == 2
    after = _files(out)

    # the new target is the one a build with the current fit gives
    fresh = co.build_pair(co.TestEdits(rows, data_root=data), plan[2])
    t_ab, t_ba = cli.load_targets(out / "targets" / f"{big}.npz")
    assert np.array_equal(t_ab, fresh.target_ab.as_uint8())
    assert np.array_equal(t_ba, fresh.target_ba.as_uint8())
    assert 0.2 < (t_ab == 1).mean() < 0.5 and (t_ab == 0).mean() > 0.45

    # old files kept, nothing else touched
    backup = out / "targets_fit1" / f"{big}.npz"
    assert backup.read_bytes() == before[str(Path("targets") / f"{big}.npz")]
    assert (out / "index_fit1.jsonl").read_bytes() == before["index.jsonl"]
    assert (out / "answers_fit1.csv").read_bytes() == before["answers.csv"]
    assert after["plan.json"] == before["plan.json"]
    for e in plan[:2]:
        name = str(Path("targets") / f"{e['pair_id']}.npz")
        assert after[name] == before[name]
        assert not (out / "targets_fit1" / f"{e['pair_id']}.npz").exists()

    # answers and index: only the two target areas of the changed pair moved
    new_answers = _answers(out / "answers.csv")
    assert list(new_answers) == [e["pair_id"] for e in plan]  # plan order
    for pid, row in new_answers.items():
        for k, v in row.items():
            if pid == big and k in cli.AREAS:
                assert float(v) == pytest.approx(fresh.answer[k])
                assert float(v) < float(old_answers[pid][k]) - 10.0
            else:
                assert v == old_answers[pid][k]
    index = cli.read_index(out / "index.jsonl")
    assert [r["pair_id"] for r in index] == [e["pair_id"] for e in reversed(plan)]  # order kept
    assert {r["pair_id"]: r["answer"][cli.AREAS[0]] for r in index}[big] == pytest.approx(
        fresh.answer[cli.AREAS[0]]
    )

    record = json.loads((out / cli.RECORD).read_text(encoding="utf-8"))
    assert record["fit_version"] == cli.homography.FIT_VERSION
    assert record["changed_pair_ids"] == [big]


def test_a_finished_set_is_refused(run):
    _go(run, dry_run=False)
    with pytest.raises(SystemExit, match="already holds the current targets"):
        _go(run, dry_run=False)


def test_a_killed_run_is_finished_by_running_again(run):
    out, rows, data, plan = run
    big = plan[2]["pair_id"]
    old_areas = _answers(out / "answers.csv")[big]
    # the killed run wrote the new target (and its backup) but never reached the index
    fresh = co.build_pair(co.TestEdits(rows, data_root=data), plan[2])
    path = out / "targets" / f"{big}.npz"
    (out / "targets_fit1").mkdir()
    (out / "targets_fit1" / path.name).write_bytes(path.read_bytes())
    np.savez_compressed(
        path, target_ab=fresh.target_ab.as_uint8(), target_ba=fresh.target_ba.as_uint8()
    )
    counts = _go(run, dry_run=False)
    assert counts["already"] == 1 and counts["changed"] == 0
    new = _answers(out / "answers.csv")[big]
    assert float(new[cli.AREAS[0]]) == pytest.approx(fresh.answer[cli.AREAS[0]])
    assert float(new[cli.AREAS[0]]) < float(old_areas[cli.AREAS[0]])
    assert json.loads((out / cli.RECORD).read_text(encoding="utf-8"))["changed_pair_ids"] == [big]


def test_a_foreign_target_stops_the_run_before_index_and_answers(run):
    out, _, _, plan = run
    big = plan[2]["pair_id"]
    path = out / "targets" / f"{big}.npz"
    t_ab, t_ba = cli.load_targets(path)
    t_ab = t_ab.copy()
    t_ab[:4, :4] = 1 - np.minimum(t_ab[:4, :4], 1)  # neither the version-1 nor the current one
    np.savez_compressed(path, target_ab=t_ab, target_ba=t_ba)
    before = _files(out)
    with pytest.raises(SystemExit, match="1 pairs failed"):
        _go(run, dry_run=False)
    assert _files(out) == before  # no backup, no record, index and answers as they were


def test_a_changed_image_stops_the_run(run):
    out, _, data, plan = run
    rec = next(r for r in cli.read_index(out / "index.jsonl") if r["pair_id"] == plan[2]["pair_id"])
    img = np.array(Image.open(data / rec["row"]["output"]["path"]))
    img[0, 0] = 255 - img[0, 0]
    _png(data / rec["row"]["output"]["path"], img)
    with pytest.raises(SystemExit, match="1 pairs failed"):
        _go(run, dry_run=True)


def test_a_kept_pair_that_would_change_is_an_error(run, monkeypatch):
    """The verification sample guards the shortcut: if a kept pair's rebuilt target differs
    from the stored one, the run stops."""
    out, _, _, plan = run
    small = out / "targets" / f"{plan[1]['pair_id']}.npz"
    t_ab, t_ba = cli.load_targets(small)
    t_ab = t_ab.copy()
    t_ab[0, 0] = 1 - min(int(t_ab[0, 0]), 1)  # still more than half preserved: kept
    np.savez_compressed(small, target_ab=t_ab, target_ba=t_ba)
    with pytest.raises(SystemExit, match="1 pairs failed"):
        _go(run, dry_run=True, verify_kept=3)
    assert _go(run, dry_run=True, verify_kept=0)["kept"] == 2  # unseen without the sample
